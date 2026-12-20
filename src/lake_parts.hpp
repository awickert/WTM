#ifndef WTM_LAKE_PARTS_HPP
#define WTM_LAKE_PARTS_HPP

// THE LAKE NETWORK, HELD IN PARTS: EACH UNIT ON THE RANK THAT HOLDS IT (dev.lake_path; 2026-12-20;
// benchmark/marginal_lake_evaporation/path_in_solve/README.md, "The walk on the rank that holds
// each unit").
//
// Until this file the lake walk ran on rank 0: at every evaluation of the residual five fields
// were gathered to that rank, every lake of the landscape was walked there in series, and three
// fields were scattered back. On Corsica that block was two thirds of a 4-rank run.
//
// The lakes fall into UNITS (sets of lakes that can merge; src/lake_network.hpp), small and
// local, joined one way by overflow. Here each unit is given to ONE rank, the one that holds most
// of its cells, and every rank walks its own units:
//
//   build()     rank 0 holds the network of the whole landscape (it builds the depression
//               hierarchy). It decides the owners, and sends every rank the nodes, cells and
//               levels. Each rank keeps the units it owns as a network of its own
//               (LakeNetwork with spill_far for overflow into another rank's leaf), with its cells
//               numbered 0..n-1, and builds ONE scatter between the model's fields and those n
//               cells. Most of those cells are the rank's own; the scatter also carries the few
//               that lie on other ranks.
//   to_local / from_local   a field's values at this rank's lake cells, and back.
//   exchange()  what units sent over a sill into a unit on another rank, passed on after each
//               level of the landscape's order. Collective; skipped (on every rank alike) after a
//               level from which no overflow link crosses ranks.
//
// The hierarchy itself is still built in series, once; only its result is spread.

#include "lake_network.hpp"

#include <petscao.h>
#include <petscdmda.h>
#include <petscvec.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace wtm {

struct LakeParts {
  LakeNetwork           local;          // the units this rank owns
  std::vector<PetscInt> needed;         // their cells, as natural grid indices (j * nx + i), in local order
  std::vector<int>      to_local_node;  // by node of the whole network: this rank's node, or -1
  std::vector<char>     exchange_at;    // by level: does any overflow link from that level cross ranks?
  int                   levels = 0;     // levels in the landscape's order
  long                  units_all = 0, units_mine = 0, units_split = 0, links_crossing = 0;
  VecScatter            scatter = nullptr;
  Vec                   seq = nullptr;
  MPI_Comm              comm = MPI_COMM_NULL;

  ~LakeParts() { clear(); }
  void clear() {
    if (scatter) VecScatterDestroy(&scatter);
    if (seq) VecDestroy(&seq);
    scatter = nullptr; seq = nullptr;
  }

  // `whole`: the finished network of the landscape, read on rank 0 only (may be null elsewhere).
  void build(DM da, Vec like, const LakeNetwork* whole) {
    clear();
    PetscObjectGetComm((PetscObject)da, &comm);
    PetscMPIInt rank, nranks;
    MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &nranks);
    PetscInt M, N, m, n;
    DMDAGetInfo(da, nullptr, &M, &N, nullptr, &m, &n, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    const PetscInt *lx, *ly;
    DMDAGetOwnershipRanges(da, &lx, &ly, nullptr);
    std::vector<PetscInt> xend(m), yend(n);
    for (PetscInt a = 0, s = 0; a < m; a++) { s += lx[a]; xend[a] = s; }
    for (PetscInt a = 0, s = 0; a < n; a++) { s += ly[a]; yend[a] = s; }
    const auto rank_of = [&](const std::size_t c) {
      const PetscInt i = static_cast<PetscInt>(c % M), j = static_cast<PetscInt>(c / M);
      const PetscInt px = std::upper_bound(xend.begin(), xend.end(), i) - xend.begin();
      const PetscInt py = std::upper_bound(yend.begin(), yend.end(), j) - yend.begin();
      return static_cast<int>(py * m + px);
    };

    // ---- rank 0: owners, and the network as two flat arrays ----
    std::vector<long>   ints;
    std::vector<double> reals;
    if (rank == 0) {
      const LakeNetwork& W  = *whole;
      const int          nn = static_cast<int>(W.nodes.size()), nu = static_cast<int>(W.units.size());
      std::vector<int>   owner(nu, 0);
      long               split = 0;
      for (int u = 0; u < nu; u++) {
        std::vector<long> count(nranks, 0);
        for (const int k : W.units[u])
          if (W.nodes[k].lchild < 0 && W.nodes[k].rchild < 0)
            for (const std::size_t c : W.nodes[k].cells) count[rank_of(c)]++;
        owner[u] = static_cast<int>(std::max_element(count.begin(), count.end()) - count.begin());
        split += std::count_if(count.begin(), count.end(), [](const long v) { return v > 0; }) > 1 ? 1 : 0;
      }
      int nlev = 0;
      for (const int l : W.unit_level) nlev = std::max(nlev, l + 1);
      std::vector<long> at(nlev, 0);
      long              crossing = 0;
      for (int k = 0; k < nn; k++) {
        const int u = W.unit_of[k], l = W.nodes[k].spill_leaf;
        if (u < 0 || l < 0 || W.unit_of[l] < 0 || W.unit_of[l] == u) continue;
        if (owner[W.unit_of[l]] != owner[u]) { at[W.unit_level[u]] = 1; crossing++; }
      }
      ints = {nn, nu, nlev, split, crossing};
      for (const long v : at) ints.push_back(v);
      for (int k = 0; k < nn; k++) {
        const LakeNode& nd   = W.nodes[k];
        const int       u    = W.unit_of[k];
        const bool      leaf = nd.lchild < 0 && nd.rchild < 0;
        ints.insert(ints.end(), {nd.parent, nd.lchild, nd.rchild, nd.neighbor, nd.spill_leaf, nd.contained ? 1L : 0L,
                                 u < 0 ? -1L : owner[u], u < 0 ? 0L : W.unit_level[u],
                                 leaf ? static_cast<long>(nd.cells.size()) : 0L});
        reals.push_back(nd.sill);
        if (leaf)
          for (const std::size_t c : nd.cells) {
            ints.push_back(static_cast<long>(c));
            reals.insert(reals.end(), {W.z[c], W.area[c], W.porosity[c], W.open[c], W.land[c]});
          }
      }
      reals.push_back(W.tie);
    }
    long sizes[2] = {static_cast<long>(ints.size()), static_cast<long>(reals.size())};
    MPI_Bcast(sizes, 2, MPI_LONG, 0, comm);
    ints.resize(sizes[0]); reals.resize(sizes[1]);
    MPI_Bcast(ints.data(), static_cast<int>(sizes[0]), MPI_LONG, 0, comm);
    MPI_Bcast(reals.data(), static_cast<int>(sizes[1]), MPI_DOUBLE, 0, comm);

    // ---- every rank: keep the units it owns ----
    std::size_t  ip = 0, rp = 0;
    const int    nn = static_cast<int>(ints[ip++]);
    units_all       = ints[ip++];
    levels          = static_cast<int>(ints[ip++]);
    units_split     = ints[ip++];
    links_crossing  = ints[ip++];
    exchange_at.assign(levels, 0);
    for (int l = 0; l < levels; l++) exchange_at[l] = ints[ip++] != 0;
    struct Read { long parent, lchild, rchild, neighbor, spill, contained, owner, level, ncell; double sill; std::size_t i0, r0; };
    std::vector<Read> rd(nn);
    for (int k = 0; k < nn; k++) {
      Read& a = rd[k];
      a.parent = ints[ip++]; a.lchild = ints[ip++]; a.rchild = ints[ip++]; a.neighbor = ints[ip++]; a.spill = ints[ip++];
      a.contained = ints[ip++]; a.owner = ints[ip++]; a.level = ints[ip++]; a.ncell = ints[ip++];
      a.sill = reals[rp++]; a.i0 = ip; a.r0 = rp;
      ip += static_cast<std::size_t>(a.ncell); rp += 5 * static_cast<std::size_t>(a.ncell);
    }
    const double tie = reals[rp++];
    to_local_node.assign(nn, -1);
    int mine = 0;
    for (int k = 0; k < nn; k++)
      if (rd[k].owner == rank) to_local_node[k] = mine++;
    local = LakeNetwork{};
    local.nodes.resize(mine);
    needed.clear();
    const auto here = [&](const long g) { return g >= 0 ? to_local_node[g] : -1; };
    for (int k = 0; k < nn; k++) {
      if (to_local_node[k] < 0) continue;
      const Read& a  = rd[k];
      LakeNode&   nd = local.nodes[to_local_node[k]];
      nd.parent = here(a.parent); nd.lchild = here(a.lchild); nd.rchild = here(a.rchild); nd.neighbor = here(a.neighbor);
      nd.contained = a.contained != 0; nd.sill = a.sill; nd.level = static_cast<int>(a.level);
      if (a.spill >= 0 && to_local_node[a.spill] < 0) { nd.spill_leaf = -1; nd.spill_far = a.spill; }
      else nd.spill_leaf = here(a.spill);
      for (long q = 0; q < a.ncell; q++) {
        nd.cells.push_back(needed.size());
        needed.push_back(static_cast<PetscInt>(ints[a.i0 + q]));
        const double* v = &reals[a.r0 + 5 * static_cast<std::size_t>(q)];
        local.z.push_back(v[0]); local.area.push_back(v[1]); local.porosity.push_back(v[2]);
        local.open.push_back(v[3]); local.land.push_back(v[4]);
      }
    }
    local.finish(tie);
    units_mine = static_cast<long>(local.units.size());

    // ---- one scatter between the model's fields and this rank's lake cells ----
    AO ao;
    DMDAGetAO(da, &ao);
    std::vector<PetscInt> petsc = needed;
    AOApplicationToPetsc(ao, static_cast<PetscInt>(petsc.size()), petsc.data());
    IS from, to;
    ISCreateGeneral(PETSC_COMM_SELF, static_cast<PetscInt>(petsc.size()), petsc.data(), PETSC_COPY_VALUES, &from);
    ISCreateStride(PETSC_COMM_SELF, static_cast<PetscInt>(petsc.size()), 0, 1, &to);
    VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(petsc.size()), &seq);
    VecScatterCreate(like, from, seq, to, &scatter);
    ISDestroy(&from); ISDestroy(&to);
  }

  void to_local(Vec field, std::vector<double>& out) const {
    VecScatterBegin(scatter, field, seq, INSERT_VALUES, SCATTER_FORWARD);
    VecScatterEnd(scatter, field, seq, INSERT_VALUES, SCATTER_FORWARD);
    const PetscScalar* a;
    VecGetArrayRead(seq, &a);
    out.assign(a, a + needed.size());
    VecRestoreArrayRead(seq, &a);
  }
  // `elsewhere`: the value of every cell no rank's lakes hold.
  void from_local(const std::vector<double>& in, Vec field, const double elsewhere) const {
    PetscScalar* a;
    VecGetArray(seq, &a);
    for (std::size_t c = 0; c < needed.size(); c++) a[c] = in[c];
    VecRestoreArray(seq, &a);
    VecSet(field, elsewhere);
    VecScatterBegin(scatter, seq, field, INSERT_VALUES, SCATTER_REVERSE);
    VecScatterEnd(scatter, seq, field, INSERT_VALUES, SCATTER_REVERSE);
  }

  // What this rank's units sent to leaves on other ranks goes out; what others sent to this rank's
  // leaves comes back (to_leaf then one of local's nodes). Every rank calls this for every level.
  std::vector<LakeFar> exchange(const int level, std::vector<LakeFar>& going) const {
    std::vector<LakeFar> coming;
    if (level < 0 || level >= levels || !exchange_at[level]) return coming;   // the same answer on every rank
    PetscMPIInt nranks;
    MPI_Comm_size(comm, &nranks);
    std::vector<double> out;
    for (const LakeFar& g : going) {
      out.push_back(static_cast<double>(g.to_leaf));
      out.push_back(static_cast<double>(g.sent.rate.size())); out.push_back(static_cast<double>(g.sent.lump.size()));
      for (const LakeFlow& f : g.sent.rate) { out.push_back(f.t); out.push_back(f.amount); }
      for (const LakeFlow& f : g.sent.lump) { out.push_back(f.t); out.push_back(f.amount); }
    }
    going.clear();
    int              mine = static_cast<int>(out.size());
    std::vector<int> count(nranks), start(nranks, 0);
    MPI_Allgather(&mine, 1, MPI_INT, count.data(), 1, MPI_INT, comm);
    for (int r = 1; r < nranks; r++) start[r] = start[r - 1] + count[r - 1];
    std::vector<double> all(static_cast<std::size_t>(start[nranks - 1] + count[nranks - 1]));
    MPI_Allgatherv(out.data(), mine, MPI_DOUBLE, all.data(), count.data(), start.data(), MPI_DOUBLE, comm);
    for (std::size_t p = 0; p < all.size();) {
      const long        leaf = static_cast<long>(all[p]);
      const std::size_t nr = static_cast<std::size_t>(all[p + 1]), nl = static_cast<std::size_t>(all[p + 2]);
      p += 3;
      const int l = (leaf >= 0 && leaf < static_cast<long>(to_local_node.size())) ? to_local_node[leaf] : -1;
      if (l >= 0) {
        LakeFar a;
        a.to_leaf = l;
        for (std::size_t q = 0; q < nr; q++) a.sent.rate.push_back({all[p + 2 * q], all[p + 2 * q + 1]});
        for (std::size_t q = 0; q < nl; q++) a.sent.lump.push_back({all[p + 2 * nr + 2 * q], all[p + 2 * nr + 2 * q + 1]});
        coming.push_back(std::move(a));
      }
      p += 2 * (nr + nl);
    }
    return coming;
  }
};

}  // namespace wtm

#endif

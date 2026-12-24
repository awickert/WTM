#ifndef WTM_LAKE_PARTS_HPP
#define WTM_LAKE_PARTS_HPP

// THE LAKE NETWORK, HELD IN PARTS: EACH UNIT ON THE RANK THAT HOLDS IT (model: integrated; 2026-12-20;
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
//               LEVEL. A unit's level is the most rank crossings on any chain of overflow that
//               leads to it, so a chain that stays on one rank needs no exchange at all (Corsica
//               at 4 ranks: chains of up to 10 units, 2 crossings). Each rank sends straight to
//               the ranks that hold the leaves it spills into, and receives from the ranks that
//               spill into its own; which those are is fixed when the parts are built, so no rank
//               that is not on a link takes part.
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
  std::vector<std::vector<int>> send_to, recv_from;   // by level: the ranks this one sends to and receives from
  std::vector<int>      owner_of_node;  // by node of the whole network: the rank that walks it (-1: none)
  int                   levels = 0;     // levels in the landscape's order
  long                  units_all = 0, units_mine = 0, units_split = 0, links_crossing = 0;
  long                  largest_cells = 0, largest_leaves = 0, largest_ranks = 0, median_cells = 0;   // of the units
  long                  cells_at_home = 0;   // of this rank's lake cells, those that are also its own grid cells
  // WHICH overflow links cross ranks, as one number: the sending node and the receiving leaf of each, in the
  // landscape's order, hashed (FNV-1a, 64 bits). The same set of links gives the same number on any rank count and
  // under either owner rule, so two runs can be told to hand the same water across ranks (tests/lake_in_solve_ranks).
  unsigned long long    links_fingerprint = 0;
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
  // `by_catchment` (dev.lake_owners: catchment; a TRIAL, 2026-12-22, Andy: "split our domain instead of into
  // columns or squares ... into subcatchments"): the units are given to ranks along the tree that overflow
  // makes of them, not by where their cells lie. Each unit has one unit downstream of it (where several of its
  // lakes spill out, the first of those units in the landscape's order). The units are numbered so that every
  // subtree, a catchment, is one run of numbers (children before their parent), and that sequence is cut into
  // as many runs as there are ranks, of equal weight; a unit's weight is its number of cells. A rank then
  // holds whole subcatchments, and sends only downstream. Each run goes to the rank whose rectangle holds
  // most of its cells and is still free. The grid stays in rectangles, so a rank's lake cells are no longer
  // mostly its own grid cells (cells_at_home), and the lake fields of the others move at every evaluation.
  void build(DM da, Vec like, const LakeNetwork* whole, const bool by_catchment = false) {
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
    std::vector<int>    unit_level_sent;
    if (rank == 0) {
      const LakeNetwork& W  = *whole;
      const int          nn = static_cast<int>(W.nodes.size()), nu = static_cast<int>(W.units.size());
      std::vector<int>   owner(nu, 0);
      long               split = 0, big_cells = 0, big_leaves = 0, big_ranks = 0;
      std::vector<long>  sizes;
      for (int u = 0; u < nu; u++) {
        std::vector<long> count(nranks, 0);
        long              cells = 0, leaves = 0;
        for (const int k : W.units[u])
          if (W.nodes[k].lchild < 0 && W.nodes[k].rchild < 0) {
            leaves++;
            for (const std::size_t c : W.nodes[k].cells) { count[rank_of(c)]++; cells++; }
          }
        owner[u] = static_cast<int>(std::max_element(count.begin(), count.end()) - count.begin());
        const long on = std::count_if(count.begin(), count.end(), [](const long v) { return v > 0; });
        split += on > 1 ? 1 : 0;
        sizes.push_back(cells);
        if (cells > big_cells) { big_cells = cells; big_leaves = leaves; big_ranks = on; }
      }
      if (by_catchment && nu > 0) {
        const std::vector<long> weight = sizes;             // by unit: its cells (sizes is not yet sorted)
        std::vector<int>        down(nu, -1);
        for (int u = 0; u < nu; u++)
          for (const int k : W.units[u]) {
            const int l = W.nodes[k].spill_leaf;
            const int v = l < 0 ? -1 : W.unit_of[l];
            if (v >= 0 && v != u && (down[u] < 0 || v < down[u])) down[u] = v;
          }
        std::vector<std::vector<int>> up(nu);
        for (int u = 0; u < nu; u++) if (down[u] >= 0) up[down[u]].push_back(u);
        std::vector<int> order;                             // children before their parent, a subtree in one run
        order.reserve(nu);
        std::vector<std::pair<int, std::size_t>> stack;
        for (int root = 0; root < nu; root++) {
          if (down[root] >= 0) continue;
          stack.push_back({root, 0});
          while (!stack.empty()) {
            auto& [u, at] = stack.back();
            if (at < up[u].size()) { const int c = up[u][at++]; stack.push_back({c, 0}); }
            else { order.push_back(u); stack.pop_back(); }
          }
        }
        long total = 0;
        for (const long w : weight) total += w;
        std::vector<int> part(nu, 0);
        long             before = 0;
        for (const int u : order) {                         // the part its middle falls in
          const long mid = before + weight[u] / 2;
          part[u] = total > 0 ? static_cast<int>(std::min<long>(nranks - 1, mid * nranks / total)) : 0;
          before += weight[u];
        }
        // each part to the rank whose rectangle holds most of its cells, the largest overlaps first
        std::vector<std::vector<long>> overlap(nranks, std::vector<long>(nranks, 0));
        for (int u = 0; u < nu; u++)
          for (const int k : W.units[u])
            if (W.nodes[k].lchild < 0 && W.nodes[k].rchild < 0)
              for (const std::size_t c : W.nodes[k].cells) overlap[part[u]][rank_of(c)]++;
        std::vector<int> rank_of_part(nranks, -1);
        std::vector<char> taken(nranks, 0);
        for (int n = 0; n < nranks; n++) {
          long best = -1; int bp = -1, br = -1;
          for (int p = 0; p < nranks; p++) {
            if (rank_of_part[p] >= 0) continue;
            for (int r = 0; r < nranks; r++)
              if (!taken[r] && overlap[p][r] > best) { best = overlap[p][r]; bp = p; br = r; }
          }
          rank_of_part[bp] = br; taken[br] = 1;
        }
        for (int u = 0; u < nu; u++) owner[u] = rank_of_part[part[u]];
      }
      std::sort(sizes.begin(), sizes.end());
      // LEVELS BY RANK CROSSINGS. W.units is in an order in which every unit comes after all that
      // send to it, so one pass in that order gives each unit the most crossings on any chain to it.
      std::vector<int> cross(nu, 0);
      long             crossing = 0;
      unsigned long long fingerprint = 14695981039346656037ULL;   // FNV-1a's offset basis
      const auto hash_in = [&](const long x) { fingerprint = (fingerprint ^ static_cast<unsigned long long>(x)) * 1099511628211ULL; };
      for (int u = 0; u < nu; u++)
        for (const int k : W.units[u]) {
          const int l = W.nodes[k].spill_leaf;
          if (l < 0 || W.unit_of[l] < 0 || W.unit_of[l] == u) continue;
          const int v = W.unit_of[l];
          cross[v] = std::max(cross[v], cross[u] + (owner[v] != owner[u] ? 1 : 0));
          crossing += owner[v] != owner[u] ? 1 : 0;
          if (owner[v] != owner[u]) { hash_in(k); hash_in(l); }
        }
      int nlev = 0;
      for (const int l : cross) nlev = std::max(nlev, l + 1);
      ints = {nn, nu, nlev, split, crossing, big_cells, big_leaves, big_ranks, sizes.empty() ? 0 : sizes[sizes.size() / 2],
              static_cast<long>(fingerprint)};
      unit_level_sent = cross;
      for (int k = 0; k < nn; k++) {
        const LakeNode& nd   = W.nodes[k];
        const int       u    = W.unit_of[k];
        const bool      leaf = nd.lchild < 0 && nd.rchild < 0;
        ints.insert(ints.end(), {nd.parent, nd.lchild, nd.rchild, nd.neighbor, nd.spill_leaf, nd.contained ? 1L : 0L,
                                 u < 0 ? -1L : owner[u], u < 0 ? 0L : unit_level_sent[u],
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
    largest_cells = ints[ip++]; largest_leaves = ints[ip++]; largest_ranks = ints[ip++]; median_cells = ints[ip++];
    links_fingerprint = static_cast<unsigned long long>(ints[ip++]);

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
    // Who sends to whom after each level: every node whose spill leaf is walked on another rank.
    owner_of_node.assign(nn, -1);
    for (int k = 0; k < nn; k++) owner_of_node[k] = static_cast<int>(rd[k].owner);
    send_to.assign(levels, {}); recv_from.assign(levels, {});
    for (int k = 0; k < nn; k++) {
      const long l = rd[k].spill;
      if (rd[k].owner < 0 || l < 0 || rd[l].owner < 0 || rd[l].owner == rd[k].owner) continue;
      const int level = static_cast<int>(rd[k].level);
      if (rd[k].owner == rank) send_to[level].push_back(static_cast<int>(rd[l].owner));
      if (rd[l].owner == rank) recv_from[level].push_back(static_cast<int>(rd[k].owner));
    }
    for (auto* lists : {&send_to, &recv_from})
      for (auto& v : *lists) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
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
    local.levels_given = true;
    local.finish(tie);
    units_mine = static_cast<long>(local.units.size());
    cells_at_home = 0;
    for (const PetscInt c : needed) cells_at_home += rank_of(static_cast<std::size_t>(c)) == rank ? 1 : 0;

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

  // WHERE A RECORD GOES AT ONE LEVEL'S CALL: its place in `to` (send_to of that level), or -1 when no link of that
  // level leads to the rank that holds its leaf. send_to[level] is made from the nodes OF that level (build), so a
  // record handed to the call of another level than its sender's has no place here. The walk hands each record
  // to its own level's call (lake_network_path, exchange_through), and then this is never -1; a record that has
  // none is REFUSED by exchange() and counted, never dropped in silence. Pure, so the unit cases use it as it is.
  static long place_of(const std::vector<int>& to, const std::vector<int>& owner_of_node, const long to_leaf) {
    const int  dest = (to_leaf >= 0 && to_leaf < static_cast<long>(owner_of_node.size())) ? owner_of_node[to_leaf] : -1;
    const auto at   = std::lower_bound(to.begin(), to.end(), dest);
    return (dest < 0 || at == to.end() || *at != dest) ? -1L : static_cast<long>(at - to.begin());
  }

  // What this rank's units sent to leaves on other ranks goes out; what others sent to this rank's
  // leaves comes back (to_leaf then one of local's nodes). Every rank calls this for every level.
  // `refused`: where a record with no link at this level is moved (place_of); without it such a record is lost.
  std::vector<LakeFar> exchange(const int level, std::vector<LakeFar>& going, std::vector<LakeFar>* refused = nullptr) const {
    std::vector<LakeFar> coming;
    const auto refuse_all = [&]() {
      if (refused) for (LakeFar& g : going) refused->push_back(std::move(g));
      going.clear();
    };
    if (level < 0 || level >= levels) { refuse_all(); return coming; }
    const std::vector<int>& to = send_to[level];
    const std::vector<int>& from = recv_from[level];
    if (to.empty() && from.empty()) { refuse_all(); return coming; }
    const int tag = 7300 + level;
    // One message to each rank this one spills into at this level, empty or not: that rank waits for it.
    std::vector<std::vector<double>> out(to.size());
    for (LakeFar& g : going) {
      const long at = place_of(to, owner_of_node, g.to_leaf);
      if (at < 0) { if (refused) refused->push_back(std::move(g)); continue; }   // no link of this level leads there
      std::vector<double>& b = out[static_cast<std::size_t>(at)];
      b.push_back(static_cast<double>(g.to_leaf));
      // the rate goes out change by change, as the series' own reader gives it (LakeSeries::each_change)
      b.push_back(static_cast<double>(g.sent.rate.changes())); b.push_back(static_cast<double>(g.sent.lump.size()));
      g.sent.rate.each_change([&](const double t, const double amount) { b.push_back(t); b.push_back(amount); });
      for (const LakeFlow& f : g.sent.lump) { b.push_back(f.t); b.push_back(f.amount); }
    }
    going.clear();
    std::vector<MPI_Request> sent(to.size());
    for (std::size_t q = 0; q < to.size(); q++)
      MPI_Isend(out[q].data(), static_cast<int>(out[q].size()), MPI_DOUBLE, to[q], tag, comm, &sent[q]);
    for (const int src : from) {
      MPI_Status st;
      int        n = 0;
      MPI_Probe(src, tag, comm, &st);
      MPI_Get_count(&st, MPI_DOUBLE, &n);
      std::vector<double> all(static_cast<std::size_t>(n));
      MPI_Recv(all.data(), n, MPI_DOUBLE, src, tag, comm, MPI_STATUS_IGNORE);
      for (std::size_t p = 0; p < all.size();) {
        const long        leaf = static_cast<long>(all[p]);
        const std::size_t nr = static_cast<std::size_t>(all[p + 1]), nl = static_cast<std::size_t>(all[p + 2]);
        p += 3;
        const int l = (leaf >= 0 && leaf < static_cast<long>(to_local_node.size())) ? to_local_node[leaf] : -1;
        if (l >= 0) {
          LakeFar a;
          a.to_leaf = l;
          for (std::size_t q = 0; q < nr; q++) a.sent.rate.note(all[p + 2 * q], all[p + 2 * q + 1]);
          for (std::size_t q = 0; q < nl; q++) a.sent.lump.push_back({all[p + 2 * nr + 2 * q], all[p + 2 * nr + 2 * q + 1]});
          coming.push_back(std::move(a));
        }
        p += 2 * (nr + nl);
      }
    }
    if (!sent.empty()) MPI_Waitall(static_cast<int>(sent.size()), sent.data(), MPI_STATUSES_IGNORE);
    return coming;
  }
};

}  // namespace wtm

#endif

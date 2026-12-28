#ifndef WTM_EXTENDED_FSM_PARTS_HPP
#define WTM_EXTENDED_FSM_PARTS_HPP

// THE LAKE NETWORK, HELD IN PARTS: EACH UNIT ON THE RANK THAT HOLDS IT (model: fully_coupled; 2026-12-20;
// benchmark/marginal_lake_evaporation/path_in_solve/README.md, "The walk on the rank that holds
// each unit": a heading from before 2026-12-26, when one call of the extended FSM was called a walk).
//
// Until this file the extended FSM ran on rank 0: at every evaluation of the residual five fields
// were gathered to that rank, the extended FSM ran on every lake of the landscape there in series, and three
// fields were scattered back. On Corsica that block was two thirds of a 4-rank run.
//
// The lakes fall into UNITS (sets of lakes that can merge; src/extended_fsm.hpp), small and
// local, joined one way by overflow. Here each unit is given to ONE rank, the one that holds most
// of its cells, and every rank runs the extended FSM on its own units. Where the grid is cut at saddles no unit is
// cut, so the rank that runs a unit holds all its cells and only the overflow between units travels:
//
//   build()     rank 0 holds the network of the whole landscape (it builds the depression
//               hierarchy). It decides the owners, and sends every rank the nodes, cells and
//               levels. Each rank keeps the units it owns as a network of its own
//               (ExtendedFsm with spill_far for overflow into another rank's leaf), with its cells
//               numbered 0..n-1, and builds ONE scatter between the model's fields and those n
//               cells. Most of those cells are the rank's own; the scatter also carries the few
//               that lie on other ranks.
//   to_local / from_local   a field's values at this rank's lake cells, and back.
//   ExtendedFsmPartsPipe  what a unit sends over a sill into a unit on another rank, passed on as soon
//               as THAT UNIT is run, and taken by the other rank's extended FSM as soon as it runs the
//               unit it is for (2026-12-25; until then it went after each LEVEL, a unit's level being
//               the most rank crossings on any chain of overflow that leads to it, and a chain of
//               units through 15 ranks was run one level at a time: benchmark/minneopa/
//               results.txt, section 84). Each rank sends straight to the ranks that hold the leaves
//               it spills into, and receives from the ranks that spill into its own; which links
//               those are is fixed when the parts are built, so no rank that is not on a link takes
//               part, and every rank knows how many records it waits for.
//
// The hierarchy itself is still built in series, once; only its result is spread.

#include "lake_link_tally.hpp"
#include "extended_fsm.hpp"
#include "layout.hpp"

#include <petscvec.h>

#include <algorithm>
#include <cstddef>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

struct ExtendedFsmParts {
  ExtendedFsm           local;          // the units this rank owns
  std::vector<PetscInt> needed;         // their cells, as natural grid indices (j * nx + i), in local order
  std::vector<int>      to_local_node;  // by node of the whole network: this rank's node, or -1
  std::vector<int>      owner_of_node;  // by node of the whole network: the rank that runs it (-1: none)
  // THE LINKS THAT CROSS TO OR FROM THIS RANK (ExtendedFsmPartsPipe). Going out: by node of this rank, the rank that holds
  // the leaf it spills into (-1: none on another rank), and the node's number in the whole network. Coming in: one
  // entry a link, in the order (sender's level, sender's rank, sender's node), the order in which the exchange level
  // by level handed records to the extended FSM; by node of this rank, its links (in_first, in_link); by node of the whole
  // network, the link it sends on (link_of_node, -1: none to this rank); and the ranks that send any.
  struct InLink { long from; int rank, level, leaf; };
  std::vector<int>      out_rank;
  std::vector<long>     whole_node;
  std::vector<InLink>   in_links;
  std::vector<int>      in_first, in_link, link_of_node, in_sources;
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
  // The numbers build() sends of each cell of a leaf: z, area, porosity, open, land, precip.
  static constexpr std::size_t REALS_PER_CELL = 6;

  ~ExtendedFsmParts() { clear(); }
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
  // holds whole subcatchments, and sends only downstream. Each run goes to the rank that holds most of its
  // cells and is still free. The grid stays cut as it was, so a rank's lake cells are no longer mostly its own
  // grid cells (cells_at_home), and the lake fields of the others move at every evaluation.
  // `layout`: which rank holds a cell of the grid (owner_of), and where it stands in a field's vector (global_of).
  // Nothing else is asked of it, so the ranks may hold any cells: rectangles, regions along the drainage, scattered
  // cells, none. It is asked only of cells that lie in lakes, which are land: from an owner map no rank holds any
  // other. `like`: any such field.
  void build(const Layout& layout, Vec like, const ExtendedFsm* whole, const bool by_catchment = false) {
    clear();
    PetscObjectGetComm((PetscObject)like, &comm);
    PetscMPIInt rank, nranks;
    MPI_Comm_rank(comm, &rank); MPI_Comm_size(comm, &nranks);
    const auto rank_of = [&](const std::size_t c) { return layout.owner_of(NaturalCell{static_cast<std::int64_t>(c)}); };

    // ---- rank 0: owners, and the network as two flat arrays ----
    std::vector<long>   ints;
    std::vector<double> reals;
    std::vector<int>    unit_level_sent;
    if (rank == 0) {
      const ExtendedFsm& W  = *whole;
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
        // each part to the rank that holds most of its cells, the largest overlaps first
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
      // THE PRIORITY OF A UNIT IN THE EXTENDED FSM (ExtendedFsm::unit_priority, extended_fsm_stage's order of the
      // units): the longest chain of unit work downstream of it, itself included, across ranks (the `upward rank` of HEFT,
      // Topcuoglu, Hariri and Wu 2002, with no cost for a message). A unit's work is counted as its LAKES (nodes):
      // over the 2,393 units of Minneopa 30 m their number follows the extended FSM's seconds with correlation 0.969, their
      // cells 0.843 (one-rank UNITWORK, job 11190978); A PROPOSAL. W.units has every unit after all that send to it,
      // so one pass backward gives it. benchmark/region_partition/partition.py, evaluation_pipe, models the extended
      // FSM so.
      std::vector<long> chain(nu, 0);
      for (int u = nu - 1; u >= 0; u--) {
        long down = 0;
        for (const int k : W.units[u]) {
          const int l = W.nodes[k].spill_leaf;
          const int v = l < 0 ? -1 : W.unit_of[l];
          if (v >= 0 && v != u) down = std::max(down, chain[v]);
        }
        chain[u] = static_cast<long>(W.units[u].size()) + down;
      }
      ints = {nn, nu, nlev, split, crossing, big_cells, big_leaves, big_ranks, sizes.empty() ? 0 : sizes[sizes.size() / 2],
              static_cast<long>(fingerprint)};
      unit_level_sent = cross;
      for (int k = 0; k < nn; k++) {
        const LakeNode& nd   = W.nodes[k];
        const int       u    = W.unit_of[k];
        const bool      leaf = nd.lchild < 0 && nd.rchild < 0;
        ints.insert(ints.end(), {nd.parent, nd.lchild, nd.rchild, nd.neighbor, nd.spill_leaf, nd.contained ? 1L : 0L,
                                 u < 0 ? -1L : owner[u], u < 0 ? 0L : unit_level_sent[u], u < 0 ? 0L : chain[u],
                                 leaf ? static_cast<long>(nd.cells.size()) : 0L});
        reals.push_back(nd.sill);
        if (leaf)
          for (const std::size_t c : nd.cells) {
            ints.push_back(static_cast<long>(c));
            // REALS_PER_CELL of them: z, area, porosity, open, land, precip (read back below)
            reals.insert(reals.end(), {W.z[c], W.area[c], W.porosity[c], W.open[c], W.land[c], W.precip[c]});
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

    struct Read { long parent, lchild, rchild, neighbor, spill, contained, owner, level, priority, ncell; double sill; std::size_t i0, r0; };
    std::vector<Read> rd(nn);
    for (int k = 0; k < nn; k++) {
      Read& a = rd[k];
      a.parent = ints[ip++]; a.lchild = ints[ip++]; a.rchild = ints[ip++]; a.neighbor = ints[ip++]; a.spill = ints[ip++];
      a.contained = ints[ip++]; a.owner = ints[ip++]; a.level = ints[ip++]; a.priority = ints[ip++]; a.ncell = ints[ip++];
      a.sill = reals[rp++]; a.i0 = ip; a.r0 = rp;
      ip += static_cast<std::size_t>(a.ncell); rp += REALS_PER_CELL * static_cast<std::size_t>(a.ncell);
    }
    const double tie = reals[rp++];
    owner_of_node.assign(nn, -1);
    for (int k = 0; k < nn; k++) owner_of_node[k] = static_cast<int>(rd[k].owner);
    to_local_node.assign(nn, -1);
    int mine = 0;
    for (int k = 0; k < nn; k++)
      if (rd[k].owner == rank) to_local_node[k] = mine++;
    // The links that cross: every node whose spill leaf is run on another rank.
    out_rank.assign(mine, -1); whole_node.assign(mine, -1); in_links.clear(); link_of_node.assign(nn, -1); in_sources.clear();
    for (int k = 0; k < nn; k++) if (to_local_node[k] >= 0) whole_node[to_local_node[k]] = k;
    for (int k = 0; k < nn; k++) {
      const long l = rd[k].spill;
      if (rd[k].owner < 0 || l < 0 || rd[l].owner < 0 || rd[l].owner == rd[k].owner) continue;
      if (rd[k].owner == rank) out_rank[to_local_node[k]] = static_cast<int>(rd[l].owner);
      if (rd[l].owner == rank) in_links.push_back({k, static_cast<int>(rd[k].owner), static_cast<int>(rd[k].level), to_local_node[l]});
    }
    std::sort(in_links.begin(), in_links.end(), [](const InLink& a, const InLink& b) {
      return a.level != b.level ? a.level < b.level : a.rank != b.rank ? a.rank < b.rank : a.from < b.from;
    });
    in_first.assign(mine + 1, 0);
    for (const InLink& a : in_links) in_first[a.leaf + 1]++;
    for (int q = 0; q < mine; q++) in_first[q + 1] += in_first[q];
    in_link.assign(in_links.size(), 0);
    {
      std::vector<int> at(in_first.begin(), in_first.end() - 1);
      for (std::size_t i = 0; i < in_links.size(); i++) {
        in_link[at[in_links[i].leaf]++] = static_cast<int>(i);
        link_of_node[in_links[i].from] = static_cast<int>(i);
        in_sources.push_back(in_links[i].rank);
      }
    }
    std::sort(in_sources.begin(), in_sources.end());
    in_sources.erase(std::unique(in_sources.begin(), in_sources.end()), in_sources.end());
    local = ExtendedFsm{};
    local.nodes.resize(mine);
    needed.clear();
    const auto here = [&](const long g) { return g >= 0 ? to_local_node[g] : -1; };
    for (int k = 0; k < nn; k++) {
      if (to_local_node[k] < 0) continue;
      const Read& a  = rd[k];
      LakeNode&   nd = local.nodes[to_local_node[k]];
      nd.parent = here(a.parent); nd.lchild = here(a.lchild); nd.rchild = here(a.rchild); nd.neighbor = here(a.neighbor);
      nd.contained = a.contained != 0; nd.sill = a.sill; nd.level = static_cast<int>(a.level); nd.priority = a.priority;
      if (a.spill >= 0 && to_local_node[a.spill] < 0) { nd.spill_leaf = -1; nd.spill_far = a.spill; }
      else nd.spill_leaf = here(a.spill);
      for (long q = 0; q < a.ncell; q++) {
        nd.cells.push_back(needed.size());
        needed.push_back(static_cast<PetscInt>(ints[a.i0 + q]));
        const double* v = &reals[a.r0 + REALS_PER_CELL * static_cast<std::size_t>(q)];
        local.z.push_back(v[0]); local.area.push_back(v[1]); local.porosity.push_back(v[2]);
        local.open.push_back(v[3]); local.land.push_back(v[4]); local.precip.push_back(v[5]);
      }
    }
    local.levels_given = true;
    local.finish(tie);
    units_mine = static_cast<long>(local.units.size());
    cells_at_home = 0;
    for (const PetscInt c : needed) cells_at_home += rank_of(static_cast<std::size_t>(c)) == rank ? 1 : 0;

    // ---- one scatter between the model's fields and this rank's lake cells ----
    std::vector<PetscInt> petsc;
    petsc.reserve(needed.size());
    for (const PetscInt c : needed) petsc.push_back(layout.global_of(NaturalCell{c}));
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
};

// THE OVERFLOW BETWEEN RANKS, UNIT BY UNIT (LakePipe; 2026-12-25). Made for one call of the extended FSM (one
// evaluation of the residual) on every rank, and finished by it.
//   going    after the extended FSM runs a unit, ONE MESSAGE to each rank its nodes spill into: for each such node its number
//            in the whole network, whether it wrote a record, and the record (the leaf, the rate change by change as
//            LakeSeries::each_change gives it, the lumps). A node that wrote nothing is sent as that, so the rank
//            that waits for it knows it is not coming. Sent without waiting (MPI_Isend), the sends are completed at
//            finish().
//   coming   a rank knows every link that comes in (ExtendedFsmParts::in_links) and takes what comes from ONE RANK AT A
//            TIME, in the order that rank sent it (MPI keeps the order of messages between two ranks on one tag),
//            only while something of this call is still to come from it: so no message of the next call is read
//            in this one, and none is ever probed for from any source.
//   take     waits for the links into the unit's leaves, and hands back the records among them, in the order of
//            in_links (the order the exchange level by level had).
//   finish   sends "nothing" for every link of this rank not yet sent (a node in no unit), takes in every link not
//            yet come (a record that comes after its leaf's unit was run is LATE: counted with the refused, never
//            taken in silence), and completes the sends.
// The water is counted at both ends (LakeLinkTally): sent as the extended FSM hands it over, received as it takes it;
// a record for a link this rank does not have, or late, is refused. `seconds`: the time spent in it, waits included.
class ExtendedFsmPartsPipe : public LakePipe {
 public:
  ExtendedFsmPartsPipe(const ExtendedFsmParts& parts, const double tau, LakeLinkTally* tally = nullptr)
      : P_(parts), tau_(tau), tally_(tally), arrived_(parts.in_links.size(), 0), taken_(parts.in_links.size(), 0),
        got_(parts.in_links.size()), out_done_(parts.out_rank.size(), 0) {
    const int nr = parts.comm == MPI_COMM_NULL ? 0 : [&] { int n = 0; MPI_Comm_size(parts.comm, &n); return n; }();
    left_.assign(static_cast<std::size_t>(nr), 0);
    for (const ExtendedFsmParts::InLink& a : parts.in_links) left_[static_cast<std::size_t>(a.rank)]++;
  }
  ~ExtendedFsmPartsPipe() override {
    if (!reqs_.empty()) MPI_Waitall(static_cast<int>(reqs_.size()), reqs_.data(), MPI_STATUSES_IGNORE);
  }
  int  levels() const override { return P_.levels; }
  void send(const std::vector<int>& unit, std::vector<LakeFar>& going) override {
    const double t0 = MPI_Wtime();
    std::vector<std::pair<int, std::vector<double>>> out;    // by rank sent to
    const auto buffer_to = [&](const int dest) -> std::vector<double>& {
      for (auto& o : out) if (o.first == dest) return o.second;
      out.push_back({dest, {}});
      return out.back().second;
    };
    const int n = static_cast<int>(P_.out_rank.size());
    for (LakeFar& g : going) {
      const long k = g.from;
      if (k < 0 || k >= n || P_.out_rank[k] < 0 || out_done_[k]) {   // no link of this rank sends it, or it was sent
        refuse(g.sent);
        continue;
      }
      out_done_[k] = 1;
      if (tally_) tally_->add_sent(g.sent.volume(tau_));
      std::vector<double>& b = buffer_to(P_.out_rank[k]);
      b.push_back(static_cast<double>(P_.whole_node[k])); b.push_back(1.0);
      b.push_back(static_cast<double>(g.to_leaf));
      b.push_back(static_cast<double>(g.sent.rate.changes())); b.push_back(static_cast<double>(g.sent.lump.size()));
      g.sent.rate.each_change([&](const double t, const double amount) { b.push_back(t); b.push_back(amount); });
      for (const LakeFlow& f : g.sent.lump) { b.push_back(f.t); b.push_back(f.amount); }
    }
    going.clear();
    for (const int k : unit)
      if (k >= 0 && k < n && P_.out_rank[k] >= 0 && !out_done_[k]) {
        out_done_[k] = 1;
        std::vector<double>& b = buffer_to(P_.out_rank[k]);
        b.push_back(static_cast<double>(P_.whole_node[k])); b.push_back(0.0);
      }
    for (auto& o : out) post(o.first, std::move(o.second));
    seconds += MPI_Wtime() - t0;
  }
  void poll() override {
    const double t0 = MPI_Wtime();
    for (const int src : P_.in_sources)
      while (left_[static_cast<std::size_t>(src)] > 0) {
        int flag = 0;
        MPI_Iprobe(src, TAG, P_.comm, &flag, MPI_STATUS_IGNORE);
        if (!flag) break;
        receive_from(src);
      }
    seconds += MPI_Wtime() - t0;
  }
  // Each record as it came, by the node of this rank it is for (LakePipe::arrived): the extended FSM keeps its units'
  // counts of what is missing with these, and asks missing() once a call.
  void arrived(std::vector<int>& nodes) override {
    nodes.insert(nodes.end(), came_.begin(), came_.end());
    came_.clear();
  }
  long missing(const std::vector<int>& nodes) override {
    long m = 0;
    for (const int k : nodes)
      for (int q = P_.in_first[k]; q < P_.in_first[k + 1]; q++) m += arrived_[static_cast<std::size_t>(P_.in_link[q])] ? 0 : 1;
    return m;
  }
  void wait() override {
    const long before = arrivals_;
    while (arrivals_ == before) {
      bool any = false;
      for (const int src : P_.in_sources) any = any || left_[static_cast<std::size_t>(src)] > 0;
      if (!any) return;
      poll();
    }
  }
  std::vector<LakeFar> take(const int, const std::vector<int>& nodes) override {
    const double     t0 = MPI_Wtime();
    std::vector<int> links;
    for (const int k : nodes)
      for (int q = P_.in_first[k]; q < P_.in_first[k + 1]; q++) links.push_back(P_.in_link[q]);
    std::sort(links.begin(), links.end());
    std::vector<LakeFar> coming;
    for (const int i : links) {
      while (!arrived_[static_cast<std::size_t>(i)]) receive_from(P_.in_links[static_cast<std::size_t>(i)].rank);
      taken_[static_cast<std::size_t>(i)] = 1;
      LakeFar& a = got_[static_cast<std::size_t>(i)];
      if (a.to_leaf < 0) continue;                           // it sent nothing
      if (tally_) tally_->add_received(a.sent.volume(tau_));
      coming.push_back(std::move(a));
    }
    seconds += MPI_Wtime() - t0;
    return coming;
  }
  void finish() override {
    std::vector<int> left;
    for (std::size_t k = 0; k < out_done_.size(); k++) if (P_.out_rank[k] >= 0 && !out_done_[k]) left.push_back(static_cast<int>(k));
    std::vector<LakeFar> none;
    if (!left.empty()) send(left, none);                     // (it counts its own time)
    const double t1 = MPI_Wtime();
    for (std::size_t i = 0; i < P_.in_links.size(); i++) {
      while (!arrived_[i]) receive_from(P_.in_links[i].rank);
      if (!taken_[i] && got_[i].to_leaf >= 0) { refuse(got_[i].sent); late++; }
      taken_[i] = 1;
    }
    if (!reqs_.empty()) MPI_Waitall(static_cast<int>(reqs_.size()), reqs_.data(), MPI_STATUSES_IGNORE);
    reqs_.clear(); bufs_.clear();
    seconds += MPI_Wtime() - t1;
  }
  double seconds = 0.0;          // in the pipe, waits included
  long   refused_records = 0, late = 0;
  double refused_water = 0.0;

 private:
  static constexpr int TAG = 7290;
  void refuse(const LakeSent& sd) {
    const double v = sd.volume(tau_);
    refused_records++; refused_water += v;
    if (tally_) tally_->add_refused(v);
  }
  void post(const int dest, std::vector<double>&& b) {
    bufs_.push_back(std::move(b));
    reqs_.emplace_back();
    MPI_Isend(bufs_.back().data(), static_cast<int>(bufs_.back().size()), MPI_DOUBLE, dest, TAG, P_.comm, &reqs_.back());
  }
  void receive_from(const int src) {
    if (left_[static_cast<std::size_t>(src)] <= 0)
      throw std::logic_error("ExtendedFsmPartsPipe: waiting for rank " + std::to_string(src) + ", which has nothing more to send in this call of the extended FSM");
    MPI_Status st;
    int        n = 0;
    MPI_Probe(src, TAG, P_.comm, &st);
    MPI_Get_count(&st, MPI_DOUBLE, &n);
    std::vector<double> all(static_cast<std::size_t>(n));
    MPI_Recv(all.data(), n, MPI_DOUBLE, src, TAG, P_.comm, MPI_STATUS_IGNORE);
    for (std::size_t p = 0; p < all.size();) {
      const long from = static_cast<long>(all[p]);
      const bool sent = all[p + 1] != 0.0;
      p += 2;
      const int i = (from >= 0 && from < static_cast<long>(P_.link_of_node.size())) ? P_.link_of_node[static_cast<std::size_t>(from)] : -1;
      if (i < 0 || P_.in_links[static_cast<std::size_t>(i)].rank != src || arrived_[static_cast<std::size_t>(i)])
        throw std::logic_error("ExtendedFsmPartsPipe: rank " + std::to_string(src) + " sent node " + std::to_string(from) + ", which no link of this call of the extended FSM brings here");
      LakeFar& a = got_[static_cast<std::size_t>(i)];
      a = LakeFar{};
      if (sent) {
        const std::size_t nr = static_cast<std::size_t>(all[p + 1]), nl = static_cast<std::size_t>(all[p + 2]);
        p += 3;
        a.to_leaf = P_.in_links[static_cast<std::size_t>(i)].leaf; a.from = from; a.level = P_.in_links[static_cast<std::size_t>(i)].level;
        for (std::size_t q = 0; q < nr; q++) a.sent.rate.note(all[p + 2 * q], all[p + 2 * q + 1]);
        for (std::size_t q = 0; q < nl; q++) a.sent.lump.push_back({all[p + 2 * nr + 2 * q], all[p + 2 * nr + 2 * q + 1]});
        p += 2 * (nr + nl);
      }
      arrived_[static_cast<std::size_t>(i)] = 1;
      came_.push_back(P_.in_links[static_cast<std::size_t>(i)].leaf);
      arrivals_++;
      left_[static_cast<std::size_t>(src)]--;
    }
  }
  const ExtendedFsmParts&        P_;
  const double                   tau_;
  LakeLinkTally*                 tally_;
  std::vector<char>              arrived_, taken_;
  std::vector<LakeFar>           got_;
  std::vector<char>              out_done_;
  std::vector<long>              left_;       // by rank: links still to come from it in this call
  long                           arrivals_ = 0;
  std::vector<int>               came_;       // the nodes records came into since arrived() was last asked
  std::list<std::vector<double>> bufs_;       // the messages sent, kept until their sends are complete
  std::vector<MPI_Request>       reqs_;
};

}  // namespace wtm

#endif

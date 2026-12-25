#ifndef WTM_EXTENDED_FSM_HPP
#define WTM_EXTENDED_FSM_HPP

// THE EXTENDED FILLSPILLMERGE (benchmark/EXTENDED_FSM_DESIGN.md): the node solve and the walk on the
// depression hierarchy, as pure functions, with the current FillSpillMerge as the reference it has to
// reproduce when every vertical term is zero.
//
// WHERE IT RUNS. The integrated model (model: integrated) moves the surface water between its solves
// with it, every vertical term zero: its lakes gain and lose water in the solve itself. It takes a cell
// by its number and nothing by row or column, so the cells may be a list as well as a full raster. The
// separate model runs the current FillSpillMerge.
//
// WHICH WAY THE WATER LEAVES. Water that reaches depression 0 leaves the model, to the sea or over the
// edge of the study area (ExitKind, network_hierarchy.hpp). The books keep the two apart at the moment
// it leaves: by the cell it runs off, or by the depression it spills from.
//
// The current FillSpillMerge moves QUANTITIES of water: it gathers surface water to the pits, lets
// full depressions overflow and merge, and levels each lake. The extended algorithm keeps that
// ROUTING (the hierarchy says where water goes) and adds the VERTICAL terms to each depression's
// books: water leaving upward (evaporation) and downward (to the ground). It holds no physics for
// them. They are handed in per cell, as a depth over the step that applies while the cell is under
// water.
//
// TWO PARTS.
//
// 1. THE NODE SOLVE (solve_node_level). One depression, one unknown, its level h:
//
//        water standing at level h  +  pore space filled below h  +  losses(h)  =  budget,
//
//    with h no higher than the sill. The left side rises with h and jumps up at each cell's
//    elevation (the cell goes under water, its pore space is filled, it starts to pay the wet
//    loss), so there is one answer. Either h lies between two elevations, or it sits ON one and the
//    cells there take the part of their pore space or of their wet loss that closes the budget.
//    This is src/lake_evaporation.hpp's solve_lake_level with three things added: an upper bound at
//    the sill with the overflow returned, the pore space of the cells the level sits on filled in
//    part (as FillSpillMerge does at its last cell), and the books. Without a sill it gives the
//    same levels and rates as solve_lake_level (unit-tested).
//
// 2. THE WALK (extended_fill_spill_merge). The walk of the current FillSpillMerge, unchanged in
//    order: ocean-linked depressions, then both children, then the node; overflow along geolink,
//    then odep, then parent; two full neighbors merge into their parent.
//
//    WHY THE SAME WALK STILL WORKS WITH LOSSES. A depression that is full has every cell below its
//    sill under water, so its losses no longer depend on how much more water arrives. Its capacity
//    is therefore still one fixed number per call:
//
//        capacity = volume below the sill + empty pore space + losses with every cell wet.
//
//    With that number in place of FillSpillMerge's wtd_vol the overflow logic is the same, a
//    depression that is full stays full, and each node is visited once. The level-dependent part
//    is left to the node solve, which runs once per lake at the end. A lake whose water cannot pay
//    for a full lake's losses never reaches its sill and passes nothing on: the chain below it
//    stalls.
//
// WHO PAYS WHAT. A lake pays the wet loss of the cells it covers, for the part of the step it
// covers them. A cell that is not under water pays nothing from the lake's books; its `evap_dry`
// is only reported back as that cell's evaporation (and mixed with `evap_wet` on a cell the level
// sits on), for the caller to charge to the ground as it does today.
//
// COUNT OF WATER. The sharp count of FillSpillMerge: depth above the surface, porosity times depth
// below it. Not storedVolume()'s rounded count; the conversion stays with the caller.
//
// NOT BUILT: Andy's rule for a lake that splits within a step ("at the moment that it splits, both
// sides have exactly the same water level"). Each side gets the water gathered by its own cells,
// as in the current FillSpillMerge. The place for the rule is marked in make_lake() below.
//
// NOT BUILT: FillSpillMerge's jump table (a shortcut past depressions already known to be full),
// and infiltration along the flow path (surface_water.infiltration_during_flow, which model: integrated
// refuses).
//
// Pure functions over plain arrays and the existing DepressionHierarchy: no PETSc, no MPI, no I/O.
// Unit tests: src/test_extended_fsm.cpp.

#include "dephier.hpp"
#include "network_hierarchy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wtm::xfsm {

// ---------------------------------------------------------------------------------------------
// 1. The node solve
// ---------------------------------------------------------------------------------------------

// One cell of a depression, as the node solve sees it.
//   z        ground elevation (m)
//   area     cell area (m^2)
//   wet      loss over the step while the cell is under water (m): evaporation plus ground exchange
//   dry      loss over the step charged to this node while the cell is NOT under water (m). The
//            walk passes 0: a lake does not pay for its dry banks. Kept so that the solve is a
//            superset of solve_lake_level, which charges the land rate to the lake.
//   deficit  empty pore space under the cell, as a depth of water (m, >= 0). Filled only if the
//            level reaches the cell.
struct NodeCell {
  std::size_t k;
  double      z, area, wet, dry, deficit;
};

struct NodeSolution {
  double level = std::numeric_limits<double>::quiet_NaN();  // NaN when the water reaches no cell
  bool   at_sill = false;         // the level is the sill and `overflow` leaves
  double overflow = 0.0;          // m^3
  int    n_wet = 0;               // cells under water for the whole step
  int    n_partial = 0;           // cells the level sits on
  double partial_fraction = 0.0;  // 0..1: the part of the step those cells are under water
  double pore_fraction = 0.0;     // 0..1: the part of their pore space that is filled
  double held = 0.0;              // m^3 standing above the ground
  double soaked = 0.0;            // m^3 gone into pore space
  double loss = 0.0;              // m^3 charged to the node: wet, dry and partial together
};

// Solve one node. `cells` is sorted by elevation in place. `budget` is the node's water (m^3).
// `sill` is the highest level the node can hold (m); +infinity for none. Cells above the sill stay
// dry. On return, for cells[c]:
//   wet_frac[c]   1 under water, 0 dry, in between for the cells the level sits on
//   pore_frac[c]  the part of the cell's empty pore space that was filled (0..1)
// `tie`: cells closer in elevation than this wet and dry together and share the partial fractions.
inline NodeSolution solve_node_level(std::vector<NodeCell>& cells, const double budget, const double sill,
                                     std::vector<double>& wet_frac, std::vector<double>& pore_frac,
                                     const double tie = 1.0e-9) {
  std::sort(cells.begin(), cells.end(),
            [](const NodeCell& a, const NodeCell& b) { return a.z < b.z || (a.z == b.z && a.k < b.k); });
  const std::size_t n = cells.size();
  wet_frac.assign(n, 0.0);
  pore_frac.assign(n, 0.0);
  NodeSolution sol;
  if (n == 0) {
    // No cells at all: nothing can be held. A finite sill passes everything on.
    if (std::isfinite(sill) && budget > 0.0) { sol.at_sill = true; sol.overflow = budget; sol.level = sill; }
    return sol;
  }

  // Groups of equal elevation.
  std::vector<std::size_t> g0{0};
  for (std::size_t c = 1; c < n; c++)
    if (cells[c].z - cells[c - 1].z > tie) g0.push_back(c);
  g0.push_back(n);
  const std::size_t G = g0.size() - 1;

  // Per group: area, area x elevation, wet and dry loss volumes, empty pore space.
  std::vector<double> ga(G, 0.0), gza(G, 0.0), gwet(G, 0.0), gdry(G, 0.0), gdef(G, 0.0);
  double dry_all = 0.0;
  for (std::size_t g = 0; g < G; g++)
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      if (cells[c].wet < cells[c].dry)
        throw std::invalid_argument("solve_node_level: a cell loses less under water than dry; the level is not unique");
      ga[g]   += cells[c].area;
      gza[g]  += cells[c].z * cells[c].area;
      gwet[g] += cells[c].wet * cells[c].area;
      gdry[g] += cells[c].dry * cells[c].area;
      gdef[g] += cells[c].deficit * cells[c].area;
      dry_all += cells[c].dry * cells[c].area;
    }
  // Running sums over the lowest j groups.
  // EX = what a wet group costs beyond a dry one: wet - dry, and its pore space filled.
  std::vector<double> A(G + 1, 0.0), ZA(G + 1, 0.0), EX(G + 1, 0.0);
  for (std::size_t g = 0; g < G; g++) {
    A[g + 1]  = A[g] + ga[g];
    ZA[g + 1] = ZA[g] + gza[g];
    EX[g + 1] = EX[g] + (gwet[g] - gdry[g]) + gdef[g];
  }
  const double free_water = budget - dry_all;

  // Groups that lie at or below the sill: the only ones that can be under water.
  std::size_t Gs = G;
  while (Gs > 0 && cells[g0[Gs - 1]].z > sill) Gs--;

  std::size_t jwet  = Gs;   // the lowest jwet groups are under water
  std::size_t gpart = G;    // the group the level sits on, if any
  double      lossf = 0.0, poref = 0.0;
  bool        done  = false;

  if (std::isfinite(sill)) {
    // FULL: every group below the sill wet and the level at the sill. What is left over leaves.
    const double full_need = sill * A[Gs] - ZA[Gs] + EX[Gs];
    if (free_water >= full_need) {
      sol.at_sill  = true;
      sol.overflow = free_water - full_need;
      sol.level    = sill;
      done         = true;
    }
  }
  while (!done && jwet > 0) {
    // With the lowest jwet groups under water: standing volume at level h is h*A - ZA, so
    // h = (free_water - EX + ZA) / A.
    const double h    = (free_water - EX[jwet] + ZA[jwet]) / A[jwet];
    const double ztop = cells[g0[jwet - 1]].z;
    if (h > ztop) { sol.level = h; break; }                 // the top wet group is under water
    // The level would fall to the top group's elevation or below. Put the level ON it and ask what
    // the water that reaches it can pay for: first its pore space, then its wet loss.
    const std::size_t g = jwet - 1;
    const double standing = ztop * A[g] - ZA[g];            // water held by the groups below it
    const double reaching = free_water - EX[g] - standing;  // water that reaches group g
    const double extra    = reaching - gdef[g];             // ...and what is left once its pore space is full
    const double room     = gwet[g] - gdry[g];
    if (extra >= 0.0) {
      // Pore space full; the group is under water for the part of the step it can afford.
      // (extra <= room here, because h <= ztop.)
      gpart = g; poref = 1.0; lossf = room > 0.0 ? std::min(1.0, extra / room) : 0.0;
      jwet = g; sol.level = ztop;
      break;
    }
    if (reaching >= 0.0) {
      // The lake reaches the group but cannot fill its pore space: the level stands at its
      // elevation and the water goes into the ground there.
      gpart = g; poref = gdef[g] > 0.0 ? reaching / gdef[g] : 0.0; lossf = 0.0;
      jwet = g; sol.level = ztop;
      break;
    }
    jwet = g;                                               // the lake does not reach it
  }

  for (std::size_t g = 0; g < G; g++)
    for (std::size_t c = g0[g]; c < g0[g + 1]; c++) {
      const double a = cells[c].area;
      if (g < jwet) {
        wet_frac[c] = 1.0; pore_frac[c] = 1.0; sol.n_wet++;
        sol.held += std::max(0.0, sol.level - cells[c].z) * a;
      } else if (g == gpart) {
        wet_frac[c] = lossf; pore_frac[c] = poref; sol.n_partial++;
      }
      sol.soaked += pore_frac[c] * cells[c].deficit * a;
      sol.loss   += (cells[c].dry + wet_frac[c] * (cells[c].wet - cells[c].dry)) * a;
    }
  sol.partial_fraction = lossf;
  sol.pore_fraction    = poref;
  return sol;
}

// ---------------------------------------------------------------------------------------------
// 2. The walk on the depression hierarchy
// ---------------------------------------------------------------------------------------------

// What is handed in, per cell: arrays of length n, indexed by the cell numbers of the hierarchy's
// my_cells. The three after `arriving` may be null, meaning zero everywhere.
struct CellInputs {
  std::size_t   n         = 0;
  const double* z         = nullptr;  // ground elevation (m)
  const double* area      = nullptr;  // cell area (m^2)
  const double* porosity  = nullptr;
  const double* w         = nullptr;  // water table at the start (m; > 0 is standing water)
  const double* arriving  = nullptr;  // surface water arriving at the cell over the step (m). A negative one
                                       // is taken from the cell's standing water, and no further.
  const double* evap_wet  = nullptr;  // evaporation over the step if the cell is under water (m)
  const double* evap_dry  = nullptr;  // evaporation over the step if it is not (m); reported back only
  const double* to_ground = nullptr;  // water leaving downward over the step while under water (m)
  // How water leaves the model (NetworkHierarchy): per cell, for what runs off it, and per depression,
  // for what spills from it. Null: all of it goes to the sea, as where the sea is the only way out.
  const ExitKind* cell_leaves_by  = nullptr;
  const ExitKind* spill_leaves_by = nullptr;
};

enum class NodeState : char {
  UNUSED,              // a parent whose children are not merged: it holds nothing of its own
  DRY,                 // a leaf that received no water
  PARTLY_FULL,         // a lake below its sill
  AT_SILL,             // a lake at its sill; what it could not hold went on
  MERGED_INTO_PARENT   // full, and part of the lake of an ancestor
};

// The books of one depression. They are complete for a LAKE (DRY, PARTLY_FULL or AT_SILL): the
// node together with everything merged into it. For a lake,
//     inflow + from_upstream  =  held + soaked + up + down + overflow.
// A depression MERGED_INTO_PARENT or UNUSED carries only `gathered`.
struct DepressionBooks {
  NodeState                    state = NodeState::UNUSED;
  double                       level = std::numeric_limits<double>::quiet_NaN();  // m; NaN if no water
  double                       gathered = 0.0;       // m^3 this LEAF collected from its own cells
  double                       inflow = 0.0;         // m^3 gathered by all the leaves of the lake
  double                       from_upstream = 0.0;  // m^3 received across other lakes' sills
  double                       held = 0.0;           // m^3 standing above the ground at the end
  double                       soaked = 0.0;         // m^3 gone into pore space
  double                       up = 0.0;             // m^3 evaporated from the lake
  double                       down = 0.0;           // m^3 to the ground from the lake
  double                       overflow = 0.0;       // m^3 sent across its sill
  richdem::dephier::dh_label_t overflow_to = richdem::dephier::NO_VALUE;  // the lake (or OCEAN) that received it
};

// One crossing of a sill during the walk: `volume` left depression `from` and entered leaf `to`
// (or the OCEAN).
struct Transfer {
  richdem::dephier::dh_label_t from, to;
  double                       volume;
};

struct Result {
  std::vector<DepressionBooks> dep;          // indexed as the hierarchy
  std::vector<double>          w;            // the water table at the end (m)
  std::vector<double>          placed;       // its change in the sharp count (m of water): what the solve receives
  std::vector<double>          evap;         // evaporation charged to the cell (m): evap_wet, evap_dry, or in between
  std::vector<double>          to_ground;    // water the cell sent downward (m)
  std::vector<double>          level_above;  // lake level minus ground elevation (m); 0 off lakes
  double                       ocean = 0.0;  // m^3 that reached the ocean
  double                       over_boundary = 0.0;  // m^3 that left over the edge of the study area
  int                          full = 0;     // depressions that hold all they can, merged ones included
  std::vector<Transfer>        transfers;
  long                         node_visits = 0;     // nodes evaluated by the walk
  long                         overflow_steps = 0;  // steps taken while passing overflow on
  long                         node_solves = 0;     // lakes solved for their level
};

namespace detail {

namespace dh = richdem::dephier;

template <class elev_t>
struct Walk {
  const dh::DepressionHierarchy<elev_t>& deps;
  const CellInputs&                      in;
  Result&                                out;
  std::vector<double>                    W;        // water in each node, counting merged children
  std::vector<double>                    cap;      // what a full node takes: volume, pore space, wet losses
  std::vector<dh::dh_label_t>            leaf_of;  // per cell: the leaf it drains to (OCEAN if none)
  std::vector<dh::dh_label_t>            lake_of;  // per node: the lake it ended in
  std::vector<char>                      taken;    // per cell: scratch for make_lake

  double at(const double* p, const std::size_t k) const { return p ? p[k] : 0.0; }
  double wet_loss(const std::size_t k) const { return at(in.evap_wet, k) + at(in.to_ground, k); }

  // Water leaves the model.
  void leaves(const ExitKind by, const double volume) {
    (booked_over_boundary(by) ? out.over_boundary : out.ocean) += volume;   // an outlet's with the boundary's
  }

  // GATHER, and the capacity of every node. Both follow the current FillSpillMerge line by line
  // (MoveWaterIntoPits without infiltration; CalculateWtdVol), so that with zero losses the
  // capacities are the same numbers.
  void gather_and_size() {
    const std::size_t nd = deps.size();
    W.assign(nd, 0.0);
    cap.assign(nd, 0.0);
    leaf_of.assign(in.n, dh::OCEAN);
    for (std::size_t d = 1; d < nd; d++)
      for (const auto c : deps[d].my_cells) leaf_of[c] = static_cast<dh::dh_label_t>(d);

    std::vector<double> pore_only(nd, 0.0), loss_only(nd, 0.0);
    for (std::size_t k = 0; k < in.n; k++) {
      // Standing water and arriving water go to the cell's leaf; the table is left at the surface.
      const double surface = std::max(in.w[k], 0.0) + in.arriving[k];
      out.w[k] = std::min(in.w[k], 0.0);
      if (surface > 0.0) {
        const double v = surface * in.area[k];
        if (leaf_of[k] == dh::OCEAN) leaves(in.cell_leaves_by ? in.cell_leaves_by[k] : ExitKind::COAST, v);
        else { W[leaf_of[k]] += v; out.dep[leaf_of[k]].gathered += v; }
      }
      // The smallest depression that holds the cell below its sill (dephier's final_label).
      auto cl = leaf_of[k];
      while (cl != dh::OCEAN && in.z[k] > static_cast<double>(deps[cl].out_elev))
        cl = deps[cl].ocean_parent ? dh::OCEAN : deps[cl].parent;
      if (cl == dh::OCEAN) continue;
      pore_only[cl] -= in.area[k] * in.porosity[k] * out.w[k];
      loss_only[cl] += wet_loss(k) * in.area[k];
    }
    for (std::size_t d = 1; d < nd; d++) {
      const auto& dep = deps[d];
      double wtd_vol  = dep.dep_vol + pore_only[d];
      if (dep.lchild != dh::NO_VALUE) {   // children have smaller labels, so theirs are final
        wtd_vol      += pore_only[dep.lchild];
        wtd_vol      += pore_only[dep.rchild];
        pore_only[d] += pore_only[dep.lchild];
        pore_only[d] += pore_only[dep.rchild];
        loss_only[d] += loss_only[dep.lchild] + loss_only[dep.rchild];
      }
      if (wtd_vol < dep.dep_vol) wtd_vol = dep.dep_vol;
      cap[d] = wtd_vol + loss_only[d];
    }
  }

  // Water `extra` arrives at `root` and is passed on until it has all been taken. FillSpillMerge's
  // OverflowInto without the jump table, written as a loop.
  void overflow_into(dh::dh_label_t root, const dh::dh_label_t stop, double extra) {
    dh::dh_label_t from = root;   // the depression the water comes from
    for (;;) {
      out.overflow_steps++;
      if (root == dh::OCEAN) { leaves(in.spill_leaves_by ? in.spill_leaves_by[from] : ExitKind::COAST, extra); return; }
      const auto& dep = deps[root];
      if (W[root] > cap[root]) { extra += W[root] - cap[root]; W[root] = cap[root]; }
      // The parent of the depression that started this: it takes what is left and is looked at
      // when the walk reaches it.
      if (root == stop) { W[root] += extra; return; }
      // FIRST: this depression itself.
      if (W[root] < cap[root]) {
        const double room = cap[root] - W[root];
        if (extra >= room) { W[root] = cap[root]; extra -= room; }
        else               { W[root] = std::min(W[root] + extra, cap[root]); extra = 0.0; }
      }
      if (!(extra > 0.0)) return;
      // SECOND: its neighbor, entered at the bottom, if the neighbor has room.
      if (dep.odep != dh::NO_VALUE) {
        if (W[dep.odep] < cap[dep.odep]) {
          out.transfers.push_back({root, dep.geolink, extra});
          from = root;
          root = dep.geolink;
          continue;
        }
        extra += W[dep.odep] - cap[dep.odep];
        W[dep.odep] = cap[dep.odep];
      }
      // THIRD: the parent. Both neighbors are full, so the parent holds everything below it: the
      // merge. A depression that is only ocean-linked to its parent is not inside it; its water
      // crosses a sill instead.
      const auto p = dep.parent;
      if (!dep.ocean_parent && W[p] == 0.0) {
        W[p] += W[root];
        if (dep.odep != dh::NO_VALUE) W[p] += W[dep.odep];
      }
      if (dep.ocean_parent) out.transfers.push_back({root, p, extra});
      from = root;
      root = p;
    }
  }

  // FillSpillMerge's MoveWaterInDepHier: ocean-linked depressions, then the children, then the node.
  void move(const dh::dh_label_t d) {
    if (d == dh::NO_VALUE) return;
    const auto& dep = deps[d];
    for (const auto c : dep.ocean_linked) move(c);
    move(dep.lchild);
    move(dep.rchild);
    if (d == dh::OCEAN) return;
    out.node_visits++;
    if (dep.lchild != dh::NO_VALUE && W[dep.lchild] >= cap[dep.lchild] && W[dep.rchild] >= cap[dep.rchild] &&
        W[d] == 0.0)
      W[d] += W[dep.lchild] + W[dep.rchild];
    if (W[d] > cap[d]) overflow_into(d, dep.parent, 0.0);
  }

  void mark_merged(const dh::dh_label_t d, const dh::dh_label_t lake, std::vector<dh::dh_label_t>& leaves) {
    if (d == dh::NO_VALUE) return;
    lake_of[d] = lake;
    if (d != lake) out.dep[d].state = NodeState::MERGED_INTO_PARENT;
    if (deps[d].lchild == dh::NO_VALUE) leaves.push_back(d);
    mark_merged(deps[d].lchild, lake, leaves);
    mark_merged(deps[d].rchild, lake, leaves);
  }

  // Node d ends as a lake of its own, with W[d] of water on the cells of its whole subtree that
  // lie at or below its sill.
  void make_lake(const dh::dh_label_t d) {
    const auto& dep   = deps[d];
    auto&       books = out.dep[d];
    if (W[d] <= 0.0) {
      // Nothing here. A parent in this state is simply not in use; its children are lakes of
      // their own and have been dealt with.
      lake_of[d]  = d;
      books.state = dep.lchild == dh::NO_VALUE ? NodeState::DRY : NodeState::UNUSED;
      return;
    }
    std::vector<dh::dh_label_t> leaves;
    mark_merged(d, d, leaves);
    const double sill = static_cast<double>(dep.out_elev);

    // ANDY'S SPLIT RULE GOES HERE (NOT BUILT). When this node has children that were one lake at
    // the start of the step and are two lakes now, "at the moment that it splits, both sides have
    // exactly the same water level": each side should start the rest of the step with what its own
    // shape holds at the internal sill. It needs to know whether the lake was joined at the start
    // of the step, which is not among the inputs yet. As built, each side has the water gathered
    // by its own cells plus what crossed the sill by overflow, as in the current FillSpillMerge.

    // The lake's cells: those of its leaves that lie at or below the sill. A leaf lists a cell of
    // a flat more than once (dephier appends a cell each time the flood pops it), so each cell is
    // taken the first time only.
    std::vector<NodeCell> cells;
    for (const auto leaf : leaves) {
      books.inflow += out.dep[leaf].gathered;
      for (const auto c : deps[leaf].my_cells) {
        if (in.z[c] > sill || taken[c]) continue;
        taken[c] = 1;
        cells.push_back({c, in.z[c], in.area[c], wet_loss(c), 0.0, -in.porosity[c] * out.w[c]});
      }
    }
    for (const auto& c : cells) taken[c.k] = 0;

    if (W[d] >= cap[d]) {
      // FULL. The level is known: the sill. Every cell is under water and its pore space is full.
      books.state = NodeState::AT_SILL;
      books.level = sill;
      for (const auto& c : cells) set_cell(c, sill, 1.0, 1.0, books);
      return;
    }
    books.state = NodeState::PARTLY_FULL;
    std::vector<double> wet_frac, pore_frac;
    out.node_solves++;
    // No sill is passed: the walk has already decided that this node is not full. tie = 0: only
    // cells at exactly the same elevation share.
    NodeSolution sol = solve_node_level(cells, W[d], std::numeric_limits<double>::infinity(), wet_frac, pore_frac, 0.0);
    if (sol.level > sill) sol.level = sill;   // round-off only
    books.level = sol.level;
    for (std::size_t c = 0; c < cells.size(); c++) set_cell(cells[c], sol.level, wet_frac[c], pore_frac[c], books);
  }

  // Write one cell of a lake and add it to the lake's books.
  void set_cell(const NodeCell& c, const double level, const double wet_frac, const double pore_frac,
                DepressionBooks& books) {
    const std::size_t k  = c.k;
    const double      w0 = out.w[k];   // <= 0 since the gather
    if (wet_frac >= 1.0) {
      out.w[k]           = std::max(0.0, level - c.z);
      out.level_above[k] = out.w[k];
      books.held        += out.w[k] * c.area;
      books.soaked      += c.deficit * c.area;
    } else if (pore_frac > 0.0) {
      out.w[k]      = pore_frac >= 1.0 ? 0.0 : w0 - pore_frac * w0;
      books.soaked += pore_frac * c.deficit * c.area;
    }
    out.evap[k]      = wet_frac >= 1.0 ? at(in.evap_wet, k)
                                       : at(in.evap_dry, k) + wet_frac * (at(in.evap_wet, k) - at(in.evap_dry, k));
    out.to_ground[k] = wet_frac * at(in.to_ground, k);
    books.up        += wet_frac * at(in.evap_wet, k) * c.area;
    books.down      += out.to_ground[k] * c.area;
  }

  // FillSpillMerge's FindDepressionsToFill. Returns true if d is full and belongs to the lake of
  // its parent.
  bool fill(const dh::dh_label_t d) {
    if (d == dh::NO_VALUE) return false;
    const auto& dep = deps[d];
    for (const auto c : dep.ocean_linked) fill(c);
    if (d == dh::OCEAN) return false;
    fill(dep.lchild);
    fill(dep.rchild);
    if (W[d] < cap[d] || dep.ocean_parent || (W[d] == cap[d] && W[dep.parent] == 0.0)) {
      make_lake(d);
      return false;
    }
    return true;
  }

  void run() {
    const std::size_t nd = deps.size();
    out.dep.assign(nd, DepressionBooks());
    out.w.assign(in.n, 0.0);
    out.placed.assign(in.n, 0.0);
    out.evap.assign(in.n, 0.0);
    out.to_ground.assign(in.n, 0.0);
    out.level_above.assign(in.n, 0.0);
    lake_of.assign(nd, dh::NO_VALUE);
    taken.assign(in.n, 0);
    for (std::size_t k = 0; k < in.n; k++) out.evap[k] = at(in.evap_dry, k);

    gather_and_size();
    move(dh::OCEAN);
    fill(dh::OCEAN);
    for (std::size_t d = 1; d < nd; d++) out.full += W[d] >= cap[d] ? 1 : 0;

    // Sill crossings between lakes go into the books; crossings inside one lake do not.
    for (const auto& t : out.transfers) {
      const auto a = lake_of[t.from];
      const auto b = t.to == dh::OCEAN ? dh::OCEAN : lake_of[t.to];
      if (a == b) continue;
      out.dep[a].overflow   += t.volume;
      out.dep[a].overflow_to = b;
      if (b != dh::OCEAN) out.dep[b].from_upstream += t.volume;
    }
    // The change of each cell's water in the sharp count.
    for (std::size_t k = 0; k < in.n; k++) {
      const double por    = in.porosity[k];
      const double before = in.w[k] > 0.0 ? in.w[k] : por * in.w[k];
      const double after  = out.w[k] > 0.0 ? out.w[k] : por * out.w[k];
      out.placed[k]       = after - before;
    }
  }
};

}  // namespace detail

// The extended FillSpillMerge on a hierarchy built by GetDepressionHierarchy. The hierarchy is
// read only. With evap_wet and to_ground zero (or null) the table it returns is the one the current
// FillSpillMerge writes (infiltration off), which src/test_extended_fsm.cpp checks cell by cell.
template <class elev_t>
Result extended_fill_spill_merge(const richdem::dephier::DepressionHierarchy<elev_t>& deps, const CellInputs& in) {
  if (!in.z || !in.area || !in.porosity || !in.w || !in.arriving)
    throw std::invalid_argument("extended_fill_spill_merge: z, area, porosity, w and arriving are required");
  for (std::size_t k = 0; k < in.n; k++)
    if ((in.evap_wet ? in.evap_wet[k] : 0.0) + (in.to_ground ? in.to_ground[k] : 0.0) < 0.0)
      throw std::invalid_argument("extended_fill_spill_merge: a cell gains water by being under water; the level is not unique");
  Result out;
  detail::Walk<elev_t> walk{deps, in, out, {}, {}, {}, {}, {}};
  walk.run();
  return out;
}

}  // namespace wtm::xfsm

#endif

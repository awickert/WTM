#ifndef WTM_EXTENDED_FSM_HPP
#define WTM_EXTENDED_FSM_HPP

// EVERY LAKE OF A LANDSCAPE THROUGH ONE STAGE, TOGETHER (model: fully_coupled; built 2026-12-20;
// benchmark/marginal_lake_evaporation/path_in_solve/README.md).
//
// src/extended_fsm_one_lake.hpp follows ONE depression. A landscape's lakes are not independent: a lake that
// reaches its sill sends its surplus into a neighbor, two full neighbors become one lake in the
// depression that holds them both, and a lake that falls back to the saddle between two basins
// becomes two again. Until this file those steps were left to the routing, between coupling
// passes, and on Corsica the solve and the routing then moved the same water (the run failed with
// 1.5 to 2.2 km of water exchanged per pass at one cell).
//
// THE MAP IS THE DEPRESSION HIERARCHY (Andy, 2026-12-20: FillSpillMerge "shows us where water
// should go ... in a way that is predictable and knowable"). Its nodes are the depressions: the
// leaves are the pits' own basins, and each inner node is the depression two neighbors form once
// both are full. For every node it says where the sill is, which leaf an overflow first runs
// into, which neighbor it shares a saddle with, and which node holds them both. Nothing here
// decides where water goes; that is read off the map.
//
// WHAT IS FOLLOWED. At every moment of the stage a set of nodes is ACTIVE: each holds one lake,
// with one level, over all the cells of all the leaves under it. Between events everything is at
// constant rates, as in extended_fsm_one_lake.hpp, and the events are
//
//   in one lake   the level reaches the next ground, or falls to the top wet ground, or reaches
//                 ground whose pores are not full (it waits there while they fill); the level
//                 passes, or STAYS ON that ground with the ground evaporating what reaches it
//   at a sill     the lake is full: its surplus becomes an inflow of the lake that holds the leaf
//                 the map names (or leaves for the ocean)
//   a merge       a full lake's neighbor is full too: the node that holds both becomes the lake
//   a split       a merged lake falls to the saddle of its two parts: they are lakes again
//
// Because one lake's spill is another's inflow, the events of all lakes are taken in order of
// time: the earliest anywhere is found, every lake is advanced to it, and the rates are set again.
//
// Pure functions over plain arrays: no PETSc, no MPI. Unit tests: src/test_extended_fsm.cpp.

#include "evaporation_path.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

namespace wtm {

// THE ORDER IN WHICH WATER COVERS A LAKE'S CELLS, AND WHICH OF THEM ARE ONE GROUND. This is the depression hierarchy's
// rule (common/dephier, include/dephier/filling_order.hpp), written once for WTM: by elevation, the lowest first; cells
// of one elevation by cell number; and one ground (the hierarchy's "level") is the cells whose elevations are equal
// as numbers, with no tolerance (0.0 and -0.0 are equal). A leaf's cells come from the hierarchy in this order, and
// lakes_from_hierarchy holds this rule to the hierarchy's own marks of a new level (extended_fsm_from_hierarchy.hpp).
// A merged lake has no list in the hierarchy: its list is its children's, merged by this rule (ExtendedFsm::build),
// as filling_order.hpp says a caller is to do. Whatever orders a lake's cells, or asks whether two of them are one
// ground, calls this. `z`: the ground of every cell, by cell number.
struct FillingRule {
  const std::vector<double>& z;
  bool before(const std::size_t a, const std::size_t b) const { return z[a] < z[b] || (z[a] == z[b] && a < b); }
  bool one_ground(const std::size_t a, const std::size_t b) const { return z[a] == z[b]; }
};

// One depression of the hierarchy, as the network needs it. Indices are into ExtendedFsm::nodes.
struct LakeNode {
  int    parent = -1;        // the node that holds this one and its neighbor; -1: none (the ocean is next)
  int    lchild = -1, rchild = -1;
  int    neighbor = -1;      // the node this one overflows into as a whole; -1: none
  int    spill_leaf = -1;    // the leaf an overflow first runs into; -1: the ocean (or spill_far)
  // A NETWORK MAY BE ONE PART OF A LANDSCAPE'S (the units one MPI rank holds). Then an overflow can
  // run into a leaf of another part: spill_far names it by an id the parts agree on, spill_leaf is
  // -1, and the water is handed over through extended_fsm_stage's exchange, not sent to the ocean.
  // `level`: the unit's place in the order of the WHOLE landscape (every unit after all that send
  // to it), so that the extended FSM can run on the parts level by level; 0 when the network stands alone.
  long   spill_far = -1;
  int    level = 0;
  // `priority`: which of the units a part can run it takes first (extended_fsm_stage's order of the units): the
  // largest. Its unit's longest chain of work downstream, across parts (ExtendedFsmParts::build); 0 when it stands alone.
  long   priority = 0;
  bool   contained = true;   // false: it only drains THROUGH its parent's ground and never merges into it
  double sill = std::numeric_limits<double>::infinity();
  std::vector<std::size_t> cells;   // grid indices, ascending ground elevation: every cell of every leaf under it
  // Filled by ExtendedFsm::finish(): the cells in GROUNDS (runs of elevations equal as numbers: FillingRule), which
  // the extended FSM needs at every call and which do not change between calls.
  std::vector<std::size_t> ground_start;   // index in `cells` where each ground begins, and cells.size() last
  std::size_t              grounds_to_sill = 0;   // grounds at or below the sill
  // STANDING WATER FOLLOWS THE PLAIN RULE: a lake's volume is its area times its depth (Andy,
  // 2026-12-20). So the water standing over a lake's first n grounds at level h is
  //     h x (their area) - (their sum of area times ground elevation),
  // two running sums over the grounds (up_area, up_area_z: [n] is over the first n), and the level
  // for a volume is the same line turned round. One arithmetic step each way, whatever the size of
  // the lake. (Summed cell by cell, a lake of 4,562 cells on benchmark/red_lakes cost 18 ms a call.)
  std::vector<double>      ground_z, up_area, up_area_z;
  // More of the same kind, for the lake as an object: each ground's area, and what its cells
  // evaporate as open water and as land (sums of area times rate). A lake standing on its first n
  // grounds has the first n of these for its surface area and its evaporation.
  std::vector<double>      ground_area, ground_open, ground_land;
  // Where each ground of this node lies among the grounds of its parent (the node that holds it
  // and its neighbor once both are full): the parent's tables are the children's, merged, and
  // anything summed by ground in the children is passed up without visiting a cell.
  std::vector<std::size_t> ground_in_parent;
  int                      deepest_leaf = -1;   // the leaf under this node with the lowest pit: the lake's NAME
  // Its cells as ONE RANGE of the network's shedding order (ExtendedFsm::shed_slot): [shed_lo, shed_hi).
  std::size_t              shed_lo = 0, shed_hi = 0;
  double                   split_level = -std::numeric_limits<double>::infinity();   // a merged lake splits here
};

struct ExtendedFsm {
  std::vector<LakeNode> nodes;
  std::vector<double>   z, area, porosity, open, land;   // per grid cell; rates per unit of the stage's time
  // Per grid cell, the precipitation rate as it reaches the ground, per unit of the stage's time: what of `land` it
  // meets is taken at any depth below ground, and only the rest is ramped (wtm::land_rate, evaporation_path.hpp).
  std::vector<double>   precip;
  double                tie = 1.0e-9;   // grounds closer than this in elevation are one ground (set by finish)
  long                  built = 0;      // which finished network this is (set by finish): LakeStandingMemo is kept for one
  // UNITS (set by finish). Lakes that can merge act on each other both ways and are followed
  // together: a unit is one tree of nodes joined by `parent`. Between units water runs one way,
  // from a unit over its sill into the unit that holds its spill leaf, so the extended FSM runs on the units one
  // at a time, upstream first, and each hands the next the overflow it sent and when
  // (extended_fsm_stage). `units` is in that order; units caught in a ring of overflow links, which
  // no order can serve, are put together into one unit at the end.
  // THE TAG ARRAY. leaf_of[cell] is the leaf depression the cell lies in (-1: none): the depression
  // hierarchy's own label array, with its ocean label 0 turned into -1. A cell's LAKE is not stored
  // per cell: it is the lake that at this moment holds the cell's leaf (the leaf itself, or the
  // node it has merged into), found by going up the hierarchy, and the cell is IN that lake if its
  // ground is one of those the lake stands on. A lake is NAMED by the leaf under it with the
  // lowest pit (LakeNode::deepest_leaf), so the name of a lake that grows by merging is the name
  // its deepest part always had, and no cell is relabeled when lakes merge or split.
  std::vector<int>              leaf_of;
  // MAY A LAKE STAND ON THIS CELL? Only where a leaf holds it: every other cell drains to the ocean over ground
  // that has no pit. Asked where the ceiling of each cell's water is set (WTM.cpp, set_lake_ceiling).
  bool may_hold_a_lake(const std::size_t cell) const { return leaf_of[cell] >= 0; }
  std::vector<std::vector<int>> units;
  std::vector<int>              unit_of;
  std::vector<int>              unit_level;   // by unit: no unit sends to one of its own level or below
  std::vector<long>             unit_priority;   // by unit: the largest LakeNode::priority of its nodes
  // THE SHEDDING ORDER (set by finish). The cells of the network in an order in which the cells of every
  // node lie side by side: leaf after leaf as the hierarchy holds them, each leaf's cells as it lists them.
  // shed_slot[cell] is the cell's place in it (no_slot: the cell is in no leaf) and shed_slots their number.
  // A lake is a node, so anything summed over a lake's cells is a sum over one range of this order, whichever
  // lakes have merged or split (LakeShedding). A child that only drains through its parent (not `contained`)
  // is not part of the parent's lake, and its range lies outside the parent's.
  static constexpr std::size_t  no_slot = static_cast<std::size_t>(-1);
  std::vector<std::size_t>      shed_slot;
  std::size_t                   shed_slots = 0;
  // A part of a landscape (src/extended_fsm_parts.hpp) is told its nodes' levels, which there count RANK
  // CROSSINGS and so do not rise along a chain that stays inside the part: set this before finish()
  // and the levels are taken as given; the units of one level are then in an order in which each
  // still comes after those of the part that send to it.
  bool                          levels_given = false;

  // Fill the inner nodes' cell lists from their children's, and every node's grounds. Leaves
  // must hold their cells already. `tie`: grounds closer than this in elevation are one ground.
  void finish(const double tie_in = 1.0e-9) {
    if (precip.size() != land.size())
      throw std::logic_error("ExtendedFsm::finish: precip has " + std::to_string(precip.size()) + " cells and land " +
                             std::to_string(land.size()) + ": every cell needs its precipitation (wtm::land_rate)");
    tie = tie_in;
    { static long count = 0; built = ++count; }
    std::vector<char> done(nodes.size(), 0);
    for (std::size_t k = 0; k < nodes.size(); k++) build(static_cast<int>(k), done);
    const FillingRule rule{z};
    for (LakeNode& nd : nodes) {
      const auto& cl = nd.cells;
      nd.ground_start.clear(); nd.grounds_to_sill = 0;
      nd.split_level = -std::numeric_limits<double>::infinity();
      if (cl.empty()) continue;
      nd.ground_start.push_back(0);
      for (std::size_t c = 1; c < cl.size(); c++) {
        if (z[cl[c]] < z[cl[c - 1]])
          throw std::logic_error("ExtendedFsm::finish: a node's cells are not listed from the lowest ground up");
        if (!rule.one_ground(cl[c - 1], cl[c])) nd.ground_start.push_back(c);
      }
      nd.ground_start.push_back(cl.size());
      const std::size_t G = nd.ground_start.size() - 1;
      nd.ground_z.assign(G, 0.0); nd.up_area.assign(G + 1, 0.0); nd.up_area_z.assign(G + 1, 0.0);
      nd.ground_area.assign(G, 0.0); nd.ground_open.assign(G, 0.0); nd.ground_land.assign(G, 0.0);
      for (std::size_t g = 0; g < G; g++) {
        nd.ground_z[g] = z[cl[nd.ground_start[g]]];
        for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
          const std::size_t c = cl[q];
          nd.up_area_z[g + 1] += area[c] * z[c];
          nd.ground_area[g] += area[c]; nd.ground_open[g] += area[c] * open[c]; nd.ground_land[g] += area[c] * land[c];
        }
        nd.up_area[g + 1] = nd.up_area[g] + nd.ground_area[g];
        nd.up_area_z[g + 1] += nd.up_area_z[g];
      }
      // GROUND AT THE SILL IS WETTED BY THE LAKE (Andy, 2026-12-20: "Ground at the sill of a full
      // lake is wetted by the lake"; a single water table requires it). It is the lake's last
      // ground: the level reaches it, fills its pores, and stays on it or goes over it exactly as on
      // any ground below, and only a lake that has gone over it spills. Counted as below the sill
      // (z < sill) it got nothing from the lake, and on Corsica the one cell at each of nine full
      // lakes' sills drained to about 10 m below ground beside 22 to 51 m of standing water.
      while (nd.grounds_to_sill < G && z[cl[nd.ground_start[nd.grounds_to_sill]]] <= nd.sill + tie) nd.grounds_to_sill++;
      for (const int ch : {nd.lchild, nd.rchild})
        if (ch >= 0 && nodes[ch].contained) nd.split_level = std::max(nd.split_level, nodes[ch].sill);
    }
    // the tag array, each lake's name, and where each node's grounds lie in its parent's
    leaf_of.assign(z.size(), -1);
    for (std::size_t k = 0; k < nodes.size(); k++)
      if (nodes[k].lchild < 0 && nodes[k].rchild < 0)
        for (const std::size_t c : nodes[k].cells) leaf_of[c] = static_cast<int>(k);
    std::vector<char> named(nodes.size(), 0);
    for (std::size_t k = 0; k < nodes.size(); k++) name(static_cast<int>(k), named);
    std::vector<std::size_t> at(z.size(), 0);
    for (LakeNode& nd : nodes) {
      if (nd.lchild < 0 && nd.rchild < 0) continue;
      for (std::size_t g = 0; g + 1 < nd.ground_start.size(); g++)
        for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) at[nd.cells[q]] = g;
      for (const int ch : {nd.lchild, nd.rchild}) {
        if (ch < 0 || !nodes[ch].contained) continue;
        LakeNode& c = nodes[ch];
        c.ground_in_parent.assign(c.ground_start.empty() ? 0 : c.ground_start.size() - 1, 0);
        for (std::size_t g = 0; g < c.ground_in_parent.size(); g++) c.ground_in_parent[g] = at[c.cells[c.ground_start[g]]];
      }
    }
    build_units();
    shed_slot.assign(z.size(), no_slot);
    shed_slots = 0;
    for (std::size_t k = 0; k < nodes.size(); k++)
      if (nodes[k].parent < 0 || !nodes[k].contained) place(static_cast<int>(k));
    for (const LakeNode& nd : nodes)
      if (nd.lchild < 0 && nd.rchild < 0 && !nd.cells.empty() && shed_slot[nd.cells.front()] == no_slot)
        throw std::logic_error("ExtendedFsm::finish: a leaf names a parent that does not hold it as a child");
  }

 private:
  void place(const int k) {   // the node's cells take the next places of the shedding order
    LakeNode& nd = nodes[k];
    nd.shed_lo = shed_slots;
    if (nd.lchild < 0 && nd.rchild < 0) {
      for (const std::size_t c : nd.cells) {
        if (shed_slot[c] != no_slot) throw std::logic_error("ExtendedFsm::finish: a cell lies in two leaves");
        shed_slot[c] = shed_slots++;
      }
    } else {
      for (const int ch : {nd.lchild, nd.rchild})
        if (ch >= 0 && nodes[ch].contained) place(ch);
    }
    nd.shed_hi = shed_slots;
  }
  void name(const int k, std::vector<char>& named) {
    if (named[k]) return;
    named[k] = 1;
    LakeNode& nd = nodes[k];
    if (nd.lchild < 0 && nd.rchild < 0) { nd.deepest_leaf = nd.cells.empty() ? -1 : k; return; }
    nd.deepest_leaf = -1;
    for (const int ch : {nd.lchild, nd.rchild}) {
      if (ch < 0 || !nodes[ch].contained) continue;
      name(ch, named);
      const int d = nodes[ch].deepest_leaf;
      if (d < 0) continue;
      if (nd.deepest_leaf < 0 || z[nodes[d].cells.front()] < z[nodes[nd.deepest_leaf].cells.front()]) nd.deepest_leaf = d;
    }
  }
  void build_units() {
    const int nn = static_cast<int>(nodes.size());
    std::vector<int> root(nn);
    for (int k = 0; k < nn; k++) root[k] = k;
    const auto find = [&](int a) { while (root[a] != a) { root[a] = root[root[a]]; a = root[a]; } return a; };
    for (int k = 0; k < nn; k++)
      if (nodes[k].parent >= 0) root[find(k)] = find(nodes[k].parent);
    std::vector<int> id(nn, -1);
    std::vector<std::vector<int>> raw;
    for (int k = 0; k < nn; k++) {
      if (nodes[k].cells.empty()) continue;            // a node with no cells holds no lake
      const int r = find(k);
      if (id[r] < 0) { id[r] = static_cast<int>(raw.size()); raw.emplace_back(); }
      raw[id[r]].push_back(k);
    }
    const int nu = static_cast<int>(raw.size());
    std::vector<int> u_of(nn, -1);
    for (int u = 0; u < nu; u++) for (const int k : raw[u]) u_of[k] = u;
    // one-way links, and an order in which every unit comes after all that send to it
    std::vector<std::vector<int>> to(nu);
    std::vector<int> waiting(nu, 0);
    for (int k = 0; k < nn; k++) {
      const int u = u_of[k], l = nodes[k].spill_leaf;
      if (u < 0 || l < 0 || u_of[l] < 0 || u_of[l] == u) continue;
      if (std::find(to[u].begin(), to[u].end(), u_of[l]) == to[u].end()) { to[u].push_back(u_of[l]); waiting[u_of[l]]++; }
    }
    std::vector<int> order, ready, level(nu, 0);
    for (int u = 0; u < nu; u++) for (const int k : raw[u]) level[u] = std::max(level[u], nodes[k].level);
    for (int u = 0; u < nu; u++) if (waiting[u] == 0) ready.push_back(u);
    while (!ready.empty()) {
      const int u = ready.back(); ready.pop_back(); order.push_back(u);
      for (const int v : to[u]) {
        level[v] = std::max(level[v], levels_given ? level[u] : level[u] + 1);
        if (--waiting[v] == 0) ready.push_back(v);
      }
    }
    std::stable_sort(order.begin(), order.end(), [&](const int a, const int b) { return level[a] < level[b]; });
    units.clear(); unit_of.assign(nn, -1); unit_level.clear(); unit_priority.clear();
    const auto priority_of = [&](const std::vector<int>& unit) {
      long p = 0;
      for (const int k : unit) p = std::max(p, nodes[k].priority);
      return p;
    };
    for (const int u : order) {
      for (const int k : raw[u]) unit_of[k] = static_cast<int>(units.size());
      units.push_back(raw[u]); unit_level.push_back(level[u]); unit_priority.push_back(priority_of(raw[u]));
    }
    std::vector<int> ring;                              // what no order could place
    int ring_level = unit_level.empty() ? 0 : unit_level.back();
    for (int u = 0; u < nu; u++) if (waiting[u] > 0) { ring.insert(ring.end(), raw[u].begin(), raw[u].end()); ring_level = std::max(ring_level, level[u]); }
    if (!ring.empty()) {
      for (const int k : ring) unit_of[k] = static_cast<int>(units.size());
      units.push_back(ring); unit_level.push_back(ring_level); unit_priority.push_back(priority_of(ring));
    }
  }
  void build(const int k, std::vector<char>& done) {
    if (done[k]) return;
    done[k] = 1;
    LakeNode& nd = nodes[k];
    if (nd.lchild < 0 && nd.rchild < 0) return;
    nd.cells.clear();
    for (const int ch : {nd.lchild, nd.rchild}) {
      if (ch < 0) continue;
      build(ch, done);
      if (!nodes[ch].contained) continue;
      nd.cells.insert(nd.cells.end(), nodes[ch].cells.begin(), nodes[ch].cells.end());
    }
    // A merged lake's cells are its children's, in the one filling order (FillingRule). No cell is in two leaves
    // (place() refuses it), so none is here twice.
    const FillingRule rule{z};
    std::sort(nd.cells.begin(), nd.cells.end(), [&](const std::size_t a, const std::size_t b) { return rule.before(a, b); });
  }
};

// A LAKE, AS THE EXTENDED FSM LEAVES IT: the part of a depression with standing water, as one object.
struct Lake {
  int    name = -1;        // the leaf under it with the lowest pit (LakeNode::deepest_leaf)
  int    node = -1;        // the node of the hierarchy it fills
  double level = 0.0;      // its one water level (the elevation of its surface)
  double area = 0.0;       // its surface area
  double volume = 0.0;     // its standing water (m^3)
  double evaporated = 0.0; // what it evaporated during the stage (m^3)
};

struct ExtendedFsmResult {
  std::vector<double> stored_end, evaporated, shed;   // per grid cell; NaN / 0 / 0 for a cell in no node
  // UNMET ET per grid cell (m; 0 for a cell in no node; 2026-12-26): the land rate the depth ramp turned off while the
  // cell was below ground (EvapPath::unmet), made beside `evaporated` on the same pieces. Not water: in no balance.
  std::vector<double> unmet;
  std::vector<Lake>   lakes;                          // the lakes standing at the end of the stage
  std::vector<int>    lake;                           // per grid cell: the NAME of the lake it is under at the end, -1 if none
  long events = 0, merges = 0, splits = 0, spills = 0, stays = 0;
  bool ran_out = false;   // the event guard ended the call before the stage did (a defect if ever true)
  // Water found above a lake's top at the end of the stage (m^3), which the end state cannot hold
  // and does not. It must be zero; it is reported so that it can never be dropped in silence.
  double dropped = 0.0;
  // Cells that break the rule the end of the extended FSM stands on, that a lake's cells under water are its first
  // grounds (the margin version; F4 of benchmark/minneopa/margin_walk_design.md): under water outside them, or not
  // under water inside them. It must be zero; the extended FSM says so on the error stream whenever it is not.
  long outside_prefix = 0;
  // The sharings out made (and clocks started) by the shared flat clock (LakeSheetClock). Where it ran, a unit is the old
  // sharing's to rounding, not to the last bit: it is marked in `near` below, as a unit with per-lake clocks is.
  long sheet_steps = 0;
  // The times the clock was asked to start and did not (it needs the line ramp and one rate over the cells with room);
  // the sharing went on the old way.
  long sheet_declined = 0;
  // BY NODE, WITH THE IDENTITY CHECK ON (extended_fsm_beside) and empty without it: 1 where the node's unit ran with
  // per-lake clocks or takes in what such a unit of this part sent it, so that the check holds what it answers to the
  // tolerance (ExtendedFsmBeside::close) and every other node to the last bit (ExtendedFsmClocks).
  std::vector<char> near;
};

// WHERE A CALL'S CLOCK TIME GOES (output.trace.timing; 2026-12-22). Handed to extended_fsm_stage, it is added to
// at every call of the extended FSM: the seconds in each part of the call, and for each unit the seconds, the
// turns of its guard loop and the events. A clock reading at each boundary between parts, about ten a turn;
// without it, none.
// `reached`: the cells a lake has acted on in any call so far (one entry a cell of the network; the union over
// the run). Every other cell has only ever followed its own path (lake_cell_own_path).
// THE MARGIN (2026-12-23): of the cells a lake reaches, most lie well under it the whole stage and need only its
// level. `margin_cells`: the cells a lake acted on in a call AFTER the standing water was settled, i.e. while
// the units were run (ground the level crossed, stood on or gave to, and dry cells brought up to date),
// each counted once a call and summed over the calls; `wet_cells`: the cells under water at the end of each
// call, summed likewise; `calls`: the calls. Divided by `calls` they are a call's own numbers.
// WHAT THE DRY CELLS SHED (LakeShedding; the part `shedding` is the seconds of making its sums, once a call):
// `shed_made_cells`: the cells that making goes over, summed over the calls; `shed_writes`: how often a cell's
// shedding changed after that (by unit in unit_shed_writes; where the writes are held, as in a sharing out, a cell
// counts once if its shedding at the release is not what it was at the hold) and `shed_arrivals`: how often a cell reached its
// surface and began to shed; `rate_reads`: how often a lake's dry rate was read from the sums again.
struct ExtendedFsmTiming {
  enum Part { SETUP, START, STANDING, SHEDDING, EXCHANGE, UNIT_SETUP, LUMPS, RULES_SPILLS, RULES_LAKES, SENDS, QUIET, NEXT, ADVANCE, EVENT, END, NPART };
  static const char* name(const int p) {
    static const char* names[NPART] = {"setup", "start", "standing", "shedding", "exchange", "unit_setup", "lumps", "rules_spills", "rules_lakes",
                                       "sends", "quiet", "next", "advance", "event", "end"};
    return names[p];
  }
  std::array<double, NPART> part{};
  std::vector<double>       unit_seconds;
  std::vector<long>         unit_turns, unit_events;
  std::vector<char>         reached;
  std::vector<long>         margin_call;   // by cell: the last call that counted it in margin_cells
  long                      calls = 0, margin_cells = 0, wet_cells = 0;
  // THE RULES' SWEEPS (2026-12-23, to size rules that are local to an event): the rounds of the rules, the
  // rounds in which something changed, and, summed over the rounds, the lakes of the unit (every one is gone
  // over several times a round) and those of them that were active.
  long                      rule_rounds = 0, rule_rounds_changed = 0, rule_unit_lakes = 0, rule_active_lakes = 0;
  // and the rounds in which the unit's spills were made again (LakeRulesDue: in the others they still stood)
  long                      rule_spills_made = 0;
  // THE QUIET MOMENTS (2026-12-23): the moments at which only a rate changed and no rule was looked at, and
  // those of them taken the short way (plain_moments).
  long                      quiet_moments = 0, quiet_plain = 0;
  // THE WINDOWS (2026-12-23): the runs of plain moments taken at once, and the changes of a rate sent in that
  // they took: on one feed, where the lake stands on the feed's entries (`quiet_viewed`), and on several, where
  // their sum is written down once (`quiet_merged`). A change counted here is not a quiet moment.
  // `quiet_stretches`: the stretches the windows on one feed took (a stretch lies in one piece of the feed, so
  // this is the pieces gone over: what a window on one feed costs).
  // `quiet_refused`: how often a lake did NOT stand on its feed's entries because the feed's piece sends nothing
  // somewhere in the stretch (its offset and an entry sum to less than nothing); those changes are then taken
  // moment by moment. It is counted so that it cannot act unseen.
  long                      quiet_windows = 0, quiet_viewed = 0, quiet_merged = 0, quiet_refused = 0, quiet_stretches = 0;
  long                      shed_made_cells = 0, shed_writes = 0, shed_arrivals = 0, rate_reads = 0;
  std::vector<long>         unit_shed_writes;
  // the most entries a unit's waiting cells held (LakeShedding::waiting), at any turn of any call (2026-12-26)
  long                      shed_waiting_most = 0;
  // THE CELLS A CALL MADE (the margin version, 2026-12-25; LakeCells): summed over the calls. Every other cell kept
  // its own answer and was never made.
  long                      opened_cells = 0;
  // THE UNITS RUN WITH PER-LAKE CLOCKS (ExtendedFsmClocks; 2026-12-26), summed over the calls: the unit runs with
  // clocks and by turns (`clock_units`, `turn_units`); and in the units with clocks the moments a unit was settled at
  // (`clock_moments`), the lakes brought to a moment over a time > 0 (`clock_brings`), the times what a lake is sent and
  // sends on was worked out again (`clock_sent`), the times a lake's rules were looked at (`clock_rules`), the spills
  // made again for the whole unit because a node became or stopped being a lake or a ring had been cut
  // (`clock_rebuilds`), and the lakes that became or stopped being full, taken locally (`clock_toggles`).
  long                      clock_units = 0, turn_units = 0;
  long                      clock_moments = 0, clock_brings = 0, clock_sent = 0, clock_rules = 0, clock_rebuilds = 0, clock_toggles = 0;
  // THE SHARED FLAT CLOCK (2026-12-26; LakeSheetClock): the times it started, the sharings out it made, and the times a
  // sharing out could not start it because the ground's cells with room have more than one land rate or porosity
  // (or the ramp is not the line), so that it went on the old way.
  long                      sheet_starts = 0, sheet_steps = 0, sheet_declined = 0;
};

// WHAT ONE CELL IS TO THE EXTENDED FSM, ONE DEFINITION EACH (2026-12-25, the margin version): each is used
// wherever the extended FSM, or the model, works it out, so that a cell made at the start of a call and a cell
// made only when a lake first reaches it are the same cell to the last bit.
//   its surface      the stored water at which it is full to its surface
//   its plan         on a path through the rest of the stage: what it holds at the end (no more than full; what
//                    rises above that it sheds) and what it evaporates
//   what it sheds    once it stands at its surface it sheds what rises above it to its lake, spread over the rest
//                    of the stage from that moment (`feed`, from `arrives`); a cell that never gets there sheds
//                    nothing, never
inline double lake_cell_surface(const double porosity) { return storedVolume(0.0, porosity); }
struct LakeCellPlan { double S, E, U; };   // U: its unmet ET on the way (EvapPath::unmet)
inline LakeCellPlan lake_cell_plan(const EvapPath& p, const double surf) { return {std::min(p.stored_end, surf), p.evaporated, p.unmet}; }
struct LakeCellSheds { double feed, arrives; };
inline LakeCellSheds lake_cell_sheds(const EvapPath& p, const double surf, const double area, const double dur, const double base_t) {
  const double sheds = area * std::max(0.0, p.stored_end - surf);
  const double from  = std::max(0.0, p.at_surface);
  if (sheds > 0.0 && dur - from > 0.0) return {sheds / (dur - from), base_t + from};
  return {0.0, std::numeric_limits<double>::infinity()};
}

// THE PATH OF ONE CELL OF THE NETWORK BY ITSELF through a whole stage: from its start (what stands
// above its surface belongs to its lake, not to it), on its own inflow, as ground that holds no
// standing water. Every cell begins the extended FSM with this path, and most keep it: only the cells a
// lake reaches are followed again. It depends on nothing but the cell, so the model computes it
// where the cell lives, on every rank at once, and hands the extended FSM the results (LakeOwnPaths); the
// extended FSM computes it itself when none are given. One function, so the two cannot differ.
template <class Ramp>
inline EvapPath lake_cell_own_path(const double stored0, const double inflow, const double tau, const double open,
                                   const double land, const double precip, const double porosity, Ramp&& ramp) {
  return evaporation_path(std::min(stored0, lake_cell_surface(porosity)), inflow, tau, open, land, precip, porosity, false, ramp);
}
struct LakeOwnPaths {   // per grid cell, as lake_cell_own_path returned them
  const std::vector<double>* stored_end = nullptr;
  const std::vector<double>* evaporated = nullptr;
  const std::vector<double>* at_surface = nullptr;
  const std::vector<double>* unmet      = nullptr;   // its unmet ET (EvapPath::unmet); not given: not-a-number in the answer
};

// A CELL'S PLAN THROUGH THE REST OF THE STAGE, from where it stands (2026-12-25, lifted out of the extended FSM's plan):
// from the moment base_t with stored water S, on its own inflow and what its lake gives it, unless its lake holds
// it at its surface (pin). At the start of the extended FSM, on its own, its path is its own path, which the model may
// have brought in (`own`). One definition: the extended FSM's plan of any cell at any moment, and the start of every
// cell (lake_cell_start).
struct LakeCellPlanned { double plan_S, plan_E, feed, arrives, plan_U; };   // plan_U: the plan's unmet ET (EvapPath::unmet)
template <class Ramp>
inline LakeCellPlanned lake_cell_plan_of(const ExtendedFsm& net, const std::size_t c, const double stored0, const double inflow,
                                         const LakeOwnPaths* own, const double tau, Ramp&& ramp, const double surf, const double S,
                                         const double give, const double base_t, const bool pin, const double t) {
  const double never = std::numeric_limits<double>::infinity();
  const double dur   = tau - base_t;
  if (dur <= 0.0) return {S, 0.0, 0.0, never, 0.0};
  if (pin) return {surf, net.land[c] * dur, 0.0, never, 0.0};   // held at its surface: nothing is turned off
  const bool     given = own && give == 0.0 && base_t == 0.0 && t == 0.0 && S == std::min(stored0, surf);
  const EvapPath p     = given ? EvapPath{(*own->stored_end)[c], (*own->evaporated)[c], (*own->at_surface)[c],
                                          own->unmet ? (*own->unmet)[c] : std::numeric_limits<double>::quiet_NaN()}
                               : evaporation_path(S, inflow + give, dur, net.open[c], net.land[c], net.precip[c], net.porosity[c], false, ramp);
  const LakeCellPlan  pl = lake_cell_plan(p, surf);
  const LakeCellSheds sh = lake_cell_sheds(p, surf, net.area[c], dur, base_t);
  return {pl.S, pl.E, sh.feed, sh.arrives, pl.U};
}
// What a cell that is neither under its lake nor held by it ends the stage with: where its plan takes it, and what
// it evaporated before its plan and on it. A cell no lake reaches has evaporated nothing before its plan, which is
// its own path: this is then its OWN ANSWER, the answer of every cell a call never makes.
// `unmet`: its unmet ET, as `evaporated` (U before its plan, plan_U on it).
struct LakeCellAnswer { double stored_end, evaporated, unmet; };
inline LakeCellAnswer lake_cell_dry_answer(const double plan_S, const double E, const double plan_E, const double U, const double plan_U) {
  return {plan_S, E + plan_E, U + plan_U};
}
// `direct` (optional; per grid cell, a depth per unit of the stage's time): water that falls on a
// cell and RUNS OFF without entering its ground (the model's runoff split). It reaches the cell's
// lake at once and at a constant rate, whether the cell is dry ground or under the lake, and it is
// not part of `inflow`.

// WHAT ONE UNIT SENDS ANOTHER over a sill: the rate from each moment it changed, and any lump
// handed over at an instant. Between the parts of a landscape (spill_far) these go through an
// exchange the caller supplies: after the extended FSM has finished every unit of one level it gives the
// exchange what its units sent to far leaves, and gets back what other parts sent to ITS leaves
// (to_leaf then a node of this network). The model's exchange is MPI; a unit case passes the
// records between two networks by hand.
struct LakeFlow { double t, amount; };                    // a rate from t on, or a lump at t

// THE HANDED-ON SERIES (2026-12-23; benchmark/minneopa/results.txt, sections 44 and 45). A full lake passes on
// what it is sent: what it sends is its own rate plus the rate it is sent, at every moment. Until this type
// each lake wrote that down again entry by entry, so a change made by one lake was taken as a moment of its
// own by every full lake below it (on the Minneopa watershed 38 to 40 times). Here the rate a unit sends is a
// SERIES OF PIECES in order of time, and a piece SHOWS entries that were written once:
//
//   the entries     a rate as it was written down: an amount from each moment it changed, nothing before the
//                   first (LakeEntries). They are written once and then only read; any number of pieces, in
//                   any number of series, may show the same ones.
//   a piece         the entries [lo, hi) of one LakeEntries with an `offset` added to each: from the moment of
//                   the first of them until the next piece begins. Entries of the unit's own are a piece with
//                   no offset on entries the series holds itself (note). A WINDOW is a piece on the entries a
//                   FEED's piece shows, with the lake's own rate added to that piece's offset (window): the
//                   lake writes nothing down, and a lake below it that does the same stands on the same
//                   entries, so a chain of such lakes is always one step deep.
//   the value       ONE DEFINITION, value_of: the offset plus the entry's amount, and nothing where that is
//                   below nothing (a lake sends its surplus or nothing). Every reader goes through it.
//
// EVERY CHANGE KEEPS ITS OWN MOMENT: a piece shows the very entries, and nothing is sampled, joined or thinned.
// What changes against writing the sum down at every lake is the order of the additions (the offsets of a
// chain are added to each other first), which is rounding.
//
// THE READERS, here beside it, and nowhere else:
//   (1) change by change   by the reader's place: settle(t) moves it to what holds at t, now(t) is what the
//                          series sends then, next(t) the moment it next changes; each_change goes over all
//                          of them (the exchange between ranks writes a series out with it).
//   (2) the integral       over a stretch of one piece, from a running sum kept with the entries.
//   (3) the least          over a stretch of one piece, from a tree of minima kept with the entries: exact,
//                          because the value rises with the entry's amount.
// A STRETCH (ahead) is the changes after the reader's place that lie in one piece and before a bound: what a
// full lake takes at once.
struct LakeEntries {
  std::vector<LakeFlow> at;
  double                least = std::numeric_limits<double>::infinity();   // the smallest amount in it
  void add(const double t, const double amount) { at.push_back({t, amount}); least = std::min(least, amount); }
  // The integral of the rate from the moment of entry `from` to the moment of entry `to` (from <= to).
  double integral(const std::size_t from, const std::size_t to) const {
    if (to - from <= scan_integral) {
      double s = 0.0;
      for (std::size_t i = from; i < to; i++) s += at[i].amount * (at[i + 1].t - at[i].t);
      return s;
    }
    if (sum_.size() != at.size()) {                          // made at the first question (the entries are complete when they are read)
      sum_.resize(at.size());
      double s = 0.0;
      for (std::size_t i = 0; i < at.size(); i++) { sum_[i] = s; if (i + 1 < at.size()) s += at[i].amount * (at[i + 1].t - at[i].t); }
    }
    return sum_[to] - sum_[from];
  }
  // The smallest amount among the entries [lo, hi).
  double least_in(std::size_t lo, std::size_t hi) const {
    double m = std::numeric_limits<double>::infinity();
    if (hi - lo <= scan_least) {
      for (std::size_t i = lo; i < hi; i++) m = std::min(m, at[i].amount);
      return m;
    }
    const std::size_t n = at.size();
    if (low_.size() != 2 * n) {
      low_.resize(2 * n);
      for (std::size_t i = 0; i < n; i++) low_[n + i] = at[i].amount;
      for (std::size_t i = n; i-- > 1;) low_[i] = std::min(low_[2 * i], low_[2 * i + 1]);
    }
    for (lo += n, hi += n; lo < hi; lo >>= 1, hi >>= 1) {
      if (lo & 1) m = std::min(m, low_[lo++]);
      if (hi & 1) m = std::min(m, low_[--hi]);
    }
    return m;
  }
  // UP TO HOW MANY ENTRIES THE ENTRIES THEMSELVES ARE GONE OVER, one number for each reader (until 2026-12-24
  // one number, 16, served both). BOTH ARE ESTIMATES FROM COUNTING OPERATIONS, NOT TIMINGS, and a proposal:
  //   the integral   going over is a chain of additions, each waiting for the one before (about 3 cycles an
  //                  entry); looked up, it is two reads of the running sum. Looking up wins from about 4.
  //   the least      going over is about 2 to 3 cycles an entry; looked up, the tree of minima is climbed
  //                  with two poorly predicted tests a level (about 100 cycles at 16 entries). Going over
  //                  wins to about 40.
  // The least is the same number either way. The integral is a sum of steps one way and a difference of two
  // running sums the other (which rounds as the running sums do, not as the stretch's own steps), so its
  // number says which stretches differ by rounding. Public for the unit case that counts both ways.
  static constexpr std::size_t scan_integral = 4, scan_least = 40;
  // For ExtendedFsmCheck, which takes a stretch twice: the entries after the first n are taken away again.
  void cut(const std::size_t n) {
    at.resize(n); sum_.clear(); low_.clear();
    least = std::numeric_limits<double>::infinity();
    for (const LakeFlow& f : at) least = std::min(least, f.amount);
  }

 private:
  mutable std::vector<double>  sum_, low_;                   // [i]: the integral up to entry i; a tree of minima of two
};
struct LakePiece {
  double             from = 0.0, offset = 0.0;
  const LakeEntries* on = nullptr;     // the entries it shows; the series keeps them (LakeSeries::keeps)
  std::size_t        lo = 0, hi = 0;
  std::uint32_t      kept = 0;         // which of the series' kept entries `on` is: 0 its own, else one it stands on
};
struct LakeSeriesPlace { std::size_t pi = 0, ei = 0; bool operator==(const LakeSeriesPlace& o) const { return pi == o.pi && ei == o.ei; } };
struct LakeSeriesMark { std::size_t pieces = 0, hi = 0, mine = 0; };
struct LakeSeriesStretch { std::size_t piece = 0, lo = 0, hi = 0; };
struct LakeSeries {
  using Place = LakeSeriesPlace;       // the reader's place: a piece, and an entry of those it shows
  using Mark = LakeSeriesMark;         // where a series ended when the mark was taken
  using Stretch = LakeSeriesStretch;   // the entries [lo, hi) of one piece
  // THE ONE DEFINITION OF WHAT A PIECE SENDS at an entry.
  static double value_of(const double offset, const double amount) { return std::max(0.0, offset + amount); }

  std::vector<LakePiece> pieces;
  LakeSeries() = default;
  LakeSeries(std::initializer_list<LakeFlow> plain) { for (const LakeFlow& f : plain) note(f.t, f.amount); }

  bool        empty() const { return pieces.empty(); }
  std::size_t changes() const { std::size_t n = 0; for (const LakePiece& p : pieces) n += p.hi - p.lo; return n; }
  std::size_t windows() const { std::size_t n = 0; for (const LakePiece& p : pieces) n += p.kept != 0 ? 1 : 0; return n; }

  // ---- writing ----
  // An entry of its own: from t on it sends value_of(offset, amount). (A series that has been copied or read
  // is not written to again by its copy: the entries of its own are shared with the copy, and each shows
  // only its own [lo, hi) of them.)
  void note(const double t, const double amount, const double offset = 0.0) {
    if (!mine_) mine_ = std::make_shared<LakeEntries>();
    const std::size_t n = mine_->at.size();
    mine_->add(t, amount);
    if (!pieces.empty() && pieces.back().on == mine_.get() && pieces.back().hi == n && pieces.back().offset == offset) pieces.back().hi = n + 1;
    else push({t, offset, mine_.get(), n, n + 1, 0});
  }
  // A window: from the first change of the stretch `s` of `feed` it sends what the entries that stretch shows
  // hold, with `offset` added (the feed's own offset there is not: whoever stands on a feed adds it in). The
  // entries are kept alive by this series too, once for all its pieces on them that follow each other.
  void window(const LakeSeries& feed, const LakeSeriesStretch& s, const double offset) {
    const LakePiece& shown = feed.pieces[s.piece];
    if (!pieces.empty() && pieces.back().on == shown.on && pieces.back().hi == s.lo && pieces.back().offset == offset) { pieces.back().hi = s.hi; return; }
    if (stands_on_.empty() || stands_on_.back().get() != shown.on) stands_on_.push_back(feed.keeps(shown));
    push({shown.on->at[s.lo].t, offset, shown.on, s.lo, s.hi, static_cast<std::uint32_t>(stands_on_.size())});
  }
  std::shared_ptr<const LakeEntries> keeps(const LakePiece& p) const { return p.kept == 0 ? std::shared_ptr<const LakeEntries>(mine_) : stands_on_[p.kept - 1]; }
  // Written out as entries of its own, change by change: what crosses to another part of the landscape.
  LakeSeries plain() const {
    LakeSeries out;
    each_change([&](const double t, const double amount) { out.note(t, amount); });
    return out;
  }

  // ---- (1) change by change ----
  Place place() const { return {pi_, ei_}; }
  void  place(const Place& p) { pi_ = p.pi; ei_ = p.ei; }
  void  rewind() { pi_ = 0; ei_ = pieces.empty() ? 0 : pieces[0].lo; }
  // The reader's place moves on to the piece and the entry that hold at t.
  void settle(const double t) {
    if (pieces.empty()) return;
    while (pi_ + 1 < pieces.size() && pieces[pi_ + 1].from <= t) { pi_++; ei_ = pieces[pi_].lo; }
    const LakePiece& p = pieces[pi_];
    while (ei_ + 1 < p.hi && p.on->at[ei_ + 1].t <= t) ei_++;
  }
  // At the reader's place: has it begun by t, what it sends at t, and the moment it next changes (or begins).
  bool   begun(const double t) const { return !pieces.empty() && pieces[pi_].from <= t; }
  double now(const double t) const { return begun(t) ? value_of(pieces[pi_].offset, pieces[pi_].on->at[ei_].amount) : 0.0; }
  double next(const double t) const {
    if (pieces.empty()) return std::numeric_limits<double>::infinity();
    if (pieces[pi_].from > t) return pieces[pi_].from;
    if (ei_ + 1 < pieces[pi_].hi) return pieces[pi_].on->at[ei_ + 1].t;
    return pi_ + 1 < pieces.size() ? pieces[pi_ + 1].from : std::numeric_limits<double>::infinity();
  }
  // Every change in order, fn(t, what it sends from t); `since`: only those written after that mark.
  Mark mark() const { return {pieces.size(), pieces.empty() ? 0 : pieces.back().hi, mine_ ? mine_->at.size() : 0}; }
  template <class Fn>
  void each_change(Fn&& fn, const Mark since = Mark{}) const {
    for (std::size_t q = since.pieces > 0 ? since.pieces - 1 : 0; q < pieces.size(); q++) {
      const LakePiece& p = pieces[q];
      for (std::size_t e = (q + 1 == since.pieces) ? since.hi : p.lo; e < p.hi; e++) fn(p.on->at[e].t, value_of(p.offset, p.on->at[e].amount));
    }
  }
  // For ExtendedFsmCheck: what was written after the mark is taken away again.
  void cut(const Mark& m) {
    pieces.resize(m.pieces);
    if (m.pieces > 0) pieces.back().hi = m.hi;
    if (mine_) mine_->cut(m.mine);
  }

  // ---- a stretch: the changes after the reader's place (as settled at t) in one piece and before `bound` ----
  bool ahead(const double t, const double bound, Stretch& s) const {
    if (pieces.empty()) return false;
    std::size_t p = pi_, lo = 0;
    if (pieces[p].from > t) lo = pieces[p].lo;               // it has not begun: its first entry is the first change
    else if (ei_ + 1 < pieces[p].hi) lo = ei_ + 1;
    else { if (++p == pieces.size()) return false; lo = pieces[p].lo; }
    const std::vector<LakeFlow>& at = pieces[p].on->at;
    if (!(at[lo].t < bound)) return false;
    std::size_t hi = pieces[p].hi;
    if (!(at[hi - 1].t < bound))                             // the bound falls in the piece: the first entry at or after it
      hi = static_cast<std::size_t>(std::lower_bound(at.begin() + static_cast<std::ptrdiff_t>(lo) + 1, at.begin() + static_cast<std::ptrdiff_t>(hi), bound,
                                                     [](const LakeFlow& f, const double b) { return f.t < b; }) - at.begin());
    s.piece = p; s.lo = lo; s.hi = hi;
    return true;
  }
  double                                    offset(const Stretch& s) const { return pieces[s.piece].offset; }
  const LakeEntries*                        on(const Stretch& s) const { return pieces[s.piece].on; }
  double time(const Stretch& s, const std::size_t entry) const { return pieces[s.piece].on->at[entry].t; }
  double value(const Stretch& s, const std::size_t entry) const { return value_of(pieces[s.piece].offset, pieces[s.piece].on->at[entry].amount); }
  // The smallest amount the entries of the stretch hold (before the offset): where offset + this is below
  // nothing, the piece sends nothing somewhere in the stretch.
  double low(const Stretch& s) const { return pieces[s.piece].on->least_in(s.lo, s.hi); }
  // (3) the least it sends at any change of the stretch
  double least(const Stretch& s) const { return value_of(pieces[s.piece].offset, low(s)); }
  // (2) the integral of what it sends from the first change of the stretch to its last
  double integral(const Stretch& s) const {
    const LakePiece&             p  = pieces[s.piece];
    const std::vector<LakeFlow>& at = p.on->at;
    if (!(p.offset + p.on->least < 0.0) || !(p.offset + low(s) < 0.0)) return p.offset * (at[s.hi - 1].t - at[s.lo].t) + p.on->integral(s.lo, s.hi - 1);
    double sum = 0.0;                                        // it sends nothing somewhere: entry by entry
    for (std::size_t e = s.lo; e + 1 < s.hi; e++) sum += value_of(p.offset, at[e].amount) * (at[e + 1].t - at[e].t);
    return sum;
  }
  // (2) over the whole series: what it sends from its first change to `end` (the end of the stage), as the
  // integral of each piece from its first change to its last, and the piece's last value held until the next
  // piece begins or the stage ends (as settle reads it). For the report of the water that crosses between
  // ranks (LakeLinkTally, src/extended_fsm_parts.hpp); the extended FSM does not call it.
  double integral_to(const double end) const {
    double sum = 0.0;
    for (std::size_t q = 0; q < pieces.size(); q++) {
      const Stretch s{q, pieces[q].lo, pieces[q].hi};
      if (s.hi <= s.lo) continue;
      const double until = q + 1 < pieces.size() ? pieces[q + 1].from : end;
      sum += integral(s) + value(s, s.hi - 1) * (until - time(s, s.hi - 1));
    }
    return sum;
  }
  // The first change of the stretch at which is(what it sends) holds; s.hi if at none.
  template <class Is>
  std::size_t first(const Stretch& s, Is&& is) const {
    std::size_t e = s.lo;
    while (e < s.hi && !is(value(s, e))) e++;
    return e;
  }
  // The reader's place is moved to the change `entry` of the stretch.
  void take(const Stretch& s, const std::size_t entry) { pi_ = s.piece; ei_ = entry; }

 private:
  void push(LakePiece p) {
    pieces.push_back(std::move(p));
    if (pieces.size() == 1) ei_ = pieces[0].lo;
  }
  std::shared_ptr<LakeEntries> mine_;                        // the entries of its own
  std::vector<std::shared_ptr<const LakeEntries>> stands_on_;   // the entries of others that its windows show, kept alive
  std::size_t                  pi_ = 0, ei_ = 0;             // the reader's place: a piece, and an entry of those it shows
};
struct LakeSent {
  LakeSeries rate; std::vector<LakeFlow> lump; std::size_t li = 0; double last = 0.0;
  // WHERE IT STANDS AMONG WHAT A LEAF IS SENT (extended_fsm_events, `into`): what a leaf is sent is read in the order
  // its records stand in, and sums in that order. The order is the one the extended FSM had when it exchanged level by
  // level (until 2026-12-25), whatever order the units are now run in: `order` is 2 x the level of the unit that wrote
  // it (0 for the first phase), or 2 x the sender's level + 1 for a record from another part, and records of one
  // order keep the order they came in, except that records this part's units write in the units' loop stand in
  // the order of the units in ExtendedFsm::units (`unit`, the unit that wrote it; -1 for the first phase and for
  // another part): the order of the extended FSM level by level, whatever order the units are now run in (it
  // takes the ready unit of highest priority, LakeNode::priority). `by`: the node that writes it, for a record of
  // this part (-1 otherwise).
  int order = 0, by = -1, unit = -1;
  // The water it hands over in a stage that ends at `end` (m^3): the rate's integral and every lump.
  double volume(const double end) const {
    double v = rate.integral_to(end);
    for (const LakeFlow& f : lump) v += f.amount;
    return v;
  }
};
// `from`: the node that sent it (the sender's own number going out, the landscape's coming in); `level`: that node's
// level (the rank crossings on the worst chain to it, ExtendedFsmParts::build).
struct LakeFar  { long to_leaf = -1; LakeSent sent; long from = -1; int level = -1; };
// THE EXCHANGE LEVEL BY LEVEL: called once for every level of the landscape, in order, with what the extended FSM's units
// of that level sent to other parts, it hands back what other parts sent to this one's leaves. The unit cases hand
// records between networks by hand with it, and the frozen extended FSM (extended_fsm_all_cells.hpp) speaks it; the
// extended FSM itself speaks LakePipe, below, and takes a LakeExchange through LakeLevelPipe.
using LakeExchange = std::function<std::vector<LakeFar>(int level, std::vector<LakeFar>& sent_far)>;

// THE OVERFLOW BETWEEN PARTS, UNIT BY UNIT (2026-12-25; benchmark/minneopa/results.txt, section 84: the time above
// 16 ranks went to a chain of units run in turn through 15 ranks, each rank waiting for a whole level of the
// others). The extended FSM hands a unit's records over the moment it has run on THAT UNIT (send), and runs on a
// unit as soon as what other parts send to its leaves has come (missing, take); it does not wait for a level.
// Where the overflow is DECIDED (the sending unit's run) and where it is USED (the receiving unit's run) are the
// same as before: only the waiting between them changed. What a unit takes is the same records, placed among what
// its leaves are sent in the same order (LakeSent::order), so the answer is the same to the last bit.
//   send     after the extended FSM has run on `unit` (its nodes), the records its nodes wrote for leaves of
//            other parts; every node of the unit that spills to another part is then done, whether it wrote one or
//            not
//   poll     take in what has come, without waiting
//   missing  how many of the records for leaves among `nodes` have not come
//   wait     until something more has come (called only while something is missing)
//   take     what was sent to leaves among `nodes` (to_leaf: this part's node), waiting for all of it; `level`:
//            the level of the unit they are for
//   finish   at the end of the call: whatever is still to go goes and whatever is still to come comes
//   arrived  the nodes of this part into which a record has come since it was last asked, one entry a record, put at
//            the end of `nodes` (2026-12-26). A pipe that says something is missing says this too: the extended FSM
//            asks what each unit lacks once a call, and then keeps the count as records arrive (its ready units)
// `in_level_order`: the pipe holds a LakeExchange (LakeLevelPipe), which hands records over a level at a time, so
// the extended FSM takes its units in the order of their levels. `levels`: the landscape's levels.
class LakePipe {
 public:
  virtual ~LakePipe() = default;
  virtual bool                 in_level_order() const { return false; }
  virtual int                  levels() const = 0;
  virtual void                 send(const std::vector<int>& unit, std::vector<LakeFar>& going) = 0;
  virtual void                 poll() {}
  virtual long                 missing(const std::vector<int>& nodes) { (void)nodes; return 0; }
  virtual void                 arrived(std::vector<int>& nodes) { (void)nodes; }
  virtual void                 wait() {}
  virtual std::vector<LakeFar> take(int level, const std::vector<int>& nodes) = 0;
  virtual void                 finish() = 0;
};

// A LakeExchange as a pipe: the records the extended FSM sends wait for their level's call, which is made when a unit
// of a higher level asks for what it is sent, or at the end; every level's call is made once, in order, as the
// extended FSM made them before the pipe. Records of one call go out in the order of their nodes, as they did.
class LakeLevelPipe : public LakePipe {
 public:
  LakeLevelPipe(const LakeExchange& ex, const int nlevels) : ex_(ex), levels_(nlevels) {}
  bool in_level_order() const override { return true; }
  int  levels() const override { return levels_; }
  void send(const std::vector<int>&, std::vector<LakeFar>& going) override {
    for (LakeFar& g : going) waiting_.push_back(std::move(g));
    going.clear();
  }
  std::vector<LakeFar> take(const int level, const std::vector<int>& nodes) override {
    calls_through(level - 1);
    std::vector<LakeFar> out, keep;
    for (LakeFar& a : came_) (std::find(nodes.begin(), nodes.end(), static_cast<int>(a.to_leaf)) != nodes.end() ? out : keep).push_back(std::move(a));
    came_ = std::move(keep);
    return out;
  }
  void finish() override { calls_through(levels_ - 1); came_.clear(); }

 private:
  void calls_through(const int upto) {
    for (; next_ <= upto; next_++) {
      std::vector<LakeFar> going, later;
      for (LakeFar& g : waiting_) (g.level <= next_ ? going : later).push_back(std::move(g));
      waiting_ = std::move(later);
      std::stable_sort(going.begin(), going.end(), [](const LakeFar& a, const LakeFar& b) { return a.from < b.from; });
      for (LakeFar& a : ex_(next_, going)) { a.level = next_; came_.push_back(std::move(a)); }
    }
  }
  const LakeExchange&  ex_;
  int                  levels_ = 0, next_ = 0;
  std::vector<LakeFar> waiting_, came_;
};

// THE STANDING LAKES, KEPT FROM ONE CALL TO THE NEXT (2026-12-22; Andy: "Is it worthwhile simply remembering
// where the water is and changing the lakes marginally as opposed to rebuilding them from scratch?").
// A call of the extended FSM starts from every leaf depression as a lake of its own and merges upward. Where the
// starting water stands above a sill, that merging does not depend on the inflows: it is the same at every evaluation of
// the residual in a stage, because the starting water is. On the settled Minneopa Creek watershed every
// one of a call's 1,722 merges was of that kind (benchmark/minneopa/results.txt, section 16). So the extended FSM
// first settles the standing water by itself (its first phase, which looks at no inflow), and what that
// phase leaves is kept here: the lakes, the cells it touched, and the lumps it handed on. The next call with
// the same network and the same starting water takes it up and does not rebuild. The caller owns the memo;
// without one, every call makes the phase again, and the answer is the same to the last bit.
//   THE CELLS UNDER THE STANDING WATER ARE KEPT BY A FLAG (the margin version, 2026-12-25). The phase leaves a cell it
// put under water in one state only: full to its surface, under water, brought up to the first instant and
// shedding nothing (lake_cell_made). So such a cell is kept as `standing`, one flag a cell, and is made in that
// state when a lake first acts on it in a call that takes the memo up; the cells the phase touched and left
// out of the water are kept as they were left. That every cell it put under water is in that one state is
// checked where the memo is made, and a cell that is not is counted (standing_unlike) and said.
//   THE STAGE MARK (the margin version, 2026-12-25). Whether the starting water is the one the memo was made for is
// decided by comparing it, cell by cell, at every call. A caller that knows when its starting water changes says
// so with `mark` (a number it changes whenever it does): the memo then fits by the mark, and the starting water
// is compared only by the identity check (extended_fsm_beside), which counts a mark that stood while the water
// changed (F1 of benchmark/minneopa/margin_walk_design.md). `mark` below 0: compared, as before. The model gives its
// solve's mark (AppCtx::solve_mark, moved at every SNESSolve; src/solve_mark.hpp) since 2026-12-26; until then it gave
// none, and the starting water was compared at every evaluation.
struct LakeStandingMemo {
  bool                valid = false;
  long                built = 0;             // the network's (ExtendedFsm::built)
  bool                together = false, far = false;
  std::vector<double> stored0;               // the starting water it was made for
  long                mark = -1, mark_made = -1;   // the caller's mark of its starting water now, and when the memo was made
  // every node's lake after the phase
  std::vector<char>        active;
  std::vector<std::size_t> mg;
  std::vector<int>         regime;
  std::vector<double>      W, giving, R_at, carry, to_ocean;
  // the cells the phase brought up to date and left out of the water, and how it left them
  std::vector<std::size_t> cells;
  std::vector<double>      S, base_t, feed, arrives, give;
  std::vector<char>        held, pin;
  // by grid cell: under the standing water (1) or not; how many are, and how many the phase left otherwise than the flag says
  std::vector<char>        standing;
  long                     standing_cells = 0, standing_unlike = 0;
  // the lumps it handed to other units and to other ranks
  std::vector<std::vector<LakeSent>> into;
  std::vector<int>                   sent_as;
  std::vector<LakeSent>              far_out;
  std::vector<char>                  far_used;
  long merges = 0;
  long taken = 0, made = 0;                  // calls that took it up, and calls that made it
};

// WHAT A LAKE'S DRY CELLS SHED TO IT, KEPT UP TO DATE (2026-12-23). A dry cell that stands at its surface
// sheds its surplus to its lake: `feed`, from the moment `arrives` (extended_fsm_stage, plan). The lake's rate
// holds the sum of that over its dry cells. Until this struct the sum was made again from the cells whenever
// one of them had changed: on the Minneopa watershed from a saturated start 11 million times in 230 calls,
// 400 to 500 cells each time and a sort of those still to arrive, after events that had changed ONE cell's
// shedding or none (benchmark/minneopa/results.txt, section 33). Here nothing is made again:
//
//   one definition   what a cell sheds NOW is its feed if it has arrived and nothing if not (shedding).
//                    Every write of a cell's feed or arrival goes through set(), and time passing an arrival
//                    through advance(); nothing else can change what a cell sheds.
//   the sums         the cells lie in the network's shedding order, in which every lake is one range
//                    (ExtendedFsm::shed_slot). Above them stands a tree of sums of two: a write changes the
//                    sums on the way up from its cell and no others, and the sum over any range, i.e. over
//                    any lake however it was merged, is read from a few of them (rate). Merging and splitting
//                    lakes moves nothing.
//   the waiting      cells that will arrive later in the stage wait by unit, earliest first, ONE ENTRY A CELL:
//                    a cell planned again moves its own entry to its new arrival, or takes it out if it no
//                    longer waits (2026-12-26). Until then it left its old entry behind, to be passed over when
//                    it came to the front: a lake giving to a flat ground of thousands of cells plans them all
//                    again at every arrival (on the Minneopa DEM watershed from 2 m below ground, 2.08 billion
//                    plans on one rank in the first year of the run; benchmark/minneopa/results.txt, section 94),
//                    and each plan of a cell still below its surface left an entry behind. Which of several
//                    cells that arrive at one moment comes first does not matter: each is put in the sums, whose
//                    values do not depend on the order (below), and its lake's rate is read again.
//
// WHY SUMS OF TWO AND NOT "TAKE THE OLD VALUE OFF, ADD THE NEW". A sum kept by subtracting holds the rounding
// of everything that was ever in it. The rules ask whether a lake's rate is above zero, below it, or the
// same as it was, with no margin; a lake whose cells shed nothing must read exactly nothing. Every sum here
// is made by additions of the present values alone, so it does not depend on what went before.
//
// The sums are made once a call (make), when the standing water has been settled: that phase asks for no
// rate. Before it, set() only writes the cell. EVERY CELL OF A LEAF IS SET BEFORE THE SUMS ARE MADE (lake_hand,
// from its start; the margin version, 2026-12-25), so begin() does not fill the cells' feeds and arrivals: a cell in
// no leaf is never read.
struct LakeShedding {
  static double shedding(const double feed, const double arrives, const double t) { return arrives <= t ? feed : 0.0; }

  void begin(const std::size_t ncell) {
    feed_.resize(ncell);
    arrives_.resize(ncell);
    made_ = false;
  }
  double feed(const std::size_t c) const { return feed_[c]; }
  double arrives(const std::size_t c) const { return arrives_[c]; }
  bool   made() const { return made_; }
  // what the cell sheds now, as the sums hold it
  double now(const std::size_t c) const { return sum_[n_ + (*slot_)[c]]; }

  // The sums and the waiting cells, from every cell as it stands at the moment t. unit_of(c): the unit that
  // is run with the cell's lake; `units` their number.
  template <class UnitOf>
  void make(const std::vector<std::size_t>& slot, const std::size_t slots, const std::size_t units, const double t, UnitOf&& unit_of) {
    slot_ = &slot; n_ = slots;
    sum_.resize(2 * n_);                                     // (not filled: every cell's entry is written below, and then every sum of two)
    waiting_.resize(units);
    for (auto& w : waiting_) w.clear();                      // (emptied, not made again: a kept LakeShedding keeps their room)
    place_.resize(slot.size());
    for (std::size_t c = 0; c < slot.size(); c++) {
      if (slot[c] == ExtendedFsm::no_slot) continue;
      sum_[n_ + slot[c]] = shedding(feed_[c], arrives_[c], t);
      place_[c] = none;
      if (waits(arrives_[c], t)) { auto& w = waiting_[unit_of(c)]; place_[c] = w.size(); w.push_back({arrives_[c], c}); }
    }
    for (std::size_t i = n_; i-- > 1;) sum_[i] = sum_[2 * i] + sum_[2 * i + 1];
    for (auto& w : waiting_)
      for (std::size_t i = w.size() / 2; i-- > 0;) down(w, i);
    made_ = true;
  }
  // The cell's feed and arrival are these from the moment t. True if what it sheds now changed.
  bool set(const std::size_t c, const std::size_t unit, const double feed, const double arrives, const double t) {
    feed_[c] = feed; arrives_[c] = arrives;
    if (!made_) return false;
    auto& w = waiting_[unit];
    if (waits(arrives, t)) {
      if (place_[c] == none) { place_[c] = w.size(); w.push_back({arrives, c}); up(w, place_[c]); }
      else { const std::size_t i = place_[c]; w[i].at = arrives; up(w, i); down(w, place_[c]); }
    } else if (place_[c] != none) {
      take_out(w, place_[c]);
    }
    const double v = shedding(feed, arrives, t);
    if (!held_) return put(c, v);
    const std::size_t i = n_ + (*slot_)[c];                  // held: the cell's place only (release, below)
    if (sum_[i] == v) return false;
    if (!held_mark_[i - n_]) { held_mark_[i - n_] = 1; held_places_.push_back(i); held_was_.push_back(sum_[i]); }
    sum_[i] = v;
    held_wrote_ = true;
    return false;
  }
  // A SHARING OUT WRITES ITS CELLS HELD, AND THE SUMS ARE MADE ONCE (2026-12-26). A lake that gives to the ground at its
  // level brings every cell of it to now (what it sheds: nothing) and plans it again (what it sheds on its new plan),
  // and it does so whenever its rate changes: on the Minneopa DEM watershed from 2 m below ground, 535 times a call
  // over a flat of 3,519 cells on average, the sums above each cell made at each of its two writes, and the lake's
  // rate read again at each (benchmark/minneopa/results.txt, section 94). Between hold() and release() a write puts
  // the cell's value in its place and nothing above it, and no sum may be read (rate and advance refuse). release()
  // then makes again, from the bottom up and each once, every sum of two above a cell whose value is not the one it had
  // at hold(): A CELL WRITTEN AND WRITTEN BACK TO THE SAME BITS MOVES NO SUM. The sums are then those that the same
  // writes made one at a time leave, to the last bit, because every sum of two is made from its two parts alone
  // (above), whatever was in it before. Returned: the cells whose value changed, and whether any of the writes
  // changed a value when it was made (then, made one at a time, it would have had the lake's rate read again).
  struct Released { long changed = 0; bool wrote = false; };
  void hold() {
    if (!made_) throw std::logic_error("LakeShedding::hold: the sums are not made");
    if (held_) throw std::logic_error("LakeShedding::hold: the writes are held already");
    held_mark_.resize(n_, 0);
    held_ = true; held_wrote_ = false;
  }
  Released release() {
    if (!held_) throw std::logic_error("LakeShedding::release: the writes are not held");
    Released out;
    out.wrote = held_wrote_;
    below_.clear();
    for (std::size_t q = 0; q < held_places_.size(); q++) {
      const std::size_t i = held_places_[q];
      held_mark_[i - n_] = 0;
      if (sum_[i] == held_was_[q]) continue;                 // written and written back
      out.changed++;
      if (i > 1) below_.push_back(i >> 1);
    }
    held_places_.clear(); held_was_.clear();
    // Each sum of two to make again, made once, the largest place first: both its parts (2i, 2i + 1) are final by
    // then. Two lists, each largest first: the sums just above the changed cells (below_), and those above a sum that
    // changed (above_, which stays in that order because it is filled in that order); the larger head is made next.
    std::sort(below_.begin(), below_.end(), std::greater<std::size_t>());
    above_.clear();
    std::size_t b = 0, a = 0, last = 0;
    while (b < below_.size() || a < above_.size()) {
      const std::size_t i = (a < above_.size() && (b >= below_.size() || above_[a] > below_[b])) ? above_[a++] : below_[b++];
      if (i == last) continue;                               // (already made)
      last = i;
      const double both = sum_[2 * i] + sum_[2 * i + 1];
      if (sum_[i] == both) continue;                         // unchanged: the sum above it needs nothing from it
      sum_[i] = both;
      if (i > 1 && (above_.empty() || above_.back() != (i >> 1))) above_.push_back(i >> 1);
    }
    held_ = false;
    return out;
  }
  bool held() const { return held_; }
  // Time has come to t: every cell of the unit that has arrived by now sheds. arrived(c) for each.
  template <class Arrived>
  void advance(const std::size_t unit, const double t, Arrived&& arrived) {
    if (held_) throw std::logic_error("LakeShedding::advance: the writes are held");
    auto& w = waiting_[unit];
    while (!w.empty() && w.front().at <= t) {
      const std::size_t c = w.front().cell;
      take_out(w, 0);
      put(c, shedding(feed_[c], arrives_[c], t));
      arrived(c);
    }
  }
  // When the unit's next cell arrives (infinity: none will).
  double next(const std::size_t unit) const {
    const auto& w = waiting_[unit];
    return w.empty() ? std::numeric_limits<double>::infinity() : w.front().at;
  }
  // The entries the unit's waiting cells hold: one a cell.
  std::size_t waiting(const std::size_t unit) const { return waiting_[unit].size(); }
  // For unit cases: not-a-number in every entry of the sums, which make() does not fill before it writes them, and
  // in every cell's feed and arrival, which begin() does not fill.
  void spoil() {
    for (std::vector<double>* v : {&sum_, &feed_, &arrives_}) std::fill(v->begin(), v->end(), std::numeric_limits<double>::quiet_NaN());
  }
  // For the identity check (extended_fsm_beside): the same, sized for `slots` cells in the order and `ncell` in all.
  void spoil(const std::size_t slots, const std::size_t ncell) {
    sum_.assign(2 * slots, std::numeric_limits<double>::quiet_NaN());
    feed_.assign(ncell, std::numeric_limits<double>::quiet_NaN()); arrives_.assign(ncell, std::numeric_limits<double>::quiet_NaN());
  }
  // What the cells in the places [lo, hi) of the order shed now, together.
  double rate(std::size_t lo, std::size_t hi) const {
    if (held_) throw std::logic_error("LakeShedding::rate: a sum read while the writes are held");
    double left = 0.0, right = 0.0;
    for (lo += n_, hi += n_; lo < hi; lo >>= 1, hi >>= 1) {
      if (lo & 1) left += sum_[lo++];
      if (hi & 1) right = sum_[--hi] + right;
    }
    return left + right;
  }

 private:
  static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  struct Waiting { double at; std::size_t cell; };
  static bool waits(const double arrives, const double t) { return arrives > t && arrives < std::numeric_limits<double>::infinity(); }
  // The unit's waiting cells as a heap, the earliest at the front, with each cell's place in it (place_).
  void swap_places(std::vector<Waiting>& w, const std::size_t a, const std::size_t b) {
    std::swap(w[a], w[b]); place_[w[a].cell] = a; place_[w[b].cell] = b;
  }
  void up(std::vector<Waiting>& w, std::size_t i) {
    while (i > 0) {
      const std::size_t p = (i - 1) / 2;
      if (!(w[i].at < w[p].at)) return;
      swap_places(w, i, p); i = p;
    }
  }
  void down(std::vector<Waiting>& w, std::size_t i) {
    for (;;) {
      const std::size_t l = 2 * i + 1, r = l + 1;
      std::size_t       m = i;
      if (l < w.size() && w[l].at < w[m].at) m = l;
      if (r < w.size() && w[r].at < w[m].at) m = r;
      if (m == i) return;
      swap_places(w, i, m); i = m;
    }
  }
  void take_out(std::vector<Waiting>& w, const std::size_t i) {
    place_[w[i].cell] = none;
    if (i + 1 != w.size()) { w[i] = w.back(); place_[w[i].cell] = i; }
    w.pop_back();
    if (i < w.size()) { up(w, i); down(w, i); }   // (moved up: what now stands at i was above it, and sits right)
  }
  bool put(const std::size_t c, const double v) {            // the cell's place, and the sums above it that change
    std::size_t i = n_ + (*slot_)[c];
    if (sum_[i] == v) return false;
    sum_[i] = v;
    for (i >>= 1; i >= 1; i >>= 1) {
      const double both = sum_[2 * i] + sum_[2 * i + 1];
      if (sum_[i] == both) break;
      sum_[i] = both;
    }
    return true;
  }
  std::vector<double>               feed_, arrives_;         // per grid cell
  const std::vector<std::size_t>*   slot_ = nullptr;         // the network's shedding order
  std::size_t                       n_ = 0;
  std::vector<double>               sum_;                    // [n_ + slot]: a cell; [i] = [2i] + [2i+1] below that
  std::vector<std::vector<Waiting>> waiting_;                // by unit: a heap, the earliest arrival first, one entry a waiting cell
  std::vector<std::size_t>          place_;                  // per grid cell: its place in its unit's heap, or none
  bool                              made_ = false;
  // the writes held (hold, release): the places written, each once, with what they held at hold(); the sums to make again
  bool                              held_ = false, held_wrote_ = false;
  std::vector<char>                 held_mark_;              // per place in the order
  std::vector<std::size_t>          held_places_, below_, above_;
  std::vector<double>               held_was_;
};

// WHAT THE RULES OF THE EXTENDED FSM HAVE STILL TO DO, KEPT AT THE EVENTS (2026-12-23). After an event the
// extended FSM applies its rules to the lakes of the unit in rounds until nothing changes (extended_fsm_stage, step (1)).
// This struct holds what decides how much of a round there is to do, and every write of it is here.
//
//   the regime       what a lake is doing: MOVING (its level rises or falls through a ground), STAYING (it
//                    rests on a ground), GIVING (it gives to a ground whose pores are not full), FULL (it
//                    stands at its sill and sends on its surplus). It is read anywhere, as a plain value, and
//                    written by set_regime alone: an assignment to it does not compile.
//   the spills       where each lake's overflow goes and what each full lake sends on (the extended FSM's set_targets
//                    and spills_now) were made again at every round of the rules: on the Minneopa watershed
//                    from a saturated start 11.5 million times in 230 calls, while after a rule had applied
//                    they came out different, for any lake, in at most 4 % of the rounds, and in the first
//                    round of a turn in at most 21 % (benchmark/minneopa/results.txt, section 35). They are
//                    ONE FUNCTION of: which nodes of the unit are lakes, which of those are full, the full
//                    lakes' dry rates, and what other units send in at this moment. So they STAND until an
//                    event changes one of those, and the event says so where it is applied:
//                      a node becomes a lake or stops being one   (the extended FSM's set_active)
//                      a lake becomes full or stops being full    (set_regime)
//                      a full lake's dry rate is read again and is another number  (the extended FSM's dry_rate_read)
//                      the clock reaches the moment at which what another unit sends next changes  (clock_to)
//                      a quiet moment writes another number into them  (the quiet moments work them out
//                      senders first, which is not always to the last bit what the passes of spills_now leave)
//                    When they no longer stand they are made again IN FULL. Lake by lake would not give the
//                    same bits: spills_now ends its passes on a test over the whole unit (no spill moved by
//                    more than 1e-12 of itself), and in 0.14 % of its calls on that run the last pass had
//                    still changed a spill by less, which the lake below was then not sent.
struct LakeRulesDue {
  enum Regime { MOVING, STAYING, GIVING, FULL };
  class Kept {
   public:
    operator Regime() const { return v_; }
   private:
    friend struct LakeRulesDue;
    Regime v_ = MOVING;
  };
  void set_regime(Kept& kept, const Regime v) {
    if ((kept.v_ == FULL) != (v == FULL)) spills_stand_ = false;
    kept.v_ = v;
  }
  void begin_unit() { spills_stand_ = false; }          // a unit's run begins: nothing of it has been made yet
  void spills_changed() { spills_stand_ = false; }      // an event changed what the spills are made from
  void spills_made() { spills_stand_ = true; }
  bool spills_stand() const { return spills_stand_; }

 private:
  bool spills_stand_ = false;
};

// ONE CELL AS THE EXTENDED FSM HOLDS IT (2026-12-25, the margin version; until then ten arrays with one entry a cell):
//   surf      its stored water when full to its surface (lake_cell_surface)
//   S         its stored water now, at most surf (what stands above it is its lake's), as of base_t
//   E         what it has evaporated since the start of the stage, up to base_t
//   U         its unmet ET since the start of the stage, up to base_t (EvapPath::unmet): made beside E at every
//             place E is added to, from the same piece; nothing on a piece at or above its surface
//   base_t    the moment it was last brought up to date
//   plan_S    where its plan takes it by the end of the stage, and plan_E what it evaporates on the way (plan_U: its
//             unmet ET on the way)
//   give      what its lake gives it (a rate per unit area), beside its own inflow
//   wet       under its lake's water; held: on the ground its lake's level stays on; pin: held at its surface
//             by what its lake makes up (as land)
struct LakeCellState {
  double surf, S, E, base_t, plan_S, plan_E, give, U, plan_U;
  char   wet, held, pin;
};
// WHAT A CELL OF THE GROUND AT A LAKE'S LEVEL LACKS (m per time): what it loses at the land rate beyond its
// inflow, at its surface or below it; nothing for a gaining cell. One definition, for what a lake counts as lacked
// and what it gives (partition, here and in the frozen extended FSM of src/extended_fsm_all_cells.hpp).
inline double lake_cell_lacks(const ExtendedFsm& net, const std::size_t c, const double inflow) {
  return inflow < net.land[c] ? net.land[c] - inflow : 0.0;
}
// THE EVEN SHEET: WHAT A LAKE GIVES A GROUND WITH ROOM (2026-12-26; Andy: "The lake needs a continuous even surface").
// When a lake's level reaches a ground whose pores are not all full, what it has for that ground beyond what the
// losing cells lack goes to the cells with room as ONE SHEET: the same depth of water on every cell with room. One
// definition, for water that comes as a rate and water that comes as a lump, here and in the frozen extended FSM:
//   room     a cell has room when its stored water is below its surface (has_room), and its room is the
//            difference
//   a rate   P (m^3 per time) is the same depth per time on every cell with room: P over their area (rate)
//   a lump   V (m^3) that cannot fill them all is the same depth d on every cell with room, where a cell whose room
//            is less than d fills to its surface and what it could not take spreads over the rest: d is such that
//            the sum of area x min(d, room) is V (lump). It is a water-filling: the cells are sorted by room once,
//            and those with the least room fill first. The rate is the lump's sheet for a lump so small that
//            no cell fills.
// Until 2026-12-26 a lump was divided by NEED (each cell given spare x its own room x area / all the room: every
// cell equally fractionally full) while a rate went by area: two rules for one situation. A lump's sheet is now the
// rate's.
//   The cells are added in the order the caller goes over the ground (add), and the sums are made in that order, so
// that the rate is (P over the area summed in that order), the number partition has always made.
class LakeEvenSheet {
 public:
  static bool has_room(const double S, const double surf) { return S < surf; }
  void   clear() { cells_.clear(); area_ = 0.0; }
  // a cell of the ground as it stands now: taken only if it has room
  void   add(const std::size_t c, const double area, const double S, const double surf) {
    if (!has_room(S, surf)) return;
    cells_.push_back({c, area, surf - S});
    area_ += area;
  }
  double room_area() const { return area_; }
  std::size_t rooms() const { return cells_.size(); }
  // a cell with room has reached its surface: it leaves the sheet (LakeSheetClock; the list is not kept after a lump)
  void   leave(const double area) { area_ -= area; }
  // A RATE: the depth per time every cell with room is given.
  double rate(const double P) const { return P / area_; }
  // A LUMP V (m^3): `give(c, full, d)` for every cell with room, in the order of their room, least first: `full`, it
  // fills to its surface; otherwise its stored water rises by d. Returns what was left over: nothing, unless V
  // fills every cell (then what is beyond their room), which the caller keeps.
  template <class Give>
  double lump(const double V, Give&& give) {
    std::stable_sort(cells_.begin(), cells_.end(), [](const Cell& a, const Cell& b) { return a.room < b.room; });
    double      left = V, open_area = area_, d = 0.0;
    std::size_t i = 0;
    for (; i < cells_.size(); i++) {
      d = left / open_area;
      if (d < cells_[i].room) break;                         // this cell and every one after it take d
      left -= cells_[i].area * cells_[i].room;
      open_area -= cells_[i].area;
    }
    for (std::size_t j = 0; j < cells_.size(); j++) give(cells_[j].c, j < i, d);
    return i < cells_.size() ? 0.0 : std::max(0.0, left);
  }

 private:
  struct Cell { std::size_t c; double area, room; };
  std::vector<Cell> cells_;
  double            area_ = 0.0;
};
// THE SHEET OVER THE WHOLE GROUND AT THE LAKE'S LEVEL, THE CELLS AT THEIR SURFACE INCLUDED (2026-12-28, branch
// flat-at-level). What the lake has for that ground, R (m^3 per time), is ONE even sheet s: every cell below its surface
// is given s, and a losing cell AT its surface is given s up to what it lacks there (lake_cell_lacks), which holds it
// at its surface (pin). s is the one depth per time at which the gifts add up to R,
//     s x (the area with room) + sum over the losing cells at their surface of A_c min(s, lack_c) = R,
// a water-filling, as the lump's (LakeEvenSheet::lump): the claims sorted by what they lack, the least first.
// Infinity where R covers every claim and no cell has room (the ground full and held: the lake's edge).
//   WHY (benchmark/bowl_spilling_diagnose; the report of 2026-12-27): until this rule a cell BELOW its surface was
// given exactly what it lacked at its own head (the rule of 2026-12-25) plus the sheet, so its path moved by the sheet
// alone whatever its head, and at rest (sheet 0) the ground's heads obeyed ONE equation, the sum of their lack
// equal to the lake's surplus: four starts settled up to 0.162 m apart. Now a cell below its surface takes the sheet
// and nothing that depends on its own head, so each cell rests where its own budget closes: inflow(h) + s = its
// evaporation, one equation in its own head. A cell at its surface that the sheet covers is held there as lake
// ground is (Andy, 2026-12-28, (a): "the flat's heads are held at the level ... the groundwater solve's own Darcy flow
// decides what it drains"); a lake with nothing for the ground lets it go and falls below it ((b)).
//   THE GIFT IS CONTINUOUS AT THE SURFACE: a covered cell at its surface takes what it lacks; one the sheet does not
// cover takes s there and just below it alike, and sinks on its own path. (Pro rata, the rule it replaces where the
// lake did not cover every claim, gave a cell phi x its lack at its surface and the sheet a hair below it.)
struct LakeSheetClaim { double area, lack; };
inline double lake_sheet_rate(const double R, const double room_area, std::vector<LakeSheetClaim>& claims) {
  std::stable_sort(claims.begin(), claims.end(), [](const LakeSheetClaim& a, const LakeSheetClaim& b) { return a.lack < b.lack; });
  double left = R, open = room_area;
  for (const LakeSheetClaim& q : claims) open += q.area;
  for (const LakeSheetClaim& q : claims) {
    const double s = left / open;
    if (s <= q.lack) return s;                               // this claim and every one after it take s
    left -= q.area * q.lack;
    open -= q.area;
  }
  return open > 0.0 ? left / open : std::numeric_limits<double>::infinity();
}

// THE SHARED FLAT CLOCK: THE EVEN SHEET CARRIED BY ONE NUMBER, NOT BY EVERY CELL (2026-12-26, branch even-sheet).
// A lake that gives to a ground with room shares its surplus out again whenever its rate changes, and its rate
// changes every time a cell of the ground reaches its surface. Until this type every cell of the ground was then
// brought to now on its old share and planned again on its new one: on the Minneopa DEM watershed from 2 m below
// ground, 590,814 sharings over flats of 3,519 cells on average, 2.08e9 cell plans in one unit in the first year
// (benchmark/minneopa/results.txt, section 94).
//   Under the even sheet every cell with room is given the same depth per time, s, and nothing else (since 2026-12-28,
// lake_sheet_rate; until then also what it lacked, which left its rest independent of its head). A cell's
// stored water, as x = V - its surface, then moves by its own inflow and by s alone. Below ground it evaporates by
// the July rule, wtm::land_rate(land, precip): the part M its precipitation meets at any depth, and the deficit D
// times the line ramp A = 1 - x/x_d (LineRamp; x_d the extinction depth as x). So, with T = span / D:
//     below the extinction depth   x' = (Q - M) + s          Q = its inflow: it evaporates M there
//     on the ramp                  x' = (Q - M - D) + s - x/T
// linear in s, with a coefficient that is the same for every cell of one land rate, one met part and one porosity.
// So the sheet reaches every cell through ONE NUMBER for each part of the path: D_s, the depth the sheet has given
// (D_s' = s), below the extinction depth, and beta, that depth as the ramp's evaporation answers it
// (beta' = s - beta/T), on the ramp. Each cell is its own path, which does not depend on the lake, plus that number:
//     x(t) = x0 + (Q - M) (t - t0) + D_s(t)               below (since the clock started at t0)
//     x(t) = beta(t) + bT + K e^{-(t - t0)/T},  b = Q - (M + D)   on the ramp
// with K fixed where the cell entered the ramp (the clock's start, or the moment it crossed the extinction depth).
// A change of the sheet changes D_s (the member D) and beta from then on and touches no cell. When each cell arrives is then a
// closed form (a straight line to the extinction depth and one logarithm), and the earliest is found by going over
// them (next): no cell is planned, and nothing is written but the arrival of the next.
//   EXACT, NOT APPROXIMATE: the same path as evaporation_path takes, written another way, so the same arrivals to
// rounding. Against today's plan-everything sharing (a copy of evaporation_path's LineRamp branch, line for line),
// 24 trials of 200 cells, losing and gaining, rooms to 0.5 and 3 m: the same cells arrived in the same order, the
// largest difference of an arrival 1.1e-15 of the stage (benchmark/minneopa/sheet_clock_proto.py). Losing cells all take Q = land, so they share one path and arrive in the order of
// their room; gaining cells differ by their own surplus b, and their order follows from the closed forms.
//   It runs while the lake covers what its losing cells lack and has room to give to; the stage's own extended FSM
// starts it at the end of a sharing out (partition) and stops it, bringing every cell it carries to now as its own
// state and plan, wherever anything else is to read those cells (a lump handed to the lake, the end of the unit's
// run) or the lake no longer covers what they lack. It needs the line ramp and one land rate, met part and porosity over the
// cells with room (one T); where they differ the sharing goes on the old way, and that is counted. Where
// precipitation meets the whole land rate (D = 0, nothing to taper) every cell below ground moves in a straight line at
// (Q - M) + s to its surface, as the path does, and the clock carries that too (ramped false): on the Minneopa DEM
// watershed the precipitation 0.891 m/yr exceeds the land rate 0.641 on every land cell.
// UNTIL 2026-12-26 (branch clock-july) THE CLOCK CARRIED ITS OWN RULE, the one of 2026-12-19: T = span / land and no
// evaporation below the extinction depth, L A. With precipitation that is not the path's (evaporation_path, the
// frozen extended FSM, every other piece of this one): on the flat of the unit case with precipitation 0.04 against
// a land rate 0.1, 3 of 3 clocked calls differed from the frozen extended FSM, and a cell below the extinction depth
// evaporated nothing where the rule takes 0.04 a unit of time. It now takes M and D from wtm::land_rate, the one
// definition, with the precipitation the network carries (ExtendedFsm::precip, wtm::split_rain's met).
struct LakeSheetClock {
  struct Cell {
    std::size_t c;
    double      area, Q, b;          // Q = its inflow (below its surface the lake gives it the sheet alone); b = Q - (M + D)
    double      x0;                  // its stored water less its surface when the clock started
    double      K;                   // on the ramp: x = beta + bT + K u (u below)
    char        ramp;                // on the ramp (1) or below the extinction depth (0)
  };
  int                      k = -1;   // the lake whose ground it carries; -1: off
  double                   t0 = 0.0, t = 0.0, s = 0.0, D = 0.0, beta = 0.0;   // started; brought to; the sheet since t; D and beta at t
  double                   u = 1.0;     // e^{-(t - t_u)/T}, from a moment t_u the clock chose (rebase)
  double                   T = 0.0, xd = 0.0, surf = 0.0;                      // the ground's one time constant (span / D), extinction depth (as x), surface
  LandRate                 lr{0.0, 0.0};                                       // the ground's one land rate below ground, M and D (wtm::land_rate)
  // WHERE NOTHING IS TAPERED (D <= 0: precipitation meets the whole land rate) there is no ramp, and below ground every cell
  // moves in a straight line at (Q - M) + s to its surface, as evaporation_path takes it (its branch for no deficit):
  // ramped false, T unused, no cell on the ramp.
  bool                     ramped = true;
  double                   lack = 0.0;                                         // what the ground's losing cells AT their surface (pinned) lack, m^3 per time
  double                   maxlack = 0.0;                                      // the most any of them lacks (m per time): the clock runs while s covers it
  double                   gas = 0.0;   // the ground's gaining cells at their surface: area x (inflow - land), summed
  LakeEvenSheet            room;        // the area of the cells with room (rate)
  std::vector<Cell>        cells;       // the cells with room
  std::vector<std::size_t> fronts, due; // places in `cells`: those whose arrival stands written; those that arrived

  // ON THE RAMP each cell is x = beta + bT + K u: its own exponential, e^{-(t - te)/T} from where it entered the ramp,
  // is K u with one u for every cell, so that bringing a cell to now is a multiplication and no cell needs an
  // exponential of its own. (u is made 1 again, and every K multiplied by it, when it falls below 1e-150: rebase.)
  // BELOW THE EXTINCTION DEPTH a cell has been there since the clock started: x = x0 + (Q - M) (t - t0) + D_s.
  double below(const Cell& e) const { return e.Q - lr.met; }   // x' below the extinction depth, but the sheet
  double x_now(const Cell& e) const { return e.ramp ? beta + e.b * T + e.K * u : e.x0 + below(e) * (t - t0) + D; }
  // what reached the cell since the clock started, beside its storage (m of water): its inflow and the sheet
  double water_in(const Cell& e) const { return e.Q * (t - t0) + D; }
  void start(const double now) {
    t0 = t = now; D = 0.0; beta = 0.0; u = 1.0;
    if (ramped) for (Cell& e : cells) e.K = e.x0 - e.b * T;
  }
  // the common numbers brought to `to` on the sheet s, and every cell that crossed the extinction depth on the way
  // moved to the ramp at the moment it crossed
  void advance(const double to) {
    const double dt = to - t;
    if (!(dt > 0.0)) return;
    if (!ramped) { D += s * dt; t = to; return; }            // (a straight line: the sheet's depth alone)
    if (dt > 300.0 * T) { advance(t + 300.0 * T); advance(to); return; }   // (so that no exponential underflows)
    const double sT = s * T;
    for (Cell& e : cells) {
      if (e.ramp) continue;
      const double x = x_now(e), up = below(e) + s;
      if (!(up > 0.0) || x + up * dt < xd) continue;
      const double tc = std::max(0.0, (xd - x) / up);        // from t
      const double uc = u * std::exp(-tc / T), bc = sT + (beta - sT) * std::exp(-tc / T);
      e.K = (xd - bc - e.b * T) / uc;
      e.ramp = 1;
    }
    D += s * dt;
    beta = sT + (beta - sT) * std::exp(-dt / T);
    u *= std::exp(-dt / T);
    t = to;
    if (u < 1e-150) {                                        // rebase
      for (Cell& e : cells) if (e.ramp) e.K *= u;
      u = 1.0;
    }
  }
  // ITS CLOSED FORMS HOLD while no cell on the ramp could sink to the extinction depth, below which its own path goes on
  // in a straight line that they do not follow. At the extinction depth a cell on the ramp moves at b + s + D = Q + s - M,
  // so it stays on the ramp while Q + s >= M. (Until 2026-12-28 every cell the clock carried had Q at or above the land
  // rate, which is at or above M, and this always held; a losing cell below its surface now has its own inflow.)
  bool holds() const {
    if (!ramped) return true;
    for (const Cell& e : cells) if (e.ramp && e.Q + s < lr.met) return false;
    return true;
  }
  // THE NEXT ARRIVAL on the sheet s from now: the cells that reach their surface first (`fronts`, places in `cells`)
  // and when, or infinity when none does before `until`. On the ramp a cell arrives after T log(1 + r), r = -x / ((s + b) T),
  // so the earliest is the least r and one logarithm is taken; below the extinction depth after a straight line to
  // it and then the same.
  double next(const double until) {
    const double never = std::numeric_limits<double>::infinity();
    fronts.clear();
    double      best_r = never;
    for (std::size_t at = 0; at < cells.size(); at++) {      // the ramp: the least r
      const Cell& e = cells[at];
      if (!e.ramp) continue;
      const double kk = (s + e.b) * T;
      if (!(kk > 0.0)) continue;
      const double r = std::max(0.0, -x_now(e) / kk);
      if (r < best_r) { best_r = r; fronts.assign(1, at); }
      else if (r == best_r) fronts.push_back(at);
    }
    double best = best_r < never ? t + T * std::log1p(best_r) : never;
    for (std::size_t at = 0; at < cells.size(); at++) {      // below: each in full
      const Cell& e = cells[at];
      if (e.ramp) continue;
      const double up = below(e) + s;
      if (!(up > 0.0)) continue;
      double when;
      if (!ramped) when = t + std::max(0.0, -x_now(e)) / up;  // a straight line to its surface
      else {
        const double kk = (s + e.b) * T;
        if (!(kk > 0.0)) continue;
        when = t + std::max(0.0, (xd - x_now(e)) / up) + T * std::log1p(-xd / kk);
      }
      if (when < best) { best = when; fronts.assign(1, at); }
      else if (when == best) fronts.push_back(at);
    }
    if (!(best < until)) { fronts.clear(); return never; }
    return best;
  }
};
// A CELL AT THE START OF A CALL, ON ITS OWN: what stands above its surface is its lake's, it has evaporated
// nothing, and its plan is its own path. One definition: the extended FSM makes a cell with it (make_cell), its pass on
// the way in takes what each cell sheds and each cell's own answer from it, and the identity check holds the
// frozen extended FSM's cells against it. `planned`: the plan, and what the cell sheds on it.
template <class Ramp>
inline LakeCellState lake_cell_start(const ExtendedFsm& net, const std::size_t c, const double stored0, const double inflow,
                                     const LakeOwnPaths* own, const double tau, Ramp&& ramp, const double surf, LakeCellPlanned& planned) {
  const double S0 = std::min(stored0, surf);
  planned = lake_cell_plan_of(net, c, stored0, inflow, own, tau, ramp, surf, S0, 0.0, 0.0, false, 0.0);
  return LakeCellState{surf, S0, 0.0, 0.0, planned.plan_S, planned.plan_E, 0.0, 0.0, planned.plan_U, 0, 0, 0};
}
// A CELL AS A CALL MAKES IT: its start, or, under the standing water a call took up from the call before
// (LakeStandingMemo::standing), as the first phase of that call left it: full to its surface, under water, and
// shedding nothing. One definition, for the extended FSM (make_cell, and what each cell sheds on the way in), for the
// memo, which keeps such a cell by its flag alone (and checks that it may), and for the identity check.
template <class Ramp>
inline LakeCellState lake_cell_made(const ExtendedFsm& net, const std::size_t c, const double stored0, const double inflow,
                                    const LakeOwnPaths* own, const double tau, Ramp&& ramp, const double surf, const bool standing,
                                    LakeCellPlanned& planned) {
  LakeCellState cs = lake_cell_start(net, c, stored0, inflow, own, tau, ramp, surf, planned);
  if (standing) { cs.S = cs.surf; cs.wet = 1; planned.feed = 0.0; planned.arrives = std::numeric_limits<double>::infinity(); }
  return cs;
}
// Two numbers the same to the last bit (not-a-number included).
inline bool lake_same_bits(const double a, const double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
inline bool lake_same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
// Two states of a cell the same to the last bit.
inline bool lake_same_state(const LakeCellState& a, const LakeCellState& b) {
  return lake_same_bits(a.surf, b.surf) && lake_same_bits(a.S, b.S) && lake_same_bits(a.E, b.E) && lake_same_bits(a.base_t, b.base_t) &&
         lake_same_bits(a.plan_S, b.plan_S) && lake_same_bits(a.plan_E, b.plan_E) && lake_same_bits(a.give, b.give) &&
         lake_same_bits(a.U, b.U) && lake_same_bits(a.plan_U, b.plan_U) && a.wet == b.wet &&
         a.held == b.held && a.pin == b.pin;
}
// THE CELLS A CALL HAS MADE (2026-12-25, the margin version). A cell's state is made in ONE place, open(), the
// first time the call asks for the cell, and the cell is then listed (opened): a lake that never comes near a
// cell never makes it. Whether a cell is made in this call is a stamp, the call's number, so nothing is
// cleared between calls. There is no other way to a cell's state: the states are private, and an access that
// does not go through open() does not compile (as LakeRulesDue::Kept holds a lake's regime).
class LakeCells {
 public:
  // A call on a network of `ncell` cells begins: no cell is made yet.
  void begin(const std::size_t ncell) {
    if (st_.size() != ncell) { st_.resize(ncell); stamp_.resize(ncell, 0); }
    if (++call_ == 0) { std::fill(stamp_.begin(), stamp_.end(), 0u); call_ = 1; }   // (the count went round)
    opened_.clear();
  }
  // The cell's state; made by make(state) the first time this call asks for it.
  template <class Make>
  LakeCellState& open(const std::size_t c, Make&& make) {
    if (stamp_[c] != call_) { stamp_[c] = call_; opened_.push_back(c); make(st_[c]); }
    return st_[c];
  }
  // The cell's state if this call has made it, and nothing otherwise (to read, never to make; the second, for the
  // end's finish, lake_end_finish, which adds to a made cell's evaporation).
  const LakeCellState* made(const std::size_t c) const { return stamp_[c] == call_ ? &st_[c] : nullptr; }
  LakeCellState*       made(const std::size_t c) { return stamp_[c] == call_ ? &st_[c] : nullptr; }
  // The cells this call has made, in the order it made them.
  const std::vector<std::size_t>& opened() const { return opened_; }
  // For unit cases and the identity check: not-a-number in every state, and 2 in each flag, sized for `ncell`.
  void spoil(const std::size_t ncell) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    st_.resize(ncell); stamp_.resize(ncell, 0);
    for (LakeCellState& s : st_) s = LakeCellState{nan, nan, nan, nan, nan, nan, nan, nan, nan, 2, 2, 2};
  }
  void spoil() { spoil(st_.size()); }

 private:
  std::vector<LakeCellState> st_;
  std::vector<std::uint32_t> stamp_;
  std::vector<std::size_t>   opened_;
  std::uint32_t              call_ = 0;
};

// WHAT A CELL UNDER A LAKE EVAPORATES, A UNIT OF AREA AND OF TIME: as open water, or as land on ground at the lake's
// sill (the one ground the level never rises above: no water stands on it). One definition, for the extended FSM's
// rates and for what its cells under water are given (came_out, and the end's finish, lake_end_finish).
inline double lake_over_rate(const ExtendedFsm& net, const int k, const std::size_t c) {
  return net.z[c] >= net.nodes[k].sill - net.tie ? net.land[c] : net.open[c];
}

// WHAT THE END OF A CALL LEAVES TO ITS FINISH (2026-12-26). The end of a call answers for every cell a lake reached:
// its stored water, its lake, what it evaporated and what it shed. The residual reads only the first two. What a cell
// under water evaporated is the lake's time over its ground times its rate, added to the cell at the end (came_out),
// one cell at a time: on the DEM watershed at one rank about 30 of the residual's 439 s (benchmark/minneopa, job
// 11227006), at every evaluation, while what it gives is read only after a solve (the stage's evaporation and
// shedding, and the books). So the end keeps what those adds are made from, and the FINISH makes them, once, when
// the answer is read (lake_end_finish): for each lake that stands at the end, in the end's order, the time each of
// its grounds under water has been under (`time_under`, from `under0`) and the share of what it sent to the ocean
// that each of its cells under water sheds (`share`), and the lakes with nothing under water that sent to the
// ocean (`sent_off_dry`, on their first cell). The finish adds to the same cells' states (LakeCells, kept until the
// next call begins) in the same order, so the answer is the one the end made before, to the last bit.
// `on`: the call's end has not been finished.
struct LakeEndPending {
  struct Lake { int k; std::size_t mg, wet_end, under0; double share; };
  bool                                        on = false;
  std::vector<Lake>                           lakes;
  std::vector<double>                         time_under;
  std::vector<std::pair<std::size_t, double>> sent_off_dry;
  void begin() { on = true; lakes.clear(); time_under.clear(); sent_off_dry.clear(); }
};
// THE FINISH: what the cells a call made evaporated and shed, into `evaporated` and `shed` (one entry a cell of the
// network): its cells under water from the kept times (each cell lies in the grounds of exactly one lake that stands),
// and the cells it made that are not under water from their states. Every other cell's answer is its own (lake_hand).
// It finishes once: then `on` is false and a second call does nothing (and says so: false).
// `unmet` (optional): the cells' unmet ET beside `evaporated`; a cell under water turns nothing off while it is under.
inline bool lake_end_finish(const ExtendedFsm& net, LakeCells& cells, LakeEndPending& end, std::vector<double>& evaporated, std::vector<double>& shed,
                            std::vector<double>* unmet = nullptr) {
  if (!end.on) return false;
  for (const LakeEndPending::Lake& L : end.lakes) {
    const LakeNode& nd = net.nodes[static_cast<std::size_t>(L.k)];
    const auto&     cl = nd.cells;
    for (std::size_t g = 0; g < L.mg; g++) {
      const double time_under = end.time_under[L.under0 + g];
      if (time_under > 0.0)
        for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) cells.made(cl[q])->E += lake_over_rate(net, L.k, cl[q]) * time_under;
    }
    for (std::size_t q = 0; q < L.wet_end; q++) {
      evaporated[cl[q]] = cells.made(cl[q])->E; shed[cl[q]] = L.share;
      if (unmet) (*unmet)[cl[q]] = cells.made(cl[q])->U;
    }
  }
  for (const std::size_t c : cells.opened()) {
    const LakeCellState& cs = *cells.made(c);
    if (cs.wet) continue;                                    // (its lake's, above)
    const LakeCellAnswer a = cs.held ? LakeCellAnswer{cs.S, cs.E, cs.U} : lake_cell_dry_answer(cs.plan_S, cs.E, cs.plan_E, cs.U, cs.plan_U);
    double shed_c = 0.0;
    for (const auto& s : end.sent_off_dry) if (s.first == c) shed_c += s.second;   // (a lake's first cell is not under water when nothing of it is: cells have area)
    evaporated[c] = a.evaporated; shed[c] = shed_c;
    if (unmet) (*unmet)[c] = a.unmet;
  }
  end.on = false;
  return true;
}

// THE EXTENDED FSM'S ARRAYS, KEPT FROM ONE CALL TO THE NEXT (2026-12-23). A call works on its cells (LakeCells) and two
// arrays with one entry a cell in LakeShedding, on three with one entry a GROUND of every node (a cell is a
// ground of every node above its leaf: 4.9 grounds for each cell on the Minneopa watershed), and returns four a
// cell. Until this struct every call made them all and gave them up at its end: on that watershed from a
// saturated start 2.6 of the extended FSM's 18.7 seconds, and a call is made at every evaluation of the residual
// (benchmark/minneopa/results.txt, section 36). The caller now keeps them here and hands the same
// ExtendedFsmSpace to every call; without one a call makes its own, as before.
//   KEEPING THEM GAINS NOTHING BY ITSELF: the time is in FILLING them, 27 MB a call on the busiest of four
// ranks, not in making them (section 36). So what is kept is not filled where the extended FSM writes an entry before
// it reads it:
//   cells                       a cell's state is made when the call first asks for it (LakeCells::open)
//   ground_in                   a leaf's grounds are written in that pass; a node above is set to nothing when
//                               its sums are first made from its children's (ground_inflow)
//   under_water                 a node's running sum begins at nothing when it is first made (pooled)
//   under_since                 written when a ground goes under (went_under), and for the grounds a kept
//                               standing lake already covers when that lake is taken up
//   LakeShedding's sums         every cell's entry and every sum of two is written when they are made (make)
// The others are filled as before: a call reads them where it has not written (what LakeShedding holds, and
// the result's four). spoil() is for unit cases: it puts not-a-number in every entry of the arrays that are
// not filled, so that a call that read one before writing it would show it.
//   The result's arrays leave with the result. A caller that is done with a result hands them back
// (take_back) and the next call uses them again; a caller that keeps the result loses nothing.
struct ExtendedFsmSpace {
  LakeCells           cells;
  LakeShedding        shed;
  std::vector<double> ground_in, under_water, under_since;        // per ground of every node
  std::vector<double> stored_end, evaporated, shed_out;           // the result's, between two calls
  std::vector<double> unmet;                                      // (and its unmet ET)
  std::vector<int>    lake;
  // THE END'S FINISH, LEFT TO THE CALLER (2026-12-26; LakeEndPending). With `defer_end` set, a call answers for its
  // cells' stored water and lakes, and leaves what the cells a lake reached evaporated and shed to the finish, which
  // the caller makes when it reads them (extended_fsm_finish), on the arrays it handed back (take_back). Without it a
  // call finishes at its end, as always. `end`: what the last call left to its finish.
  bool                defer_end = false;
  LakeEndPending      end;
  void take_back(ExtendedFsmResult& r) {
    stored_end = std::move(r.stored_end); evaporated = std::move(r.evaporated); shed_out = std::move(r.shed); lake = std::move(r.lake);
    unmet = std::move(r.unmet);
  }
  void spoil() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::vector<double>* v : {&ground_in, &under_water, &under_since}) std::fill(v->begin(), v->end(), nan);
    cells.spoil();
    shed.spoil();
  }
  // For the identity check (extended_fsm_beside): EVERY array, those the extended FSM fills too, sized for `net` and
  // spoiled (not-a-number, and 2 in a flag), so that a call that read an entry it had not made would show it.
  void spoil_for(const ExtendedFsm& net) {
    const double      nan = std::numeric_limits<double>::quiet_NaN();
    const std::size_t n   = net.z.size();
    std::size_t       grounds = 0;
    for (const LakeNode& nd : net.nodes) grounds += nd.ground_start.empty() ? 0 : nd.ground_start.size() - 1;
    cells.spoil(n);
    for (std::vector<double>* v : {&stored_end, &evaporated, &shed_out, &unmet}) v->assign(n, nan);
    lake.assign(n, -7);
    ground_in.assign(grounds, nan); under_since.assign(grounds, nan); under_water.assign(grounds + net.nodes.size(), nan);
    shed.spoil(net.shed_slots, n);
  }
};

// WHAT THE EXTENDED FSM KEEPS, HELD AGAINST WHAT IT IS KEPT FROM (for unit cases; it changes no answer). Handed to
// extended_fsm_stage:
//   the dry rates    every time a lake's rate is asked for, what its dry cells shed is also summed from the
//                    cells themselves, as it was before LakeShedding: over the lake's cells above the grounds
//                    under water, those that have arrived. And every time the extended FSM asks when the next cell of
//                    the unit arrives, that is also found from the cells. `worst`: the largest difference of
//                    the two rates, as a share of the sum of the feeds in it (the two are sums of the same
//                    numbers in another order, so rounding is all that may separate them; where nothing sheds
//                    both must be exactly nothing, and a difference there reads as infinity). `nexts_differ`:
//                    how often the two next arrivals were not the same moment (they must be, to the last bit).
//   the active list  before and after every round of the rules, and before and after the events of a turn,
//                    the list of the unit's active lakes is also made from the unit's nodes. `lists_differ`:
//                    how often the kept list was not that one, lake for lake in the unit's order, or a node
//                    that is no lake did not hold what the sweeps wrote to such a node (it sends nothing, to
//                    no one, has no partner, is sent nothing).
//   the spills       at every round of the rules in which the unit's spills still stand (LakeRulesDue), they
//                    are also made again, as they were at every round before. `spills_held`: how often;
//                    `spills_differ`: how often what stood was not, to the last bit, what making them again
//                    gives (where each active lake sends, its partner, what it is sent with and without its
//                    partner's part, what it sends, and a full lake's rate).
//   the plain moments  every quiet moment that is taken the short way (plain_moments: one full lake, a rate
//                    sent in changes, nothing else) is taken alone, put back, and taken the full way from the
//                    same state. `plain_held`: how often; `plain_differ`: how often the two did not leave, to
//                    the last bit, the same clock, the same lake (its time under water, what it sent to the
//                    ocean, what it is sent, its rate, what it sends on), the same place in every rate sent
//                    in, the same last entry of what the unit sends, the same verdict on whether the rules
//                    must take the moment, and the same word on whether the spills still stand.
//                    This is done with `moments` set, and the extended FSM then takes NO windows: it is the
//                    extended FSM moment by moment, the reference for the one with windows.
//   the windows      without `moments`, every plain stretch is taken moment by moment (plain_moments), put
//                    back, and taken as the extended FSM takes it, with windows (held_stretch in extended_fsm_stage
//                    says what must be the same to the last bit and what may differ by rounding).
//                    `windows_held`: the stretches held; `windows_taken`: those of them in which a window
//                    was taken (counted when a ExtendedFsmTiming is handed in too); `windows_differ`: those in
//                    which something that must be the same was not; `window_changes`: the changes of what
//                    the unit sends that were compared; `window_worst`, `window_worst_of_value`: the largest
//                    difference by rounding, as a share of the size of what was added and of the number.
//   the order of the units  with other parts (LakePipe), at every turn at which a unit is taken, the unit the ready
//                    units' heap gives is held against the one the scan of every unit whose senders have run gives
//                    (the order until 2026-12-26). `units_held`: the turns; `units_differ`: those at which the two were
//                    not the same unit. `unit_order`: the units in the order they were run, call after call.
struct ExtendedFsmCheck {
  long   units_held = 0, units_differ = 0;
  std::vector<long> unit_order;
  long   rates = 0, nexts = 0, nexts_differ = 0;
  double worst = 0.0;
  long   lists = 0, lists_differ = 0;
  long   spills_held = 0, spills_differ = 0;
  long   plain_held = 0, plain_differ = 0;
  bool   moments = false;
  long   windows_held = 0, windows_taken = 0, windows_differ = 0, window_changes = 0;
  double window_worst = 0.0, window_worst_of_value = 0.0;
};

// AN INSTRUMENT, NOT A BEHAVIOR (2026-12-24, branch split-lake): with WTM_TRACE_SPLIT set in the environment,
// every call prints each node's water through the stage (SPLITTRACE node), and every split what the merged
// lake had and what each part is given (SPLITTRACE split, SPLITTRACE part). It changes no number.
inline bool lake_split_trace_on() {
  static const bool on = std::getenv("WTM_TRACE_SPLIT") != nullptr;
  return on;
}

// AN INSTRUMENT, NOT A BEHAVIOR (2026-12-24, branch ledger-step4): with WTM_TRACE_EFSM_LEDGER set, every call prints its
// own ledger (EFSMLEDGER: what its cells held and took in, less what they hold, evaporated and sent to the ocean, m^3; it
// closes only where nothing crosses to another rank, so on one rank), and every cell held at its surface that is brought
// to now after a time held (EFSMHELD: what that adds to the books beyond what the cell and its lake had). It changes no number.
inline bool lake_ledger_trace_on() {
  static const bool on = std::getenv("WTM_TRACE_EFSM_LEDGER") != nullptr;
  return on;
}

// AN INSTRUMENT, NOT A BEHAVIOR (2026-12-27, branch svspill-diagnose): with WTM_TRACE_GIVE=<path> set, every call
// OVERWRITES <path> (so the file holds the last call's state) with each active lake's give to the ground at its level
// (GIVELAKE: regime, level, R as partition counts it, what that ground's losing cells lack, its room, the even
// sheet s = (R - lack) / room) and each cell of that ground (GIVECELL: inflow, lack, give, stored water against its
// surface, land rate, and the stage's start and end water). Read only, at the end of the stage; on one rank (each rank
// would write the same path). It changes no number. With WTM_TRACE_GIVE_APPEND also set, every call is APPENDED, so
// that a stage can be followed through a run: the last call before tau changes is a solve's last evaluation.
inline const char* lake_give_trace_path() {
  static const char* p = std::getenv("WTM_TRACE_GIVE");
  return p;
}

// HOW THE EXTENDED FSM RUNS A UNIT (2026-12-26, branch efsm-clocks; the clocks themselves from the branch lake-clocks,
// 2026-12-25; Andy: "Agree. Try it." on benchmark/minneopa/results.txt, section 91, and the chain-floor measurements):
//   clocks   EACH LAKE KEEPS ITS OWN CLOCK. A lake is brought to the unit's moment only when it is read or its rate is
//            about to change, each lake's next event waits in a queue, and an event touches only the lakes it
//            concerns: the lake itself, the lakes its spill reaches, its neighbor. extended_fsm_events says where each
//            quantity is decided and where it is used.
//   turns    every lake moved together to the earliest event anywhere, and the rules gone over for every lake of the
//            unit at every turn: the extended FSM until 2026-12-26, kept as it was, to the last bit.
// A UNIT OF `from` NODES OR MORE runs with clocks, a smaller one by turns. The cost of a turn grows with the lakes of
// the unit and the clocks' own bookkeeping does not pay in a small one: measured on the Minneopa DEM watershed (Agate
// job 11228470, one rank), clocks ran its largest unit (483 nodes) at 0.447 of its time by turns, units of 17 to 57
// nodes at 0.99 to 1.17, and all units together 3 % slower; of the single thresholds, 58 was best there and on the
// Minneopa HUC-10 (job 11207246). `from` is dev.lake_clocks_from (src/parameters.hpp): 58 by default, A PROPOSAL; a
// number above every unit's size runs every unit by turns. Only the turns are the frozen extended FSM to the last bit:
// with clocks a lake's water is summed over the moments that lake is brought to, so the identity check holds a unit
// with clocks, and every unit of its part that it sends to, to a tolerance (ExtendedFsmBeside::close).
struct ExtendedFsmClocks {
  long from = 58;
  bool for_unit(const std::size_t nodes) const { return static_cast<long>(nodes) >= from; }
};
inline ExtendedFsmClocks& extended_fsm_clocks() {
  static ExtendedFsmClocks clocks;
  return clocks;
}

}  // namespace wtm

// The extended FSM before its margin version, frozen: the reference the identity check holds every call against.
#include "extended_fsm_all_cells.hpp"

namespace wtm {

// THE EXTENDED FSM IN THREE PARTS (the margin version, 2026-12-25): what every cell hands it (lake_hand), the
// extended FSM itself, which makes a cell only when a lake reaches it and answers for those cells alone
// (extended_fsm_events, LakeAnswer), and the answers of all cells, each its own answer but where the extended FSM
// answered for it (extended_fsm_margin).
// The model calls the three through extended_fsm_stage, below; in the model's next stage it calls the first and
// the last itself, where its cells are.

// WHERE EACH NODE'S GROUNDS LIE in the arrays with one entry a ground of every node (ExtendedFsmSpace::ground_in,
// under_water, under_since): node k's from first[k] to first[k + 1], the last entry their number. One definition,
// for lake_hand and the extended FSM.
inline void lake_first_ground(const ExtendedFsm& net, std::vector<std::size_t>& first) {
  const std::size_t nn = net.nodes.size();
  first.assign(nn + 1, 0);
  for (std::size_t k = 0; k < nn; k++) {
    const std::size_t ng = net.nodes[k].ground_start.size();
    first[k + 1] = first[k] + (ng == 0 ? 0 : ng - 1);
  }
}
// WHAT EVERY CELL HANDS THE EXTENDED FSM, made by lake_hand, the one maker of these sums: what it needs of every cell
// from its start on, and nothing a lake has to reach.
//   memo_fits       whether the call takes up the standing lakes kept (LakeStandingMemo): decided here, once
//   W0, direct      by node, at a leaf: its cells' standing water at the start (area x what stands above the
//                   surface; summed only where the extended FSM makes its first phase), and their direct runoff
//   first_ground    lake_first_ground
//   by ground       at a leaf, the sum of area x inflow over each ground (into ExtendedFsmSpace::ground_in)
//   by cell         what it sheds and from when (into ExtendedFsmSpace::shed, before its sums are made), and its own
//                   answer (lake_cell_dry_answer on its start: the answer of every cell the call does not make)
// Each sum is made in the order the extended FSM made it on its way in, cell by cell along each leaf's grounds, so the
// sums are the same to the last bit.
struct LakeHanded {
  bool                     memo_fits = false;
  std::vector<double>      W0, direct;
  std::vector<std::size_t> first_ground;
};
template <class Ramp>
inline void lake_hand(const ExtendedFsm& net, const std::vector<double>& stored0, const std::vector<double>& inflow, const double tau, Ramp&& ramp,
                      const LakeOwnPaths* own, const std::vector<double>* direct, const bool together, const bool far, LakeStandingMemo* memo,
                      ExtendedFsmTiming* timing, ExtendedFsmSpace& sp, LakeHanded& handed, std::vector<double>& own_end, std::vector<double>& own_evap,
                      std::vector<double>& own_unmet) {
  const auto        t0    = std::chrono::steady_clock::now();
  const std::size_t ncell = net.z.size();
  const std::size_t nn    = net.nodes.size();
  handed.memo_fits = memo && memo->valid && memo->built == net.built && memo->together == together && memo->far == far &&
                     (memo->mark >= 0 ? memo->mark == memo->mark_made : memo->stored0 == stored0);
  lake_first_ground(net, handed.first_ground);
  handed.W0.assign(nn, 0.0); handed.direct.assign(nn, 0.0);
  sp.shed.begin(ncell);
  sp.ground_in.resize(handed.first_ground[nn]);
  if (timing && timing->reached.size() != ncell) timing->reached.assign(ncell, 0);
  double por_last = std::numeric_limits<double>::quiet_NaN(), surf_last = 0.0;   // most cells share a porosity with the one before
  for (std::size_t k = 0; k < nn; k++) {
    const LakeNode& nd = net.nodes[k];
    if (nd.lchild >= 0 || nd.rchild >= 0 || nd.cells.empty()) continue;
    const std::size_t G = nd.ground_start.size() - 1;
    for (std::size_t g = 0; g < G; g++) {
      double in_g = 0.0;
      for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
        const std::size_t c = nd.cells[q];
        if (!(net.porosity[c] == por_last)) { por_last = net.porosity[c]; surf_last = lake_cell_surface(por_last); }
        if (!handed.memo_fits) handed.W0[k] += net.area[c] * std::max(0.0, stored0[c] - surf_last);   // (taken up, the lakes' water is the memo's)
        const bool standing = handed.memo_fits && memo->standing[c] != 0;
        if (timing && (stored0[c] > surf_last || standing)) timing->reached[c] = 1;                   // its standing water goes to its lake
        LakeCellPlanned planned;
        (void)lake_cell_made(net, c, stored0[c], inflow[c], own, tau, ramp, surf_last, standing, planned);
        sp.shed.set(c, together ? 0 : static_cast<std::size_t>(net.unit_of[net.leaf_of[c]]), planned.feed, planned.arrives, 0.0);
        const LakeCellAnswer mine = lake_cell_dry_answer(planned.plan_S, 0.0, planned.plan_E, 0.0, planned.plan_U);
        own_end[c] = mine.stored_end; own_evap[c] = mine.evaporated; own_unmet[c] = mine.unmet;
        in_g += net.area[c] * inflow[c];
        if (direct) handed.direct[k] += net.area[c] * (*direct)[c];
      }
      sp.ground_in[handed.first_ground[k] + g] = in_g;
    }
  }
  if (timing) timing->part[ExtendedFsmTiming::START] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
// WHAT A CALL HANDS BACK: the lakes, the counts, and the answer of every cell the call made (which a lake reached):
// its stored water at the end and the name of the lake it is under (-1: none); what it evaporated and shed is left
// to the end's finish (LakeEndPending). Every other cell keeps its own answer (lake_hand). `trace`: each node as the call left it, with WTM_TRACE_SPLIT only.
struct LakeCellAnswerAt { std::size_t cell; double stored_end; int lake; };   // (what it evaporated and shed: LakeEndPending)
struct LakeAnswer {
  std::vector<LakeCellAnswerAt> cells;
  std::vector<Lake>             lakes;
  long                          events = 0, merges = 0, splits = 0, spills = 0, stays = 0;
  bool                          ran_out = false;
  double                        dropped = 0.0;
  long                          outside_prefix = 0;
  long                          sheet_steps = 0;   // (ExtendedFsmResult::sheet_steps)
  long                          sheet_declined = 0;   // (ExtendedFsmResult::sheet_declined)
  struct NodeTrace { int k, active; double W; std::size_t mg; };
  std::vector<NodeTrace>        trace;
  std::vector<char>             near;   // (ExtendedFsmResult::near)
};

// The identity check (extended_fsm_beside, below): whether it is on, and a turn of the units' order held against
// the scan (`differ`: the two units were not the same).
inline bool extended_fsm_beside_on();
inline void extended_fsm_beside_units(bool differ);

// THE EXTENDED FSM ITSELF, on what lake_hand handed it (in `space`, and `handed`). Called through extended_fsm_margin.
template <class Ramp>
inline LakeAnswer extended_fsm_events(const ExtendedFsm& net, const std::vector<double>& stored0,
                                      const std::vector<double>& inflow, const double tau, Ramp&& ramp,
                                      const LakeOwnPaths* own, const std::vector<double>* direct, const bool together,
                                      LakePipe* pipe,
                                      LakeStandingMemo* memo, ExtendedFsmTiming* timing,
                                      ExtendedFsmCheck* check, ExtendedFsmSpace& sp, const LakeHanded& handed) {
  auto       lap_last = std::chrono::steady_clock::now();
  const auto lap = [&](const int part) {                   // the time since the last reading belongs to `part`
    if (!timing) return;
    const auto now = std::chrono::steady_clock::now();
    timing->part[part] += std::chrono::duration<double>(now - lap_last).count();
    lap_last = now;
  };
  const double      tie   = net.tie;
  const std::size_t ncell = net.z.size();
  const int         nn    = static_cast<int>(net.nodes.size());
  const double      NaN   = std::numeric_limits<double>::quiet_NaN();
  // THE ARRAYS ARE THE CALLER'S (ExtendedFsmSpace), or the call's own (extended_fsm_margin), as lake_hand left them.
  // What an earlier call left in them is not read: each is either filled here, as it was when the call made it,
  // or written before it is read.
  LakeCells& cells = sp.cells;                             // no cell is made yet (LakeCells, below)
  cells.begin(ncell);
  sp.end.begin();                                          // nothing is left to the finish of an earlier call (LakeEndPending)
  LakeAnswer res;
  // A CELL A LAKE REACHES (ExtendedFsmTiming::reached): noted wherever the extended FSM makes a cell's state differ from
  // its plain own path. Nothing without `timing`, and it changes no answer with it.
  if (timing && timing->reached.size() != ncell) timing->reached.assign(ncell, 0);
  if (timing && timing->margin_call.size() != ncell) timing->margin_call.assign(ncell, 0);
  if (timing) timing->calls++;
  bool       margin_on = false;   // true while the units are run
  const auto reach = [&](const std::size_t c) {
    if (!timing) return;
    timing->reached[c] = 1;
    if (margin_on && timing->margin_call[c] != timing->calls) { timing->margin_call[c] = timing->calls; timing->margin_cells++; }
  };
  if (nn == 0) {
    // A part with no lakes still makes every call of the exchange: the other parts are waiting
    // for it. (Returning at once here left 8 and 16-rank runs on Corsica waiting for ever: a rank
    // that held no unit never joined the collective calls.)
    if (pipe && !together) pipe->finish();
    return res;
  }

  // ---- per cell ----
  // A cell's feed is what a dry cell sheds to its lake once it stands at the surface, and its arrival is
  // WHEN that is: a cell whose table is still rising sheds nothing until then. (Spread over the
  // whole stage from its start, a pit's own later surplus "raised the lake to the pit's ground"
  // at once, found the ground not full, and went round without end: 34 of 932 calls on Corsica.)
  // Both are held by `shed` (LakeShedding), which keeps every lake's sum of them: they are written
  // through shed_set alone, below; every cell's, from its start, was written by lake_hand.
  const double        never = std::numeric_limits<double>::infinity();
  LakeShedding& shed = sp.shed;
  // THE CELLS (LakeCells, LakeCellState). Held: on a ground the level stays on (neither wet nor planned). What
  // the lake gives a cell of the ground at its level is a rate per unit area, beside the cell's own inflow,
  // and `pin`: the cell stands at its surface with exactly what it lacks made up, so it stays there,
  // evaporating as land (stated, not integrated: no rounding can move it).
  //   THE ONE PLACE A CELL'S STATE IS MADE (make_cell, through open), the first time the call asks for the cell:
  // its start, on its own (lake_cell_start), whenever that is, or under the standing water this call takes up
  // (lake_cell_made). A cell no lake reaches is never made; its answer is its own answer (lake_hand).
  // (The call's cells began with the call: cells.begin, above.)
  //   Whether this call takes up the standing lakes kept from the call before (LakeStandingMemo) was decided once,
  // by lake_hand: by the caller's mark of its starting water where it gives one, by the starting water itself
  // where not.
  const bool memo_fits = handed.memo_fits;
  const auto standing_at = [&](const std::size_t c) { return memo_fits && memo->standing[c] != 0; };
  const auto make_cell = [&](const std::size_t c, LakeCellState& cs) {
    LakeCellPlanned planned;
    cs = lake_cell_made(net, c, stored0[c], inflow[c], own, tau, ramp, lake_cell_surface(net.porosity[c]), standing_at(c), planned);
  };
  const auto open = [&](const std::size_t c) -> LakeCellState& {
    return cells.open(c, [&](LakeCellState& cs) { make_cell(c, cs); });
  };
  const auto own_path = [&](const std::size_t c, const double from, const double q, const double dur) {
    return evaporation_path(from, q, dur, net.open[c], net.land[c], net.precip[c], net.porosity[c], false, ramp);
  };
  double t = 0.0;

  // ---- per node ----
  // GIVING: the lake has risen to ground that is not all full to its surface. THAT GROUND IS NOT
  // LAKE (Andy, 2026-12-20: "lakes require surface water, and so are the portion of the depression
  // with surface water"; cells at the lake's level are treated "individually as long as it is
  // groundwater, and as a group once they join the lake"). Each of its cells keeps its own budget;
  // the lake only GIVES it water (partition, below) and no cell is drawn down for another.
  using Regime = LakeRulesDue::Regime;
  constexpr Regime MOVING = LakeRulesDue::MOVING, STAYING = LakeRulesDue::STAYING, GIVING = LakeRulesDue::GIVING, FULL = LakeRulesDue::FULL;
  struct Run {
    bool                     active = false;
    const std::size_t*       g0 = nullptr;   // group starts in the node's cell list: the network's own (LakeNode::ground_start), not a copy
    std::size_t              ng = 0;         // how many entries g0 has: one more than the node has grounds, or none
    std::size_t              gs = 0;   // groups whose ground lies at or below the sill
    std::size_t              mg = 0;   // groups under water
    double                   W = 0.0;  // standing water (m^3)
    LakeRulesDue::Kept       regime;         // MOVING at first; written through set_regime, below
    double                   giving = 0.0;    // GIVING: what the lake hands the cells of ground mg (m^3 per time)
    double                   R_at = 0.0;      // GIVING: the lake's rate when that was last shared out
    double                   in = 0.0;        // inflow from other lakes' spills (m^3 per time)
    double                   carry = 0.0;     // a lump over the sill still to hand on (m^3)
    double                   to_ocean = 0.0;  // m^3 sent to the ocean during the stage
    double                   floor = -std::numeric_limits<double>::infinity();   // a merged lake splits here
  };
  std::vector<Run> run(nn);
  LakeRulesDue     rules;
  // EACH LAKE ITS OWN CLOCK, in a unit run with clocks (ExtendedFsmClocks; 2026-12-25, branch lake-clocks; for big units
  // only since 2026-12-26). WHERE EACH QUANTITY IS DECIDED AND WHERE IT IS USED:
  //   a lake's rate     pooled(k): its grounds under water (by mg), what its dry cells shed (dry_rate), its direct
  //                     runoff, and what it is sent (in). DECIDED by its own state (its events and its rules: mg,
  //                     regime, giving), by its dry cells (dry_rate_read), and by what other units and the full lakes
  //                     of its unit send it (lake_sent, below). USED by the lake's own advance (bring), by its next
  //                     event (its key in the queue), by its rules, and, for a full lake, by what it sends on (spill),
  //                     which is the rate of the lake below it.
  //   a lake's water    W, its time under water (clock), what it sent to the ocean, and the evaporation of the cells
  //                     of the ground it rests on: DECIDED by its rate over the time since its own clock tk[k]
  //                     (advance_lake, through bring), USED wherever the lake is read.
  // THE MARK: every change of an input of a lake's rate is made only after the lake is brought to now at the rate it
  // had (bring); the lake is then touched: its rules are looked at again, what it sends on is worked out again (and
  // if that changed, the lake below it is touched), and its next event is put in the queue again. So a rate is held
  // exactly over [tk, t], and no lake is moved by a rate it did not have. Nothing is sampled: each change keeps its own
  // moment. In a unit run by turns, and outside the units' loop, `clocks` is false and none of this acts: every lake
  // is moved at every turn, as before.
  bool                     clocks = false;        // the unit now run has per-lake clocks (false outside the units' loop)
  std::vector<double>      tk(nn, 0.0);           // by node: the moment its lake was last brought to
  std::vector<long>        touched_at(nn, -1);    // by node: the moment (serial) it was last touched at
  std::vector<int>         touched_now;           // the lakes touched at this moment
  long                     serial = 0;            // the moment the unit is settled at, counted
  std::vector<char>        dirty(nn, 0), queued(nn, 0);
  std::vector<int>         dirty_at, work;        // dirty: a min-heap of places in the unit; work: lakes whose sending is to be worked out
  std::vector<int>         topo_full;             // lakes that became or stopped being full since the spills were last put in order
  bool                     topo_all = false;      // a node became or stopped being a lake: the spills of the unit are made again
  std::function<void(int)> bring_fn, touch_fn;    // (made below, where everything they use is)
  std::vector<int>         merge_recheck;         // the parts of a lake that split at recheck_at: a merge was blocked then (would_merge)
  double                   recheck_at = 0.0;
  std::vector<long>        key_ver(nn, 0);        // by node: which of its keys in the queue of events is its own (the others are old)
  std::vector<std::vector<int>> senders_of(nn), feeds_of(nn);   // by lake: the full lakes of the unit that spill into it (in the unit's
                                                                //   order) and the feeds of other units that reach it (in the receivers' order)
  std::vector<char>        is_sender(nn, 0);      // by node: listed among senders_of[dest]
  std::vector<int>         rb_waiting(nn, 0);     // (rebuild's count of the senders a lake waits for)
  bool                     ring_cut = false;      // set_targets sent a ring of full lakes to the ocean: any change of the full lakes is made again in full
  long                     running = -1;          // the unit now run, or -1 outside the units' loop
  const auto set_regime = [&](const int k, const Regime v) {   // THE ONE PLACE A LAKE'S REGIME IS WRITTEN
    if (clocks) {
      touch_fn(k);                                           // (its water so far, at the regime it had)
      if ((run[k].regime == FULL) != (v == FULL) && running >= 0) topo_full.push_back(k);
    }
    rules.set_regime(run[k].regime, v);
  };
  for (int k = 0; k < nn; k++)
    if (!net.nodes[k].cells.empty() && net.nodes[k].ground_start.empty())
      throw std::logic_error("extended_fsm_stage: ExtendedFsm::finish() has not been called on this network");
  for (int k = 0; k < nn; k++) {   // the grounds are the network's (ExtendedFsm::finish)
    run[k].g0 = net.nodes[k].ground_start.data(); run[k].ng = net.nodes[k].ground_start.size();
    run[k].gs = net.nodes[k].grounds_to_sill; run[k].floor = net.nodes[k].split_level;
  }
  // WHAT IS KEPT FOR EACH GROUND OF EACH NODE LIES IN ONE ROW, node after node (first_ground), as
  // FillSpillMerge keeps what it knows of each depression in one array. (Each node had three small
  // arrays of its own, made and thrown away at every call: 14,000 allocations a call on
  // benchmark/red_lakes.)
  const std::vector<std::size_t>& first_ground   = handed.first_ground;   // (lake_first_ground)
  const std::size_t               grounds_in_all = first_ground[nn];
  const auto zg = [&](const int k, const std::size_t g) { return net.z[net.nodes[k].cells[run[k].g0[g]]]; };
  // THE RATE OF GROUND THE LAKE HAS REACHED. Ground below the sill is under standing water and
  // evaporates as open water. Ground AT the sill is the one ground the level can never rise
  // above: the lake holds it full to its surface and runs over it, but no water stands on it, and
  // by the model's rule (open water where water stands, land elsewhere) it evaporates as land.
  // (With the open-water rate there, 50 sill cells on Corsica added 3.4e+08 m^3 in 100 years,
  // 2 % of all evaporation: benchmark/marginal_lake_evaporation/path_in_solve/results_corsica_sill.txt.)
  const auto over_rate = [&](const int k, const std::size_t c) { return lake_over_rate(net, k, c); };
  const auto standing = [&](const std::size_t c, const double h) {
    return h > net.z[c] ? h - net.z[c] : 0.0;               // the plain rule: the depth standing on the cell
  };
  // The standing water over the first mg grounds at a level h at or above them all, and the level
  // at which those grounds hold a volume W (LakeNode::up_area, up_area_z).
  const auto volume_at = [&](const int k, const double h, const std::size_t mg) {
    return h * net.nodes[k].up_area[mg] - net.nodes[k].up_area_z[mg];
  };
  const auto level_at = [&](const int k, const double W, const std::size_t mg) {
    return (W + net.nodes[k].up_area_z[mg]) / net.nodes[k].up_area[mg];
  };
  const auto top_of = [&](const int k, const std::size_t mg) { return mg < run[k].gs ? zg(k, mg) : net.nodes[k].sill; };
  std::vector<double> cap_cache(nn, -1.0);   // a node's volume at its sill does not change during the call
  const auto cap_of = [&](const int k) {
    if (cap_cache[k] < 0.0) cap_cache[k] = volume_at(k, net.nodes[k].sill, run[k].gs);
    return cap_cache[k];
  };
  const auto group  = [&](const int k, const std::size_t g, auto&& fn) {
    const auto& cl = net.nodes[k].cells;
    for (std::size_t c = run[k].g0[g]; c < run[k].g0[g + 1]; c++) fn(cl[c]);
  };
  // The active lake that holds this leaf, or -1. THE ANSWER IS KEPT (FillSpillMerge's jump table):
  // it changes only when lakes merge or split (`shape`), and it is asked for at every turn for
  // every leaf that is sent water.
  long              shape = 1;
  std::vector<long> over_shape(nn, 0);
  std::vector<int>  over_kept(nn, -1);
  const auto active_over = [&](const int leaf_asked) {
    if (leaf_asked >= 0 && over_shape[leaf_asked] == shape) return over_kept[leaf_asked];
    int leaf = leaf_asked;
    while (leaf >= 0 && !run[leaf].active) leaf = net.nodes[leaf].parent;
    if (leaf_asked >= 0) { over_shape[leaf_asked] = shape; over_kept[leaf_asked] = leaf; }
    return leaf;
  };
  // THE ONE PLACE A CELL'S SHEDDING IS WRITTEN. The sums take the change at once (LakeShedding::set), and
  // the rate of the lake that holds the cell is read from them again: a lake's rate is right at every
  // moment, and nothing is marked to be made again later.
  std::vector<double> dry_rate(nn, 0.0);   // by node: what its dry cells shed now (kept for the lakes)
  const auto dry_rate_read = [&](const int k) {
    if (clocks) touch_fn(k);                                 // (brought at the rate it had; then looked at again)
    const double was = dry_rate[k];
    dry_rate[k] = shed.rate(net.nodes[k].shed_lo, net.nodes[k].shed_hi);
    if (run[k].regime == FULL && dry_rate[k] != was) rules.spills_changed();   // what a full lake sends on is made from it
    if (timing) timing->rate_reads++;
  };
  int        held_by = -1;   // while a sharing out holds the writes (shed_hold): its lake
  const auto shed_set = [&](const std::size_t c, const double feed, const double arrives) {
    const std::size_t unit = together ? 0 : static_cast<std::size_t>(net.unit_of[net.leaf_of[c]]);
    if (held_by >= 0 && active_over(net.leaf_of[c]) != held_by)
      throw std::logic_error("extended_fsm_stage: a cell of another lake written while a sharing out holds the writes");
    if (!shed.set(c, unit, feed, arrives, t)) return;        // (held: always false; shed_release counts and reads)
    if (timing) { timing->shed_writes++; if (running >= 0) timing->unit_shed_writes[running]++; }
    const int k = active_over(net.leaf_of[c]);
    if (k >= 0) dry_rate_read(k);
  };
  // THE WRITES OF ONE SHARING OUT, HELD (LakeShedding::hold): every cell they write is of the lake k, which gives to its
  // ground and is not full (so reading its rate again moves no spill), and nothing between hold and release reads a
  // sum. At release the sums are made once, the cells whose shedding changed are counted, and the lake's rate is read
  // again if any write changed a value: what the same writes made one at a time leave, to the last bit.
  const auto shed_hold = [&](const int k) {
    if (run[k].regime == FULL) throw std::logic_error("extended_fsm_stage: a full lake's writes held");
    shed.hold(); held_by = k;
  };
  const auto shed_release = [&](const int k) {
    const LakeShedding::Released rel = shed.release();
    held_by = -1;
    if (timing) { timing->shed_writes += rel.changed; if (running >= 0) timing->unit_shed_writes[running] += rel.changed; }
    if (rel.wrote) dry_rate_read(k);
  };
  const auto plan = [&](const std::size_t c) {
    LakeCellState&        cs = open(c);
    const LakeCellPlanned pl = lake_cell_plan_of(net, c, stored0[c], inflow[c], own, tau, ramp, cs.surf, cs.S, cs.give, cs.base_t, cs.pin != 0, t);
    cs.plan_S = pl.plan_S;
    cs.plan_E = pl.plan_E;
    cs.plan_U = pl.plan_U;
    shed_set(c, pl.feed, pl.arrives);
  };
  // THE LAKE'S RATE: its cells under water take their inflow less open-water evaporation, its dry
  // cells that stand at their surface shed to it, and other lakes spill into it. (The ground the
  // level stays on is in neither part.) Every cell's inflow is fixed for the call, so the rate is
  // CONSTANT BETWEEN EVENTS, and it is kept in the hierarchy's own terms, not summed again over the
  // lake's cells whenever something happens (2.7 million cell visits a call on the largest unit of
  // benchmark/red_lakes):
  //   under water   the cells under water are the lake's first mg GROUNDS, in order, so their part
  //                 is one entry of a running sum over the node's grounds (under_water), made
  //                 once a call for each node that holds a lake;
  //   dry           what the dry cells shed is one number a lake (dry_rate), brought up to date at
  //                 the event that changes it: a cell's shedding written (shed_set), a cell arriving
  //                 at its surface (take_arrivals), lakes merging or splitting. A cell under water or
  //                 on the ground the level stays on sheds nothing, so the sum over ALL the lake's
  //                 cells is the sum over its dry ones.
  // The cells' inflows, summed by ground, are made from the cells only at the LEAVES; a node above
  // takes its children's sums, ground into ground (LakeNode::ground_in_parent). So a lake that
  // forms by merging brings its table with it, and no cell is visited for it.
  std::vector<double>& ground_in = sp.ground_in;           // by node (first_ground): each ground's sum of area times inflow
  ground_in.resize(grounds_in_all);                        // (not filled: ExtendedFsmSpace)
  std::vector<char>   ground_in_made(nn, 0);
  const std::function<const double*(int)> ground_inflow = [&](const int k) -> const double* {
    const LakeNode& nd = net.nodes[k];
    const std::size_t G = first_ground[k + 1] - first_ground[k];
    double* const mine = ground_in.data() + first_ground[k];
    if (ground_in_made[k] || G == 0) return mine;
    ground_in_made[k] = 1;
    std::fill(mine, mine + G, 0.0);                         // its sums begin from nothing
    if (nd.lchild < 0 && nd.rchild < 0) {
      for (std::size_t g = 0; g < G; g++)
        for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) mine[g] += net.area[nd.cells[q]] * inflow[nd.cells[q]];
    } else {
      for (const int ch : {nd.lchild, nd.rchild}) {
        if (ch < 0 || !net.nodes[ch].contained) continue;
        const double* const of_child = ground_inflow(ch);
        const std::size_t   Gc = first_ground[ch + 1] - first_ground[ch];
        for (std::size_t g = 0; g < Gc; g++) mine[net.nodes[ch].ground_in_parent[g]] += of_child[g];
      }
    }
    return mine;
  };
  // by node: [g] = sum over its first g grounds of area (inflow - rate under water); one entry more than it has grounds
  std::vector<double>& under_water = sp.under_water;
  under_water.resize(grounds_in_all + nn);                 // (not filled: ExtendedFsmSpace)
  std::vector<char>   under_water_made(nn, 0);
  const auto under = [&](const int k) { return under_water.data() + first_ground[k] + k; };
  //                 Dry cells that will reach their surface later in the stage wait in order of
  //                 that moment (LakeShedding); as the extended FSM passes each one it begins to shed.
  std::vector<double> direct_all(nn, 0.0);
  std::vector<char>   direct_done(nn, 0);
  const auto check_rate = [&](const int k) {                 // ExtendedFsmCheck: the lake's dry rate, from its cells
    const auto& cl = net.nodes[k].cells;
    double from_cells = 0.0, size = 0.0;
    for (std::size_t q = run[k].g0[run[k].mg]; q < cl.size(); q++)
      if (shed.arrives(cl[q]) <= t) { from_cells += shed.feed(cl[q]); size += std::fabs(shed.feed(cl[q])); }
    check->rates++;
    if (dry_rate[k] != from_cells) check->worst = std::max(check->worst, std::fabs(dry_rate[k] - from_cells) / size);
  };
  const auto pooled_own = [&](const int k, const bool checked = true) {   // the lake's rate WITHOUT what other lakes send it
    if (!shed.made()) throw std::logic_error("extended_fsm_stage: a lake's rate asked for before the dry cells' sums were made");
    const auto& cl = net.nodes[k].cells;
    const Run&  rk = run[k];
    if (rk.ng == 0) return 0.0;
    if (!under_water_made[k]) {
      under_water_made[k] = 1;
      const std::size_t   G    = rk.ng - 1;
      const double* const in_g = ground_inflow(k);
      const LakeNode&     nd   = net.nodes[k];
      double* const       uw   = under(k);
      uw[0] = 0.0;                                           // over none of its grounds: nothing
      for (std::size_t g = 0; g < G; g++)
        uw[g + 1] = uw[g] + in_g[g] - (nd.ground_z[g] >= nd.sill - tie ? nd.ground_land[g] : nd.ground_open[g]);
      if (direct && !direct_done[k]) for (const std::size_t c : cl) direct_all[k] += net.area[c] * (*direct)[c];   // runs off to the lake wherever it falls (a leaf's was summed on the way in)
    }
    if (check && checked) check_rate(k);
    return under(k)[rk.mg] + dry_rate[k] + direct_all[k];
  };
  // (What it is sent is added LAST, as it always was: the plain moments, which hold pooled_own aside while only
  // what the lake is sent changes, add it the same way and get the same bits.)
  const auto pooled = [&](const int k) {
    const Run& rk = run[k];
    return rk.ng == 0 ? rk.in : pooled_own(k) + rk.in;
  };
  // The same rate as the lake HAD, for bring (per-lake clocks): asked at the moment a cell's shedding has already
  // changed and the lake's dry rate is about to be read again, so it is not held against the cells (ExtendedFsmCheck),
  // whose sum is the new one.
  const auto pooled_had = [&](const int k) {
    const Run& rk = run[k];
    return rk.ng == 0 ? rk.in : pooled_own(k, false) + rk.in;
  };
  // EVAPORATION UNDER WATER IS KEPT BY THE LAKE, ground by ground: each lake has a clock of the time
  // the extended FSM has followed it, each ground notes the clock when it went under, and its cells are given
  // their evaporation (their own rate times the time under) once, when the ground comes out, the
  // lake becomes part of another, or the stage ends. Every cell of a ground is under for the same
  // time, so nothing is lost by not adding to every cell at every turn; the moment a ground
  // crosses between land and water is an event of the extended FSM, and each side is charged for its own time.
  std::vector<double>              clock(nn, 0.0), lake_evaporated(nn, 0.0);   // the second: each lake's own total (m^3)
  std::vector<double>& under_since = sp.under_since;      // by node (first_ground)
  under_since.resize(grounds_in_all);                      // (not filled: ExtendedFsmSpace)
  const auto went_under = [&](const int k, const std::size_t g) {
    if (clocks) bring_fn(k);                                 // (its clock read at this moment)
    under_since[first_ground[k] + g] = clock[k];
  };
  // The ground's part (the lake's own total; its clock), and the time it was under. At the end of the call the cells'
  // part is left to the finish (LakeEndPending, lake_end_finish), which adds what came_out adds here.
  const auto came_out_ground = [&](const int k, const std::size_t g) {
    if (clocks) bring_fn(k);                                 // (its clock read at this moment)
    const double time_under = clock[k] - under_since[first_ground[k] + g];
    if (time_under > 0.0) {
      const LakeNode& nd = net.nodes[k];
      lake_evaporated[k] += time_under * (nd.ground_z[g] >= nd.sill - tie ? nd.ground_land[g] : nd.ground_open[g]);
    }
    under_since[first_ground[k] + g] = clock[k];
    return time_under;
  };
  const auto came_out = [&](const int k, const std::size_t g) {     // hand the ground's cells what they evaporated under water
    const double time_under = came_out_ground(k, g);
    if (time_under > 0.0) group(k, g, [&](const std::size_t c) { reach(c); open(c).E += over_rate(k, c) * time_under; });
  };
  std::vector<std::size_t>* settle_log = nullptr;   // the standing-water phase notes the cells it brings up to date
  // Bring a dry cell to now; true up what it shed. THE ONE PLACE A CELL IS BROUGHT TO NOW, whatever it was doing: a
  // cell held at its lake's level is not on a path of its own. Its inflow has been the lake's since the lake came to
  // rest on it, and its evaporation was booked as the time went (step (3)), so only its clock moves. (Until 2026-12-24
  // partition knew this and relevel did not: a lump that came to a lake at rest counted the ground's inflow over the
  // rest twice. benchmark/minneopa/results.txt, section 75.)
  const auto settle = [&](const int k, const std::size_t c) {
    if (clocks) touch_fn(k);                                 // (what the cell shed is trued up in the lake's water, at this moment)
    if (settle_log) settle_log->push_back(c);
    reach(c);
    LakeCellState& cs  = open(c);
    const double   dur = t - cs.base_t;
    const bool     tell = lake_ledger_trace_on() && cs.held && dur > 0.0;   // (instrument)
    const double   had = tell ? run[k].W + net.area[c] * (cs.S + cs.E) : 0.0, S_was = cs.S;
    if (cs.held) {
      cs.S = cs.surf;
    } else if (dur > 0.0 && cs.pin) {
      cs.S = cs.surf;
      cs.E += net.land[c] * dur;                             // (held at its surface: no unmet ET)
    } else if (dur > 0.0 && shed.arrives(c) <= t) {
      // THE PLAN ALREADY HOLDS THIS CHANGEOVER: the cell reached its surface at its arrival and has
      // stood there since, shedding its feed (which its lake has had) and evaporating as land. It
      // is used, not derived again: a second integration up to this moment lands a rounding error
      // short of the surface, the ground's pores read as "not yet full", and the extended FSM goes round
      // on the spot (12 of 2955 calls on Corsica at 10-yr steps).
      cs.S = cs.surf;
      cs.E += cs.plan_E - net.land[c] * (tau - t);
      cs.U += cs.plan_U;                                     // all of the plan's unmet ET came before its arrival
    } else if (dur > 0.0) {
      const EvapPath p = own_path(c, cs.S, inflow[c] + cs.give, dur);
      run[k].W += net.area[c] * std::max(0.0, p.stored_end - cs.surf) - shed.feed(c) * std::max(0.0, t - std::max(shed.arrives(c), cs.base_t));
      cs.S = std::min(p.stored_end, cs.surf);
      cs.E += p.evaporated;
      cs.U += p.unmet;
    }
    if (tell)
      std::printf("EFSMHELD node=%d regime=%d mg=%zu gs=%zu W=%.12e cell=%zu t=%.12e base_t=%.12e dur=%.12e tau=%.12e area=%.9e inflow=%.12e land=%.12e "
                  "arrives=%.6e S_was=%.12e S=%.12e surf=%.12e added=%.12e inflow_x_dur=%.12e\n", k, static_cast<int>(static_cast<Regime>(run[k].regime)), run[k].mg, run[k].gs,
                  run[k].W, c, t, cs.base_t, dur, tau, net.area[c], inflow[c], net.land[c], shed.arrives(c), S_was, cs.S, cs.surf,
                  run[k].W + net.area[c] * (cs.S + cs.E) - had, net.area[c] * inflow[c] * dur);
    cs.held = 0; cs.base_t = t; shed_set(c, 0.0, never);
  };
  const auto target_of = [&](const int k) {  // where a full lake's surplus goes: a lake, or -1 for the ocean
    const int leaf = net.nodes[k].spill_leaf;
    if (leaf < 0) return -1;
    const int a = active_over(leaf);
    return (a == k) ? -1 : a;
  };

  // THE SHARED FLAT CLOCKS (LakeSheetClock), one for each lake that gives to its ground under one: a pool, and the
  // clock of each lake (-1: none).
  std::vector<LakeSheetClock> sheets;
  std::vector<int>            sheet_of(nn, -1);
  bool                        sheet_in_unit = false;   // a clock ran in the unit now run (the identity check: ExtendedFsmResult::near)
  // THE CLOCK STOPS: every cell it carries is brought to now as its own state, on the share it had, and planned
  // again, as the old sharing would have left it (to rounding), and the lake's ground is the old sharing's again.
  // Called wherever anything other than the clock is to read those cells: partition when the lake no longer covers
  // what they lack, a lump handed to the lake (relevel), the end of the unit's run.
  const auto sheet_stop = [&](const int k) {
    const int i = sheet_of[k];
    if (i < 0) return;
    LakeSheetClock& sc = sheets[static_cast<std::size_t>(i)];
    sc.advance(t);
    shed_hold(k);
    for (const std::size_t at : sc.fronts) {                 // a front whose written arrival has come reaches its surface
      if (!(shed.arrives(sc.cells[at].c) <= t)) continue;
      LakeSheetClock::Cell& e = sc.cells[at];
      LakeCellState&        cs = open(e.c);
      reach(e.c);
      const double   ev = sc.water_in(e) + e.x0;             // what reached it, less what it stored (to its surface)
      cs.E += ev;
      cs.U += net.land[e.c] * (sc.t - sc.t0) - ev;           // below its surface since the clock started (EvapPath::unmet)
      cs.S = cs.surf; cs.base_t = t; cs.give = sc.s; cs.pin = 0;
      plan(e.c);
      e.c = static_cast<std::size_t>(-1);                    // (done)
    }
    for (const LakeSheetClock::Cell& e : sc.cells) {
      if (e.c == static_cast<std::size_t>(-1)) continue;
      reach(e.c);
      LakeCellState& cs = open(e.c);
      const double   x  = std::min(0.0, sc.x_now(e));
      const double   ev = sc.water_in(e) - (x - e.x0);       // what reached it, less what it stored
      cs.E += ev;
      cs.U += net.land[e.c] * (sc.t - sc.t0) - ev;           // below its surface since the clock started (EvapPath::unmet)
      cs.S = std::min(sc.surf + x, cs.surf);
      cs.base_t = t; cs.give = sc.s; cs.pin = 0;
      plan(e.c);
    }
    shed_release(k);
    sc.k = -1; sc.cells.clear(); sc.fronts.clear();
    sheet_of[k] = -1;
  };
  // A LUMP THAT CANNOT FILL THE GROUND AT THE LAKE'S LEVEL goes to its cells with room as one even sheet
  // (LakeEvenSheet::lump), and the lake keeps only what is beyond all their room, if rounding leaves any. One
  // definition, for a lake handed water (relevel) and a lake that reaches the top of its ground with too little to
  // fill it (step (4)).
  LakeEvenSheet sheet;
  const auto give_lump = [&](const int k, const double V) {
    sheet.clear();
    group(k, run[k].mg, [&](const std::size_t c) { const LakeCellState& cs = open(c); sheet.add(c, net.area[c], cs.S, cs.surf); });
    return V - sheet.lump(V, [&](const std::size_t c, const bool full, const double d) {
      reach(c); LakeCellState& cs = open(c); cs.S = full ? cs.surf : cs.S + d;
    });
  };
  // A lake takes more water than the level it had: go up through the grounds it now covers,
  // filling their pores on the way. Stops in GIVING if the water does not fill a ground's pores.
  //   What a lake is doing changes only where it goes over a ground: one that is handed too little to rise goes on
  // resting on its ground, or giving to it. (Until 2026-12-24 it was set MOVING whatever came, with its ground still
  // held: a lake that loses without that ground then fell, and the ground's inflow and evaporation went to no books.)
  const auto relevel = [&](const int k) {
    if (clocks) touch_fn(k);
    Run& r = run[k];
    sheet_stop(k);                                           // its ground's cells as their own (a shared flat clock stops)
    while (r.mg < r.gs && r.W > volume_at(k, zg(k, r.mg), r.mg) + 1e-12) {
      const double spare = r.W - volume_at(k, zg(k, r.mg), r.mg);
      double need = 0.0, ag = 0.0;
      group(k, r.mg, [&](const std::size_t c) { settle(k, c); const LakeCellState& cs = open(c); need += net.area[c] * (cs.surf - cs.S); ag += net.area[c]; });
      if (need <= spare) {
        r.W -= need;
        group(k, r.mg, [&](const std::size_t c) { reach(c); LakeCellState& cs = open(c); cs.S = cs.surf; cs.wet = 1; cs.held = 0; cs.give = 0.0; cs.pin = 0; });
        went_under(k, r.mg);
        r.mg++; set_regime(k, MOVING);
      } else {
        r.W -= give_lump(k, spare);
        set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;   // (1) shares out what the lake has, cell by cell
        return;
      }
    }
  };

  // THE ACTIVE LAKES OF THE UNIT NOW RUN, AS A LIST (2026-12-23). The rules, and every other sweep of a
  // turn, concern the lakes that stand; the nodes of a unit are about four times as many (on the Minneopa
  // watershed from a saturated start a round of the rules went over 36 nodes of which 9 held a lake:
  // benchmark/minneopa/results.txt, section 22b). `act` holds the unit's active lakes in the unit's own
  // order, so that a sweep over it does what a sweep over the unit did, in the same order: the same sums
  // added in the same sequence, the same lake found first. It is made when a unit's run begins and
  // changed only here, at the event that makes a node a lake or ends it (a merge, a split).
  //   A node that is not a lake keeps, for the sweeps, what they used to write to it every round: it sends
  // nothing, to no one, has no partner and is sent nothing. Those are set here once, when it stops being a
  // lake, so that a node that becomes a lake again starts from them.
  std::vector<double> spill(nn, 0.0), in_others(nn, 0.0);
  std::vector<int>    dest(nn, -1), partner(nn, -1);
  std::vector<int>    act, place_in_unit(nn, 0);
  const auto set_active = [&](const int k, const bool on) {
    if (clocks && !on) touch_fn(k);                          // (brought to now before it ends; its sending, nothing now, is noted)
    run[k].active = on;
    if (on) tk[k] = t;                                       // a lake from this moment: its own clock starts now
    if (clocks && running >= 0) topo_all = true;             // where the unit's water goes is made again
    rules.spills_changed();                                // which nodes are lakes is what the spills are made from
    if (!on) { spill[k] = 0.0; in_others[k] = 0.0; dest[k] = -1; partner[k] = -1; }
    if (running < 0) return;                                 // no unit is run yet: its list is made when its run begins
    const auto at = std::lower_bound(act.begin(), act.end(), k, [&](const int a, const int b) { return place_in_unit[a] < place_in_unit[b]; });
    const bool listed = at != act.end() && *at == k;
    if (listed == on) throw std::logic_error("extended_fsm_stage: a node made a lake twice, or ended as one twice");
    if (on) act.insert(at, k); else act.erase(at);
  };

  lap(ExtendedFsmTiming::SETUP);
  // ---- the start: every leaf is a lake, holding the standing water of its own cells ----
  // THE CELLS ARE READ ONCE, ON THE WAY IN (2026-12-21), as FillSpillMerge reads them once when it
  // moves their water to the pits: one pass over each leaf's cells, ground by ground, takes
  // everything the extended FSM needs from a cell. Its stored water at the surface, the standing water it
  // brings its lake, its own path through the stage, and its part of its ground's inflow and of
  // its leaf's direct runoff. From here on the extended FSM works with grounds and lakes, and comes back
  // to a cell only where an event concerns that cell. (These were four passes: one over every cell
  // for the surface, one a leaf for water and paths, and one a leaf each for the two sums, made
  // when the leaf's rate was first asked for.) The sums are made in the order they were, so they
  // are the same to the last bit. It is here for its shape and not for speed: measured, it costs
  // the same (benchmark/red_lakes/results_profile.txt).
  //   THAT PASS IS lake_hand NOW, before the extended FSM (the margin version, 2026-12-25), and it makes no cell: it
  // hands the extended FSM each leaf's sums and each cell's shedding from its start, and the caller each cell's own
  // answer. Here every leaf becomes a lake with what it was handed.
  for (int k = 0; k < nn; k++) {
    const LakeNode& nd = net.nodes[k];
    if (nd.lchild >= 0 || nd.rchild >= 0 || nd.cells.empty()) continue;
    set_active(k, true);
    ground_in_made[k] = 1;
    if (!memo_fits) run[k].W = handed.W0[k];                 // (taken up, the lakes' water is the memo's)
    direct_all[k] = handed.direct[k];
    direct_done[k] = 1;
  }

  // WHAT THE LAKE HAS FOR THE GROUND AT ITS LEVEL: its rate without that ground's own cells. One
  // definition, used where the lake gives to that ground (partition) and where it rests on it
  // (STAYING), so that the two cannot disagree about which side of zero a balance is on.
  const auto lake_without_ground = [&](const int k) {
    const Run&  r  = run[k];
    const auto& cl = net.nodes[k].cells;
    double b = pooled(k);
    for (std::size_t q = r.g0[r.mg]; q < r.g0[r.mg + 1]; q++) b -= shed.now(cl[q]);   // what is in the lake's sum, as it is in it
    return b;
  };
  // A CELL THE SHARED FLAT CLOCK CARRIES REACHES ITS SURFACE: it is its own cell again, at its surface, held there by
  // what it lacks (losing) or shedding its surplus (gaining), as the old sharing out leaves such a cell. `pays`: its
  // arrival came out as now while it was a rounding error below its surface, and the lake makes that up, as partition
  // does with a cell full the instant it is planned.
  const auto sheet_arrive = [&](LakeSheetClock& sc, const std::size_t at, const int k, const bool pays) {
    const LakeSheetClock::Cell e = sc.cells[at];
    reach(e.c);
    LakeCellState& cs = open(e.c);
    const double   x  = pays ? std::min(0.0, sc.x_now(e)) : 0.0;
    const double   ev = sc.water_in(e) - (x - e.x0);         // what reached it, less what it stored
    cs.E += ev;
    cs.U += net.land[e.c] * (sc.t - sc.t0) - ev;             // below its surface since the clock started (EvapPath::unmet)
    if (pays) run[k].W -= e.area * (-x);
    cs.S = cs.surf; cs.base_t = t;
    if (inflow[e.c] < net.land[e.c]) {                       // a claim now, covered by the sheet that brought it up
      cs.pin = 1; cs.give = lake_cell_lacks(net, e.c, inflow[e.c]);
      sc.lack += e.area * cs.give; sc.maxlack = std::max(sc.maxlack, cs.give);
    }
    else { cs.pin = 0; cs.give = 0.0; sc.gas += e.area * (inflow[e.c] - net.land[e.c]); }
    plan(e.c);
    sc.room.leave(e.area);
    sc.cells[at] = sc.cells.back(); sc.cells.pop_back();
  };
  // THE NEXT ARRIVAL ON THE SHEET THAT NOW STANDS (LakeSheetClock::next), and sheet_write: the shedding of the cells
  // that arrive then, each with the feed its plan would have, area x (b + s).
  const auto sheet_write = [&](LakeSheetClock& sc, const int k, const double best) {
    if (sc.fronts.empty()) return;
    shed_hold(k);
    for (const std::size_t at : sc.fronts) { const LakeSheetClock::Cell& e = sc.cells[at]; shed_set(e.c, e.area * (e.b + sc.s), best); }
    shed_release(k);
  };
  // A SHARING OUT BY THE CLOCK: the clock brought to now, the cells whose written arrival has come brought to their
  // surface, the sheet made again from the lake's rate, and the next arrival written. No other cell is touched. False
  // (and the clock stopped) where the lake no longer covers what its losing cells lack or has no cell with room left:
  // partition then goes on the old way.
  const auto sheet_partition = [&](const int k) -> bool {
    const int i = sheet_of[k];
    if (i < 0) return false;
    LakeSheetClock& sc = sheets[static_cast<std::size_t>(i)];
    Run&            r  = run[k];
    if (timing) timing->sheet_steps++;
    res.sheet_steps++; sheet_in_unit = true;
    sc.advance(t);
    shed_hold(k);
    sc.due.clear();
    for (const std::size_t at : sc.fronts) {
      const std::size_t c = sc.cells[at].c;
      if (shed.arrives(c) <= t) sc.due.push_back(at);
      else shed_set(c, 0.0, never);                          // taken back: the sheet is made again below
    }
    sc.fronts.clear();
    std::sort(sc.due.begin(), sc.due.end(), std::greater<std::size_t>());   // (the last places first: each leaves by the back)
    for (const std::size_t at : sc.due) sheet_arrive(sc, at, k, false);
    shed_release(k);
    for (;;) {
      const double R = lake_without_ground(k) + sc.gas;      // as partition counts it: the ground's gaining cells at their surface added
      if (!(R > 0.0) || sc.cells.empty()) { sheet_stop(k); return false; }
      sc.s = sc.room.rate(R - sc.lack);                      // the even sheet
      if (!(sc.s >= sc.maxlack)) { sheet_stop(k); return false; }   // a pinned cell no longer covered: shared out cell by cell
      if (!sc.holds()) { sheet_stop(k); return false; }    // a cell on the ramp could sink below it: shared out cell by cell
      const double best = sc.next(tau);
      if (best <= t) {                                       // full the instant the sheet stands: out of the lake's water
        sc.due = sc.fronts;
        std::sort(sc.due.begin(), sc.due.end(), std::greater<std::size_t>());
        for (const std::size_t at : sc.due) sheet_arrive(sc, at, k, true);
        sc.fronts.clear();
        continue;
      }
      sheet_write(sc, k, best);
      r.giving = sc.lack + sc.s * sc.room.room_area();
      r.R_at = pooled(k);
      return true;
    }
  };
  // THE CLOCK STARTS at the end of a sharing out by the old way that leaves the lake covering what its losing cells lack
  // and giving the sheet s to cells with room: those cells are taken from their state now, every other cell of the
  // ground keeps the plan the sharing gave it, and only the next arrival stays written. It needs the line ramp and one
  // land rate (wtm::land_rate: met part and deficit) and porosity over the cells with room; otherwise it does not start, and that is counted.
  const auto sheet_start = [&](const int k, const double s, const double lack, const double maxlack, const double gas) {
    if constexpr (!std::is_same_v<std::decay_t<Ramp>, LineRamp>) {
      (void)k; (void)s; (void)lack; (void)maxlack; (void)gas;
      if (timing) timing->sheet_declined++;
      res.sheet_declined++;
    } else {
      int i = -1;
      for (std::size_t j = 0; j < sheets.size() && i < 0; j++) if (sheets[j].k < 0) i = static_cast<int>(j);
      if (i < 0) { sheets.emplace_back(); i = static_cast<int>(sheets.size()) - 1; }
      LakeSheetClock& sc = sheets[static_cast<std::size_t>(i)];
      sc.cells.clear(); sc.fronts.clear(); sc.room.clear();
      double   por = NaN;
      LandRate lr{NaN, NaN};                                 // wtm::land_rate of the first cell with room: one for all of them
      bool     one = true;
      group(k, run[k].mg, [&](const std::size_t c) {
        const LakeCellState& cs = open(c);
        if (!LakeEvenSheet::has_room(cs.S, cs.surf)) return;
        const LandRate mine = land_rate(net.land[c], net.precip[c]);
        if (sc.cells.empty()) { lr = mine; por = net.porosity[c]; }
        else if (!(mine.met == lr.met && mine.deficit == lr.deficit && net.porosity[c] == por)) one = false;
        LakeSheetClock::Cell e;
        e.c = c; e.area = net.area[c]; e.Q = inflow[c]; e.b = 0.0;
        e.x0 = cs.S - cs.surf; e.K = 0.0;
        e.ramp = cs.S >= storedVolume(-ramp.extinction_depth, net.porosity[c]) ? 1 : 0;   // as evaporation_path decides it
        sc.cells.push_back(e);
        sc.room.add(c, net.area[c], cs.S, cs.surf);
      });
      if (sc.cells.empty() || !one || !(lr.at(1.0) > 0.0) || !(ramp.extinction_depth > 0.0)) {
        sc.cells.clear();
        if (timing) timing->sheet_declined++;
        res.sheet_declined++;
        return;
      }
      const double surf = lake_cell_surface(por), dry = storedVolume(-ramp.extinction_depth, por);
      sc.k = k; sc.s = s;
      sc.ramped = lr.deficit > 0.0;                          // (else a straight line to the surface: LakeSheetClock::ramped)
      sc.T = sc.ramped ? (surf - dry) / lr.deficit : 0.0; sc.xd = dry - surf; sc.lr = lr; sc.surf = surf; sc.lack = lack; sc.maxlack = maxlack; sc.gas = gas;
      if (!sc.ramped) for (LakeSheetClock::Cell& e : sc.cells) e.ramp = 0;
      if (sc.ramped && !(sc.T > 0.0)) {                      // (no ramp to speak of: a porosity of nothing)
        sc.k = -1; sc.cells.clear();
        if (timing) timing->sheet_declined++;
        res.sheet_declined++;
        return;
      }
      for (LakeSheetClock::Cell& e : sc.cells) e.b = e.Q - lr.at(1.0);   // Q - (M + D)
      if (!sc.holds()) {                                     // (a cell on the ramp could sink below it: LakeSheetClock::holds)
        sc.k = -1; sc.cells.clear();
        if (timing) timing->sheet_declined++;
        res.sheet_declined++;
        return;
      }
      sc.start(t);
      // A cell the old sharing planned as not yet full that comes out as arriving now (they differ by rounding): the
      // clock does not start, and the old sharing's plans stand.
      const double best = sc.next(tau);
      if (best <= t) {
        sc.k = -1; sc.cells.clear(); sc.fronts.clear();
        if (timing) timing->sheet_declined++;
        res.sheet_declined++;
        return;
      }
      sheet_of[k] = i;
      if (timing) timing->sheet_starts++;
      res.sheet_steps++; sheet_in_unit = true;               // (the identity check holds the unit to the tolerance from here)
      shed_hold(k);
      for (const LakeSheetClock::Cell& e : sc.cells) shed_set(e.c, 0.0, never);   // only the next arrival stays written
      shed_release(k);
      sheet_write(sc, k, best);
    }
  };
  // A WRITTEN ARRIVAL HAS COME: the clock must share out again whatever the lake's rate reads. (Its feed, area x (b + s),
  // can be lost in the rounding of the lake's dry sum where s is tiny, and the rate would then read the same; the old
  // sharing out had every cell's own arrival written and did not depend on it.) One test, for the rules (GIVING).
  const auto sheet_due = [&](const int k) {
    const int i = sheet_of[k];
    if (i < 0) return false;
    const LakeSheetClock& sc = sheets[static_cast<std::size_t>(i)];
    for (const std::size_t at : sc.fronts) if (shed.arrives(sc.cells[at].c) <= t) return true;
    return false;
  };
  // THE LAKE GIVES TO THE GROUND AT ITS LEVEL, CELL BY CELL. Each cell of that ground is groundwater
  // with its own budget:
  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   below its surface                               it is given the even sheet s, and nothing else;
  //   at its surface, losing (inflow < land rate)     it is given s up to what it lacks there: covered, it is
  //                                                   held at its surface (pin), as lake ground is; not covered,
  //                                                   it takes s and sinks by its own path.
  // s is the one rate at which the gifts add up to what the lake has (lake_sheet_rate, a water-filling). A gaining
  // cell never sinks for another. If the lake has nothing to give, the ground is let go and the lake falls below it.
  // When every cell is full and held and the lake covers them all, the ground has joined the lake's edge and the
  // lake rests on it (STAYING).
  //   UNTIL 2026-12-28 a losing cell was given what it lacked WHETHER OR NOT IT STOOD AT ITS SURFACE (2026-12-25), and
  // the sheet only beside that; where the lake could not cover every claim, each cell got the same share of its lack
  // (pro rata). A cell below its surface then moved by the sheet alone whatever its head, and the rest of the ground
  // was a family (benchmark/bowl_spilling_diagnose: four starts 0.162 m apart). The rule of 2026-12-25 had replaced one
  // in which only a cell at its surface was counted as lacking and one below it took a share by area: a lake a hair
  // under what its cells lacked left them at their surface or 4 cm below it on alternate iterations (Minneopa, cut into
  // 4 regions; benchmark/minneopa/results.txt, section 83). The water-filling keeps what that fix was for: a cell's
  // gift is the same at its surface and a hair below it whenever the sheet does not cover it.
  std::vector<LakeSheetClaim> claims;
  const auto partition = [&](const int k) {
    if (clocks) touch_fn(k);
    Run& r = run[k];
    if (sheet_partition(k)) return;                          // the shared flat clock carries the ground (LakeSheetClock)
    shed_hold(k);
    group(k, r.mg, [&](const std::size_t c) {
      settle(k, c);                                           // (and reaches it: every cell of the ground the lake gives to, here and below)
    });
    shed_release(k);
    // A CELL THAT REACHES ITS SURFACE THE INSTANT IT IS PLANNED IS FULL, NOT ROOM. A cell a rounding
    // error below its surface (3e-17 m, left by a pro-rata fill) was counted as room and handed all
    // the lake's surplus; its own path stood at its surface at once and shed that surplus straight
    // back, so the lake's rate was no longer what it gave. Held at its ground, the lake then gained
    // the difference for the rest of the stage, and the end of the stage dropped what stood above
    // its top (benchmark/red_lakes: 1.7e-04 of the recharge in 20 yr on one rank; found by an agent
    // with a per-call ledger). Such a cell is brought to its surface out of the lake's water and the
    // ground is shared out again; each round takes at least one cell out of the room, so they end.
    for (;;) {
      double R = lake_without_ground(k), lack = 0.0, gas = 0.0, maxlack = 0.0;
      sheet.clear();                                          // the cells with room, and their area
      claims.clear();                                         // the losing cells at their surface
      group(k, r.mg, [&](const std::size_t c) {
        const LakeCellState& cs = open(c);
        if (LakeEvenSheet::has_room(cs.S, cs.surf)) sheet.add(c, net.area[c], cs.S, cs.surf);
        else if (inflow[c] >= net.land[c]) { const double g = net.area[c] * (inflow[c] - net.land[c]); R += g; gas += g; }
        else {
          const double lk = lake_cell_lacks(net, c, inflow[c]);
          lack += net.area[c] * lk; maxlack = std::max(maxlack, lk);
          claims.push_back({net.area[c], lk});
        }
      });
      const double room_area = sheet.room_area();
      const bool   gives = R > 0.0;
      if (gives && room_area <= 0.0 && R >= lack) {           // every cell full and held: the lake's edge
        group(k, r.mg, [&](const std::size_t c) {
          reach(c); LakeCellState& cs = open(c); cs.give = 0.0; cs.pin = 0; cs.held = 1; cs.S = cs.surf; shed_set(c, 0.0, never);
        });
        r.giving = 0.0; set_regime(k, STAYING); res.stays++;
        return;
      }
      const double s = gives ? lake_sheet_rate(R, room_area, claims) : 0.0;   // the even sheet
      r.giving = 0.0;
      shed_hold(k);
      group(k, r.mg, [&](const std::size_t c) {
        reach(c);
        LakeCellState& cs = open(c);
        cs.give = 0.0; cs.pin = 0;
        if (gives) {
          if (LakeEvenSheet::has_room(cs.S, cs.surf)) cs.give = s;
          else if (inflow[c] < net.land[c]) {
            const double lk = lake_cell_lacks(net, c, inflow[c]);
            if (lk <= s) { cs.give = lk; cs.pin = 1; } else cs.give = s;
          }
        }
        r.giving += net.area[c] * cs.give;
        cs.base_t = t; plan(c);
      });
      shed_release(k);
      bool full_at_once = false;
      group(k, r.mg, [&](const std::size_t c) {
        LakeCellState& cs = open(c);
        if (LakeEvenSheet::has_room(cs.S, cs.surf) && shed.arrives(c) <= t) { reach(c); r.W -= net.area[c] * (cs.surf - cs.S); cs.S = cs.surf; full_at_once = true; }
      });
      if (full_at_once) continue;
      if (!gives) { set_regime(k, MOVING); r.giving = 0.0; return; }   // nothing to give: the ground is let go
      if (s >= maxlack) sheet_start(k, s, lack, maxlack, gas);  // every claim pinned: from here the clock carries the cells with room
      r.R_at = pooled(k);
      return;
    }
  };

  const auto merge_into = [&](const int p, const int a, const int b) {
    if (clocks) { touch_fn(a); touch_fn(b); }                // (each part's water up to now, at its own rate)
    Run& r = run[p];
    shape++;
    set_active(p, true);
    if (clocks) touch_fn(p);
    set_regime(p, MOVING); r.giving = 0.0; r.in = 0.0;
    r.W = run[a].W + run[b].W + run[a].carry + run[b].carry;
    r.to_ocean += run[a].to_ocean + run[b].to_ocean;
    for (const int ch : {a, b}) {
      for (std::size_t g = 0; g < run[ch].mg; g++) came_out(ch, g);   // what each part's grounds evaporated, at that part's rates
      lake_evaporated[p] += lake_evaporated[ch]; lake_evaporated[ch] = 0.0;
      set_active(ch, false);
      run[ch].carry = 0.0; run[ch].to_ocean = 0.0; run[ch].W = 0.0;
    }
    shape++;
    r.mg = 0;
    while (r.mg < r.gs && open(net.nodes[p].cells[r.g0[r.mg]]).wet) { went_under(p, r.mg); r.mg++; }
    if (shed.made()) dry_rate_read(p);   // the two parts' dry cells are its own now: one range of the sums
    relevel(p);
    res.merges++;
  };
  const auto split = [&](const int p) {
    if (clocks) touch_fn(p);
    Run& r = run[p];
    if (lake_split_trace_on())
      std::printf("SPLITTRACE split t=%.17g tau=%.17g node=%d W=%.17g mg=%zu level=%.17g pooled=%.17g in=%.17g regime=%d\n", t, tau,
                  p, r.W, r.mg, r.mg > 0 ? level_at(p, r.W, r.mg) : NaN, shed.made() ? pooled(p) : NaN, r.in,
                  static_cast<int>(r.regime));
    for (std::size_t g = 0; g < r.mg; g++) came_out(p, g);
    for (const int ch : {net.nodes[p].lchild, net.nodes[p].rchild}) {
      if (ch < 0 || !net.nodes[ch].contained) continue;
      Run& c = run[ch];
      // Each part stands at its sill. Its ground AT the sill may already have come out of the
      // water on the way down; then the part is a lake at that ground's level, not a full one.
      set_active(ch, true);
      if (clocks) { touch_fn(ch); merge_recheck.push_back(ch); recheck_at = t; }   // (a merge blocked at this moment: looked at again at the next)
      c.giving = 0.0; c.in = 0.0; c.carry = 0.0;
      c.mg = 0;
      while (c.mg < c.gs && open(net.nodes[ch].cells[c.g0[c.mg]]).wet) { went_under(ch, c.mg); c.mg++; }
      set_regime(ch, (c.mg == c.gs) ? FULL : MOVING);
      c.W = cap_of(ch);
      dry_rate_read(ch);                 // each part's own range of the sums
      if (lake_split_trace_on()) {
        double q = 0.0, a = 0.0;
        for (const std::size_t cc : net.nodes[ch].cells) { q += net.area[cc] * inflow[cc]; a += net.area[cc]; }
        std::printf("SPLITTRACE part t=%.17g node=%d cells=%zu area=%.17g W=%.17g mg=%zu gs=%zu regime=%d wet_area=%.17g "
                    "pooled=%.17g dry=%.17g sum_a_inflow=%.17g\n", t, ch, net.nodes[ch].cells.size(), a, c.W, c.mg, c.gs,
                    static_cast<int>(c.regime), net.nodes[ch].up_area[c.mg], pooled(ch), dry_rate[ch], q);
      }
    }
    // the ocean share stays with one part; it is only a sum
    const int keep = net.nodes[p].lchild >= 0 ? net.nodes[p].lchild : net.nodes[p].rchild;
    if (keep >= 0) { run[keep].to_ocean += r.to_ocean; lake_evaporated[keep] += lake_evaporated[p]; lake_evaporated[p] = 0.0; }
    set_active(p, false);
    r.W = 0.0; r.to_ocean = 0.0;
    shape++;
    res.splits++;
  };

  // A LAKE OVER dt AT ITS RATE R, as its regime has it: THE ONE ADVANCE LAW, for the turn that moves every lake
  // (step (3)) and for a lake brought to now on its own clock (bring, with per-lake clocks). Its grounds under water
  // evaporate on its clock and are assigned when they come out; a lake on the move gains R dt; a full lake that spills
  // to the ocean sends it spill x dt; the cells of the ground a lake rests on evaporate between the land and the
  // open-water rate as the lake's balance allows; a lake giving to its ground keeps what it does not give.
  const auto advance_lake = [&](const int k, const double dt, const double R) {
    Run& r = run[k];
    clock[k] += dt;                                         // its grounds under water evaporate; assigned when they come out
    if (r.regime == MOVING) r.W += R * dt;
    else if (r.regime == FULL) { if (dest[k] == -1) r.to_ocean += spill[k] * dt; }
    else if (r.regime == STAYING) {
      double aq = 0.0, aland = 0.0, aspan = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        aq += net.area[c] * inflow[c]; aland += net.area[c] * net.land[c]; aspan += net.area[c] * (over_rate(k, c) - net.land[c]);
      });
      const double f = aspan > 0.0 ? std::min(1.0, std::max(0.0, (aq + R - aland) / aspan)) : 0.0;
      group(k, r.mg, [&](const std::size_t c) { reach(c); open(c).E += (net.land[c] + f * (over_rate(k, c) - net.land[c])) * dt; });
    } else if (r.regime == GIVING) {
      r.W += (R - r.giving) * dt;                           // nothing, while all it has is given
    }
  };

  // WHAT HAPPENS AT A LAKE'S OWN EVENT, the level at the top or the bottom of the ground it is on: one definition, for
  // the turn's step (4) and for the extended FSM with per-lake clocks (which brings the lake to the moment first).
  const auto lake_event = [&](const int k) {
    Run& r = run[k];
    res.events++;
    if (r.regime == MOVING) {
      const double R = pooled(k);
      if (R > 0.0) {
        const double at_top = volume_at(k, top_of(k, r.mg), r.mg);
        r.W = at_top;
        if (r.mg == r.gs) { set_regime(k, FULL); res.spills++; return; }
        // Bring the ground's cells to now. What they really shed since their plan was made is
        // trued up in W, so the level may be a hair above or below their ground.
        double need = 0.0;
        group(k, r.mg, [&](const std::size_t c) { settle(k, c); const LakeCellState& cs = open(c); need += net.area[c] * (cs.surf - cs.S); });
        double over = r.W - at_top;
        if (over < -1e-12 * (1.0 + at_top)) { group(k, r.mg, [&](const std::size_t c) { plan(c); }); return; }   // not there yet
        over = std::max(0.0, over);
        if (need > over) {
          // the pores take what is above their ground, as one even sheet; from here the lake gives, cell by cell
          r.W = at_top + (over - give_lump(k, over)); set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;
        } else if (over - need > 1e-12 * (1.0 + at_top)) {
          // water stands above full ground: it is under water now, and falls back if it cannot stay
          r.W -= need;
          group(k, r.mg, [&](const std::size_t c) { reach(c); LakeCellState& cs = open(c); cs.S = cs.surf; cs.wet = 1; cs.held = 0; cs.give = 0.0; cs.pin = 0; });
          went_under(k, r.mg);
          r.mg++;
        } else {
          r.W = at_top;
          group(k, r.mg, [&](const std::size_t c) { reach(c); LakeCellState& cs = open(c); cs.S = cs.surf; cs.held = 1; });
          set_regime(k, STAYING); res.stays++;                 // (1) decides: under, stay, or off the surface
        }
      } else if (R < 0.0 && r.mg > 0) {
        const double bot = std::max(zg(k, r.mg - 1), r.floor);
        r.W = volume_at(k, bot, r.mg);
        if (zg(k, r.mg - 1) < r.floor) { split(k); return; }
        r.mg--;
        came_out(k, r.mg);
        group(k, r.mg, [&](const std::size_t c) {
          reach(c); LakeCellState& cs = open(c); cs.wet = 0; cs.S = cs.surf; cs.base_t = t; shed_set(c, 0.0, never); cs.held = 1;
        });
        set_regime(k, STAYING); res.stays++;                   // (1) decides: back under, stay, or off the surface
      }
    }
  };

  // A LAKE BROUGHT TO NOW ON ITS OWN CLOCK (per-lake clocks): what it did since tk[k], at the rate it had all that time
  // (no input of that rate has changed since: every change is made after bring). A node that is no lake only has its
  // clock set. A clock never goes back: a unit's moment starts at 0 again for the next unit, whose lakes have not been
  // moved (each unit's lakes are its own; the unit's start says so if one was).
  bring_fn = [&](const int k) {
    const double dt = t - tk[k];
    if (!(dt > 0.0)) return;
    tk[k] = t;
    if (!run[k].active) return;
    advance_lake(k, dt, pooled_had(k));
    if (timing) timing->clock_brings++;
  };
  // THE LAKE IS TO BE LOOKED AT AGAIN at this moment: its rules (and its neighbor's, whose merge reads it), what it
  // sends on (queue), its next event and its sending to other units (touched, at the end of the moment).
  const auto mark_dirty = [&](const int k) {
    if (dirty[k]) return;
    dirty[k] = 1;
    dirty_at.push_back(place_in_unit[k]);
    std::push_heap(dirty_at.begin(), dirty_at.end(), std::greater<int>());
  };
  const auto mark = [&](const int k) {
    if (touched_at[k] != serial) { touched_at[k] = serial; touched_now.push_back(k); }
    mark_dirty(k);
    const int o = net.nodes[k].neighbor;
    if (o >= 0 && run[o].active) mark_dirty(o);
  };
  const auto queue = [&](const int k) {
    if (!queued[k]) { queued[k] = 1; work.push_back(k); }
  };
  touch_fn = [&](const int k) {
    bring_fn(k);
    if (running < 0) return;                                 // (no unit is run)
    mark(k);
    queue(k);
  };

  // ---- the extended FSM ----
  // THE GUARD. Each ground of each lake can be reached, left, filled or stayed on a few times in a
  // stage, and each node can fill, merge or split a few times. Forty turns for each is far more
  // than any call that ends needs; a call that uses them all is going round and is reported.
  std::vector<double> next_dt(nn, 0.0);
  std::vector<double> rate_last(nn, 0.0);   // each full lake's rate as spills_now last found it
  std::vector<double> split_at(nn, -1.0);   // when a merged lake resting on its saddle became its two parts (the rules, STAYING)
  // for the quiet moments: the unit's active lakes (q_act, q_slot), their order senders first, who sends to
  // each within the unit (q_snd) and from other units (q_fed), and which a change has reached (q_dirty)
  std::vector<int>    q_act, q_order, q_snd, q_snd_start, q_fill, q_left, q_fed, q_fed_start, q_fed_l, q_fed_i, q_fed_to;
  std::vector<int>    q_slot(nn, -1);
  std::vector<double> q_fed_amount;
  std::vector<char>   q_dirty(nn, 0);
  std::vector<LakeSent*> q_feed;            // the plain moments: the unit's feeds by address, in the order of q_fed_l
  std::vector<char>   leaves_unit(nn, 0);   // does the node's overflow leave the unit now run? It is the map's, fixed for the call
  // ONE UNIT AT A TIME, UPSTREAM FIRST (ExtendedFsm::units). What a unit sends over a sill into
  // another unit is kept as it happened: the rate from each moment it changed (Flow), and any lump
  // handed over at an instant. The receiving unit, run later, takes these as inflows of the lake
  // that holds the named leaf, and their moments as events of its own. `together`: every lake in
  // one call, as before the units; the two must agree, and a unit case holds them to it.
  using Flow = LakeFlow; using Sent = LakeSent;
  std::vector<std::vector<Sent>> into(nn);               // by receiving leaf
  std::vector<int>               sent_as(nn, -1);        // a sending node's entry in into[its spill leaf]
  std::vector<Sent>              far_out(nn);            // what a node sent to a leaf of another part
  std::vector<char>              far_used(nn, 0);
  std::vector<std::vector<int>>  all_together;
  if (together) { all_together.emplace_back(); for (int k = 0; k < nn; k++) if (!net.nodes[k].cells.empty()) all_together.back().push_back(k); }
  const std::vector<std::vector<int>>& call_units = together ? all_together : net.units;
  const auto outside = [&](const int k, const std::vector<int>& unit_now) {   // does k's overflow leave this unit?
    const int l = net.nodes[k].spill_leaf;
    if (net.nodes[k].spill_far >= 0) return true;
    return !together && l >= 0 && net.unit_of[l] != net.unit_of[unit_now.front()];
  };
  // `order_now`: where what this part's units write now stands among what a leaf is sent (LakeSent::order): 0 in
  // the first phase, 2 x the level of the unit run in the units' loop.
  int        order_now = 0;
  const auto sent_of = [&](const int k) -> Sent& {
    const int l = net.nodes[k].spill_leaf;
    if (net.nodes[k].spill_far >= 0) { far_used[k] = 1; return far_out[k]; }
    if (sent_as[k] < 0) {
      sent_as[k] = static_cast<int>(into[l].size());
      into[l].emplace_back();
      into[l].back().order = order_now; into[l].back().by = k; into[l].back().unit = static_cast<int>(running);
    }
    return into[l][sent_as[k]];
  };
  // THE OVERFLOW BETWEEN PARTS GOES UNIT BY UNIT (LakePipe). What a unit's nodes wrote for leaves of other parts
  // goes out as soon as the unit is run: its rules and its FIRST PHASE alike (the standing water's lumps, at
  // t = 0, made or taken from the memo before the units' loop), as one record a node. The record carries its
  // node's level, at which the parts have its link (ExtendedFsmParts::build).
  const auto send_unit = [&](const std::vector<int>& unit) {
    std::vector<LakeFar> going;
    for (const int k : unit)
      if (far_used[k]) {
        // WHAT CROSSES TO ANOTHER PART IS WRITTEN OUT, change by change, as entries of its own (LakeSeries::plain):
        // the other part cannot stand on entries this one holds.
        if (far_out[k].rate.windows() > 0) far_out[k].rate = far_out[k].rate.plain();
        going.push_back({net.nodes[k].spill_far, std::move(far_out[k]), k, net.nodes[k].level}); far_out[k] = Sent{}; far_used[k] = 0;
      }
    pipe->send(unit, going);
  };
  // What other parts sent to a unit's leaves, placed among what each leaf is sent where the extended FSM level by level
  // placed it (LakeSent::order: after what this part wrote before the sender's level was exchanged, before what it
  // wrote after), so that the leaf's records are read, and summed, in the same order.
  const auto take_unit = [&](const std::vector<int>& unit, const int level) {
    for (LakeFar& a : pipe->take(level, unit)) {
      if (a.to_leaf < 0 || a.to_leaf >= nn) continue;
      const int l = static_cast<int>(a.to_leaf);
      a.sent.rate.rewind(); a.sent.li = 0; a.sent.order = 2 * a.level + 1; a.sent.by = -1; a.sent.unit = -1;
      into[l].push_back(std::move(a.sent));
    }
    // Every leaf of the unit, not only those another part sent to: two units of this part of one level that send
    // to one leaf may have been run in either order (next_unit), and their records are put back in the order of
    // ExtendedFsm::units (LakeSent::unit), as the extended FSM level by level wrote them.
    const auto before = [](const Sent& x, const Sent& y) { return x.order != y.order ? x.order < y.order : x.unit < y.unit; };
    for (const int l : unit) {
      if (into[l].size() < 2 || std::is_sorted(into[l].begin(), into[l].end(), before)) continue;
      std::stable_sort(into[l].begin(), into[l].end(), before);
      for (std::size_t i = 0; i < into[l].size(); i++) if (into[l][i].by >= 0) sent_as[into[l][i].by] = static_cast<int>(i);
    }
  };
  // WHERE EACH LAKE'S OVERFLOW GOES, as the lakes stand: a lake of this unit, the ocean (-1), or another unit
  // (-2); two full lakes that name each other are partners; a longer ring of full lakes with nothing to merge
  // into sends its water to the ocean. One definition, for the rules and for the standing-water phase.
  // `lakes`: the unit's active lakes, or the whole unit (a node that is no lake is passed over); `n`: the
  // nodes of the unit, the bound of the search for a ring.
  const auto set_targets = [&](const std::vector<int>& lakes, const int n) {
    for (const int k : lakes) { dest[k] = !run[k].active ? -1 : (leaves_unit[k] ? -2 : target_of(k)); partner[k] = -1; }
    for (const int k : lakes) {
      if (!run[k].active || run[k].regime != FULL) continue;
      const int j = dest[k];
      if (j >= 0 && run[j].regime == FULL && dest[j] == k) { partner[k] = j; continue; }
    }
    for (const int k : lakes) {
      if (!run[k].active || run[k].regime != FULL || partner[k] >= 0) continue;
      int j = dest[k], hops = 0;
      while (j >= 0 && run[j].regime == FULL && partner[j] < 0 && hops <= n) { j = dest[j]; hops++; }
      if (hops > n) dest[k] = -1;
    }
  };
  // ---- the first phase: the standing water, settled by itself ----
  // Everything here follows from the starting water alone, at t = 0: each leaf's lake rises through the
  // grounds its water covers; water above a sill is a lump that makes the lake full, and is handed on to the
  // lake it spills into, to another unit or rank, or to the ocean; a full lake with a lump and its full
  // neighbor become one lake. These are the rules' own steps for standing water (the rules below still hold
  // them, for lumps that arrive later), taken here before any inflow is looked at, so that what they leave
  // can be kept (LakeStandingMemo). The rules then begin from lakes that already stand as they should.
  lap(ExtendedFsmTiming::START);
  if (memo_fits) {
    for (int k = 0; k < nn; k++) {
      Run& r = run[k];
      r.active = memo->active[k] != 0; r.mg = memo->mg[k]; set_regime(k, static_cast<Regime>(memo->regime[k])); r.W = memo->W[k];
      r.giving = memo->giving[k]; r.R_at = memo->R_at[k]; r.carry = memo->carry[k]; r.to_ocean = memo->to_ocean[k]; r.in = 0.0;
      if (r.active) for (std::size_t g = 0; g < r.mg; g++) went_under(k, g);   // the grounds it covers went under at the first instant
    }
    for (std::size_t i = 0; i < memo->cells.size(); i++) {   // the cells it touched and left out of the water (those under it: standing_at)
      const std::size_t c = memo->cells[i];
      reach(c);
      LakeCellState& cs = open(c);
      cs.S = memo->S[i]; cs.base_t = memo->base_t[i]; shed_set(c, memo->feed[i], memo->arrives[i]); cs.give = memo->give[i];
      cs.held = memo->held[i]; cs.pin = memo->pin[i];
    }
    into = memo->into; sent_as = memo->sent_as; far_out = memo->far_out; far_used = memo->far_used;
    shape++;   // (res.merges counts the merges this call MADE: the kept ones are not among them)
    memo->taken++;
  } else {
    std::vector<std::size_t> touched;
    settle_log = &touched;
    for (int k = 0; k < nn; k++)
      if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0 && !net.nodes[k].cells.empty()) relevel(k);
    for (const std::vector<int>& unit : call_units) {
      const int n = static_cast<int>(unit.size());
      for (const int k : unit) leaves_unit[k] = outside(k, unit) ? 1 : 0;
      for (const int l : unit)                              // lumps from the units already settled
        for (Sent& sd : into[l])
          while (sd.li < sd.lump.size() && sd.lump[sd.li].t <= 0.0) {
            const int a = active_over(l);
            if (a >= 0) { run[a].W += sd.lump[sd.li].amount; relevel(a); }
            sd.li++;
          }
      bool changed = true;
      for (long round = 0; changed && round < 64L * n + 256L; round++) {   // what is left when it stops is the rules'
        changed = false;
        set_targets(unit, n);
        for (int q = 0; q < n && !changed; q++) {
          const int k = unit[q];
          if (!run[k].active) continue;
          Run&            r  = run[k];
          const LakeNode& nd = net.nodes[k];
          if (r.W > cap_of(k) * (1.0 + 1e-14) + 1e-9 && r.mg == r.gs) { r.carry += r.W - cap_of(k); r.W = cap_of(k); set_regime(k, FULL); changed = true; }
          if (r.regime != FULL || !(r.carry > 0.0)) continue;
          const int o = nd.neighbor, p = nd.parent;
          if (o >= 0 && p >= 0 && run[o].active && run[o].regime == FULL && net.nodes[o].parent == p && nd.contained && net.nodes[o].contained) {
            merge_into(p, k, o); changed = true; break;
          }
          const int j = dest[k];
          if (j == -2) sent_of(k).lump.push_back({0.0, r.carry});
          else if (j < 0) r.to_ocean += r.carry;
          else { run[j].W += r.carry; relevel(j); }
          r.carry = 0.0; changed = true;
        }
      }
    }
    settle_log = nullptr;
    if (memo) {
      memo->valid = true; memo->built = net.built; memo->together = together; memo->far = pipe != nullptr; memo->stored0 = stored0;
      memo->mark_made = memo->mark;
      memo->active.resize(nn); memo->mg.resize(nn); memo->regime.resize(nn); memo->W.resize(nn); memo->giving.resize(nn);
      memo->R_at.resize(nn); memo->carry.resize(nn); memo->to_ocean.resize(nn);
      for (int k = 0; k < nn; k++) {
        const Run& r = run[k];
        memo->active[k] = r.active ? 1 : 0; memo->mg[k] = r.mg; memo->regime[k] = static_cast<int>(r.regime); memo->W[k] = r.W;
        memo->giving[k] = r.giving; memo->R_at[k] = r.R_at; memo->carry[k] = r.carry; memo->to_ocean[k] = r.to_ocean;
      }
      std::sort(touched.begin(), touched.end());
      touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
      // a cell under the water is kept by its flag, if the phase left it as lake_cell_made makes such a cell
      memo->cells.clear(); memo->S.clear(); memo->base_t.clear(); memo->feed.clear(); memo->arrives.clear(); memo->give.clear();
      memo->held.clear(); memo->pin.clear();
      memo->standing.assign(ncell, 0);
      memo->standing_cells = 0; memo->standing_unlike = 0;
      for (const std::size_t c : touched) {
        const LakeCellState& cs = open(c);
        if (cs.wet) {
          LakeCellPlanned     pl;
          const LakeCellState as = lake_cell_made(net, c, stored0[c], inflow[c], own, tau, ramp, cs.surf, true, pl);
          if (!lake_same_state(cs, as) || !lake_same_bits(shed.feed(c), pl.feed) || !lake_same_bits(shed.arrives(c), pl.arrives)) memo->standing_unlike++;
          memo->standing[c] = 1; memo->standing_cells++;
          continue;
        }
        memo->cells.push_back(c);
        memo->S.push_back(cs.S); memo->base_t.push_back(cs.base_t); memo->feed.push_back(shed.feed(c)); memo->arrives.push_back(shed.arrives(c));
        memo->give.push_back(cs.give); memo->held.push_back(cs.held); memo->pin.push_back(cs.pin);
      }
      if (memo->standing_unlike != 0)
        std::fprintf(stderr, "EXTENDED FSM: %ld of the %ld cells the standing water covers were left by the first phase otherwise than they are kept "
                     "(lake_cell_made): a call that takes these lakes up does not make them as they were\n", memo->standing_unlike, memo->standing_cells);
      // What is kept of what the units send is LUMPS: no rate has been written yet. (A copy of a series shows
      // the same entries as the series; one that held a rate would have to be written out first.)
      for (const Sent& sd : far_out) if (!sd.rate.empty()) throw std::logic_error("extended_fsm_stage: a rate was sent before the standing water was settled");
      for (const std::vector<Sent>& to : into)
        for (const Sent& sd : to) if (!sd.rate.empty()) throw std::logic_error("extended_fsm_stage: a rate was sent before the standing water was settled");
      memo->into = into; memo->sent_as = sent_as; memo->far_out = far_out; memo->far_used = far_used;
      memo->merges = res.merges;   // how many lakes the standing water merged, for the record
      memo->made++;
    }
  }

  lap(ExtendedFsmTiming::STANDING);
  if (timing && timing->unit_seconds.size() != call_units.size()) {
    timing->unit_seconds.assign(call_units.size(), 0.0); timing->unit_turns.assign(call_units.size(), 0); timing->unit_events.assign(call_units.size(), 0);
    timing->unit_shed_writes.assign(call_units.size(), 0);
  }
  // THE DRY CELLS' SUMS ARE MADE HERE, ONCE: the standing water is settled, every cell has its plan, and from
  // here on the lakes' rates are asked for. Every lake that stands reads its rate from them; after this they
  // follow each change as it is made (shed_set, take_arrivals, merge_into, split).
  shed.make(net.shed_slot, net.shed_slots, call_units.size(), t,
            [&](const std::size_t c) { return together ? std::size_t(0) : static_cast<std::size_t>(net.unit_of[net.leaf_of[c]]); });
  for (int k = 0; k < nn; k++) if (run[k].active) dry_rate_read(k);
  if (timing) timing->shed_made_cells += static_cast<long>(net.shed_slots);
  lap(ExtendedFsmTiming::SHEDDING);
  bool finished = true;
  margin_on = true;
  // THE ORDER OF THE UNITS. Without other parts, as ExtendedFsm::units lists them (every unit after all that send
  // to it). With them (LakePipe), a unit is run as soon as it can be: when every unit of this part that sends
  // to it is run and what other parts send to its leaves has come; of those that can, the one of highest
  // priority (ExtendedFsm::unit_priority: the longest chain of work downstream of it, across parts, so that a unit
  // on the landscape's critical path does not queue behind work that can wait; 2026-12-25), the first in that list
  // (the lowest level first) among equals. Nothing a unit takes in depends on the order, only on the units before
  // it in the overflow: LakeSent::order and LakeSent::unit place what it is sent where the extended FSM level by level
  // placed it, so it is summed in the same order. No wait can go round: a rank waits only while none of its units
  // can be run, and the first unit of the list not yet run waits only for units of lower levels, and this
  // part has run, and sent, all of its own.
  //   THE UNITS READY TO BE RUN ARE KEPT IN A HEAP (2026-12-26). A unit is ready when every unit of this part that
  // sends to it has been run (`ahead` is 0) and nothing other parts send to its leaves is still to come (`lacking` is
  // 0). Each count falls at the event that changes it and is kept there: `ahead` when a unit that sends to it has run,
  // `lacking` when a record into one of its leaves arrives (LakePipe::arrived; asked of the pipe once a call, with
  // LakePipe::missing). A unit goes into the heap the moment it becomes ready, and the heap gives the units in the
  // order above: the highest priority, and among equals the lowest index (the first in ExtendedFsm::units); in level
  // order (LakeLevelPipe), the lowest index. Until 2026-12-26 every unit whose senders had run was asked again what it
  // lacked at every unit's turn (pipe->missing over its leaves), O(units^2) a call: 48 to 59 s of a residual of
  // 439 s on one rank on the DEM watershed (benchmark/minneopa, job 11227006). The same units in the same order, so
  // the same answer to the last bit; that the old scan takes the same unit at every turn is checked when a unit case
  // hands in an ExtendedFsmCheck and in the identity check (extended_fsm_beside), and counted there (units_differ).
  const bool                    piped = pipe && !together;
  const bool                    by_level = piped && pipe->in_level_order();
  const std::size_t             nunits = call_units.size();
  // (the identity check, ExtendedFsmResult::near: by unit, a unit of this part with per-lake clocks sends to it)
  const bool                    want_near = extended_fsm_beside_on();
  std::vector<char>             near_unit(want_near ? nunits : 0, 0);
  if (want_near) res.near.assign(static_cast<std::size_t>(nn), 0);
  std::vector<int>              ahead(piped ? nunits : 0, 0);   // by unit: units of this part that send to it, not yet run
  std::vector<std::vector<int>> below(piped ? nunits : 0);      // by unit: the units of this part it sends to
  std::vector<long>             lacking(piped ? nunits : 0, 0); // by unit: records for its leaves not yet come
  std::vector<char>             unit_state(piped ? nunits : 0, 0);   // by unit: 0 waiting, 1 ready (in the heap), 2 run
  std::vector<std::size_t>      ready;                          // a heap: the ready unit taken next at its front
  long                          free_left = 0;                  // units not yet run whose senders of this part have all run
  std::vector<int>              came;                           // what LakePipe::arrived hands back
  const auto taken_after = [&](const std::size_t a, const std::size_t b) {   // the heap's order: a is taken after b
    if (!by_level && net.unit_priority[a] != net.unit_priority[b]) return net.unit_priority[a] < net.unit_priority[b];
    return a > b;
  };
  const auto make_ready = [&](const std::size_t u) {
    unit_state[u] = 1;
    ready.push_back(u);
    std::push_heap(ready.begin(), ready.end(), taken_after);
  };
  const auto note_arrivals = [&]() {                            // records came: their units lack that much less
    came.clear();
    pipe->arrived(came);
    for (const int k : came) {
      const int u = net.unit_of[k];
      if (u < 0) continue;                                      // (a node in no unit: no unit's count holds it, as missing() asked)
      if (--lacking[static_cast<std::size_t>(u)] == 0 && ahead[static_cast<std::size_t>(u)] == 0 && unit_state[static_cast<std::size_t>(u)] == 0)
        make_ready(static_cast<std::size_t>(u));
    }
  };
  if (piped) {
    for (std::size_t u = 0; u < nunits; u++)
      for (const int k : call_units[u]) {
        const int l = net.nodes[k].spill_leaf;
        const int v = l < 0 ? -1 : net.unit_of[l];
        if (v >= 0 && static_cast<std::size_t>(v) != u) { below[u].push_back(v); ahead[static_cast<std::size_t>(v)]++; }
      }
    if (!by_level) {
      came.clear();
      pipe->arrived(came);                                      // (what came before now is in what missing() says)
      for (std::size_t u = 0; u < nunits; u++) lacking[u] = pipe->missing(call_units[u]);
    }
    for (std::size_t u = 0; u < nunits; u++)
      if (ahead[u] == 0) { free_left++; if (lacking[u] == 0) make_ready(u); }
  }
  // The order as it was taken until the heap: every unit whose senders have run is scanned, and asked what it lacks.
  // For the check alone.
  const bool scan_beside = piped && (check != nullptr || extended_fsm_beside_on());
  const auto scanned = [&]() -> std::size_t {
    std::size_t best = nunits;
    for (std::size_t u = 0; u < nunits; u++) {
      if (ahead[u] != 0 || unit_state[u] == 2) continue;
      if (by_level) return u;
      if ((best == nunits || net.unit_priority[u] > net.unit_priority[best]) && pipe->missing(call_units[u]) == 0) best = u;
    }
    return best;
  };
  const auto next_unit = [&]() -> std::size_t {
    if (free_left == 0) throw std::logic_error("extended_fsm_stage: no unit can be run, but some are not (a ring of overflow between units)");
    for (;;) {
      if (!by_level) { pipe->poll(); note_arrivals(); }
      if (scan_beside) {
        const std::size_t want = scanned(), got = ready.empty() ? nunits : ready.front();
        if (check) { check->units_held++; check->units_differ += want != got ? 1 : 0; }
        if (extended_fsm_beside_on()) extended_fsm_beside_units(want != got);
      }
      if (!ready.empty()) {
        std::pop_heap(ready.begin(), ready.end(), taken_after);
        const std::size_t u = ready.back();
        ready.pop_back();
        return u;
      }
      pipe->wait();                                             // (in level order every unit whose senders have run is ready)
    }
  };
  for (std::size_t step = 0; step < nunits; step++) {
  const std::size_t ui = piped ? next_unit() : step;
  running = static_cast<long>(ui);
  const std::vector<int>& U = call_units[ui];
  const int nU = static_cast<int>(U.size());
  if (check && piped) check->unit_order.push_back(static_cast<long>(ui));
  if (piped) { unit_state[ui] = 2; free_left--; take_unit(U, net.unit_level[ui]); }
  if (!together) order_now = 2 * net.unit_level[ui];
  lap(ExtendedFsmTiming::EXCHANGE);
  const auto unit_t0 = lap_last;
  const long unit_events0 = res.events;
  long       unit_turns = 0;
  std::vector<int> receivers;                            // this unit's leaves that are sent water
  for (const int k : U) if (!into[k].empty()) receivers.push_back(k);
  long groups_all = 0;
  for (const int k : U) groups_all += run[k].ng == 0 ? 0 : static_cast<long>(run[k].ng) - 1;
  long turns_from_outside = 0;
  for (const int l : receivers) for (const Sent& sd : into[l]) turns_from_outside += static_cast<long>(sd.rate.changes() + sd.lump.size());
  long cells_all = 0;
  for (const int k : U) if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0) cells_all += static_cast<long>(net.nodes[k].cells.size());
  const long guard_max = 40L * (groups_all + nU) + 200L + 4L * turns_from_outside + 8L * cells_all;
  bool finished_unit = false;
  t = 0.0;
  rules.begin_unit();
  for (const int k : U) leaves_unit[k] = outside(k, U) ? 1 : 0;
  act.clear();
  for (int q = 0; q < nU; q++) { place_in_unit[U[q]] = q; if (run[U[q]].active) act.push_back(U[q]); }
  std::vector<int> senders;                              // this unit's nodes whose overflow leaves it: the map's, fixed for the call
  for (const int k : U) if (leaves_unit[k]) senders.push_back(k);
  std::vector<int> at_event;                             // step (4): the lakes as they were when the clock was moved
  const auto check_list = [&]() {                        // ExtendedFsmCheck: the active list, from the unit's nodes
    std::size_t q = 0;
    bool        same = true;
    for (const int k : U) {
      if (run[k].active) { same = same && q < act.size() && act[q] == k; q++; }
      else same = same && spill[k] == 0.0 && in_others[k] == 0.0 && dest[k] == -1 && partner[k] == -1;
    }
    check->lists++;
    if (!same || q != act.size()) check->lists_differ++;
  };
  // The rates other units send in, as they stand at t; and outside_next, the moment up to which they stand:
  // the earliest at which one of them gives way to its next, or begins. One function, so that what is added
  // and until when it holds are read from the same entries.
  double     outside_next = never;
  const auto add_from_outside = [&]() {
    outside_next = never;
    for (const int l : receivers)
      for (Sent& sd : into[l]) {
        sd.rate.settle(t);
        outside_next = std::min(outside_next, sd.rate.next(t));
        if (!sd.rate.begun(t)) continue;
        const int a = active_over(l);
        if (a >= 0) { const double sent = sd.rate.now(t); run[a].in += sent; in_others[a] += sent; }
      }
  };
  // THE ONE PLACE THE CLOCK OF A UNIT'S RUN IS MOVED. What other units send is part of what the spills are
  // made from, and it changes with time alone: the spills stand only up to outside_next.
  const auto clock_to = [&](const double now) {
    t = now;
    if (t >= outside_next) rules.spills_changed();
  };
  // WHAT EACH FULL LAKE SENDS ON, with dest and partner as they stand: found by going round until
  // no spill moves. One definition, for the rules and for the passing-on below.
  const auto spills_passes = [&]() {
    // Where no full lake spills into a lake of this unit, the first round is the answer: a second
    // would add the same numbers and find nothing moved.
    bool within = false;
    for (const int k : act) if (run[k].regime == FULL && dest[k] >= 0) within = true;
    for (int pass = 0; pass <= nU; pass++) {
      bool moved = false;
      for (const int k : act) { run[k].in = 0.0; in_others[k] = 0.0; }
      add_from_outside();
      for (const int k : act)
        if (run[k].regime == FULL && dest[k] >= 0) {
          run[dest[k]].in += spill[k];
          if (partner[dest[k]] != k) in_others[dest[k]] += spill[k];
        }
      for (const int k : act) {
        if (run[k].regime != FULL) continue;
        rate_last[k] = pooled(k);
        const double s = std::max(0.0, rate_last[k] - run[k].in + in_others[k]);
        if (std::fabs(s - spill[k]) > 1e-12 * (1.0 + std::fabs(s))) moved = true;
        spill[k] = s;
      }
      if (!moved || !within) break;
    }
  };
  // SPILLS. Each full lake hands on its surplus to the lake that holds the leaf the map names.
  // Two full neighbors name each other: each then hands on only what it has WITHOUT the other's
  // spill (partner[k]), or the same water would go round between them; whether the pair rises
  // as one lake is decided by the rules from what the two have together. A longer ring of full lakes
  // with nothing to merge into sends its water to the ocean.
  // dest: the lake of THIS unit that takes k's overflow; -1 the ocean; -2 another unit (kept in `into`)
  // Made from nothing each time: every number of it that an active lake holds is written here.
  const auto spills_now = [&]() {
    for (const int k : act) { run[k].in = 0.0; spill[k] = 0.0; }
    set_targets(act, nU);
    spills_passes();
  };
  // ExtendedFsmCheck: the spills that stand, against making them again.
  std::vector<double> held_real;
  std::vector<int>    held_int;
  const auto check_spills = [&]() {
    held_real.clear(); held_int.clear();
    for (const int k : act) {
      held_real.insert(held_real.end(), {run[k].in, in_others[k], spill[k], run[k].regime == FULL ? rate_last[k] : 0.0});
      held_int.insert(held_int.end(), {dest[k], partner[k]});
    }
    spills_now();
    bool        same = true;
    std::size_t i = 0;
    for (const int k : act) {
      same = same && held_real[4 * i] == run[k].in && held_real[4 * i + 1] == in_others[k] && held_real[4 * i + 2] == spill[k] &&
             held_real[4 * i + 3] == (run[k].regime == FULL ? rate_last[k] : 0.0) && held_int[2 * i] == dest[k] && held_int[2 * i + 1] == partner[k];
      i++;
    }
    check->spills_held++;
    if (!same) check->spills_differ++;
  };
  // A full lake and the neighbor it shares a saddle with are both full, and together they gain
  // water (what each has without the other's spill, summed): they become one lake.
  const auto would_merge = [&](const int k) {
    const LakeNode& nd = net.nodes[k];
    const int       o = nd.neighbor, p = nd.parent;
    if (o < 0 || p < 0 || !run[o].active || run[o].regime != FULL || net.nodes[o].parent != p || !nd.contained ||
        !net.nodes[o].contained) return false;
    // The lake they would make has just split at this very moment, because as one lake it could not
    // hold its saddle: they are two until something changes (or a lump is handed over).
    if (split_at[p] == t && !(run[k].carry > 0.0 || run[o].carry > 0.0)) return false;
    const double both = (pooled(k) - run[k].in + in_others[k]) + (pooled(o) - run[o].in + in_others[o]);
    return both > 0.0 || run[k].carry > 0.0 || run[o].carry > 0.0;
  };
  // THE RULES OF ONE LAKE, AT THIS INSTANT: a lump over its sill, a merge, a regime that the present rates no
  // longer allow. True if one of them applied: the lake, or the list of lakes, is then no longer what it was.
  // `look_only`: nothing is done; true if a rule WOULD apply. The conditions are written once, here, for both.
  const auto rules_of = [&](const int k, const bool look_only) -> bool {
    Run&            r  = run[k];
    const LakeNode& nd = net.nodes[k];
    bool            fired = false;
    // a lump over the sill
    if (r.W > cap_of(k) * (1.0 + 1e-14) + 1e-9 && r.mg == r.gs) {
      if (look_only) return true;
      r.carry += r.W - cap_of(k); r.W = cap_of(k); set_regime(k, FULL); fired = true;
    }
    if (r.regime == MOVING && r.mg == r.gs && r.W >= cap_of(k) - 1e-9 && pooled(k) > 0.0) {
      if (look_only) return true;
      r.W = cap_of(k); set_regime(k, FULL); res.spills++; fired = true;
    }
    if (r.regime == FULL) {
      // merge: this lake and the neighbor it shares a saddle with are both full
      if (would_merge(k)) {
        if (look_only) return true;
        merge_into(nd.parent, k, nd.neighbor);
        return true;
      }
      if (r.carry > 0.0) {
        if (look_only) return true;
        const int j = dest[k];
        if (j == -2) sent_of(k).lump.push_back({t, r.carry});
        else if (j < 0) r.to_ocean += r.carry;
        else { if (clocks) touch_fn(j); run[j].W += r.carry; relevel(j); }   // (with clocks: j's water up to now first)
        r.carry = 0.0;
        return true;
      }
      if (pooled(k) < 0.0) {
        if (look_only) return true;
        set_regime(k, MOVING); fired = true;
      }
    } else if (r.regime == STAYING) {
      double aq = 0.0, aland = 0.0, aopen = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        aq += net.area[c] * inflow[c]; aland += net.area[c] * net.land[c]; aopen += net.area[c] * over_rate(k, c);
      });
      const double below = lake_without_ground(k);
      // The ground's balance at the land rate, counted exactly as partition counts it (surplus
      // less lack over full cells): below zero the lake cannot hold every cell at its surface
      // and the cells are groundwater again, each on its own; no margin at the boundary.
      double balance = below;
      group(k, r.mg, [&](const std::size_t c) { balance += net.area[c] * (inflow[c] - net.land[c]); });
      // more reaches it than open water takes: it goes under. Ground at the sill has one rate,
      // so it is either gone over (the lake spills what is left) or it comes off the surface.
      // A MERGED LAKE THAT CANNOT HOLD ITS SADDLE IS TWO LAKES (Andy and Claude, 2026-12-22). A lake
      // made of two parts comes down as one lake to its saddle (the split level), and may rest on
      // the saddle ground. While it can hold that ground at its surface, water crosses the saddle
      // and it is one lake still. When it cannot, nothing crosses: it becomes its two parts, each
      // at its own sill with all its water, and each goes its own way from this moment. A gaining
      // part holds its own sill ground first and sends on what is left; a losing part falls.
      //   Until then such a lake went on as ONE lake that GIVES: it pooled the parts' balances
      // first and gave the saddle ground what was left, as long as anything was left, and split
      // only when nothing was. So the saddle cell got a trickle when the pooled rate was a hair
      // above zero and all it needed when it was a hair below. On the Minneopa watershed from a
      // saturated start one such cell ended a stage at its surface or 3.4 cm of stored water
      // below it on alternate iterations and the solve could not settle
      // (benchmark/minneopa/results.txt, sections 4 and 5).
      //   The lake stands AT the split level here (a ground above it is given to and let go as
      // before, and the lake splits when it has fallen to the level), so the parts' volumes at
      // their sills are exactly its water. split_at: the parts do not merge again at this same
      // moment (would_merge), because this balance has just said that as one lake they cannot stay.
      //   The saddle ground is LET GO first, as a lake lets go of any ground it has nothing for
      // (partition): its cells go on from their surface, each on its own path, and what they shed
      // reaches the part they lie in. (Left held, they belonged to no lake and to no path: their
      // inflow went nowhere, and the part they lie in fell where it should have stayed full.)
      if (balance < 0.0 && zg(k, r.mg) <= r.floor + tie) {
        if (look_only) return true;
        group(k, r.mg, [&](const std::size_t c) {
          reach(c); LakeCellState& cs = open(c); cs.held = 0; cs.base_t = t; cs.S = cs.surf; cs.give = 0.0; cs.pin = 0; plan(c);
        });
        split_at[k] = t; split(k);
        return true;
      }
      if (balance < 0.0) {
        if (look_only) return true;
        set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN; fired = true;
      } else if (aq + below > aopen || aopen <= aland) {
        if (look_only) return true;
        group(k, r.mg, [&](const std::size_t c) { reach(c); LakeCellState& cs = open(c); cs.wet = 1; cs.held = 0; });
        went_under(k, r.mg);
        r.mg++; set_regime(k, MOVING); fired = true;
      }
    } else if (r.regime == GIVING) {
      // Shared out again whenever the lake's rate is no longer the one it was shared out at
      // (a cell of the ground has reached its surface, or the lake's own inflow has changed).
      if (!(pooled(k) == r.R_at) || sheet_due(k)) {
        if (look_only) return true;
        partition(k);
        return true;
      }
    }
    return fired;
  };
  // What this unit sends to another, from this moment: noted whenever it changes.
  const auto note_send = [&](const int k) {
    const double now = (run[k].active && run[k].regime == FULL) ? spill[k] : 0.0;
    if (now == 0.0 && (net.nodes[k].spill_far >= 0 ? !far_used[k] : sent_as[k] < 0)) return;
    Sent& sd = sent_of(k);
    if (now != sd.last || sd.rate.empty()) { sd.rate.note(t, now); sd.last = now; }
  };
  const auto note_sends = [&]() {
    for (const int k : senders) note_send(k);
  };
  // How long until a rising or falling lake reaches the top or the bottom of the ground it is on, at the rate R.
  const auto next_event_of = [&](const int k, const double R) {
    const Run& r = run[k];
    if (R > 0.0) return std::max(0.0, (volume_at(k, top_of(k, r.mg), r.mg) - r.W) / R);
    if (R < 0.0 && r.mg > 0) {
      const double bot = std::max(zg(k, r.mg - 1), r.floor);
      return std::max(0.0, (r.W - volume_at(k, bot, r.mg)) / (-R));
    }
    return std::numeric_limits<double>::infinity();
  };
  // The next moment at which what another unit sends changes, or it hands over a lump: no later than dt.
  const auto next_from_outside = [&](double dt) {
    for (const int l : receivers)
      for (const Sent& sd : into[l]) {
        dt = std::min(dt, std::max(0.0, sd.rate.next(t) - t));
        if (sd.li < sd.lump.size()) dt = std::min(dt, std::max(0.0, sd.lump[sd.li].t - t));
      }
    return dt;
  };
  // Cells that reached their surface by now: their shedding joins their lake's rate. noted(k): for each
  // such lake. THE ONE PLACE TIME PASSES AN ARRIVAL: it is called wherever the clock is moved.
  const auto take_arrivals = [&](auto&& noted) {
    shed.advance(ui, t, [&](const std::size_t c) {
      if (timing) timing->shed_arrivals++;
      const int k = active_over(net.leaf_of[c]);
      if (k >= 0) { dry_rate_read(k); noted(k); }
    });
  };
  const auto no_note = [](const int) {};
  // No later than dt: the moment the next cell of the unit reaches its surface and starts to shed.
  const auto before_next_arrival = [&](const double dt) {
    const double at = shed.next(ui);
    if (timing) timing->shed_waiting_most = std::max(timing->shed_waiting_most, static_cast<long>(shed.waiting(ui)));
    if (check) {                                             // ExtendedFsmCheck: the same moment, from the cells
      double from_cells = never;
      for (const int k : U) {
        if (!run[k].active || run[k].ng == 0) continue;
        const auto& cl = net.nodes[k].cells;
        for (std::size_t q = run[k].g0[run[k].mg]; q < cl.size(); q++)
          if (shed.arrives(cl[q]) > t) from_cells = std::min(from_cells, shed.arrives(cl[q]));
      }
      check->nexts++;
      if (from_cells != at) check->nexts_differ++;
    }
    return at < never ? std::min(dt, std::max(0.0, at - t)) : dt;
  };
  // THE PLAIN PATH, for a unit whose one lake is full (made unit-scope functions on 2026-12-26, branch efsm-clocks, so
  // that the extended FSM with per-lake clocks calls the same functions as the turn; nothing in them changed).
  bool   moved_on = false;                                // (the turn: did a quiet moment move the clock)
  double lump_at  = never;                                // the first lump still to come to the plain lake
  // THE PLAIN MOMENTS (2026-12-23). A unit at the foot of a chain of lakes is, as a rule, ONE lake that is
  // full, and what happens to it is that the rate it is sent changes: every change of a rate anywhere
  // upstream comes down through every full lake below. On the Minneopa watershed run to equilibrium on 16
  // ranks, the rank that held the 89 units at the foot of the chains took 636 million quiet moments, 2,288
  // for each call on each unit; in 99.99 % the unit had one active lake, and in 99.6 % a rate sent in
  // changed, no cell arrived and no lump was due (benchmark/minneopa/results.txt, section 43). Such
  // moments are taken here one after another without going back to the loop below, and each is the SAME
  // moment: the same numbers, added in the same order, through the same functions where there is one
  // (clock_to, would_merge, note_send). What does not change from one of them to the next is read once
  // and held aside: the lake's rate without what it is sent (pooled_own), when the unit's next cell
  // arrives, where the lake sends; its time under water and what it has sent to the ocean are added to
  // in place and written back at the end.
  //   by stretch   the unit has one active lake and it is full (`plain`)
  //   by moment    the next moment comes before the unit's next cell arrives, before the first lump still
  //                to come is handed over (lump_at: lumps are taken only by the rules, so it stands for
  //                the stretch) and before the stage ends; if not, nothing of that moment has been
  //                touched and the full moment below takes it (NOT_PLAIN)
  // What they do not do, because for such a moment the full one does nothing there: take arrivals (none
  // is due before the next one), hand a lump to the rules (none is due before lump_at), go over other
  // lakes (there is none).
  enum { WENT_ON, NOT_PLAIN, TO_RULES };
  // `most`: no more moments than this (ExtendedFsmCheck takes them one at a time). WENT_ON: that many were taken.
  const auto plain_moments = [&](const int k, const long most) -> int {
    const double stage_end = tau * (1.0 - 1e-15);
    const double at = shed.next(ui);
    double       own = 0.0, clock_k = 0.0, ocean_k = 0.0, spill_k = 0.0;   // read when the first moment proves plain
    bool         to_ocean = false, sends = false;
    long         done = 0;
    int          how = WENT_ON;
    while (done < most) {
      double dt = tau - t;                                // (2) the next moment: as next_from_outside and before_next_arrival
      for (const Sent* const sd : q_feed) dt = std::min(dt, std::max(0.0, sd->rate.next(t) - t));
      if (lump_at < never) dt = std::min(dt, std::max(0.0, lump_at - t));
      if (at < never) dt = std::min(dt, std::max(0.0, at - t));
      if (!(dt > 0.0)) { how = NOT_PLAIN; break; }
      const double t_new = t + dt;
      if (at <= t_new || lump_at <= t_new || t_new >= stage_end) { how = NOT_PLAIN; break; }   // a cell arrives, a lump is due, or the stage ends
      if (done == 0) {
        own = pooled_own(k); clock_k = clock[k]; ocean_k = run[k].to_ocean; spill_k = spill[k];
        to_ocean = dest[k] == -1; sends = leaves_unit[k] != 0;
      }
      clock_k += dt;                                      // (3) to that moment
      if (to_ocean) ocean_k += spill_k * dt;
      clock_to(t_new);
      done++;
      bool reached = false;                               // what other units send now
      for (std::size_t f = 0; f < q_feed.size(); f++) {
        Sent& sd = *q_feed[f];
        sd.rate.settle(t);
        const double now = sd.rate.now(t);
        if (now != q_fed_amount[f]) { q_fed_amount[f] = now; if (q_fed_to[f] >= 0) reached = true; }
      }
      if (!reached) continue;
      double in = 0.0, in_o = 0.0;                        // (1) the lake, from what it is sent, in the feeds' order
      for (std::size_t f = 0; f < q_feed.size(); f++) {
        const Sent& sd = *q_feed[f];
        if (q_fed_to[f] < 0 || !sd.rate.begun(t)) continue;
        in += sd.rate.now(t); in_o += sd.rate.now(t);
      }
      if (in != run[k].in || in_o != in_others[k]) rules.spills_changed();
      run[k].in = in; in_others[k] = in_o;
      const double rate = own + in;                       // pooled(k)
      rate_last[k] = rate;
      const double sp = std::max(0.0, rate - in + in_o);
      if (sp != spill_k) { spill_k = sp; spill[k] = sp; }
      if (rate < 0.0 || would_merge(k)) { how = TO_RULES; break; }   // it would fall or merge: the rules
      if (sends) note_send(k);
    }
    if (done > 0) {
      clock[k] = clock_k; run[k].to_ocean = ocean_k;
      moved_on = true;
      if (timing) { timing->quiet_moments += done; timing->quiet_plain += done; }
    }
    return how;
  };
  // THE WINDOWS (2026-12-23; benchmark/minneopa/results.txt, sections 44 and 45). A run of plain moments is one
  // thing to a full lake: it needs how long the run was (its time under water), the integral of what it sent
  // (to the ocean), what holds at its end, whether its rate went below nothing on the way and when first,
  // and what to hand on. None of that needs a change of the rate it is sent as a moment of its own, so the
  // run is taken at once, as far as it goes before `bound`: the unit's next cell arriving, the next lump,
  // the end of the stage. Those are the lake's own events and each ends a window; every change before
  // them is honored at its own moment, by the series (LakeSeries), not by a turn of this loop.
  //   ONE FEED   the lake takes the changes ahead a stretch at a time (the feed's changes in one of its
  //              pieces): the least of the stretch says whether the lake would fall in it (exact: its rate
  //              rises with what it is sent, and the test is the plain moment's own, own + sent < 0); if
  //              so the stretch ends before the first change at which it would, and that change is left to
  //              plain_moments, which hands it to the rules. What the lake sends on is a WINDOW on the
  //              entries the feed's piece shows, with the lake's rate added to the offset: nothing is
  //              written down again. Its integral comes from the feed's (reader 2).
  //   SEVERAL    what they send together is written down once, change by change (reader 1), as entries of
  //              the lake's own under its rate as the offset, and the test is made at every change on the
  //              way. A lake below that has this one feed stands on those entries. (A feed that holds
  //              lumps only and no rate is no feed here.)
  // WHERE EACH NUMBER IS DECIDED AND WHERE IT IS USED: what the lake is sent at a moment is decided by the
  // feed's series and read from it for that moment (the same entries, not a copy at chosen times); what the
  // lake sends is decided here as value_of(own + offset, entry) and read by the lake below from the piece
  // written here, through the same value_of.
  // It leaves the extended FSM at the last change it took, as plain_moments would after that many moments, to
  // rounding: the lake's time under water and what it sent to the ocean are one product and one difference
  // of running sums where they were sums of steps, and what it sends is (own + offset) + entry where it was
  // ((own + sent) - sent) + sent. Returns the changes taken.
  std::vector<LakeSeries::Place> q_place;
  std::vector<double>            q_sent, q_next;
  const auto windows = [&](const int k) -> long {
    // (A feed may hold lumps only and no rate: what another part handed over before it ran the unit. It
    // has no change to take, so a lake with one feed that does hold a rate is a lake with one feed.)
    std::size_t reach = 0, with_rate = 0, only = 0;
    for (std::size_t f = 0; f < q_feed.size(); f++) {
      if (q_fed_to[f] >= 0) reach++;
      if (!q_feed[f]->rate.empty()) { with_rate++; only = f; }
    }
    if (reach == 0 || with_rate == 0 || would_merge(k)) return 0;
    const double bound = std::min({shed.next(ui), lump_at, tau * (1.0 - 1e-15)});
    const double own = pooled_own(k);
    const bool   to_ocean = dest[k] == -1, sends = leaves_unit[k] != 0;
    long         took = 0, stretches = 0;
    bool         wrote = false;
    double       t_now = t, in_now = run[k].in, send_now = spill[k], ocean = run[k].to_ocean;
    for (Sent* const sd : q_feed) sd->rate.settle(t);
    if (with_rate == 1 && q_fed_to[only] >= 0) {
      LakeSeries&         feed = q_feed[only]->rate;
      LakeSeries::Stretch s;
      while (feed.ahead(t_now, bound, s)) {
        // The least of the stretch, for the two questions below. The smallest amount of ALL the entries the
        // piece stands on is no more than the stretch's: where that already answers both with no, it is the
        // answer (the value rises with the amount); only otherwise is the stretch's own least looked up.
        const double off = feed.offset(s);
        double       low = feed.on(s)->least;
        if (off + low < 0.0 || own + LakeSeries::value_of(off, low) < 0.0) low = feed.low(s);
        if (off + low < 0.0) {                            // the feed's piece sends nothing somewhere in it: left to the moments
          if (timing) timing->quiet_refused++;
          break;
        }
        const bool falls = own + LakeSeries::value_of(off, low) < 0.0;
        if (falls) s.hi = feed.first(s, [&](const double sent) { return own + sent < 0.0; });
        if (s.hi > s.lo) {
          const double t_first = feed.time(s, s.lo), t_last = feed.time(s, s.hi - 1);
          if (to_ocean) ocean += send_now * (t_first - t_now) + own * (t_last - t_first) + feed.integral(s);
          if (sends) { sent_of(k).rate.window(feed, s, own + off); wrote = true; }
          stretches++;
          feed.take(s, s.hi - 1);
          in_now = feed.value(s, s.hi - 1);
          send_now = LakeSeries::value_of(own + off, feed.on(s)->at[s.hi - 1].amount);
          took += static_cast<long>(s.hi - s.lo);
          t_now = t_last;
        }
        if (falls) break;
      }
      if (timing && took > 0) { timing->quiet_viewed += took; timing->quiet_stretches += stretches; }
    } else {
      // What each feed sends now (q_sent; nothing for one that does not reach the lake) and when it next
      // changes (q_next). A change is taken by `change`: the sum is of ALL the feeds' amounts, in the feeds'
      // order, as a plain moment makes it. THE FEED THAT CHANGES NEXT IS FOLLOWED through its changes for
      // as long as no other feed changes and the bound is not reached (a stretch of it): only its amount is
      // another number from one change to the next. (On the Minneopa run the same feed sends 18 changes in
      // a row on average: benchmark/minneopa/results.txt, section 45.) Where two feeds change at one and
      // the same moment, every feed is settled at that moment and the sum made once.
      const std::size_t nf = q_feed.size();
      q_place.resize(nf); q_sent.resize(nf); q_next.resize(nf);
      for (std::size_t f = 0; f < nf; f++) {
        const LakeSeries& feed = q_feed[f]->rate;
        q_sent[f] = (q_fed_to[f] >= 0 && feed.begun(t)) ? feed.now(t) : 0.0;
        q_next[f] = feed.next(t);
      }
      Sent* out = nullptr;
      const auto change = [&](const double at, const double in) {   // the lake is sent `in` from the moment `at`
        if (to_ocean) ocean += send_now * (at - t_now);
        t_now = at; took++;
        if (in != in_now) {
          in_now = in; send_now = LakeSeries::value_of(own, in);
          if (sends) { if (!out) out = &sent_of(k); out->rate.note(at, in, own); wrote = true; }
        }
      };
      for (;;) {
        std::size_t lead = 0;
        double      at = never, other = never;            // when the first feed changes next, and when the first of the others does
        for (std::size_t f = 0; f < nf; f++) {
          if (q_next[f] < at) { other = at; at = q_next[f]; lead = f; }
          else if (q_next[f] < other) other = q_next[f];
        }
        if (!(at < bound)) break;
        if (other == at) {                                // two feeds change at this moment
          double in = 0.0;
          for (std::size_t f = 0; f < nf; f++) {
            LakeSeries& feed = q_feed[f]->rate;
            q_place[f] = feed.place();
            feed.settle(at);
            if (q_fed_to[f] >= 0 && feed.begun(at)) in += feed.now(at);
          }
          if (own + in < 0.0) {                           // it would fall at this change: nothing of it is taken
            for (std::size_t f = 0; f < nf; f++) q_feed[f]->rate.place(q_place[f]);
            break;
          }
          change(at, in);
          for (std::size_t f = 0; f < nf; f++) {
            const LakeSeries& feed = q_feed[f]->rate;
            q_sent[f] = (q_fed_to[f] >= 0 && feed.begun(at)) ? feed.now(at) : 0.0;
            q_next[f] = feed.next(at);
          }
          continue;
        }
        LakeSeries&         feed = q_feed[lead]->rate;
        LakeSeries::Stretch s;
        if (!feed.ahead(t_now, std::min(bound, other), s)) throw std::logic_error("extended_fsm_stage: a feed's next change is not ahead of its place");
        const bool  reaches = q_fed_to[lead] >= 0;
        std::size_t e = s.lo;
        for (; e < s.hi; e++) {
          const double sent = reaches ? feed.value(s, e) : 0.0;
          double       in = 0.0;
          for (std::size_t f = 0; f < nf; f++) in += f == lead ? sent : q_sent[f];
          if (own + in < 0.0) break;                      // it would fall at this change: nothing of it is taken
          change(feed.time(s, e), in);
          q_sent[lead] = sent;
        }
        if (e > s.lo) feed.take(s, e - 1);
        q_next[lead] = feed.next(t_now);
        if (e < s.hi) break;
      }
      if (timing && took > 0) timing->quiet_merged += took;
    }
    if (took == 0) return 0;
    clock[k] += t_now - t; run[k].to_ocean = ocean;
    clock_to(t_now);
    for (std::size_t f = 0; f < q_feed.size(); f++) q_fed_amount[f] = q_feed[f]->rate.now(t_now);
    if (in_now != run[k].in || in_now != in_others[k]) rules.spills_changed();
    run[k].in = in_now; in_others[k] = in_now;
    rate_last[k] = own + in_now;
    spill[k] = send_now;
    if (wrote) sent_of(k).last = send_now;
    moved_on = true;
    if (timing) timing->quiet_windows++;
    return took;
  };
  // A PLAIN STRETCH, AS THE EXTENDED FSM TAKES IT: the windows as far as they go, then the moment they stopped before
  // (it is not plain, or the lake would fall at it: plain_moments says which). Where the windows took
  // nothing, plain_moments takes every plain moment there is, one after another, as before the windows.
  const auto plain_stretch = [&](const int k) -> int {
    for (;;) {
      const long took = windows(k);
      const int  how = plain_moments(k, took > 0 ? 1 : std::numeric_limits<long>::max());
      if (how != WENT_ON) return how;
    }
  };
  // ExtendedFsmCheck: what a moment leaves, and one plain moment held against the full one from the same state.
  struct Left {
    double t = 0.0, clock = 0.0, to_ocean = 0.0, in = 0.0, in_o = 0.0, rate = 0.0, spill = 0.0, sent_last = 0.0;
    bool stands = false, moved = false;
    std::vector<LakeSeries::Place> place;
    std::vector<double>            amount;
    LakeSeries::Mark               mark;                  // where what the unit sends ended
    std::vector<LakeFlow>          sent;                  // what the unit sends, change by change, after `since`
  };
  const auto left_now = [&](const int k, const LakeSeries::Mark* const since) {
    Left L;
    L.t = t; L.clock = clock[k]; L.to_ocean = run[k].to_ocean; L.in = run[k].in; L.in_o = in_others[k]; L.rate = rate_last[k]; L.spill = spill[k];
    L.stands = rules.spills_stand(); L.moved = moved_on;
    for (const Sent* const sd : q_feed) L.place.push_back(sd->rate.place());
    L.amount = q_fed_amount;
    const bool has = net.nodes[k].spill_far >= 0 ? far_used[k] != 0 : sent_as[k] >= 0;
    if (has) {
      const Sent& sd = net.nodes[k].spill_far >= 0 ? far_out[k] : into[net.nodes[k].spill_leaf][sent_as[k]];
      L.mark = sd.rate.mark(); L.sent_last = sd.last;
      if (since) sd.rate.each_change([&](const double at, const double amount) { L.sent.push_back({at, amount}); }, *since);
    }
    return L;
  };
  const auto put_back = [&](const int k, const Left& L, const int sent_as_was, const char far_used_was) {
    t = L.t; clock[k] = L.clock; run[k].to_ocean = L.to_ocean; run[k].in = L.in; in_others[k] = L.in_o; rate_last[k] = L.rate; spill[k] = L.spill;
    moved_on = L.moved;
    if (L.stands) rules.spills_made();
    for (std::size_t f = 0; f < q_feed.size(); f++) q_feed[f]->rate.place(L.place[f]);
    q_fed_amount = L.amount;
    if (net.nodes[k].spill_far >= 0) {
      far_out[k].rate.cut(L.mark); far_out[k].last = L.sent_last; far_used[k] = far_used_was;
    } else if (sent_as[k] >= 0) {
      std::vector<Sent>& to = into[net.nodes[k].spill_leaf];
      if (sent_as_was < 0) { to.pop_back(); sent_as[k] = -1; }
      else { to[sent_as[k]].rate.cut(L.mark); to[sent_as[k]].last = L.sent_last; }
    }
  };
  const auto same_left = [](const Left& a, const Left& b) {
    const auto eq = [](const double x, const double y) { return x == y || (x != x && y != y); };
    bool sent = a.sent.size() == b.sent.size();
    for (std::size_t i = 0; sent && i < a.sent.size(); i++) sent = eq(a.sent[i].t, b.sent[i].t) && eq(a.sent[i].amount, b.sent[i].amount);
    return eq(a.t, b.t) && eq(a.clock, b.clock) && eq(a.to_ocean, b.to_ocean) && eq(a.in, b.in) && eq(a.in_o, b.in_o) && eq(a.rate, b.rate) &&
           eq(a.spill, b.spill) && sent && eq(a.sent_last, b.sent_last) &&
           a.stands == b.stands && a.moved == b.moved && a.place == b.place && a.amount == b.amount;
  };
  // ExtendedFsmCheck: A PLAIN STRETCH TAKEN WITH WINDOWS, HELD AGAINST THE SAME STRETCH TAKEN MOMENT BY MOMENT from
  // the same state. The moments first (plain_moments, every one of them), put back, then the stretch as
  // the extended FSM takes it; the extended FSM goes on from the second. The two must leave the SAME, to the last
  // bit: the moment, what the lake is sent, its rate, the place in every rate sent in and its amount, whether the
  // rules must take the next moment, whether the spills stand. They may differ BY ROUNDING in: the lake's
  // time under water, what it sent to the ocean, what it sends, and what the unit sends read change by
  // change (as two rates in time: at every moment either changes, what each then sends). The largest such
  // difference is kept twice: as a share of the size of what was added (the lake's own rate and what it
  // sends: `window_worst`), and as a share of the number itself (`window_worst_of_value`; where a lake's
  // own rate and what it is sent nearly cancel, this one is large for the same difference).
  const auto held_stretch = [&](const int k) -> int {
    const Left   before = left_now(k, nullptr);
    const int    sent_as_was = sent_as[k];
    const char   far_used_was = far_used[k];
    const double own = std::fabs(pooled_own(k));
    const int    how_moments = plain_moments(k, std::numeric_limits<long>::max());
    const Left   m = left_now(k, &before.mark);
    put_back(k, before, sent_as_was, far_used_was);
    const long   windows_before = timing ? timing->quiet_windows : 0;
    const int    how = plain_stretch(k);
    const Left   w = left_now(k, &before.mark);
    if (m.t == before.t && w.t == before.t && how == how_moments) return how;   // nothing was taken either way
    const auto eq = [](const double x, const double y) { return x == y || (x != x && y != y); };
    check->windows_held++;
    if (timing && timing->quiet_windows > windows_before) check->windows_taken++;
    if (!(eq(m.t, w.t) && eq(m.in, w.in) && eq(m.in_o, w.in_o) && eq(m.rate, w.rate) && m.stands == w.stands && m.moved == w.moved &&
          m.place == w.place && m.amount == w.amount && how == how_moments))
      check->windows_differ++;
    const auto apart = [&](const double x, const double y, const double size) {
      const double d = std::fabs(x - y);
      if (!(d > 0.0)) return;
      check->window_worst = std::max(check->window_worst, d / size);
      check->window_worst_of_value = std::max(check->window_worst_of_value, d / std::max(std::fabs(x), std::fabs(y)));
    };
    apart(m.clock, w.clock, std::max(std::fabs(m.clock), std::fabs(w.clock)));
    apart(m.to_ocean, w.to_ocean, std::max(std::fabs(m.to_ocean), std::fabs(w.to_ocean)));
    apart(m.spill, w.spill, own + std::max(std::fabs(m.spill), std::fabs(w.spill)));
    apart(m.sent_last, w.sent_last, own + std::max(std::fabs(m.sent_last), std::fabs(w.sent_last)));
    double      sends_m = before.sent_last, sends_w = before.sent_last;
    std::size_t i = 0, j = 0;
    while (i < m.sent.size() || j < w.sent.size()) {
      const double at = std::min(i < m.sent.size() ? m.sent[i].t : never, j < w.sent.size() ? w.sent[j].t : never);
      while (i < m.sent.size() && m.sent[i].t == at) sends_m = m.sent[i++].amount;
      while (j < w.sent.size() && w.sent[j].t == at) sends_w = w.sent[j++].amount;
      apart(sends_m, sends_w, own + std::max(std::fabs(sends_m), std::fabs(sends_w)));
      check->window_changes++;
    }
    return how;
  };
  lap(ExtendedFsmTiming::UNIT_SETUP);
  clocks = extended_fsm_clocks().for_unit(U.size());
  sheet_in_unit = false;
  if (timing) { if (clocks) timing->clock_units++; else timing->turn_units++; }
  const bool near_now = want_near && (clocks || near_unit[ui] != 0);
  if (clocks) {
  // ======== THE UNIT WITH PER-LAKE CLOCKS (ExtendedFsmClocks) ========
  // The unit has one moment, t, the moment of the event taken now; each lake has its own clock tk[k] <= t. At each
  // moment: (a) the events due at it are taken (cells that reach their surface, lakes' own events, lumps and changes
  // of what other units send), each touching only the lakes it concerns; (b) settle_now: where the unit's water goes
  // (spills), then the rules of the lakes touched, in the unit's order, to the first that applies, again until none
  // does, as the turn's rounds do; (c) the sending of the lakes touched is noted and their next events queued. A lake
  // no event concerns is not looked at, and its clock stays where it was.
  //   THE EVENTS, each with its own moment, from where it is decided: a lake's own event (the level at the top or the
  // bottom of its ground) from its water and its rate when it was last touched (rekey); a cell's arrival at its
  // surface from its plan (LakeShedding's waiting cells); what another unit sends from that unit's series; the end of
  // the stage. One queue for the lakes, one for the feeds.
  struct Feed { int l; std::size_t i; };
  struct Due { double at; int place, k; long ver; };
  struct FeedDue { double at; int f; char lump; };
  const auto due_later  = [](const Due& a, const Due& b) { return a.at > b.at || (a.at == b.at && a.place > b.place); };
  const auto feed_later = [](const FeedDue& a, const FeedDue& b) { return a.at > b.at || (a.at == b.at && a.f > b.f); };
  std::vector<Feed>    feeds;                            // what other units send to this unit's leaves, in the receivers' order
  for (const int l : receivers) for (std::size_t i = 0; i < into[l].size(); i++) feeds.push_back({l, i});
  const auto feed_sd = [&](const int f) -> Sent& { return into[feeds[f].l][feeds[f].i]; };
  std::vector<Due>     lake_q;
  std::vector<FeedDue> feed_q;
  const auto feeds_due = [&]() {                         // every feed's next change and next lump, from where its reader stands
    feed_q.clear();
    for (int f = 0; f < static_cast<int>(feeds.size()); f++) {
      Sent& sd = feed_sd(f);
      sd.rate.settle(t);
      const double nx = sd.rate.next(t);
      if (nx < never) feed_q.push_back({nx, f, 0});
      if (sd.li < sd.lump.size()) feed_q.push_back({sd.lump[sd.li].t, f, 1});
    }
    std::make_heap(feed_q.begin(), feed_q.end(), feed_later);
  };
  // WHAT A LAKE IS SENT AND SENDS ON, THE ONE DEFINITION WITH CLOCKS: what the feeds that reach it send now, in the
  // receivers' order, then the spills of the full lakes of the unit that name it, in the unit's order (as the turn's
  // spills_passes adds them); a full lake sends on its own rate and what it is sent by all but its partner, written
  // so: max(0, own + in_others). (The turn writes ((own + in) - in) + in_others, the same number to rounding; but
  // through `in` it hangs on the partner's spill by rounding, and two partners then hand each other a last bit for
  // ever: the first measurement of the clocks, Agate job 11206343, did not end. Written so, a full lake's spill
  // hangs only on lakes that are not its partner, which form no ring, and working them out senders first ends.)
  // The lake is brought to now before any of it is written. If what it sends on changed, the lake below it is next.
  const auto lake_sent = [&](const int k) {
    if (!run[k].active) return;
    if (timing) timing->clock_sent++;
    double in = 0.0, in_o = 0.0;
    for (const int f : feeds_of[k]) {
      LakeSeries& sr = feed_sd(f).rate;
      sr.settle(t);
      if (!sr.begun(t)) continue;
      const double v = sr.now(t);
      in += v; in_o += v;
    }
    for (const int j : senders_of[k]) { in += spill[j]; if (partner[k] != j) in_o += spill[j]; }
    const Run& r    = run[k];
    double     rate = rate_last[k], s = 0.0;
    if (r.regime == FULL) {
      const double own_k = r.ng == 0 ? 0.0 : pooled_own(k);
      rate = r.ng == 0 ? in : own_k + in;
      s    = std::max(0.0, own_k + in_o);
    }
    if (!(in == r.in && in_o == in_others[k] && s == spill[k])) {
      bring_fn(k);                                       // (the water it had at what it was sent until now)
      const bool on = s != spill[k];
      run[k].in = in; in_others[k] = in_o; spill[k] = s;
      mark(k);
      if (on && dest[k] >= 0) queue(dest[k]);
    }
    if (r.regime == FULL) rate_last[k] = rate;
  };
  // WHERE THE UNIT'S WATER GOES, MADE AGAIN IN FULL: when a node becomes or stops being a lake (which lake each leaf
  // is under, and so every dest, can change), or when a ring of full lakes had been sent to the ocean. set_targets as
  // the turn has it; a full lake whose dest may change is brought to now first (what it sent to the ocean so far).
  const auto rebuild = [&]() {
    if (timing) timing->clock_rebuilds++;
    for (const int k : act) if (run[k].regime == FULL) bring_fn(k);
    set_targets(act, nU);
    ring_cut = false;
    for (const int k : act) if (dest[k] != (leaves_unit[k] ? -2 : target_of(k))) ring_cut = true;
    for (const int k : U) { senders_of[k].clear(); feeds_of[k].clear(); is_sender[k] = 0; }
    for (const int k : act)
      if (run[k].regime == FULL && dest[k] >= 0) { senders_of[dest[k]].push_back(k); is_sender[k] = 1; }
    for (int f = 0; f < static_cast<int>(feeds.size()); f++) {
      const int a = active_over(feeds[f].l);
      if (a >= 0) feeds_of[a].push_back(f);
    }
    // every lake worked out again, senders first (the spills of a full lake's partner are not what it sends on, so
    // a partner is no sender here); what is queued is taken last first
    std::vector<int>& waiting = rb_waiting;            // (by node; only the unit's lakes are written)
    std::vector<int>  order;
    for (const int k : act) waiting[k] = 0;
    for (const int k : act) if (is_sender[k] && partner[dest[k]] != k) waiting[dest[k]]++;
    for (const int k : act) if (waiting[k] == 0) order.push_back(k);
    for (std::size_t at = 0; at < order.size(); at++) {
      const int k = order[at];
      if (is_sender[k] && partner[dest[k]] != k && --waiting[dest[k]] == 0) order.push_back(dest[k]);
    }
    for (const int k : act) if (waiting[k] > 0) order.push_back(k);   // (none: rings are cut; if one were left, it is taken as it comes)
    for (auto it = order.rbegin(); it != order.rend(); ++it) queue(*it);
  };
  // A LAKE BECAME OR STOPPED BEING FULL: its partner, and its place among the senders of the lake below, as
  // set_targets would make them; false if a ring of full lakes may have formed (then made again in full).
  const auto local_full = [&](const int k) -> bool {
    if (timing) timing->clock_toggles++;
    if (partner[k] >= 0) { const int j = partner[k]; partner[k] = -1; if (partner[j] == k) { partner[j] = -1; queue(j); } }
    if (is_sender[k]) {
      std::vector<int>& sv = senders_of[dest[k]];
      sv.erase(std::find(sv.begin(), sv.end(), k));
      is_sender[k] = 0; queue(dest[k]);
    }
    if (run[k].active && run[k].regime == FULL) {
      const int j = dest[k];
      if (j >= 0 && run[j].regime == FULL && dest[j] == k) { partner[k] = j; partner[j] = k; queue(j); }
      if (partner[k] < 0) {
        int i = dest[k], hops = 0;
        while (i >= 0 && run[i].regime == FULL && partner[i] < 0 && hops <= nU) { i = dest[i]; hops++; }
        if (hops > nU) return false;
      }
      if (j >= 0) {
        std::vector<int>& sv = senders_of[j];
        sv.insert(std::lower_bound(sv.begin(), sv.end(), k, [&](const int a, const int b) { return place_in_unit[a] < place_in_unit[b]; }), k);
        is_sender[k] = 1; queue(j);
      }
    }
    queue(k);
    return true;
  };
  // A LAKE'S NEXT EVENT, from its water and its rate now (it was brought to now when it was touched).
  const auto rekey = [&](const int k) {
    key_ver[k]++;
    if (!run[k].active || run[k].regime != MOVING) return;
    const double d = next_event_of(k, pooled(k));
    if (!(d < never)) return;
    lake_q.push_back({tk[k] + d, place_in_unit[k], k, key_ver[k]});
    std::push_heap(lake_q.begin(), lake_q.end(), due_later);
  };
  const auto lake_due = [&](const Due& e) { return e.ver == key_ver[e.k] && run[e.k].active && run[e.k].regime == MOVING; };
  // (b) and (c): THE UNIT AT THIS MOMENT, as the turn's rounds of the rules leave it.
  const auto settle_now = [&]() {
    if (!merge_recheck.empty() && t > recheck_at) {      // a merge blocked at a split's own moment: looked at again now
      for (const int k : merge_recheck) if (run[k].active) mark_dirty(k);
      merge_recheck.clear();
    }
    for (int round = 0; round < 4 * nU + 16; round++) {
      bool in_full = topo_all || (ring_cut && !topo_full.empty());
      for (std::size_t i = 0; !in_full && i < topo_full.size(); i++) in_full = !local_full(topo_full[i]);
      topo_full.clear();
      if (in_full) { topo_all = false; rebuild(); }
      // (the lakes' spills form no ring, so this ends; a ring would go round for ever, so it is said and stopped)
      const long most = 1000L + 16L * static_cast<long>((act.size() + 1) * (act.size() + 1));
      for (long n = 0; !work.empty(); n++) {
        if (n > most) throw std::logic_error("extended_fsm_stage: what the lakes of a unit send each other does not settle (a ring of spills)");
        const int k = work.back(); work.pop_back(); queued[k] = 0; lake_sent(k);
      }
      if (check) check_list();
      lap(ExtendedFsmTiming::RULES_SPILLS);
      bool fired = false;
      while (!dirty_at.empty() && !fired) {
        std::pop_heap(dirty_at.begin(), dirty_at.end(), std::greater<int>());
        const int k = U[static_cast<std::size_t>(dirty_at.back())];
        dirty_at.pop_back(); dirty[k] = 0;
        if (!run[k].active) continue;
        bring_fn(k);
        if (timing) timing->clock_rules++;
        fired = rules_of(k, false);
        if (fired) touch_fn(k);                          // (a rule that applied: the lake is looked at again)
      }
      if (timing) { timing->rule_rounds++; if (fired) timing->rule_rounds_changed++; }
      if (check) check_list();
      lap(ExtendedFsmTiming::RULES_LAKES);
      if (!fired) break;
    }
    for (const int k : senders) if (touched_at[k] == serial) note_send(k);
    for (const int k : touched_now) rekey(k);
    touched_now.clear();
    serial++;
    if (timing) timing->clock_moments++;
    lap(ExtendedFsmTiming::SENDS);
  };
  // the unit begins: its lakes at the first instant, every one looked at, every sender noted
  for (const int k : U) {
    if (run[k].active && tk[k] != 0.0) throw std::logic_error("extended_fsm_stage: a lake of a unit not yet run has been moved on");
    dirty[k] = 0; queued[k] = 0;
  }
  dirty_at.clear(); work.clear(); touched_now.clear(); topo_full.clear(); merge_recheck.clear();
  topo_all = true; ring_cut = false;
  serial++;
  for (const int k : act) touch_fn(k);
  for (const int k : senders) if (touched_at[k] != serial) { touched_at[k] = serial; touched_now.push_back(k); }
  feeds_due();
  std::vector<int> lumps_now;
  for (long guard = 0; guard < guard_max; guard++) {
    unit_turns++;
    settle_now();
    if (t >= tau) { finished_unit = true; break; }
    // THE PLAIN PATH, as the turn takes it: one lake, full, with nothing to hand on, every feed reaching it or none.
    if (act.size() == 1 && run[act[0]].regime == FULL && run[act[0]].carry == 0.0 && run[act[0]].ng != 0) {
      const int k = act[0];
      bool      plain_now = true;
      q_fed_l.clear(); q_fed_i.clear(); q_fed_to.clear(); q_fed_amount.clear(); q_feed.clear();
      lump_at = never;
      for (int f = 0; f < static_cast<int>(feeds.size()); f++) {
        Sent&     sd = feed_sd(f);
        const int a  = active_over(feeds[f].l);
        if (a >= 0 && a != k) plain_now = false;
        q_fed_l.push_back(feeds[f].l); q_fed_i.push_back(static_cast<int>(feeds[f].i)); q_fed_to.push_back(a);
        q_fed_amount.push_back(sd.rate.now(t)); q_feed.push_back(&sd);
        if (sd.li < sd.lump.size()) lump_at = std::min(lump_at, sd.lump[sd.li].t);
      }
      if (plain_now) {
        bring_fn(k);                                     // (a change of a feed that left what it sends as it was did not bring it)
        rate_last[k] = pooled(k);
        moved_on = false;
        const double t_was = t;
        const int    how = (check && check->moments) ? plain_moments(k, std::numeric_limits<long>::max()) : (check ? held_stretch(k) : plain_stretch(k));
        if (t != t_was) { tk[k] = t; feeds_due(); }       // (the plain path moved the lake's clock and the feeds' readers itself)
        lap(ExtendedFsmTiming::QUIET);
        if (how == TO_RULES) { touch_fn(k); continue; }  // it would fall or merge: the rules, at this moment
      }
    }
    // (a) THE NEXT MOMENT: the earliest event of any kind
    while (!lake_q.empty() && !lake_due(lake_q.front())) { std::pop_heap(lake_q.begin(), lake_q.end(), due_later); lake_q.pop_back(); }
    double T = shed.next(ui);
    if (check) (void)before_next_arrival(never);         // (ExtendedFsmCheck: the same moment, from the cells)
    if (!lake_q.empty()) T = std::min(T, lake_q.front().at);
    if (!feed_q.empty()) T = std::min(T, feed_q.front().at);
    T = std::max(T, t);
    const bool at_end = !(T < tau * (1.0 - 1e-15));
    clock_to(at_end ? tau : T);
    lap(ExtendedFsmTiming::NEXT);
    take_arrivals(no_note);                              // cells that reached their surface: each touches its lake
    if (!at_end)                                         // the lakes whose own event is now
      while (!lake_q.empty() && lake_q.front().at <= t) {
        const Due e = lake_q.front();
        std::pop_heap(lake_q.begin(), lake_q.end(), due_later); lake_q.pop_back();
        if (!lake_due(e)) continue;
        touch_fn(e.k);
        lake_event(e.k);
      }
    lap(ExtendedFsmTiming::EVENT);
    lumps_now.clear();                                   // what other units hand over or change now
    while (!feed_q.empty() && feed_q.front().at <= t) {
      const FeedDue e = feed_q.front();
      std::pop_heap(feed_q.begin(), feed_q.end(), feed_later); feed_q.pop_back();
      Sent& sd = feed_sd(e.f);
      if (e.lump) { lumps_now.push_back(e.f); continue; }
      sd.rate.settle(t);
      const int a = active_over(feeds[e.f].l);
      if (a >= 0) queue(a);
      const double nx = sd.rate.next(t);
      if (nx < never) { feed_q.push_back({nx, e.f, 0}); std::push_heap(feed_q.begin(), feed_q.end(), feed_later); }
    }
    std::sort(lumps_now.begin(), lumps_now.end());       // (in the receivers' order, as the turn's step (0) takes them)
    lumps_now.erase(std::unique(lumps_now.begin(), lumps_now.end()), lumps_now.end());
    for (const int f : lumps_now) {
      Sent& sd = feed_sd(f);
      while (sd.li < sd.lump.size() && sd.lump[sd.li].t <= t) {
        const int a = active_over(feeds[f].l);
        if (a >= 0) { touch_fn(a); run[a].W += sd.lump[sd.li].amount; relevel(a); }
        sd.li++;
      }
      if (sd.li < sd.lump.size()) { feed_q.push_back({sd.lump[sd.li].t, f, 1}); std::push_heap(feed_q.begin(), feed_q.end(), feed_later); }
    }
    lap(ExtendedFsmTiming::LUMPS);
    if (at_end) for (const int k : act) bring_fn(k);     // the end of the stage: every lake there
    lap(ExtendedFsmTiming::ADVANCE);
  }
  for (const int k : act) bring_fn(k);                   // (where the guard ended it, if it did)
  } else
  for (long guard = 0; guard < guard_max; guard++) {
    unit_turns++;
    // (0) Lumps other units handed over at or before this moment.
    for (const int l : receivers)
      for (Sent& sd : into[l])
        while (sd.li < sd.lump.size() && sd.lump[sd.li].t <= t) {
          const int a = active_over(l);
          if (a >= 0) { run[a].W += sd.lump[sd.li].amount; relevel(a); }
          sd.li++;
        }
    lap(ExtendedFsmTiming::LUMPS);
    // (1) Settle the network at this instant: lumps over a sill, merges, and regimes that the
    //     present rates no longer allow. Repeated until nothing changes; none of it takes time.
    bool changed = true;
    for (int round = 0; changed && round < 4 * nU + 16; round++) {
      changed = false;
      if (check) check_list();
      // The spills (spills_now), unless they still stand: no event since they were made changed what they
      // are made from (LakeRulesDue).
      if (check && rules.spills_stand()) check_spills();
      if (!rules.spills_stand()) {
        spills_now();
        rules.spills_made();
        if (timing) timing->rule_spills_made++;
      }
      if (timing) { timing->rule_rounds++; timing->rule_unit_lakes += nU; timing->rule_active_lakes += static_cast<long>(act.size()); }
      lap(ExtendedFsmTiming::RULES_SPILLS);
      // The lakes in the unit's order, to the first at which a rule applies: the round then begins again
      // (a merge or a split has changed the list, and any change may have changed what the others are sent).
      for (std::size_t q = 0; q < act.size() && !changed; q++) changed = rules_of(act[q], false);
      if (timing && changed) timing->rule_rounds_changed++;
      if (check) check_list();
      lap(ExtendedFsmTiming::RULES_LAKES);
    }
    note_sends();
    lap(ExtendedFsmTiming::SENDS);
    if (t >= tau) { finished_unit = true; break; }

    // QUIET MOMENTS NEED NO RULES, AND TOUCH ONLY THE LAKES THE CHANGE REACHES (2026-12-21).
    // Most moments of a call are a rate changing: another unit sends more or less, or a cell reaches
    // its surface and starts to shed. Where every lake of the unit is full or simply rising or
    // falling, such a moment changes no lake's state. It changes the rate of the lake it reaches,
    // and, if that lake is full, what it sends on, and so the rate of the lake below it, down the
    // chain. FillSpillMerge follows water down such a chain and touches nothing else; so does this.
    // (On benchmark/red_lakes 75 % of the extended FSM's turns ended at a rate sent in from another unit,
    // and each was a whole turn of the rules over every lake of the unit.)
    //   - Which lake spills into which does not change while no lake changes state, so it is kept,
    //     with the lakes in order, senders before receivers (q_order).
    //   - At each moment only the lakes a change reached are worked out again, in that order, each
    //     from the same numbers added in the same order as the rules add them.
    //   - The moment belongs to the rules, which take it from there as before, when: a lake reaches
    //     the top or bottom of its ground, would fall, merge or run over; a lump is handed over;
    //     or the stage ends. Lakes resting on a ground or giving to one, a lake with a lump to
    //     hand on, and full lakes that spill into each other are the rules' throughout.
    q_act.clear();
    bool quiet = true;
    for (const int k : act) {
      if (!((run[k].regime == FULL && run[k].carry == 0.0) || run[k].regime == MOVING)) { quiet = false; break; }
      q_act.push_back(k);
    }
    quiet = quiet && !q_act.empty();
    const int nA = static_cast<int>(q_act.size());
    if (quiet) {
      for (int i = 0; i < nA; i++) q_slot[q_act[i]] = i;
      // who sends to whom within the unit, in the order the rules add them
      q_snd_start.assign(nA + 1, 0);
      for (const int k : q_act)
        if (run[k].regime == FULL && dest[k] >= 0) { if (q_slot[dest[k]] < 0) quiet = false; else q_snd_start[q_slot[dest[k]] + 1]++; }
      if (quiet) {
        for (int i = 0; i < nA; i++) q_snd_start[i + 1] += q_snd_start[i];
        q_snd.assign(q_snd_start[nA], -1); q_fill.assign(q_snd_start.begin(), q_snd_start.end() - 1);
        for (const int k : q_act)
          if (run[k].regime == FULL && dest[k] >= 0) q_snd[q_fill[q_slot[dest[k]]]++] = k;
        // senders before receivers; full lakes that spill round to each other have no such order
        q_order.clear(); q_left.resize(nA);
        for (int i = 0; i < nA; i++) { q_left[i] = q_snd_start[i + 1] - q_snd_start[i]; if (q_left[i] == 0) q_order.push_back(q_act[i]); }
        for (std::size_t at = 0; at < q_order.size(); at++) {
          const int k = q_order[at];
          if (run[k].regime == FULL && dest[k] >= 0 && --q_left[q_slot[dest[k]]] == 0) q_order.push_back(dest[k]);
        }
        if (static_cast<int>(q_order.size()) != nA) quiet = false;
      }
      if (quiet) {
        // what other units send, by the lake that takes it, in the order the rules add it
        q_fed_l.clear(); q_fed_i.clear(); q_fed_to.clear(); q_fed_amount.clear();
        q_fed_start.assign(nA + 1, 0);
        for (const int l : receivers) {
          const int a = active_over(l);
          for (std::size_t i = 0; i < into[l].size(); i++) {
            const Sent& sd = into[l][i];
            q_fed_l.push_back(l); q_fed_i.push_back(static_cast<int>(i)); q_fed_to.push_back(a);
            q_fed_amount.push_back(sd.rate.now(t));
            if (a >= 0) { if (q_slot[a] < 0) quiet = false; else q_fed_start[q_slot[a] + 1]++; }
          }
        }
      }
      if (quiet) {
        for (int i = 0; i < nA; i++) q_fed_start[i + 1] += q_fed_start[i];
        q_fed.assign(q_fed_start[nA], -1); q_fill.assign(q_fed_start.begin(), q_fed_start.end() - 1);
        for (std::size_t f = 0; f < q_fed_to.size(); f++)
          if (q_fed_to[f] >= 0) q_fed[q_fill[q_slot[q_fed_to[f]]]++] = static_cast<int>(f);
        for (const int k : q_act) rate_last[k] = pooled(k);
      }
      moved_on = false;
      const bool plain = quiet && nA == 1 && run[q_act[0]].regime == FULL && run[q_act[0]].ng != 0;
      lump_at = never;
      q_feed.clear();
      if (plain)
        for (std::size_t f = 0; f < q_fed_l.size(); f++) {
          q_feed.push_back(&into[q_fed_l[f]][q_fed_i[f]]);
          const Sent& sd = *q_feed.back();
          if (sd.li < sd.lump.size()) lump_at = std::min(lump_at, sd.lump[sd.li].t);
        }
      bool held_now = false;                                  // ExtendedFsmCheck: the moment below is one that was just taken the short way
      Left short_way;
      int  short_how = WENT_ON;
      LakeSeries::Mark short_mark;
      while (quiet) {
        if (plain && !held_now) {
          const int k = q_act[0];
          if (check && check->moments) {
            const Left before = left_now(k, nullptr);
            const int  sent_as_was = sent_as[k];
            const char far_used_was = far_used[k];
            short_mark = before.mark;
            short_how = plain_moments(k, 1);
            if (short_how != NOT_PLAIN) { short_way = left_now(k, &short_mark); put_back(k, before, sent_as_was, far_used_was); held_now = true; }
          } else {
            if ((check ? held_stretch(k) : plain_stretch(k)) == TO_RULES) break;   // (else NOT_PLAIN: the full moment)
          }
        }
        // (2) the next moment
        double dt = next_from_outside(tau - t);
        bool   own = false;
        for (const int k : q_act) {
          next_dt[k] = run[k].regime == MOVING ? next_event_of(k, rate_last[k]) : never;
          dt = std::min(dt, next_dt[k]);
        }
        dt = before_next_arrival(dt);
        for (const int k : q_act) if (next_dt[k] <= dt * (1.0 + 1e-12) + 1e-300) own = true;
        if (own || !(dt > 0.0)) {                             // a lake's own event: the rules
          if (held_now) { check->plain_held++; check->plain_differ++; }   // (the short way took it for a plain moment)
          break;
        }
        // (3) to that moment
        for (const int k : q_act) {
          Run& r = run[k];
          clock[k] += dt;
          if (r.regime == MOVING) r.W += rate_last[k] * dt;
          else if (dest[k] == -1) r.to_ocean += spill[k] * dt;
        }
        clock_to(t + dt);
        moved_on = true;
        bool to_rules = false;
        take_arrivals([&](const int k) { q_dirty[k] = 1; });   // cells that reached their surface
        if (t >= tau * (1.0 - 1e-15)) {
          clock_to(tau); take_arrivals(no_note);
          if (held_now) { check->plain_held++; check->plain_differ++; }
          break;
        }
        // (0) a lump is due: the rules
        for (const int l : receivers)
          for (const Sent& sd : into[l]) if (sd.li < sd.lump.size() && sd.lump[sd.li].t <= t) to_rules = true;
        // what other units send now
        for (std::size_t f = 0; f < q_fed_l.size(); f++) {
          Sent& sd = into[q_fed_l[f]][q_fed_i[f]];
          sd.rate.settle(t);
          const double now = sd.rate.now(t);
          if (now != q_fed_amount[f]) { q_fed_amount[f] = now; if (q_fed_to[f] >= 0) q_dirty[q_fed_to[f]] = 1; }
        }
        // (1) the lakes a change reached, senders first
        for (int at = 0; at < nA && !to_rules; at++) {
          const int k = q_order[at];
          if (!q_dirty[k]) continue;
          const int i = q_slot[k];
          double in = 0.0, in_o = 0.0;
          for (int f = q_fed_start[i]; f < q_fed_start[i + 1]; f++) {
            const Sent& sd = into[q_fed_l[q_fed[f]]][q_fed_i[q_fed[f]]];
            if (!sd.rate.begun(t)) continue;
            in += sd.rate.now(t); in_o += sd.rate.now(t);
          }
          for (int f = q_snd_start[i]; f < q_snd_start[i + 1]; f++) { in += spill[q_snd[f]]; in_o += spill[q_snd[f]]; }
          // Another number written here for what the lake is sent: the spills are no longer as spills_now
          // left them. (What a full lake sends on, below, is made from what it is sent and from its dry
          // rate: it is another number only if one of those is, and each of those says so itself.)
          if (in != run[k].in || in_o != in_others[k]) rules.spills_changed();
          run[k].in = in; in_others[k] = in_o;
          rate_last[k] = pooled(k);
          if (run[k].regime == FULL) {
            const double s = std::max(0.0, rate_last[k] - run[k].in + in_others[k]);
            if (s != spill[k]) { spill[k] = s; if (dest[k] >= 0) q_dirty[dest[k]] = 1; }
          }
        }
        // would any lake change state? Then the moment is the rules'.
        for (const int k : q_act) {
          const Run& r = run[k];
          if (r.regime == MOVING) {
            if (r.mg == r.gs && (r.W > cap_of(k) * (1.0 + 1e-14) + 1e-9 || (r.W >= cap_of(k) - 1e-9 && rate_last[k] > 0.0))) to_rules = true;
          } else if (q_dirty[k] && (rate_last[k] < 0.0 || would_merge(k))) to_rules = true;
        }
        if (!to_rules)
          for (const int k : q_act) if (q_dirty[k] && leaves_unit[k]) note_send(k);
        for (const int k : q_act) q_dirty[k] = 0;
        if (timing) timing->quiet_moments++;
        if (held_now) {
          check->plain_held++;
          if (!same_left(short_way, left_now(q_act[0], &short_mark)) || to_rules != (short_how == TO_RULES)) check->plain_differ++;
          held_now = false;
        }
        if (to_rules) break;
      }
      for (const int k : q_act) { q_slot[k] = -1; q_dirty[k] = 0; }
      if (moved_on) { lap(ExtendedFsmTiming::QUIET); continue; }
    }
    lap(ExtendedFsmTiming::QUIET);

    // (2) The earliest event anywhere, at the rates that now hold.
    double dt = next_from_outside(tau - t);                // a moment at which another unit's sending changes
    for (const int k : act) {
      next_dt[k] = std::numeric_limits<double>::infinity();
      Run& r = run[k];
      if (r.regime == MOVING) next_dt[k] = next_event_of(k, pooled(k));
      dt = std::min(dt, next_dt[k]);
    }
    dt = before_next_arrival(dt);

    lap(ExtendedFsmTiming::NEXT);
    // (3) Advance every lake to that moment.
    for (const int k : act) advance_lake(k, dt, pooled(k));
    clock_to(t + dt);
    take_arrivals(no_note);
    lap(ExtendedFsmTiming::ADVANCE);
    if (t >= tau * (1.0 - 1e-15)) { clock_to(tau); take_arrivals(no_note); continue; }   // one more turn of (1), then out

    // (4) What happened where the event was. A split here makes two nodes lakes and changes the list; they
    //     have no event of their own at this moment, so the lakes gone over are those of step (2).
    at_event = act;
    if (check) check_list();
    for (const int k : at_event) {
      if (!run[k].active || next_dt[k] > dt * (1.0 + 1e-12) + 1e-300) continue;
      lake_event(k);
    }
    if (check) check_list();
    lap(ExtendedFsmTiming::EVENT);
  }
  for (const int k : U) sheet_stop(k);                     // every cell a shared flat clock carries, brought to the end as its own
  clocks = false;
  // (the identity check: what a unit with clocks, per-lake or the shared flat clock, answers, and what any unit it sends
  // to answers, is held to the tolerance; ExtendedFsmResult::near)
  if (near_now || (want_near && sheet_in_unit)) {
    for (const int k : U) {
      res.near[static_cast<std::size_t>(k)] = 1;
      const int l = net.nodes[k].spill_leaf;
      if (together || l < 0 || net.nodes[k].spill_far >= 0) continue;
      const int v = net.unit_of[l];
      if (v >= 0 && static_cast<std::size_t>(v) != ui) near_unit[static_cast<std::size_t>(v)] = 1;
    }
  }
  if (timing) {
    lap(ExtendedFsmTiming::SENDS);
    timing->unit_seconds[ui] += std::chrono::duration<double>(lap_last - unit_t0).count();
    timing->unit_turns[ui] += unit_turns; timing->unit_events[ui] += res.events - unit_events0;
  }
  finished = finished && finished_unit;
  if (piped) {
    send_unit(U);
    for (const int v : below[ui])
      if (--ahead[static_cast<std::size_t>(v)] == 0) { free_left++; if (lacking[static_cast<std::size_t>(v)] == 0) make_ready(static_cast<std::size_t>(v)); }
    lap(ExtendedFsmTiming::EXCHANGE);
  }
  }   // the units
  margin_on = false;
  running = -1;
  if (piped) {
    std::vector<int> left;                                   // (a node in no unit; there should be none)
    for (int k = 0; k < nn; k++) if (far_used[k]) left.push_back(k);
    if (!left.empty()) send_unit(left);
    pipe->finish();
  }
  lap(ExtendedFsmTiming::EXCHANGE);
  res.ran_out = !finished;

  // ---- the end of the stage ----
  // THE END GOES OVER THE CELLS A LAKE HAS REACHED, NOT OVER EVERY CELL (the margin version, 2026-12-25), and answers
  // for those alone (LakeAnswer::cells): a cell the call never made keeps its own answer (lake_hand). The cells
  // under water are each lake's first grounds, the first g0[mg] cells of its list (F4 of
  // benchmark/minneopa/margin_walk_design.md): they take the lake's level. A cell it made that is not under water
  // ends as its state says (held at its ground, or on its plan). That the cells under water are those first
  // grounds is counted, not assumed in silence: a cell under water outside them, or one of them not under water,
  // is counted in res.outside_prefix, and said at the end of the call.
  // WHAT THE CELLS A LAKE REACHED EVAPORATED AND SHED IS LEFT TO THE FINISH (2026-12-26; LakeEndPending): the end keeps
  // each standing lake's times under water and its share of what it sent to the ocean, and lake_end_finish adds them
  // to the cells, when the answer is read.
  if (const char* gp = lake_give_trace_path()) {             // WTM_TRACE_GIVE (lake_give_trace_path): read only
    static long give_call = 0;
    give_call++;
    if (std::FILE* f = std::fopen(gp, std::getenv("WTM_TRACE_GIVE_APPEND") ? "a" : "w")) {
      std::fprintf(f, "GIVECALL call=%ld tau=%.17g\n", give_call, tau);
      for (int k = 0; k < nn; k++) {
        if (!run[k].active) continue;
        const Run& r = run[k];
        if (r.ng == 0 || r.mg + 1 >= r.ng) continue;          // (no ground above the water)
        // lack: what the losing cells AT their surface lack (the claims); s: the sheet as partition makes it (lake_sheet_rate)
        double R = shed.made() ? lake_without_ground(k) : NaN, lack = 0.0, gas = 0.0, room = 0.0;
        std::vector<LakeSheetClaim> tclaims;
        group(k, r.mg, [&](const std::size_t c) {
          const LakeCellState* cs = cells.made(c);
          if (cs && LakeEvenSheet::has_room(cs->S, cs->surf)) room += net.area[c];
          else if (cs && inflow[c] >= net.land[c]) gas += net.area[c] * (inflow[c] - net.land[c]);
          else if (cs) { lack += net.area[c] * lake_cell_lacks(net, c, inflow[c]); tclaims.push_back({net.area[c], lake_cell_lacks(net, c, inflow[c])}); }
        });
        const double Rg = R + gas;
        const double ts = Rg > 0.0 ? lake_sheet_rate(Rg, room, tclaims) : 0.0;
        std::fprintf(f, "GIVELAKE k=%d regime=%d mg=%zu gs=%zu ng=%zu ground_z=%.17g sill=%.17g level=%.17g W=%.17g cap=%.17g "
                     "R_wo_ground=%.17g gas=%.17g R=%.17g lack=%.17g room_area=%.17g s=%.17g giving=%.17g R_at=%.17g in=%.17g to_ocean=%.17g\n",
                     k, static_cast<int>(r.regime), r.mg, r.gs, r.ng, zg(k, r.mg), net.nodes[k].sill,
                     r.mg > 0 ? level_at(k, std::max(0.0, std::min(r.W, cap_of(k))), r.mg) : NaN, r.W, cap_of(k), R, gas, Rg, lack, room,
                     ts, r.giving, r.R_at, r.in, r.to_ocean);
        group(k, r.mg, [&](const std::size_t c) {
          const LakeCellState* cs = cells.made(c);
          const LandRate       lr = land_rate(net.land[c], net.precip[c]);
          const double end_S = !cs ? NaN : cs->held ? cs->S : lake_cell_dry_answer(cs->plan_S, cs->E, cs->plan_E, cs->U, cs->plan_U).stored_end;
          std::fprintf(f, "GIVECELL k=%d c=%zu z=%.17g area=%.17g made=%d inflow=%.17g lack=%.17g give=%.17g S=%.17g surf=%.17g "
                       "S_minus_surf=%.17g pin=%d held=%d wet=%d land=%.17g precip=%.17g met=%.17g deficit=%.17g stored0=%.17g stored_end=%.17g\n",
                       k, c, net.z[c], net.area[c], cs ? 1 : 0, inflow[c], lake_cell_lacks(net, c, inflow[c]), cs ? cs->give : NaN,
                       cs ? cs->S : NaN, cs ? cs->surf : NaN, cs ? cs->S - cs->surf : NaN, cs ? cs->pin : -1, cs ? cs->held : -1,
                       cs ? cs->wet : -1, net.land[c], net.precip[c], lr.met, lr.deficit, stored0[c], end_S);
        });
      }
      std::fclose(f);
    }
  }
  LakeEndPending& end = sp.end;                            // (begun with the call)
  long wet_in_prefix = 0, dry_in_prefix = 0;
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    Run& r = run[k];
    const std::size_t under0 = end.time_under.size();
    for (std::size_t g = 0; g < r.mg; g++) end.time_under.push_back(came_out_ground(k, g));
    const auto& cl = net.nodes[k].cells;
    double h = NaN, awet = 0.0;
    if (r.mg > 0) {
      const double W = std::max(0.0, std::min(r.W, cap_of(k)));
      res.dropped += std::max(0.0, r.W - volume_at(k, top_of(k, r.mg), r.mg) * (1.0 + 1e-12) - 1e-9);
      h = std::min(top_of(k, r.mg), std::max(zg(k, r.mg - 1), level_at(k, W, r.mg)));   // one level over one area
    }
    const std::size_t wet_end = r.ng == 0 ? 0 : r.g0[r.mg];  // the lake's cells under water: its first grounds
    for (std::size_t q = 0; q < wet_end; q++) awet += net.area[cl[q]];
    for (std::size_t q = 0; q < wet_end; q++) {
      const std::size_t    c  = cl[q];
      const LakeCellState& cs = open(c);
      if (cs.wet) wet_in_prefix++; else dry_in_prefix++;
      reach(c);
      if (timing) timing->wet_cells++;
      res.cells.push_back({c, cs.surf + standing(c, h), net.nodes[k].deepest_leaf});   // (the lake's name)
    }
    end.lakes.push_back({k, r.mg, wet_end, under0, awet > 0.0 ? r.to_ocean / awet : 0.0});
    if (r.mg > 0) {                                          // the lake, as one object (its cells' tags: above)
      const LakeNode& nd = net.nodes[k];
      Lake lake;
      lake.name = nd.deepest_leaf; lake.node = k; lake.level = h; lake.volume = std::max(0.0, std::min(r.W, cap_of(k)));
      lake.evaporated = lake_evaporated[k];
      lake.area = nd.up_area[r.mg];
      res.lakes.push_back(lake);
    }
    if (awet <= 0.0 && r.to_ocean > 0.0 && !cl.empty()) {
      reach(cl.front()); (void)open(cl.front());
      end.sent_off_dry.push_back({cl.front(), r.to_ocean / net.area[cl.front()]});
    }
  }
  for (const std::size_t c : cells.opened()) {
    const LakeCellState& cs = *cells.made(c);
    if (cs.wet) continue;                                    // (its lake's, above)
    if (cs.held) reach(c);
    res.cells.push_back({c, cs.held ? cs.S : lake_cell_dry_answer(cs.plan_S, cs.E, cs.plan_E, cs.U, cs.plan_U).stored_end, -1});
  }
  // (every cell of a lake's first grounds is made by now; a cell under the standing water taken up that is still
  // not made is under water outside them)
  long wet_made = 0, standing_made = 0;
  for (const std::size_t c : cells.opened()) { wet_made += cells.made(c)->wet ? 1 : 0; standing_made += standing_at(c) ? 1 : 0; }
  const long wet_outside = (wet_made - wet_in_prefix) + (memo_fits ? memo->standing_cells - standing_made : 0);
  res.outside_prefix = dry_in_prefix + wet_outside;
  if (res.outside_prefix != 0)
    std::fprintf(stderr, "EXTENDED FSM: %ld cells break the rule that a lake's cells under water are its first grounds (%ld under water outside them, %ld not under "
                 "water inside them; a number below zero: cells under water that the list of cells made does not hold): their answers are not the "
                 "extended FSM's (benchmark/minneopa/margin_walk_design.md, F4)\n", res.outside_prefix, wet_outside, dry_in_prefix);
  if (timing) timing->opened_cells += static_cast<long>(cells.opened().size());
  if (lake_split_trace_on())                                 // (printed with every cell's answer: extended_fsm_margin)
    for (int k = 0; k < nn; k++) res.trace.push_back({k, run[k].active ? 1 : 0, run[k].W, run[k].mg});
  lap(ExtendedFsmTiming::END);
  return res;
}

// THE LAKES OF A LANDSCAPE THROUGH ONE STAGE, AS THE MARGIN VERSION OF THE EXTENDED FSM FINDS THEM: what every
// cell hands it (lake_hand), the extended FSM itself, and every cell's answer, its own (from lake_hand) but where
// the extended FSM answered for it. The same call and the same answer as the extended FSM before its margin
// version (all_cells::extended_fsm_stage_all_cells).
template <class Ramp>
inline ExtendedFsmResult extended_fsm_margin(const ExtendedFsm& net, const std::vector<double>& stored0, const std::vector<double>& inflow,
                                             const double tau, Ramp&& ramp, const LakeOwnPaths* own, const std::vector<double>* direct,
                                             const bool together, LakePipe* pipe, LakeStandingMemo* memo,
                                             ExtendedFsmTiming* timing, ExtendedFsmCheck* check, ExtendedFsmSpace* space) {
  const std::size_t ncell = net.z.size();
  ExtendedFsmSpace  space_of_this_call;
  ExtendedFsmSpace& sp = space ? *space : space_of_this_call;
  ExtendedFsmResult res;
  res.stored_end = std::move(sp.stored_end); res.evaporated = std::move(sp.evaporated); res.shed = std::move(sp.shed_out); res.lake = std::move(sp.lake);
  res.unmet = std::move(sp.unmet);
  res.stored_end.assign(ncell, std::numeric_limits<double>::quiet_NaN());   // a cell in no leaf: NaN, 0, 0, -1
  res.evaporated.assign(ncell, 0.0);
  res.unmet.assign(ncell, 0.0);
  res.shed.assign(ncell, 0.0);
  res.lake.assign(ncell, -1);
  LakeHanded handed;
  lake_hand(net, stored0, inflow, tau, ramp, own, direct, together, pipe != nullptr, memo, timing, sp, handed, res.stored_end, res.evaporated, res.unmet);
  LakeAnswer a = extended_fsm_events(net, stored0, inflow, tau, ramp, own, direct, together, pipe, memo, timing, check, sp, handed);
  for (const LakeCellAnswerAt& e : a.cells) { res.stored_end[e.cell] = e.stored_end; res.lake[e.cell] = e.lake; }
  // What the cells a lake reached evaporated and shed: made now, or left to the caller's finish (defer_end). The
  // instruments below print every cell's evaporation and shedding, so with one of them on the call finishes now (the
  // caller's finish then has nothing left to do, and the numbers are the same).
  if (!sp.defer_end || lake_ledger_trace_on() || lake_split_trace_on()) lake_end_finish(net, sp.cells, sp.end, res.evaporated, res.shed, &res.unmet);
  res.lakes = std::move(a.lakes);
  res.events = a.events; res.merges = a.merges; res.splits = a.splits; res.spills = a.spills; res.stays = a.stays;
  res.ran_out = a.ran_out; res.dropped = a.dropped; res.outside_prefix = a.outside_prefix; res.sheet_steps = a.sheet_steps;
  res.sheet_declined = a.sheet_declined;
  res.near = std::move(a.near);
  if (lake_ledger_trace_on()) {
    static long call = 0;
    double held0 = 0.0, took = 0.0, ran = 0.0, held1 = 0.0, evap = 0.0, ocean = 0.0;
    for (std::size_t c = 0; c < ncell; c++) {
      if (net.leaf_of[c] < 0) continue;
      const double A = net.area[c];
      held0 += A * stored0[c]; took += A * inflow[c] * tau; if (direct) ran += A * (*direct)[c] * tau;
      held1 += A * res.stored_end[c]; evap += A * res.evaporated[c]; ocean += A * res.shed[c];
    }
    std::printf("EFSMLEDGER call=%ld tau=%.12e took=%.12e ran=%.12e change=%.12e evap=%.12e ocean=%.12e miss=%.6e dropped=%.3e merges=%ld splits=%ld ran_out=%d\n",
                ++call, tau, took, ran, held1 - held0, evap, ocean, held0 + took + ran - held1 - evap - ocean, res.dropped, res.merges, res.splits, res.ran_out ? 1 : 0);
  }
  if (lake_split_trace_on()) {
    std::printf("SPLITTRACE call tau=%.17g events=%ld merges=%ld splits=%ld\n", tau, res.events, res.merges, res.splits);
    for (const LakeAnswer::NodeTrace& tr : a.trace) {
      const int   k  = tr.k;
      const auto& cl = net.nodes[k].cells;
      if (cl.empty()) continue;
      double sa = 0.0, q = 0.0, s0 = 0.0, s1 = 0.0, ev = 0.0, sh = 0.0;
      for (const std::size_t c : cl) {
        sa += net.area[c]; q += net.area[c] * inflow[c]; s0 += net.area[c] * stored0[c];
        s1 += net.area[c] * res.stored_end[c]; ev += net.area[c] * res.evaporated[c]; sh += net.area[c] * res.shed[c];
      }
      std::printf("SPLITTRACE node k=%d parent=%d leaf=%d active=%d cells=%zu area=%.17g sum_a_inflow=%.17g s0=%.17g s1=%.17g evap=%.17g "
                  "shed=%.17g W=%.17g mg=%zu\n", k, net.nodes[k].parent, (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0) ? 1 : 0,
                  tr.active, cl.size(), sa, q, s0, s1, ev, sh, tr.W, tr.mg);
    }
  }
  return res;
}

// THE IDENTITY CHECK: EVERY CALL HELD AGAINST THE EXTENDED FSM OF EVERY CELL (2026-12-25, branch margin-walk;
// benchmark/minneopa/margin_walk_design.md, section 4). The margin version of the extended FSM changes how a call
// keeps its cells and must change no number. So, while this check is on, every call is made twice, on the same
// inputs: as the extended FSM is (extended_fsm_events) and as it was before the margin version
// (all_cells::extended_fsm_stage_all_cells, frozen in src/extended_fsm_all_cells.hpp), and the two are compared to
// the last bit:
//   the cells      every cell's stored water at the end, what it evaporated, what it shed, and its lake's name
//   the lakes      every lake's name, node, level, area, volume and evaporation
//   the counts     events, merges, splits, spills, stays, whether the guard ended the call, the water dropped,
//                  and whether the standing lakes kept from the call before were taken up (where the extended FSM
//                  made them again because the caller's mark moved, the frozen one makes them again too:
//                  `remade_by_mark`, counted, and the rest is held as at any other call)
//   the sends      everything handed to other parts of the landscape, call by call of the exchange: to which
//                  leaf, every change of the rate and its moment, every lump. What came back from the
//                  exchange is handed to the frozen extended FSM again as it came (it makes no call of its own), so
//                  the check makes no collective call and holds on any number of ranks.
// Before the call every array it keeps (ExtendedFsmSpace) is sized for the network and spoiled, those it fills
// too, so that a call that read an entry it had not made would show it. And the margin version's own objects:
//   own answers    every cell the call did not make (LakeCells::opened) must have, in the frozen extended FSM too,
//                  its own
//                  answer, to the last bit (`own_differ` counts those that do not: a part of cells_differ)
//   unmade cells   every cell the frozen extended FSM left other than it started (its state, and what it sheds: against
//                  lake_cell_start) must be one the call made (`changed_unmade` counts those that are not)
//   the prefix     the call's own count of cells under water outside their lake's first grounds, or not under
//                  water inside them (ExtendedFsmResult::outside_prefix, F4)
// ON: in the unit cases (src/test_extended_fsm.cpp turns it on for every call, `strict`: a difference throws,
// and the case it happened in fails), and in the model with WTM_EFSM_BESIDE set in the environment: then a
// difference is printed at once (EXTENDED FSM BESIDE ... DIFFERS) and counted, the model goes on with the extended FSM's
// own answer, and the totals are printed when the process ends. WTM_EFSM_BESIDE=<a directory> also writes one
// line a call to <directory>/beside.<process id>.txt. Off, it costs one test a call.
// WITH PER-LAKE CLOCKS (ExtendedFsmClocks, units of dev.lake_clocks_from nodes or more; 2026-12-25 and 2026-12-26) a
// unit is not the frozen extended FSM to the last bit, and cannot be: a lake's water is its rate summed over the
// moments that lake is brought to (its own events and those that concern it), where the frozen one summed it over every
// moment of the unit; the moments of its events are found from that water, so they move by as much; and what a full
// lake sends on is the fixed point of the spills, worked out senders first, where the frozen one stopped its passes when
// no spill moved by more than 1e-12 of itself. All three are rounding. So what such a unit answers for, and what every
// unit of the same part that it sends to answers for (it is handed what the clocks sent), is held to a TOLERANCE
// (close): the same to 1e-9 of itself, or 1e-9 where it is smaller than 1 (in its own units: m of a cell's water,
// evaporation and shedding; m, m^2 and m^3 of a lake's level, area and volume). A PROPOSAL, from counting: a lake
// brought to 1e5 moments in a call carries about 1e5 x 1.1e-16 = 1e-11 of itself, the spills 1e-12; 1e-9 leaves a
// hundred times that. What is not rounding is a decision that went the other way (a rate on the other side of zero),
// and that is a difference of the size of the water itself: the tolerance is not meant to hide it, and does not. The
// merges and splits are held exactly either way; the events, spills and stays of a call with such a unit are logged
// and counted, not held (the comparison, below, says why). What crosses to another part from such a
// unit is held by the water it hands over in the stage (LakeSent::volume) and its lumps, each to the tolerance: the
// rate's changes may fall at moments a rounding apart, or be written where the frozen one wrote a change by rounding
// alone. EVERY OTHER UNIT IS HELD TO THE LAST BIT, as before (ExtendedFsmResult::near says which is which).
struct ExtendedFsmBeside {
  bool  on = false, strict = false;
  // THE TOLERANCE, ONE DEFINITION FOR BOTH WAYS A UNIT IS NOT THE FROZEN COPY TO THE LAST BIT: per-lake clocks
  // (ExtendedFsmClocks) and the shared flat clock (LakeSheetClock). Decided 2026-12-26 (the coordinator, for Andy, who
  // delegated it): a number is held to 1e-9 of itself, with an absolute floor of 1e-9 of its unit's own scale (`floor`
  // below): for a volume (a lake's volume, water sent or handed over in a lump, water dropped) the unit's water; for a
  // head or a depth of water (a lake's level, a cell's stored water, evaporation and shedding) the unit's deepest
  // range of levels; for an area the unit's area; for a moment the stage's length. (Until then the floor was 1e-9 in
  // each number's own units, which a cell's water summed over thousands of sharings out passed by 5e-11 m and a
  // lump's moment, 1e-8 s off at 1.9 s into a stage of months, did not: benchmark/minneopa/results.txt.) THE FLOOR FOR
  // A MOMENT, the stage's length, was added to cover the moments of lumps handed on, which the sheet clock moves by
  // rounding (accepted by the coordinator, 2026-12-26). The events, spills and stays of a call with such a unit are
  // logged and counted (events_apart), not held; a call whose units all ran by turns, with no flat clock, is held to the
  // last bit (counts_held).
  static constexpr double clocks_tolerance = 1.0e-9;
  // Two numbers the same: to the last bit if `exact`, else to the tolerance with the floor `floor` (not-a-number only
  // as not-a-number).
  static bool close(const double a, const double b, const bool exact, const double floor = 1.0) {
    if (exact) return lake_same_bits(a, b);
    if (a != a || b != b) return a != a && b != b;
    return std::fabs(a - b) <= clocks_tolerance * std::max({floor, std::fabs(a), std::fabs(b)});
  }
  // THE COUNTS: held exactly, but the events, the spills (lakes filling to their sill) and the stays (lakes coming to
  // rest on a ground) in a call with a unit held to the tolerance (any clock ran in it), which are written to the log
  // (`counts`) and counted (events_apart), not held. Measured on the DEM watershed at 58 from a saturated start: on one
  // rank the events differed in 406 of 3319 calls, 1472 more over a run of 22.9 million (Agate jobs 11258496 and
  // 11266440); on 8 ranks the events in 68 to 277 calls a rank with clocked units, and on one rank the spills in 130
  // calls, 191 more (job 11266440); every cell, lake and send held to the tolerance in every call, and the merges,
  // splits and stays exactly. Why the clocks count other events and spills is not measured; a likely cause is that each
  // lake's event falls at its own moment, where a turn takes every lake whose event lies within 1e-12 of the earliest,
  // and a lake whose rate is a rounding from zero at its sill may fill twice.
  //   THE STAYS TOO (the coordinator, 2026-12-26). From the start 2 m below ground, where lakes give to flats and come
  // to rest on them, the stays differ by one in 68 calls of one rank with per-lake clocks alone (fork-master 8a65b36f,
  // job 11276010), and in those and 2 more with the sheet clock (job 11274830), always with the events, and with every
  // cell, lake and send held to the tolerance: an event a rounding apart taken once more. A call whose units all ran by
  // turns still holds every count exactly (unit case: "a count that differs ... in an unclocked call").
  //   `events_same`: whether the counts the clocks may move are the same (for events_apart and the log).
  static bool counts_held(const ExtendedFsmResult& r, const ExtendedFsmResult& o, const bool all_exact, bool& events_same) {
    events_same = r.events == o.events && r.spills == o.spills && r.stays == o.stays;
    return (events_same || !all_exact) && r.merges == o.merges && r.splits == o.splits && r.ran_out == o.ran_out &&
           close(r.dropped, o.dropped, all_exact);
  }
  // A UNIT'S OWN SCALES, for the floor: its water (the area x (|stored water| + |inflow| x the stage) of its cells, m^3),
  // its deepest range of levels (its cells' highest ground less its lowest, plus the deepest stored water, m), and its
  // area (m^2). By node (each node's unit); the identity check makes them once a call.
  struct Scales { std::vector<double> water, range, area; };
  static Scales scales_of(const ExtendedFsm& net, const std::vector<double>& stored0, const std::vector<double>& inflow, const double tau) {
    std::size_t nu = 0;
    for (const long u : net.unit_of) nu = std::max(nu, static_cast<std::size_t>(u + 1));
    std::vector<double> w(nu, 0.0), lo(nu, std::numeric_limits<double>::infinity()), hi(nu, -std::numeric_limits<double>::infinity()), deep(nu, 0.0), ar(nu, 0.0);
    for (std::size_t c = 0; c < net.z.size(); c++) {
      if (net.leaf_of[c] < 0) continue;
      const long u = net.unit_of[static_cast<std::size_t>(net.leaf_of[c])];
      if (u < 0) continue;
      const std::size_t i = static_cast<std::size_t>(u);
      w[i] += net.area[c] * (std::fabs(stored0[c]) + std::fabs(inflow[c]) * tau);
      lo[i] = std::min(lo[i], net.z[c]); hi[i] = std::max(hi[i], net.z[c]);
      deep[i] = std::max(deep[i], std::fabs(stored0[c]));
      ar[i] += net.area[c];
    }
    Scales sc;
    const std::size_t nn = net.nodes.size();
    sc.water.assign(nn, 1.0); sc.range.assign(nn, 1.0); sc.area.assign(nn, 1.0);
    for (std::size_t k = 0; k < nn && k < net.unit_of.size(); k++) {
      const long u = net.unit_of[k];
      if (u < 0 || static_cast<std::size_t>(u) >= nu || !(hi[static_cast<std::size_t>(u)] >= lo[static_cast<std::size_t>(u)])) continue;
      const std::size_t i = static_cast<std::size_t>(u);
      sc.water[k] = std::max(1.0, w[i]); sc.range[k] = std::max(1.0, hi[i] - lo[i] + deep[i]); sc.area[k] = std::max(1.0, ar[i]);
    }
    return sc;
  }
  FILE* log = nullptr;
  // (one struct, so that a unit case that makes a call differ on purpose, to show the check bites, can put the
  // counts back as they were)
  struct Counts {
    long calls = 0, differ = 0;                               // calls compared, and those in which anything differed
    long cells_differ = 0, lakes_differ = 0, counts_differ = 0, sends_differ = 0, memo_differ = 0;
    long own_differ = 0, changed_unmade = 0, outside_prefix = 0;
    long f1 = 0, standing_unlike = 0, taken = 0;              // F1; cells kept by a flag they do not fit; calls that took the standing lakes up
    long cells = 0, opened = 0, wet = 0;                      // the cells of the networks run, made, and under water at the end, summed over the calls
    long units_held = 0, units_differ = 0;                    // turns of the units' order held against the scan, and those that differ
    long finishes = 0, finish_differ = 0;                     // a caller's finishes held against its last call's answer, and those that differ
    long starts_held = 0, starts_differ = 0;                  // a caller's starting water kept for a solve, held against it gathered again
    long remade_by_mark = 0;                                  // calls that made the standing lakes again because the caller's mark moved
    long near_calls = 0, near_nodes = 0;                      // calls with a unit held to the tolerance (per-lake clocks), and its nodes summed
    long events_apart = 0;                                    // of those, the calls whose events, spills or stays count is not the frozen copy's (logged, not held)
  } n;
  // a caller's space (ExtendedFsmSpace with defer_end): what its last call's cells evaporated and shed, as the call
  // finished at once gives them (extended_fsm_finish holds the caller's finish against it)
  std::map<const ExtendedFsmSpace*, std::pair<std::vector<double>, std::vector<double>>> finish_want;
  all_cells::ExtendedFsmSpace                                    old_space;   // the frozen extended FSM's arrays
  std::map<const LakeStandingMemo*, all_cells::LakeStandingMemo> old_memos;   // its standing lakes, one for each memo of a caller
  void from_environment() {
    const char* e = std::getenv("WTM_EFSM_BESIDE");
    if (!e) return;
    on = true;
    if (*e && std::strcmp(e, "1") != 0) {
      char name[4096];
      std::snprintf(name, sizeof name, "%s/beside.%ld.txt", e, static_cast<long>(getpid()));
      log = std::fopen(name, "w");
      if (!log) std::fprintf(stderr, "EXTENDED FSM BESIDE: cannot write %s; the totals go to the error stream only\n", name);
      else std::setvbuf(log, nullptr, _IOLBF, 0);            // line by line: a run that ends without closing it loses no call
    }
  }
  void report(FILE* f) const {
    std::fprintf(f, "EXTENDED FSM BESIDE (process %ld): %ld calls held against the extended FSM of every cell; calls that differ %ld | cells that differ %ld, "
                 "lakes %ld, counts %ld, sends %ld, standing lakes taken %ld | cells not made whose answer is not their own %ld, cells changed but "
                 "not made %ld, cells outside the prefix rule %ld, F1 %ld, cells kept by a flag they do not fit %ld | cells run %ld, made %ld "
                 "(%.2f %%), under water at the end %ld (%.2f %%); calls that took the standing lakes up %ld | turns of the units' order held against "
                 "the scan %ld, that differ %ld | finishes held against the last call %ld, that differ %ld | starting water kept for a solve "
                 "held against it gathered again %ld times, differs %ld | standing lakes made again because the mark moved %ld (the frozen "
                 "extended FSM made them again too) | calls with units held to the tolerance (per-lake or sheet clocks) %ld, their nodes %ld, their events, spills or stays counted otherwise %ld\n",
                 static_cast<long>(getpid()), n.calls, n.differ, n.cells_differ, n.lakes_differ, n.counts_differ, n.sends_differ, n.memo_differ,
                 n.own_differ, n.changed_unmade, n.outside_prefix, n.f1, n.standing_unlike, n.cells, n.opened,
                 n.cells > 0 ? 100.0 * static_cast<double>(n.opened) / static_cast<double>(n.cells) : 0.0, n.wet,
                 n.cells > 0 ? 100.0 * static_cast<double>(n.wet) / static_cast<double>(n.cells) : 0.0, n.taken, n.units_held, n.units_differ, n.finishes, n.finish_differ,
                 n.starts_held, n.starts_differ, n.remade_by_mark, n.near_calls, n.near_nodes, n.events_apart);
  }
  ~ExtendedFsmBeside() {
    if (on && n.calls > 0) report(stderr);
    if (log) { report(log); std::fclose(log); }
  }
};
inline ExtendedFsmBeside& extended_fsm_beside() {
  static ExtendedFsmBeside beside;
  static const bool     read = (beside.from_environment(), true);
  (void)read;
  return beside;
}
inline bool extended_fsm_beside_on() { return extended_fsm_beside().on; }
// A caller that keeps its starting water for a solve (the model: src/solve_mark.hpp) holds it against the field
// gathered again (`differ`: not the same to the last bit).
inline void extended_fsm_beside_start(const bool differ) {
  ExtendedFsmBeside& B = extended_fsm_beside();
  B.n.starts_held++;
  B.n.starts_differ += differ ? 1 : 0;
  if (!differ) return;
  const char* what = "EXTENDED FSM BESIDE: the starting water kept for the solve DIFFERS from the field gathered again";
  if (B.strict) throw std::logic_error(what);
  std::fprintf(stderr, "%s\n", what);
}
inline void extended_fsm_beside_units(const bool differ) {
  ExtendedFsmBeside& B = extended_fsm_beside();
  B.n.units_held++;
  B.n.units_differ += differ ? 1 : 0;
}
// What one call of the exchange was handed, held against what another was: the same records, to the last bit; or, for
// a record from a node that `near` marks (per-lake clocks: ExtendedFsmResult::near), the same lumps and the same water
// handed over in a stage that ends at `end`, each to the tolerance (ExtendedFsmBeside::close).
inline bool lake_same_far(const std::vector<LakeFar>& a, const std::vector<LakeFar>& b, const std::vector<char>* near = nullptr, const double end = 0.0,
                          const ExtendedFsmBeside::Scales* sc = nullptr) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); i++) {
    const LakeSent &x = a[i].sent, &y = b[i].sent;
    const bool exact = !(near && a[i].from >= 0 && static_cast<std::size_t>(a[i].from) < near->size() && (*near)[static_cast<std::size_t>(a[i].from)]);
    if (!exact) {
      // the floors (ExtendedFsmBeside::close): the sending unit's water for what is handed over, the stage for a moment
      const std::size_t k = static_cast<std::size_t>(a[i].from);
      const double      water = sc && k < sc->water.size() ? sc->water[k] : 1.0, rate = water / std::max(end, 1.0), when = std::max(end, 1.0);
      if (a[i].to_leaf != b[i].to_leaf || x.li != y.li || x.lump.size() != y.lump.size()) return false;
      for (std::size_t j = 0; j < x.lump.size(); j++)
        if (!ExtendedFsmBeside::close(x.lump[j].t, y.lump[j].t, false, when) || !ExtendedFsmBeside::close(x.lump[j].amount, y.lump[j].amount, false, water)) return false;
      if (!ExtendedFsmBeside::close(x.rate.integral_to(end), y.rate.integral_to(end), false, water) || !ExtendedFsmBeside::close(x.last, y.last, false, rate)) return false;
      continue;
    }
    if (a[i].to_leaf != b[i].to_leaf || x.li != y.li || !lake_same_bits(x.last, y.last) || x.lump.size() != y.lump.size()) return false;
    for (std::size_t j = 0; j < x.lump.size(); j++)
      if (!lake_same_bits(x.lump[j].t, y.lump[j].t) || !lake_same_bits(x.lump[j].amount, y.lump[j].amount)) return false;
    std::vector<double> cx, cy;
    x.rate.each_change([&](const double t, const double v) { cx.push_back(t); cx.push_back(v); });
    y.rate.each_change([&](const double t, const double v) { cy.push_back(t); cy.push_back(v); });
    if (!lake_same_bits(cx, cy)) return false;
  }
  return true;
}

template <class Ramp>
inline ExtendedFsmResult extended_fsm_beside_run(const ExtendedFsm& net, const std::vector<double>& stored0, const std::vector<double>& inflow,
                                                 const double tau, Ramp&& ramp, const LakeOwnPaths* own, const std::vector<double>* direct,
                                                 const bool together, LakePipe* pipe, LakeStandingMemo* memo,
                                                 ExtendedFsmTiming* timing, ExtendedFsmCheck* check, ExtendedFsmSpace* space) {
  ExtendedFsmBeside& B = extended_fsm_beside();
  // the extended FSM, on spoiled arrays, with what it hands to the exchange and gets back written down
  ExtendedFsmSpace  space_of_this_call;
  ExtendedFsmSpace& sp = space ? *space : space_of_this_call;
  sp.spoil_for(net);
  // What the extended FSM hands the pipe and takes from it, written down: every record with its level, the records
  // sent as it sent them (before the pipe takes them), those taken as the pipe handed them (before it reads
  // them). The frozen extended FSM exchanges level by level: at each level's call it is held to the records sent at that
  // level, in the order of their nodes, and handed those taken that were sent at that level, in the order they
  // came (each leaf's in the order the extended FSM placed them: LakeSent::order).
  class Recording : public LakePipe {
   public:
    explicit Recording(LakePipe& p) : p_(p) {}
    bool                 in_level_order() const override { return p_.in_level_order(); }
    int                  levels() const override { return p_.levels(); }
    void                 send(const std::vector<int>& unit, std::vector<LakeFar>& going) override { sent.insert(sent.end(), going.begin(), going.end()); p_.send(unit, going); }
    void                 poll() override { p_.poll(); }
    long                 missing(const std::vector<int>& nodes) override { return p_.missing(nodes); }
    void                 arrived(std::vector<int>& nodes) override { p_.arrived(nodes); }
    void                 wait() override { p_.wait(); }
    std::vector<LakeFar> take(const int level, const std::vector<int>& nodes) override {
      std::vector<LakeFar> coming = p_.take(level, nodes);
      taken.insert(taken.end(), coming.begin(), coming.end());
      return coming;
    }
    void                 finish() override { p_.finish(); }
    std::vector<LakeFar> sent, taken;
   private:
    LakePipe& p_;
  };
  std::optional<Recording> recording;
  if (pipe) recording.emplace(*pipe);
  // the frozen extended FSM's standing lakes are made and taken in step with the caller's (a memo not yet made is new
  // to both)
  all_cells::LakeStandingMemo* old_memo = nullptr;
  if (memo) { old_memo = &B.old_memos[memo]; if (!memo->valid) *old_memo = all_cells::LakeStandingMemo{}; }
  const long taken0 = memo ? memo->taken : 0, old_taken0 = old_memo ? old_memo->taken : 0, made0 = memo ? memo->made : 0;
  // A caller's mark that MOVED (src/solve_mark.hpp: a new solve): the extended FSM makes the standing lakes again,
  // whatever the water, where the frozen one, which compares the water, takes its own up if the water is the same to
  // the last bit (on the Minneopa watershed at one rank, calls 3073 and 3217 of job 11247438). Both are right by their
  // own rule, and the answers are the same; but the counts differ (a call that makes the lakes counts their merges) and
  // so does whether they were taken up. So where the extended FSM made them again because the mark moved, the frozen
  // one makes them again too (`remade_by_mark`), and every answer and count is held as at any other call. A call that
  // made them again with the mark standing is not of this kind: it is held against the frozen one as it stands, and a
  // difference in taking them up is a difference (memo_differ).
  const bool mark_moved = memo && memo->valid && memo->mark >= 0 && memo->mark != memo->mark_made;
  // F1: a caller's mark that says the starting water is the memo's when it is not (the memo would be taken up for
  // water it was not made for). The starting water is compared here, where the extended FSM with a mark does not.
  const bool f1 = memo && memo->valid && memo->built == net.built && memo->mark >= 0 && memo->mark == memo->mark_made && !(memo->stored0 == stored0);
  const long        units_differ0 = B.n.units_differ;
  ExtendedFsmResult r = extended_fsm_margin(net, stored0, inflow, tau, ramp, own, direct, together, recording ? &*recording : nullptr, memo,
                                          timing, check, &sp);
  const long        units_differ = B.n.units_differ - units_differ0;   // turns at which the ready units' heap and the scan took different units
  // A call whose finish is left to the caller (defer_end): its answer finished now, on copies of what the finish works
  // on, is the answer compared here, and is kept, so that the caller's own finish, made later, can be held against it.
  std::vector<double> evaporated_now, shed_now;
  const bool          deferred = sp.end.on;
  if (deferred) {
    LakeCells      cells_now = sp.cells;
    LakeEndPending end_now   = sp.end;
    evaporated_now = r.evaporated; shed_now = r.shed;
    lake_end_finish(net, cells_now, end_now, evaporated_now, shed_now);
    B.finish_want[&sp] = {evaporated_now, shed_now};
  }
  const std::vector<double>& r_evaporated = deferred ? evaporated_now : r.evaporated;
  const std::vector<double>& r_shed       = deferred ? shed_now : r.shed;
  // each unit's own scales, for the tolerance's floors (ExtendedFsmBeside::close; made only where a unit is held to it)
  bool any_near = false;
  for (const char nr : r.near) any_near = any_near || nr != 0;
  const ExtendedFsmBeside::Scales scales = any_near ? ExtendedFsmBeside::scales_of(net, stored0, inflow, tau) : ExtendedFsmBeside::Scales{};
  // the frozen extended FSM: what came in is handed to it again; what it hands out is held against what the call did
  const int          far_levels = pipe ? pipe->levels() : 0;
  int                call = 0;
  long               sends_differ = 0;
  const LakeExchange replay = [&](const int level, std::vector<LakeFar>& going) {
    if (level != call || call >= far_levels) { sends_differ++; return std::vector<LakeFar>{}; }
    call++;
    const auto at_this_call = [&](const LakeFar& a) { return a.level == level || (level == far_levels - 1 && a.level > level); };
    std::vector<LakeFar> went, coming;
    for (const LakeFar& a : recording->sent) if (at_this_call(a)) went.push_back(a);
    std::stable_sort(went.begin(), went.end(), [](const LakeFar& a, const LakeFar& b) { return a.from < b.from; });
    if (!lake_same_far(went, going, &r.near, tau, &scales)) sends_differ++;
    for (const LakeFar& a : recording->taken) if (at_this_call(a)) coming.push_back(a);
    return coming;
  };
  ExtendedFsmCheck old_check;                                  // (with `moments` the extended FSM takes no windows: the frozen one must not either)
  if (check) old_check.moments = check->moments;
  // (counted only where the frozen extended FSM would have taken its own up: its own test, all_cells memo_fits)
  const bool old_would_take = old_memo && old_memo->valid && old_memo->built == net.built && old_memo->together == together &&
                              old_memo->far == (pipe != nullptr) && old_memo->stored0 == stored0;
  const bool remade_by_mark = mark_moved && memo->made != made0 && old_would_take;
  if (remade_by_mark) old_memo->valid = false;                 // the frozen extended FSM makes them again too
  const ExtendedFsmResult o = all_cells::extended_fsm_stage_all_cells(net, stored0, inflow, tau, ramp, own, direct, together, pipe ? &replay : nullptr,
                                                                     far_levels, old_memo, nullptr, check ? &old_check : nullptr, &B.old_space);
  if (call != far_levels) sends_differ++;
  // the comparison: to the last bit, but what a unit with per-lake clocks answers for, and what a unit it sends to
  // answers for, to the tolerance (ExtendedFsmResult::near, ExtendedFsmBeside::close)
  const auto node_exact = [&](const long k) { return !(k >= 0 && static_cast<std::size_t>(k) < r.near.size() && r.near[static_cast<std::size_t>(k)]); };
  const auto cell_exact = [&](const std::size_t c) { return node_exact(net.leaf_of[c]); };
  const auto range_of = [&](const long k) { return k >= 0 && static_cast<std::size_t>(k) < scales.range.size() ? scales.range[static_cast<std::size_t>(k)] : 1.0; };
  bool       all_exact = true;
  for (const char n : r.near) all_exact = all_exact && n == 0;
  const auto cell_same = [&](const std::size_t c) {
    const bool   exact = cell_exact(c);
    const double range = range_of(net.leaf_of[c]);
    return ExtendedFsmBeside::close(r.stored_end[c], o.stored_end[c], exact, range) && ExtendedFsmBeside::close(r_evaporated[c], o.evaporated[c], exact, range) &&
           ExtendedFsmBeside::close(r_shed[c], o.shed[c], exact, range) && r.lake[c] == o.lake[c];
  };
  long cells_differ = 0;
  const bool sized = r.stored_end.size() == o.stored_end.size() && r_evaporated.size() == o.evaporated.size() && r_shed.size() == o.shed.size() &&
                     r.lake.size() == o.lake.size();
  if (!sized) cells_differ = static_cast<long>(net.z.size()) + 1;
  else
    for (std::size_t c = 0; c < r.stored_end.size(); c++)
      if (!cell_same(c)) cells_differ++;
  bool lakes_same = r.lakes.size() == o.lakes.size();
  for (std::size_t i = 0; lakes_same && i < r.lakes.size(); i++) {
    const Lake &a = r.lakes[i], &b = o.lakes[i];
    const bool        exact = node_exact(a.node);
    const std::size_t k = static_cast<std::size_t>(a.node);
    const double      range = range_of(a.node), area = k < scales.area.size() ? scales.area[k] : 1.0, water = k < scales.water.size() ? scales.water[k] : 1.0;
    lakes_same = a.name == b.name && a.node == b.node && ExtendedFsmBeside::close(a.level, b.level, exact, range) && ExtendedFsmBeside::close(a.area, b.area, exact, area) &&
                 ExtendedFsmBeside::close(a.volume, b.volume, exact, water) && ExtendedFsmBeside::close(a.evaporated, b.evaporated, exact, water);
  }
  bool       events_same = true;
  const bool counts_same = ExtendedFsmBeside::counts_held(r, o, all_exact, events_same);
  const bool memo_same = !memo || (memo->taken - taken0) == (old_memo->taken - old_taken0);
  const bool taken = memo && memo->taken != taken0 && memo->standing.size() == net.z.size();   // the call took the standing lakes up
  const long standing_unlike = memo && memo->made != made0 ? memo->standing_unlike : 0;           // the call made them: cells kept by a flag they do not fit
  // the margin version's own objects: the cells it did not make
  const std::size_t        ncell = net.z.size();
  std::vector<char>        made(ncell, 0);
  for (const std::size_t c : sp.cells.opened()) made[c] = 1;
  long own_differ = 0, changed_unmade = 0, wet = 0;
  const all_cells::ExtendedFsmSpace& os = B.old_space;
  const bool old_sized = os.surf.size() == ncell && os.S.size() == ncell && os.E.size() == ncell && os.base_t.size() == ncell &&
                         os.plan_S.size() == ncell && os.plan_E.size() == ncell && os.give.size() == ncell && os.wet.size() == ncell &&
                         os.held.size() == ncell && os.pin.size() == ncell;
  for (std::size_t c = 0; c < ncell && sized; c++) {
    if (r.lake[c] >= 0) wet++;
    if (made[c] || net.leaf_of[c] < 0) continue;
    if (!cell_same(c)) own_differ++;
    if (!old_sized) { changed_unmade++; continue; }
    LakeCellPlanned      pl;
    const LakeCellState s0 = lake_cell_made(net, c, stored0[c], inflow[c], own, tau, ramp, lake_cell_surface(net.porosity[c]), taken && memo->standing[c] != 0, pl);
    if (!(lake_same_bits(os.surf[c], s0.surf) && lake_same_bits(os.S[c], s0.S) && lake_same_bits(os.E[c], s0.E) && lake_same_bits(os.base_t[c], s0.base_t) &&
          lake_same_bits(os.plan_S[c], s0.plan_S) && lake_same_bits(os.plan_E[c], s0.plan_E) && lake_same_bits(os.give[c], s0.give) &&
          os.wet[c] == s0.wet && os.held[c] == s0.held && os.pin[c] == s0.pin && lake_same_bits(os.shed.feed(c), pl.feed) &&
          lake_same_bits(os.shed.arrives(c), pl.arrives))) changed_unmade++;
  }
  const bool same = cells_differ == 0 && lakes_same && counts_same && sends_differ == 0 && memo_same && own_differ == 0 && changed_unmade == 0 &&
                    r.outside_prefix == 0 && !f1 && standing_unlike == 0 && units_differ == 0;
  ExtendedFsmBeside::Counts& N = B.n;
  N.calls++; N.cells += static_cast<long>(ncell); N.opened += static_cast<long>(sp.cells.opened().size()); N.wet += wet;
  N.cells_differ += cells_differ; N.lakes_differ += lakes_same ? 0 : 1; N.counts_differ += counts_same ? 0 : 1; N.sends_differ += sends_differ;
  N.memo_differ += memo_same ? 0 : 1;
  N.own_differ += own_differ; N.changed_unmade += changed_unmade; N.outside_prefix += r.outside_prefix;
  N.f1 += f1 ? 1 : 0; N.standing_unlike += standing_unlike; N.taken += taken ? 1 : 0; N.remade_by_mark += remade_by_mark ? 1 : 0;
  if (!all_exact) { N.near_calls++; for (const char n : r.near) N.near_nodes += n ? 1 : 0; N.events_apart += events_same ? 0 : 1; }
  if (!same) N.differ++;
  if (B.log)
    std::fprintf(B.log, "call %ld cells %zu made %zu wet %ld events %ld merges %ld splits %ld taken %d | cells_differ %ld lakes_same %d counts_same %d sends_differ %ld "
                 "memo_same %d own_differ %ld changed_unmade %ld outside_prefix %ld f1 %d standing_unlike %ld units_differ %ld remade_by_mark %d "
                 "\n",
                 N.calls, ncell, sp.cells.opened().size(), wet, r.events, r.merges, r.splits, taken ? 1 : 0, cells_differ, lakes_same ? 1 : 0, counts_same ? 1 : 0,
                 sends_differ, memo_same ? 1 : 0, own_differ, changed_unmade, r.outside_prefix, f1 ? 1 : 0, standing_unlike, units_differ, remade_by_mark ? 1 : 0);
  if (B.log && (!counts_same || !events_same))                                 // which counts: the call's, then the frozen extended FSM's
    std::fprintf(B.log, "counts %ld events %ld %ld merges %ld %ld splits %ld %ld spills %ld %ld stays %ld %ld ran_out %d %d dropped %.17g %.17g near %d\n",
                 N.calls, r.events, o.events, r.merges, o.merges, r.splits, o.splits, r.spills, o.spills, r.stays, o.stays, r.ran_out ? 1 : 0,
                 o.ran_out ? 1 : 0, r.dropped, o.dropped, all_exact ? 0 : 1);
  if (!same) {
    char what[1024];
    std::snprintf(what, sizeof what, "EXTENDED FSM BESIDE call %ld DIFFERS from the extended FSM of every cell: cells %ld, lakes %s, counts %s, sends %ld, standing lakes %s; "
                  "cells not made whose answer is not their own %ld, cells changed but not made %ld, cells outside the prefix rule %ld; a stage mark that "
                  "stood while the starting water changed (F1) %d, cells under the standing water kept by a flag they do not fit %ld, turns of the "
                  "units' order unlike the scan's %ld",
                  N.calls, cells_differ, lakes_same ? "same" : "DIFFER", counts_same ? "same" : "DIFFER", sends_differ, memo_same ? "same" : "DIFFER",
                  own_differ, changed_unmade, r.outside_prefix, f1 ? 1 : 0, standing_unlike, units_differ);
    if (B.strict) throw std::logic_error(what);
    std::fprintf(stderr, "%s\n", what);
  }
  return r;
}

// THE CALLER'S FINISH (2026-12-26; LakeEndPending): what the cells its last call made evaporated and shed, into the
// result's arrays it handed back to `sp` (ExtendedFsmSpace::take_back): sp.evaporated and sp.shed_out. Made after a
// solve, before anything reads them, on the state the last call left. With the identity check on, held against that
// call's answer as it finished at once, to the last bit (`finishes`, `finish_differ`). True if it finished now.
inline bool extended_fsm_finish(const ExtendedFsm& net, ExtendedFsmSpace& sp) {
  if (!lake_end_finish(net, sp.cells, sp.end, sp.evaporated, sp.shed_out, &sp.unmet)) return false;
  ExtendedFsmBeside& B = extended_fsm_beside();
  if (!B.on) return true;
  const auto want = B.finish_want.find(&sp);
  const bool same = want != B.finish_want.end() && lake_same_bits(sp.evaporated, want->second.first) && lake_same_bits(sp.shed_out, want->second.second);
  B.n.finishes++;
  if (!same) {
    B.n.finish_differ++;
    const char* what = "EXTENDED FSM BESIDE: a caller's finish DIFFERS from its last call's answer finished at once (what the cells evaporated and shed)";
    if (B.strict) throw std::logic_error(what);
    std::fprintf(stderr, "%s\n", what);
  }
  if (B.log) std::fprintf(B.log, "finish %ld same %d\n", B.n.finishes, same ? 1 : 0);
  return true;
}

// THE LAKES OF A LANDSCAPE THROUGH ONE STAGE (extended_fsm_margin: lake_hand, the extended FSM, every cell's answer),
// held against the extended FSM of every cell when the identity check is on (extended_fsm_beside). Its call is the
// call the model and the unit cases have always made.
template <class Ramp>
inline ExtendedFsmResult extended_fsm_stage(const ExtendedFsm& net, const std::vector<double>& stored0,
                                           const std::vector<double>& inflow, const double tau, Ramp&& ramp,
                                           const LakeOwnPaths* own = nullptr,
                                           const std::vector<double>* direct = nullptr, const bool together = false,
                                           const LakeExchange* far = nullptr, const int far_levels = 0,
                                           LakeStandingMemo* memo = nullptr, ExtendedFsmTiming* timing = nullptr,
                                           ExtendedFsmCheck* check = nullptr, ExtendedFsmSpace* space = nullptr, LakePipe* pipe = nullptr) {
  std::optional<LakeLevelPipe> by_levels;                    // a LakeExchange, level by level (the unit cases)
  if (far && !pipe) pipe = &by_levels.emplace(*far, far_levels);
  if (extended_fsm_beside().on)
    return extended_fsm_beside_run(net, stored0, inflow, tau, ramp, own, direct, together, pipe, memo, timing, check, space);
  return extended_fsm_margin(net, stored0, inflow, tau, ramp, own, direct, together, pipe, memo, timing, check, space);
}

}  // namespace wtm

#endif

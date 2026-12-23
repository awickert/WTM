#ifndef WTM_LAKE_NETWORK_HPP
#define WTM_LAKE_NETWORK_HPP

// EVERY LAKE OF A LANDSCAPE THROUGH ONE STAGE, TOGETHER (routing: in_solve; built 2026-12-20;
// benchmark/marginal_lake_evaporation/path_in_solve/README.md).
//
// src/lake_path.hpp follows ONE depression. A landscape's lakes are not independent: a lake that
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
// constant rates, as in lake_path.hpp, and the events are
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
// Pure functions over plain arrays: no PETSc, no MPI. Unit tests: src/test_lake_network.cpp.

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
#include <memory>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace wtm {

// One depression of the hierarchy, as the network needs it. Indices are into LakeNetwork::nodes.
struct LakeNode {
  int    parent = -1;        // the node that holds this one and its neighbor; -1: none (the ocean is next)
  int    lchild = -1, rchild = -1;
  int    neighbor = -1;      // the node this one overflows into as a whole; -1: none
  int    spill_leaf = -1;    // the leaf an overflow first runs into; -1: the ocean (or spill_far)
  // A NETWORK MAY BE ONE PART OF A LANDSCAPE'S (the units one MPI rank holds). Then an overflow can
  // run into a leaf of another part: spill_far names it by an id the parts agree on, spill_leaf is
  // -1, and the water is handed over through lake_network_path's exchange, not sent to the ocean.
  // `level`: the unit's place in the order of the WHOLE landscape (every unit after all that send
  // to it), so that the parts can be walked level by level; 0 when the network stands alone.
  long   spill_far = -1;
  int    level = 0;
  bool   contained = true;   // false: it only drains THROUGH its parent's ground and never merges into it
  double sill = std::numeric_limits<double>::infinity();
  std::vector<std::size_t> cells;   // grid indices, ascending ground elevation: every cell of every leaf under it
  // Filled by LakeNetwork::finish(): the cells in GROUNDS (runs of equal elevation), which a walk
  // needs at every call and which do not change between calls.
  std::vector<std::size_t> ground_start;   // index in `cells` where each ground begins, and cells.size() last
  std::size_t              grounds_to_sill = 0;   // grounds at or below the sill
  // STANDING WATER FOLLOWS THE PLAIN RULE: a lake's volume is its area times its depth (Andy,
  // 2026-12-20). So the water standing over a lake's first n grounds at level h is
  //     h x (their area) - (their sum of area times ground elevation),
  // two running sums over the grounds (up_area, up_area_z: [n] is over the first n), and the level
  // for a volume is the same line turned round. One arithmetic step each way, whatever the size of
  // the lake. (Summed cell by cell, a lake of 4,562 cells on benchmark/red_lakes cost 18 ms a walk.)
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
  // Its cells as ONE RANGE of the network's shedding order (LakeNetwork::shed_slot): [shed_lo, shed_hi).
  std::size_t              shed_lo = 0, shed_hi = 0;
  double                   split_level = -std::numeric_limits<double>::infinity();   // a merged lake splits here
};

struct LakeNetwork {
  std::vector<LakeNode> nodes;
  std::vector<double>   z, area, porosity, open, land;   // per grid cell; rates per unit of the stage's time
  double                tie = 1.0e-9;   // grounds closer than this in elevation are one ground (set by finish)
  long                  built = 0;      // which finished network this is (set by finish): LakeStandingMemo is kept for one
  // UNITS (set by finish). Lakes that can merge act on each other both ways and are followed
  // together: a unit is one tree of nodes joined by `parent`. Between units water runs one way,
  // from a unit over its sill into the unit that holds its spill leaf, so the units are walked one
  // at a time, upstream first, and each hands the next the overflow it sent and when
  // (lake_network_path). `units` is in that order; units caught in a ring of overflow links, which
  // no order can serve, are put together into one unit at the end.
  // THE TAG ARRAY. leaf_of[cell] is the leaf depression the cell lies in (-1: none): the depression
  // hierarchy's own label array, with its ocean label 0 turned into -1. A cell's LAKE is not stored
  // per cell: it is the lake that at this moment holds the cell's leaf (the leaf itself, or the
  // node it has merged into), found by going up the hierarchy, and the cell is IN that lake if its
  // ground is one of those the lake stands on. A lake is NAMED by the leaf under it with the
  // lowest pit (LakeNode::deepest_leaf), so the name of a lake that grows by merging is the name
  // its deepest part always had, and no cell is relabeled when lakes merge or split.
  std::vector<int>              leaf_of;
  std::vector<std::vector<int>> units;
  std::vector<int>              unit_of;
  std::vector<int>              unit_level;   // by unit: no unit sends to one of its own level or below
  // THE SHEDDING ORDER (set by finish). The cells of the network in an order in which the cells of every
  // node lie side by side: leaf after leaf as the hierarchy holds them, each leaf's cells as it lists them.
  // shed_slot[cell] is the cell's place in it (no_slot: the cell is in no leaf) and shed_slots their number.
  // A lake is a node, so anything summed over a lake's cells is a sum over one range of this order, whichever
  // lakes have merged or split (LakeShedding). A child that only drains through its parent (not `contained`)
  // is not part of the parent's lake, and its range lies outside the parent's.
  static constexpr std::size_t  no_slot = static_cast<std::size_t>(-1);
  std::vector<std::size_t>      shed_slot;
  std::size_t                   shed_slots = 0;
  // A part of a landscape (src/lake_parts.hpp) is told its nodes' levels, which there count RANK
  // CROSSINGS and so do not rise along a chain that stays inside the part: set this before finish()
  // and the levels are taken as given; the units of one level are then in an order in which each
  // still comes after those of the part that send to it.
  bool                          levels_given = false;

  // Fill the inner nodes' cell lists from their children's, and every node's grounds. Leaves
  // must hold their cells already. `tie`: grounds closer than this in elevation are one ground.
  void finish(const double tie_in = 1.0e-9) {
    tie = tie_in;
    { static long count = 0; built = ++count; }
    std::vector<char> done(nodes.size(), 0);
    for (std::size_t k = 0; k < nodes.size(); k++) build(static_cast<int>(k), done);
    for (LakeNode& nd : nodes) {
      const auto& cl = nd.cells;
      nd.ground_start.clear(); nd.grounds_to_sill = 0;
      nd.split_level = -std::numeric_limits<double>::infinity();
      if (cl.empty()) continue;
      nd.ground_start.push_back(0);
      for (std::size_t c = 1; c < cl.size(); c++)
        if (z[cl[c]] - z[cl[c - 1]] > tie) nd.ground_start.push_back(c);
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
        throw std::logic_error("LakeNetwork::finish: a leaf names a parent that does not hold it as a child");
  }

 private:
  void place(const int k) {   // the node's cells take the next places of the shedding order
    LakeNode& nd = nodes[k];
    nd.shed_lo = shed_slots;
    if (nd.lchild < 0 && nd.rchild < 0) {
      for (const std::size_t c : nd.cells) {
        if (shed_slot[c] != no_slot) throw std::logic_error("LakeNetwork::finish: a cell lies in two leaves");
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
    units.clear(); unit_of.assign(nn, -1); unit_level.clear();
    for (const int u : order) {
      for (const int k : raw[u]) unit_of[k] = static_cast<int>(units.size());
      units.push_back(raw[u]); unit_level.push_back(level[u]);
    }
    std::vector<int> ring;                              // what no order could place
    int ring_level = unit_level.empty() ? 0 : unit_level.back();
    for (int u = 0; u < nu; u++) if (waiting[u] > 0) { ring.insert(ring.end(), raw[u].begin(), raw[u].end()); ring_level = std::max(ring_level, level[u]); }
    if (!ring.empty()) { for (const int k : ring) unit_of[k] = static_cast<int>(units.size()); units.push_back(ring); unit_level.push_back(ring_level); }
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
    std::sort(nd.cells.begin(), nd.cells.end(),
              [&](const std::size_t a, const std::size_t b) { return z[a] < z[b] || (z[a] == z[b] && a < b); });
    nd.cells.erase(std::unique(nd.cells.begin(), nd.cells.end()), nd.cells.end());
  }
};

// A LAKE, AS THE WALK LEAVES IT: the part of a depression with standing water, as one object.
struct Lake {
  int    name = -1;        // the leaf under it with the lowest pit (LakeNode::deepest_leaf)
  int    node = -1;        // the node of the hierarchy it fills
  double level = 0.0;      // its one water level (the elevation of its surface)
  double area = 0.0;       // its surface area
  double volume = 0.0;     // its standing water (m^3)
  double evaporated = 0.0; // what it evaporated during the stage (m^3)
};

struct LakeNetworkResult {
  std::vector<double> stored_end, evaporated, shed;   // per grid cell; NaN / 0 / 0 for a cell in no node
  std::vector<Lake>   lakes;                          // the lakes standing at the end of the stage
  std::vector<int>    lake;                           // per grid cell: the NAME of the lake it is under at the end, -1 if none
  long events = 0, merges = 0, splits = 0, spills = 0, stays = 0;
  bool ran_out = false;   // the event guard ended the walk before the stage did (a defect if ever true)
  // Water found above a lake's top at the end of the stage (m^3), which the end state cannot hold
  // and does not. It must be zero; it is reported so that it can never be dropped in silence.
  double dropped = 0.0;
};

// WHERE A WALK'S CLOCK TIME GOES (output.trace.timing; 2026-12-22). Handed to lake_network_path, it is added to
// at every walk: the seconds in each part of the walk, and for each unit the seconds, the turns of its guard
// loop and the events. A clock reading at each boundary between parts, about ten a turn; without it, none.
// `reached`: the cells a lake has acted on in any walk so far (one entry a cell of the network; the union over
// the run). Every other cell has only ever followed its own path (lake_cell_own_path).
// THE MARGIN (2026-12-23): of the cells a lake reaches, most lie well under it the whole stage and need only its
// level. `margin_cells`: the cells a lake acted on in a walk AFTER the standing water was settled, i.e. while
// the units were walked (ground the level crossed, stood on or gave to, and dry cells brought up to date),
// each counted once a walk and summed over the walks; `wet_cells`: the cells under water at the end of each
// walk, summed likewise; `walks`: the walks. Divided by `walks` they are a walk's own numbers.
// WHAT THE DRY CELLS SHED (LakeShedding; the part `shedding` is the seconds of making its sums, once a walk):
// `shed_made_cells`: the cells that making goes over, summed over the walks; `shed_writes`: how often a cell's
// shedding changed after that (by unit in unit_shed_writes) and `shed_arrivals`: how often a cell reached its
// surface and began to shed; `rate_reads`: how often a lake's dry rate was read from the sums again.
struct LakeWalkTiming {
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
  std::vector<long>         margin_walk;   // by cell: the last walk that counted it in margin_cells
  long                      walks = 0, margin_cells = 0, wet_cells = 0;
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
};

// THE PATH OF ONE CELL OF THE NETWORK BY ITSELF through a whole stage: from its start (what stands
// above its surface belongs to its lake, not to it), on its own inflow, as ground that holds no
// standing water. Every cell begins the walk with this path, and most keep it: only the cells a
// lake reaches are followed again. It depends on nothing but the cell, so the model computes it
// where the cell lives, on every rank at once, and hands the walk the results (LakeOwnPaths); the
// walk computes it itself when none are given. One function, so the two cannot differ.
template <class Ramp>
inline EvapPath lake_cell_own_path(const double stored0, const double inflow, const double tau, const double open,
                                   const double land, const double porosity, Ramp&& ramp) {
  return evaporation_path(std::min(stored0, storedVolume(0.0, porosity)), inflow, tau, open, land, porosity, false, ramp);
}
struct LakeOwnPaths {   // per grid cell, as lake_cell_own_path returned them
  const std::vector<double>* stored_end = nullptr;
  const std::vector<double>* evaporated = nullptr;
  const std::vector<double>* at_surface = nullptr;
};
// `direct` (optional; per grid cell, a depth per unit of the stage's time): water that falls on a
// cell and RUNS OFF without entering its ground (the model's runoff split). It reaches the cell's
// lake at once and at a constant rate, whether the cell is dry ground or under the lake, and it is
// not part of `inflow`.

// WHAT ONE UNIT SENDS ANOTHER over a sill: the rate from each moment it changed, and any lump
// handed over at an instant. Between the parts of a landscape (spill_far) these go through an
// exchange the caller supplies: after the walk has finished every unit of one level it gives the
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
    if (to - from <= short_span) {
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
    if (hi - lo <= short_span) {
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
  // For LakeWalkCheck, which takes a stretch twice: the entries after the first n are taken away again.
  void cut(const std::size_t n) {
    at.resize(n); sum_.clear(); low_.clear();
    least = std::numeric_limits<double>::infinity();
    for (const LakeFlow& f : at) least = std::min(least, f.amount);
  }

 private:
  static constexpr std::size_t short_span = 16;              // up to here the entries themselves are gone over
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
  // For LakeWalkCheck: what was written after the mark is taken away again.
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
struct LakeSent { LakeSeries rate; std::vector<LakeFlow> lump; std::size_t li = 0; double last = 0.0; };
struct LakeFar  { long to_leaf = -1; LakeSent sent; };
using LakeExchange = std::function<std::vector<LakeFar>(int level, std::vector<LakeFar>& sent_far)>;

// THE STANDING LAKES, KEPT FROM ONE WALK TO THE NEXT (2026-12-22; Andy: "Is it worthwhile simply remembering
// where the water is and changing the lakes marginally as opposed to rebuilding them from scratch?").
// A walk starts from every leaf depression as a lake of its own and merges upward. Where the starting water
// stands above a sill, that merging does not depend on the inflows: it is the same at every evaluation of
// the residual in a stage, because the starting water is. On the settled Minneopa Creek watershed every
// one of a walk's 1,722 merges was of that kind (benchmark/minneopa/results.txt, section 16). So the walk
// first settles the standing water by itself (its first phase, which looks at no inflow), and what that
// phase leaves is kept here: the lakes, the cells it touched, and the lumps it handed on. The next walk with
// the same network and the same starting water takes it up and does not rebuild. The caller owns the memo;
// without one, every walk makes the phase again, and the answer is the same to the last bit.
struct LakeStandingMemo {
  bool                valid = false;
  long                built = 0;             // the network's (LakeNetwork::built)
  bool                together = false, far = false;
  std::vector<double> stored0;               // the starting water it was made for
  // every node's lake after the phase
  std::vector<char>        active;
  std::vector<std::size_t> mg;
  std::vector<int>         regime;
  std::vector<double>      W, giving, R_at, carry, to_ocean;
  // the cells the phase brought up to date, and how it left them
  std::vector<std::size_t> cells;
  std::vector<double>      S, base_t, feed, arrives, give;
  std::vector<char>        wet, held, pin;
  // the lumps it handed to other units and to other ranks
  std::vector<std::vector<LakeSent>> into;
  std::vector<int>                   sent_as;
  std::vector<LakeSent>              far_out;
  std::vector<char>                  far_used;
  long merges = 0;
  long taken = 0, made = 0;                  // walks that took it up, and walks that made it
};

// WHAT A LAKE'S DRY CELLS SHED TO IT, KEPT UP TO DATE (2026-12-23). A dry cell that stands at its surface
// sheds its surplus to its lake: `feed`, from the moment `arrives` (lake_network_path, plan). The lake's rate
// holds the sum of that over its dry cells. Until this struct the sum was made again from the cells whenever
// one of them had changed: on the Minneopa watershed from a saturated start 11 million times in 230 walks,
// 400 to 500 cells each time and a sort of those still to arrive, after events that had changed ONE cell's
// shedding or none (benchmark/minneopa/results.txt, section 33). Here nothing is made again:
//
//   one definition   what a cell sheds NOW is its feed if it has arrived and nothing if not (shedding).
//                    Every write of a cell's feed or arrival goes through set(), and time passing an arrival
//                    through advance(); nothing else can change what a cell sheds.
//   the sums         the cells lie in the network's shedding order, in which every lake is one range
//                    (LakeNetwork::shed_slot). Above them stands a tree of sums of two: a write changes the
//                    sums on the way up from its cell and no others, and the sum over any range, i.e. over
//                    any lake however it was merged, is read from a few of them (rate). Merging and splitting
//                    lakes moves nothing.
//   the waiting      cells that will arrive later in the stage wait by unit, earliest first. A cell planned
//                    again leaves its old entry behind: an entry counts only while it still names the
//                    cell's arrival.
//
// WHY SUMS OF TWO AND NOT "TAKE THE OLD VALUE OFF, ADD THE NEW". A sum kept by subtracting holds the rounding
// of everything that was ever in it. The rules ask whether a lake's rate is above zero, below it, or the
// same as it was, with no margin; a lake whose cells shed nothing must read exactly nothing. Every sum here
// is made by additions of the present values alone, so it does not depend on what went before.
//
// The sums are made once a walk (make), when the standing water has been settled: that phase asks for no
// rate. Before it, set() only writes the cell.
struct LakeShedding {
  static double shedding(const double feed, const double arrives, const double t) { return arrives <= t ? feed : 0.0; }

  void begin(const std::size_t ncell) {
    feed_.assign(ncell, 0.0);
    arrives_.assign(ncell, std::numeric_limits<double>::infinity());
    made_ = false;
  }
  double feed(const std::size_t c) const { return feed_[c]; }
  double arrives(const std::size_t c) const { return arrives_[c]; }
  bool   made() const { return made_; }
  // what the cell sheds now, as the sums hold it
  double now(const std::size_t c) const { return sum_[n_ + (*slot_)[c]]; }

  // The sums and the waiting cells, from every cell as it stands at the moment t. unit_of(c): the unit that
  // is walked with the cell's lake; `units` their number.
  template <class UnitOf>
  void make(const std::vector<std::size_t>& slot, const std::size_t slots, const std::size_t units, const double t, UnitOf&& unit_of) {
    slot_ = &slot; n_ = slots;
    sum_.resize(2 * n_);                                     // (not filled: every cell's entry is written below, and then every sum of two)
    waiting_.resize(units);
    for (auto& w : waiting_) w.clear();                      // (emptied, not made again: a kept LakeShedding keeps their room)
    for (std::size_t c = 0; c < slot.size(); c++) {
      if (slot[c] == LakeNetwork::no_slot) continue;
      sum_[n_ + slot[c]] = shedding(feed_[c], arrives_[c], t);
      if (arrives_[c] > t && arrives_[c] < std::numeric_limits<double>::infinity()) waiting_[unit_of(c)].push_back({arrives_[c], c});
    }
    for (std::size_t i = n_; i-- > 1;) sum_[i] = sum_[2 * i] + sum_[2 * i + 1];
    for (auto& w : waiting_) std::make_heap(w.begin(), w.end(), later);
    made_ = true;
  }
  // The cell's feed and arrival are these from the moment t. True if what it sheds now changed.
  bool set(const std::size_t c, const std::size_t unit, const double feed, const double arrives, const double t) {
    feed_[c] = feed; arrives_[c] = arrives;
    if (!made_) return false;
    if (arrives > t && arrives < std::numeric_limits<double>::infinity()) {
      waiting_[unit].push_back({arrives, c});
      std::push_heap(waiting_[unit].begin(), waiting_[unit].end(), later);
    }
    return put(c, shedding(feed, arrives, t));
  }
  // Time has come to t: every cell of the unit that has arrived by now sheds. arrived(c) for each.
  template <class Arrived>
  void advance(const std::size_t unit, const double t, Arrived&& arrived) {
    auto& w = waiting_[unit];
    while (!w.empty() && w.front().at <= t) {
      const Waiting e = w.front();
      std::pop_heap(w.begin(), w.end(), later); w.pop_back();
      if (arrives_[e.cell] != e.at) continue;                 // planned again since: its present entry is elsewhere
      put(e.cell, shedding(feed_[e.cell], arrives_[e.cell], t));
      arrived(e.cell);
    }
  }
  // When the unit's next cell arrives (infinity: none will).
  double next(const std::size_t unit) {
    auto& w = waiting_[unit];
    while (!w.empty() && arrives_[w.front().cell] != w.front().at) { std::pop_heap(w.begin(), w.end(), later); w.pop_back(); }
    return w.empty() ? std::numeric_limits<double>::infinity() : w.front().at;
  }
  // For unit cases: not-a-number in every entry of the sums, which make() does not fill before it writes them.
  void spoil() { std::fill(sum_.begin(), sum_.end(), std::numeric_limits<double>::quiet_NaN()); }
  // What the cells in the places [lo, hi) of the order shed now, together.
  double rate(std::size_t lo, std::size_t hi) const {
    double left = 0.0, right = 0.0;
    for (lo += n_, hi += n_; lo < hi; lo >>= 1, hi >>= 1) {
      if (lo & 1) left += sum_[lo++];
      if (hi & 1) right = sum_[--hi] + right;
    }
    return left + right;
  }

 private:
  struct Waiting { double at; std::size_t cell; };
  static bool later(const Waiting& a, const Waiting& b) { return a.at > b.at; }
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
  std::vector<std::vector<Waiting>> waiting_;                // by unit: a heap, the earliest arrival first
  bool                              made_ = false;
};

// WHAT THE RULES OF THE WALK HAVE STILL TO DO, KEPT AT THE EVENTS (2026-12-23). After an event the walk
// applies its rules to the lakes of the unit in rounds until nothing changes (lake_network_path, step (1)).
// This struct holds what decides how much of a round there is to do, and every write of it is here.
//
//   the regime       what a lake is doing: MOVING (its level rises or falls through a ground), STAYING (it
//                    rests on a ground), GIVING (it gives to a ground whose pores are not full), FULL (it
//                    stands at its sill and sends on its surplus). It is read anywhere, as a plain value, and
//                    written by set_regime alone: an assignment to it does not compile.
//   the spills       where each lake's overflow goes and what each full lake sends on (the walk's set_targets
//                    and spills_now) were made again at every round of the rules: on the Minneopa watershed
//                    from a saturated start 11.5 million times in 230 walks, while after a rule had applied
//                    they came out different, for any lake, in at most 4 % of the rounds, and in the first
//                    round of a turn in at most 21 % (benchmark/minneopa/results.txt, section 35). They are
//                    ONE FUNCTION of: which nodes of the unit are lakes, which of those are full, the full
//                    lakes' dry rates, and what other units send in at this moment. So they STAND until an
//                    event changes one of those, and the event says so where it is applied:
//                      a node becomes a lake or stops being one   (the walk's set_active)
//                      a lake becomes full or stops being full    (set_regime)
//                      a full lake's dry rate is read again and is another number  (the walk's dry_rate_read)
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
  void begin_unit() { spills_stand_ = false; }          // a unit's walk begins: nothing of it has been made yet
  void spills_changed() { spills_stand_ = false; }      // an event changed what the spills are made from
  void spills_made() { spills_stand_ = true; }
  bool spills_stand() const { return spills_stand_; }

 private:
  bool spills_stand_ = false;
};

// THE WALK'S ARRAYS, KEPT FROM ONE WALK TO THE NEXT (2026-12-23). A walk works on ten arrays with one entry a
// cell and two more in LakeShedding, on three with one entry a GROUND of every node (a cell is a ground of
// every node above its leaf: 4.9 grounds for each cell on the Minneopa watershed), and returns four a cell.
// Until this struct every walk made them all and gave them up at its end: on that watershed from a saturated
// start 2.6 of the walk's 18.7 seconds, and a walk is made at every evaluation of the residual
// (benchmark/minneopa/results.txt, section 36). The caller now keeps them here and hands the same
// LakeWalkSpace to every walk; without one a walk makes its own, as before.
//   KEEPING THEM GAINS NOTHING BY ITSELF: the time is in FILLING them, 27 MB a walk on the busiest of four
// ranks, not in making them (section 36). So what is kept is not filled where the walk writes an entry before
// it reads it:
//   surf, S, plan_S, plan_E     written for every cell at the start of the walk (the one pass over the cells)
//   ground_in                   a leaf's grounds are written in that pass; a node above is set to nothing when
//                               its sums are first made from its children's (ground_inflow)
//   under_water                 a node's running sum begins at nothing when it is first made (pooled)
//   under_since                 written when a ground goes under (went_under), and for the grounds a kept
//                               standing lake already covers when that lake is taken up
//   LakeShedding's sums         every cell's entry and every sum of two is written when they are made (make)
// The others are filled as before: a walk reads them where it has not written (E, base_t, give, wet, held,
// pin, what LakeShedding holds, and the result's four). spoil() is for unit cases: it puts not-a-number in
// every entry of the arrays that are not filled, so that a walk that read one before writing it would show it.
//   The result's arrays leave with the result. A caller that is done with a result hands them back
// (take_back) and the next walk uses them again; a caller that keeps the result loses nothing.
struct LakeWalkSpace {
  std::vector<double> surf, S, E, base_t, plan_S, plan_E, give;   // per grid cell
  std::vector<char>   wet, held, pin;
  LakeShedding        shed;
  std::vector<double> ground_in, under_water, under_since;        // per ground of every node
  std::vector<double> stored_end, evaporated, shed_out;           // the result's, between two walks
  std::vector<int>    lake;
  // MARGIN TRIAL: the end's passes (each lake's level and wet area; the cells by branch, lake after lake)
  struct EndSpan { int k; std::size_t w, h, d; };
  std::vector<double>      end_h, end_awet;
  std::vector<std::size_t> end_wet, end_held, end_dry;
  std::vector<EndSpan>     end_span;
  void take_back(LakeNetworkResult& r) {
    stored_end = std::move(r.stored_end); evaporated = std::move(r.evaporated); shed_out = std::move(r.shed); lake = std::move(r.lake);
  }
  void spoil() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::vector<double>* v : {&surf, &S, &plan_S, &plan_E, &ground_in, &under_water, &under_since}) std::fill(v->begin(), v->end(), nan);
    shed.spoil();
  }
};

// WHAT THE WALK KEEPS, HELD AGAINST WHAT IT IS KEPT FROM (for unit cases; it changes no answer). Handed to
// lake_network_path:
//   the dry rates    every time a lake's rate is asked for, what its dry cells shed is also summed from the
//                    cells themselves, as it was before LakeShedding: over the lake's cells above the grounds
//                    under water, those that have arrived. And every time the walk asks when the next cell of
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
//                    This is done with `moments` set, and the walk then takes NO windows: it is the walk
//                    moment by moment, the reference for the one with windows.
//   the windows      without `moments`, every plain stretch is taken moment by moment (plain_moments), put
//                    back, and taken as the walk takes it, with windows (held_stretch in lake_network_path
//                    says what must be the same to the last bit and what may differ by rounding).
//                    `windows_held`: the stretches held; `windows_taken`: those of them in which a window
//                    was taken (counted when a LakeWalkTiming is handed in too); `windows_differ`: those in
//                    which something that must be the same was not; `window_changes`: the changes of what
//                    the unit sends that were compared; `window_worst`, `window_worst_of_value`: the largest
//                    difference by rounding, as a share of the size of what was added and of the number.
struct LakeWalkCheck {
  long   rates = 0, nexts = 0, nexts_differ = 0;
  double worst = 0.0;
  long   lists = 0, lists_differ = 0;
  long   spills_held = 0, spills_differ = 0;
  long   plain_held = 0, plain_differ = 0;
  bool   moments = false;
  long   windows_held = 0, windows_taken = 0, windows_differ = 0, window_changes = 0;
  double window_worst = 0.0, window_worst_of_value = 0.0;
};

// A MEASURING TRIAL, NOT TO BE MERGED (2026-12-24, branch margin-walk-trial; step C0 of the margin walk's
// design). It counts and reads the clock; it changes no answer. One MarginTrial a process (a rank), added to
// by every walk that is handed a LakeWalkTiming (output.trace.timing) and by the model around the walk, and
// printed once a rank at the end of the run as MARGINTRIAL (WTM.cpp). What each entry is stands beside it.
//   The walk's start and end are run as SEPARATE PASSES over the cells so that each pass can be timed with two
// clock readings a walk and none a cell. Every sum is still made of the same numbers in the same order, and a
// cell's own writes do not depend on another cell's, so the answer is the same; the passes go over memory more
// than once, so their seconds add up to more than the one pass they replace.
//   WTM_MARGINTRIAL_VALUES=1: also hold every cell's state at the end of the units against its state when the
// standing water was settled, and look for a wet cell outside the prefix at every merge and split. Those passes
// are not booked to the walk's parts (t_own), but they go over every cell: read no time from such a run.
//   WTM_MARGINTRIAL_BARRIER=1: an MPI_Barrier before the fields are brought in and before the answers go out,
// timed by itself, so that what is left of lake_in and lake_out is work and the barrier is the waiting.
struct MarginTrial {
  enum Kind { SECONDS, COUNT, PER_WALK, LARGEST };
  enum Q {
    // the walk's start, by pass
    T_START_SURFACE,       // the surface of every cell
    T_START_STANDING_SUM,  // each leaf's standing water summed from its cells (and the leaf made a lake)
    T_START_STORED_WRITE,  // S[c] written
    T_START_PLAN,          // plan(c): the own path taken or made, plan_S and plan_E written, feed and arrival set
    T_START_GROUND_IN,     // each leaf ground's inflow summed
    T_START_DIRECT,        // each leaf's direct runoff summed
    // the walk's end, by pass
    T_END_CAME_OUT,        // came_out for every ground under water
    T_END_LEVEL,           // each lake's level, and what was dropped
    T_END_AWET,            // each lake's wet area summed over all its cells
    T_END_CLASSIFY,        // wet and held read for every cell; THE TRIAL'S OWN lists and counts are made here
    T_END_WET,             // the writes of the wet cells
    T_END_HELD,            // the writes of the held cells
    T_END_DRY,             // the writes of the cells neither wet nor held: the own path copied
    T_END_LAKES,           // the Lake objects and the tags of each lake's prefix
    T_OWN,                 // the trial's own passes, kept out of the walk's parts
    // the model around the walk
    T_IN_BARRIER, T_IN_FIRST_BEGIN, T_IN_FIRST_END, T_IN_FIRST_COPY, T_IN_REST_BEGIN, T_IN_REST_END, T_IN_REST_COPY,
    T_OUT_BARRIER, T_OUT_FIRST_FILL, T_OUT_FIRST_VECSET, T_OUT_FIRST_BEGIN, T_OUT_FIRST_END,
    T_OUT_REST_FILL, T_OUT_REST_VECSET, T_OUT_REST_BEGIN, T_OUT_REST_END,
    T_FINAL_LOOP,          // the loop over this rank's own grid cells after the answers are back
    // counts
    WALKS, CLOCK_READS,
    CELLS, NODES, LEAVES, LEAF_GROUNDS, LEAF_CELLS, GROUNDS_ALL,   // of the rank's network, as the last walk saw it
    STANDING_START, STANDING_START_MAX,      // cells with water above their surface in the starting water
    WET_AFTER_STANDING, WET_AFTER_STANDING_MAX,   // cells under a lake when the standing water is settled
    MEMO_CELLS, MEMO_CELLS_MAX,              // cells the kept standing lakes bring up to date (walks that took them up)
    MARGIN, MARGIN_MAX,                      // cells an event wrote while the units were walked (reach)
    WET_END, WET_END_MAX, HELD_END, HELD_END_MAX, DRY_END, DRY_END_MAX,
    LAKES_END, LAKES_END_MAX, LAKES_WATER_END, LAKES_WATER_END_MAX,
    // WTM_MARGINTRIAL_VALUES only
    CHANGED, CHANGED_MAX,                    // cells whose state at the end of the units is not what it was when the standing water was settled
    CHANGED_NOT_REACHED, CHANGED_NOT_REACHED_MAX,   // ... of those, cells that reach() did not note while the units were walked
    F4_MERGE_CHECKS, F4_MERGE_BAD,           // merges and splits looked at; those that left a wet cell outside the prefix or a dry one in it
    // F4, at the end of every walk
    F4_LAKES_CHECKED, F4_WALKS_BAD, F4_LAKES_BAD, F4_WET_OUTSIDE, F4_DRY_INSIDE,
    // F1
    F1_MEMO_FIT,                 // walks whose starting water was, cell for cell, the kept one
    F1_SWITCH_SAME_START,        // ... of those, walks before which a stage switch had been passed
    F1_CHANGED_AT_SWITCH, F1_CELLS_CHANGED_AT_SWITCH, F1_CELLS_CHANGED_AT_SWITCH_MAX,
    F1_CHANGED_NO_SWITCH, F1_CELLS_CHANGED_NO_SWITCH,   // the starting water differed with NO stage switch since the last walk
    F1_MEMO_NEW,                 // the first walk, or the network was built again
    F1_STAGE_SWITCHES,
    // the model
    EVALS, FINAL_VISITED, FINAL_WRITTEN,     // the final loop: cells gone over and cells written, at the last evaluation
    NQ
  };
  struct Entry { const char* name; Kind kind; };
  static Entry entry(const int q) {
    static const Entry e[NQ] = {
        {"t_start_surface", SECONDS}, {"t_start_standing_sum", SECONDS}, {"t_start_stored_write", SECONDS}, {"t_start_plan", SECONDS},
        {"t_start_ground_in", SECONDS}, {"t_start_direct", SECONDS},
        {"t_end_came_out", SECONDS}, {"t_end_level", SECONDS}, {"t_end_awet", SECONDS}, {"t_end_classify", SECONDS}, {"t_end_wet", SECONDS},
        {"t_end_held", SECONDS}, {"t_end_dry", SECONDS}, {"t_end_lakes", SECONDS}, {"t_own", SECONDS},
        {"t_in_barrier", SECONDS}, {"t_in_first_begin", SECONDS}, {"t_in_first_end", SECONDS}, {"t_in_first_copy", SECONDS},
        {"t_in_rest_begin", SECONDS}, {"t_in_rest_end", SECONDS}, {"t_in_rest_copy", SECONDS},
        {"t_out_barrier", SECONDS}, {"t_out_first_fill", SECONDS}, {"t_out_first_vecset", SECONDS}, {"t_out_first_begin", SECONDS},
        {"t_out_first_end", SECONDS}, {"t_out_rest_fill", SECONDS}, {"t_out_rest_vecset", SECONDS}, {"t_out_rest_begin", SECONDS},
        {"t_out_rest_end", SECONDS}, {"t_final_loop", SECONDS},
        {"walks", COUNT}, {"clock_reads", COUNT},
        {"cells", COUNT}, {"nodes", COUNT}, {"leaves", COUNT}, {"leaf_grounds", COUNT}, {"leaf_cells", COUNT}, {"grounds_of_all_nodes", COUNT},
        {"standing_start", PER_WALK}, {"standing_start", LARGEST}, {"wet_after_standing", PER_WALK}, {"wet_after_standing", LARGEST},
        {"memo_cells", PER_WALK}, {"memo_cells", LARGEST}, {"margin", PER_WALK}, {"margin", LARGEST},
        {"wet_end", PER_WALK}, {"wet_end", LARGEST}, {"held_end", PER_WALK}, {"held_end", LARGEST}, {"dry_end", PER_WALK}, {"dry_end", LARGEST},
        {"lakes_end", PER_WALK}, {"lakes_end", LARGEST}, {"lakes_with_water_end", PER_WALK}, {"lakes_with_water_end", LARGEST},
        {"changed", PER_WALK}, {"changed", LARGEST}, {"changed_not_reached", PER_WALK}, {"changed_not_reached", LARGEST},
        {"f4_merge_checks", COUNT}, {"f4_merge_bad", COUNT},
        {"f4_lakes_checked", COUNT}, {"f4_walks_bad", COUNT}, {"f4_lakes_bad", COUNT}, {"f4_wet_outside", COUNT}, {"f4_dry_inside", COUNT},
        {"f1_memo_fit", COUNT}, {"f1_switch_same_start", COUNT}, {"f1_changed_at_switch", COUNT}, {"f1_cells_changed_at_switch", COUNT},
        {"f1_cells_changed_at_switch", LARGEST}, {"f1_changed_no_switch", COUNT}, {"f1_cells_changed_no_switch", COUNT},
        {"f1_memo_new", COUNT}, {"f1_stage_switches", COUNT},
        {"evaluations", COUNT}, {"final_loop_cells", COUNT}, {"final_loop_written", COUNT}};
    return e[q];
  }
  std::array<double, NQ> v{};
  bool values = false, barrier = false;
  long stage_mark = 0, mark_at_last_walk = -1;   // the first is moved by the model at its two stage switches
  // the state when the standing water was settled (WTM_MARGINTRIAL_VALUES)
  std::vector<double> snap_S, snap_base_t, snap_give, snap_E, snap_feed, snap_arrives, snap_plan_S, snap_plan_E;
  std::vector<char>   snap_wet, snap_held, snap_pin;
  MarginTrial() {
    const char* a = std::getenv("WTM_MARGINTRIAL_VALUES");
    const char* b = std::getenv("WTM_MARGINTRIAL_BARRIER");
    values = a && a[0] == '1'; barrier = b && b[0] == '1';
  }
  void walk_count(const Q sum, const Q largest, const double n) { v[sum] += n; v[largest] = std::max(v[largest], n); }
};
inline MarginTrial& margin_trial() { static MarginTrial t; return t; }

template <class Ramp>
inline LakeNetworkResult lake_network_path(const LakeNetwork& net, const std::vector<double>& stored0,
                                           const std::vector<double>& inflow, const double tau, Ramp&& ramp,
                                           const LakeOwnPaths* own = nullptr,
                                           const std::vector<double>* direct = nullptr, const bool together = false,
                                           const LakeExchange* far = nullptr, const int far_levels = 0,
                                           LakeStandingMemo* memo = nullptr, LakeWalkTiming* timing = nullptr,
                                           LakeWalkCheck* check = nullptr, LakeWalkSpace* space = nullptr) {
  auto       lap_last = std::chrono::steady_clock::now();
  const auto lap = [&](const int part) {                   // the time since the last reading belongs to `part`
    if (!timing) return;
    const auto now = std::chrono::steady_clock::now();
    timing->part[part] += std::chrono::duration<double>(now - lap_last).count();
    lap_last = now;
  };
  // MARGIN TRIAL: its own clock for the passes of the start and the end (mt_to: the time since its last reading
  // belongs to `q`), and mt_own for a pass of the trial's own, whose time is taken out of the walk's parts.
  MarginTrial* const mt = timing ? &margin_trial() : nullptr;
  auto               mt_last = lap_last;
  const auto mt_to = [&](const MarginTrial::Q q) {
    if (!mt) return;
    const auto now = std::chrono::steady_clock::now();
    mt->v[q] += std::chrono::duration<double>(now - mt_last).count();
    mt->v[MarginTrial::CLOCK_READS]++;
    mt_last = now;
  };
  const auto mt_own = [&](auto&& pass) {
    if (!mt) return;
    const auto from = std::chrono::steady_clock::now();
    pass();
    const auto to = std::chrono::steady_clock::now();
    mt->v[MarginTrial::T_OWN] += std::chrono::duration<double>(to - from).count();
    mt->v[MarginTrial::CLOCK_READS] += 2;
    lap_last += to - from;
  };
  const double      tie   = net.tie;
  const std::size_t ncell = net.z.size();
  const int         nn    = static_cast<int>(net.nodes.size());
  const double      NaN   = std::numeric_limits<double>::quiet_NaN();
  // THE ARRAYS ARE THE CALLER'S (LakeWalkSpace), or this walk's own. What an earlier walk left in them is not
  // read: each is either filled here, as it was when the walk made it, or written before it is read.
  LakeWalkSpace  space_of_this_walk;
  LakeWalkSpace& sp = space ? *space : space_of_this_walk;
  LakeNetworkResult res;
  res.stored_end = std::move(sp.stored_end); res.evaporated = std::move(sp.evaporated); res.shed = std::move(sp.shed_out); res.lake = std::move(sp.lake);
  res.stored_end.assign(ncell, NaN);
  res.evaporated.assign(ncell, 0.0);
  res.shed.assign(ncell, 0.0);
  res.lake.assign(ncell, -1);
  // A CELL A LAKE REACHES (LakeWalkTiming::reached): noted wherever the walk makes a cell's state differ from
  // its plain own path. Nothing without `timing`, and it changes no answer with it.
  if (timing && timing->reached.size() != ncell) timing->reached.assign(ncell, 0);
  if (timing && timing->margin_walk.size() != ncell) timing->margin_walk.assign(ncell, 0);
  if (timing) timing->walks++;
  bool       margin_on = false;   // true while the units are walked
  const auto reach = [&](const std::size_t c) {
    if (!timing) return;
    timing->reached[c] = 1;
    if (margin_on && timing->margin_walk[c] != timing->walks) { timing->margin_walk[c] = timing->walks; timing->margin_cells++; }
  };
  if (nn == 0) {
    // A part with no lakes still makes every call of the exchange: the other parts are waiting
    // for it. (Returning at once here left 8 and 16-rank runs on Corsica waiting for ever: a rank
    // that held no unit never joined the collective calls.)
    std::vector<LakeFar> nothing;
    for (int level = 0; far && !together && level < far_levels; level++) (*far)(level, nothing);
    return res;
  }

  // ---- per cell ----
  // A cell's feed is what a dry cell sheds to its lake once it stands at the surface, and its arrival is
  // WHEN that is: a cell whose table is still rising sheds nothing until then. (Spread over the
  // whole stage from its start, a pit's own later surplus "raised the lake to the pit's ground"
  // at once, found the ground not full, and went round without end: 34 of 932 walks on Corsica.)
  // Both are held by `shed` (LakeShedding), which keeps every lake's sum of them: they are written
  // through shed_set alone, below.
  const double        never = std::numeric_limits<double>::infinity();
  std::vector<double> &surf = sp.surf, &S = sp.S, &E = sp.E, &base_t = sp.base_t, &plan_S = sp.plan_S, &plan_E = sp.plan_E;
  surf.resize(ncell);                                      // (not filled: LakeWalkSpace)
  S.resize(ncell);
  plan_S.resize(ncell);
  plan_E.resize(ncell);
  E.assign(ncell, 0.0);
  base_t.assign(ncell, 0.0);
  LakeShedding& shed = sp.shed;
  shed.begin(ncell);
  std::vector<char> &wet = sp.wet, &held = sp.held;   // held: on a ground the level stays on (neither wet nor planned)
  wet.assign(ncell, 0);
  held.assign(ncell, 0);
  // What the lake gives a cell of the ground at its level (a rate per unit area, beside the cell's
  // own inflow), and `pin`: the cell stands at its surface with exactly what it lacks made up, so
  // it stays there, evaporating as land (stated, not integrated: no rounding can move it).
  std::vector<double>& give = sp.give;
  std::vector<char>&   pin  = sp.pin;
  give.assign(ncell, 0.0);
  pin.assign(ncell, 0);
  const auto own_path = [&](const std::size_t c, const double from, const double q, const double dur) {
    return evaporation_path(from, q, dur, net.open[c], net.land[c], net.porosity[c], false, ramp);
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
  const auto set_regime = [&](const int k, const Regime v) { rules.set_regime(run[k].regime, v); };   // THE ONE PLACE A LAKE'S REGIME IS WRITTEN
  for (int k = 0; k < nn; k++)
    if (!net.nodes[k].cells.empty() && net.nodes[k].ground_start.empty())
      throw std::logic_error("lake_network_path: LakeNetwork::finish() has not been called on this network");
  for (int k = 0; k < nn; k++) {   // the grounds are the network's (LakeNetwork::finish)
    run[k].g0 = net.nodes[k].ground_start.data(); run[k].ng = net.nodes[k].ground_start.size();
    run[k].gs = net.nodes[k].grounds_to_sill; run[k].floor = net.nodes[k].split_level;
  }
  // WHAT IS KEPT FOR EACH GROUND OF EACH NODE LIES IN ONE ROW, node after node (first_ground), as
  // FillSpillMerge keeps what it knows of each depression in one array. (Each node had three small
  // arrays of its own, made and thrown away at every walk: 14,000 allocations a walk on
  // benchmark/red_lakes.)
  std::vector<std::size_t> first_ground(nn + 1, 0);
  for (int k = 0; k < nn; k++) first_ground[k + 1] = first_ground[k] + (run[k].ng == 0 ? 0 : run[k].ng - 1);
  const std::size_t grounds_in_all = first_ground[nn];
  const auto zg = [&](const int k, const std::size_t g) { return net.z[net.nodes[k].cells[run[k].g0[g]]]; };
  // THE RATE OF GROUND THE LAKE HAS REACHED. Ground below the sill is under standing water and
  // evaporates as open water. Ground AT the sill is the one ground the level can never rise
  // above: the lake holds it full to its surface and runs over it, but no water stands on it, and
  // by the model's rule (open water where water stands, land elsewhere) it evaporates as land.
  // (With the open-water rate there, 50 sill cells on Corsica added 3.4e+08 m^3 in 100 years,
  // 2 % of all evaporation: benchmark/marginal_lake_evaporation/path_in_solve/results_corsica_sill.txt.)
  const auto over_rate = [&](const int k, const std::size_t c) {
    return net.z[c] >= net.nodes[k].sill - tie ? net.land[c] : net.open[c];
  };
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
  std::vector<double> cap_cache(nn, -1.0);   // a node's volume at its sill does not change during the walk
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
  long                walking = -1;        // the unit now walked, or -1 outside the units' loop
  const auto dry_rate_read = [&](const int k) {
    const double was = dry_rate[k];
    dry_rate[k] = shed.rate(net.nodes[k].shed_lo, net.nodes[k].shed_hi);
    if (run[k].regime == FULL && dry_rate[k] != was) rules.spills_changed();   // what a full lake sends on is made from it
    if (timing) timing->rate_reads++;
  };
  const auto shed_set = [&](const std::size_t c, const double feed, const double arrives) {
    const std::size_t unit = together ? 0 : static_cast<std::size_t>(net.unit_of[net.leaf_of[c]]);
    if (!shed.set(c, unit, feed, arrives, t)) return;
    if (timing) { timing->shed_writes++; if (walking >= 0) timing->unit_shed_writes[walking]++; }
    const int k = active_over(net.leaf_of[c]);
    if (k >= 0) dry_rate_read(k);
  };
  const auto plan = [&](const std::size_t c) {
    const double dur = tau - base_t[c];
    if (dur <= 0.0) { plan_S[c] = S[c]; plan_E[c] = 0.0; shed_set(c, 0.0, never); return; }
    if (pin[c]) { plan_S[c] = surf[c]; plan_E[c] = net.land[c] * dur; shed_set(c, 0.0, never); return; }
    // At the start of the walk the path is the cell's own, and may have been brought in.
    const bool     given = own && give[c] == 0.0 && base_t[c] == 0.0 && t == 0.0 && S[c] == std::min(stored0[c], surf[c]);
    const EvapPath p     = given ? EvapPath{(*own->stored_end)[c], (*own->evaporated)[c], (*own->at_surface)[c]}
                                 : own_path(c, S[c], inflow[c] + give[c], dur);
    plan_S[c] = std::min(p.stored_end, surf[c]);
    plan_E[c] = p.evaporated;
    const double sheds = net.area[c] * std::max(0.0, p.stored_end - surf[c]);
    const double from  = std::max(0.0, p.at_surface);
    if (sheds > 0.0 && dur - from > 0.0) shed_set(c, sheds / (dur - from), base_t[c] + from);
    else shed_set(c, 0.0, never);
  };
  // THE LAKE'S RATE: its cells under water take their inflow less open-water evaporation, its dry
  // cells that stand at their surface shed to it, and other lakes spill into it. (The ground the
  // level stays on is in neither part.) Every cell's inflow is fixed for the walk, so the rate is
  // CONSTANT BETWEEN EVENTS, and it is kept in the hierarchy's own terms, not summed again over the
  // lake's cells whenever something happens (2.7 million cell visits a walk on the largest unit of
  // benchmark/red_lakes):
  //   under water   the cells under water are the lake's first mg GROUNDS, in order, so their part
  //                 is one entry of a running sum over the node's grounds (under_water), made
  //                 once a walk for each node that holds a lake;
  //   dry           what the dry cells shed is one number a lake (dry_rate), brought up to date at
  //                 the event that changes it: a cell's shedding written (shed_set), a cell arriving
  //                 at its surface (take_arrivals), lakes merging or splitting. A cell under water or
  //                 on the ground the level stays on sheds nothing, so the sum over ALL the lake's
  //                 cells is the sum over its dry ones.
  // The cells' inflows, summed by ground, are made from the cells only at the LEAVES; a node above
  // takes its children's sums, ground into ground (LakeNode::ground_in_parent). So a lake that
  // forms by merging brings its table with it, and no cell is visited for it.
  std::vector<double>& ground_in = sp.ground_in;           // by node (first_ground): each ground's sum of area times inflow
  ground_in.resize(grounds_in_all);                        // (not filled: LakeWalkSpace)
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
  under_water.resize(grounds_in_all + nn);                 // (not filled: LakeWalkSpace)
  std::vector<char>   under_water_made(nn, 0);
  const auto under = [&](const int k) { return under_water.data() + first_ground[k] + k; };
  //                 Dry cells that will reach their surface later in the stage wait in order of
  //                 that moment (LakeShedding); as the walk passes each one it begins to shed.
  std::vector<double> direct_all(nn, 0.0);
  std::vector<char>   direct_done(nn, 0);
  const auto check_rate = [&](const int k) {                 // LakeWalkCheck: the lake's dry rate, from its cells
    const auto& cl = net.nodes[k].cells;
    double from_cells = 0.0, size = 0.0;
    for (std::size_t q = run[k].g0[run[k].mg]; q < cl.size(); q++)
      if (shed.arrives(cl[q]) <= t) { from_cells += shed.feed(cl[q]); size += std::fabs(shed.feed(cl[q])); }
    check->rates++;
    if (dry_rate[k] != from_cells) check->worst = std::max(check->worst, std::fabs(dry_rate[k] - from_cells) / size);
  };
  const auto pooled_own = [&](const int k) {         // the lake's rate WITHOUT what other lakes send it
    if (!shed.made()) throw std::logic_error("lake_network_path: a lake's rate asked for before the dry cells' sums were made");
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
    if (check) check_rate(k);
    return under(k)[rk.mg] + dry_rate[k] + direct_all[k];
  };
  // (What it is sent is added LAST, as it always was: the plain moments, which hold pooled_own aside while only
  // what the lake is sent changes, add it the same way and get the same bits.)
  const auto pooled = [&](const int k) {
    const Run& rk = run[k];
    return rk.ng == 0 ? rk.in : pooled_own(k) + rk.in;
  };
  // EVAPORATION UNDER WATER IS KEPT BY THE LAKE, ground by ground: each lake has a clock of the time
  // it has been walked, each ground notes the clock when it went under, and its cells are given
  // their evaporation (their own rate times the time under) once, when the ground comes out, the
  // lake becomes part of another, or the stage ends. Every cell of a ground is under for the same
  // time, so nothing is lost by not adding to every cell at every turn; the moment a ground
  // crosses between land and water is an event of the walk, and each side is charged for its own time.
  std::vector<double>              clock(nn, 0.0), lake_evaporated(nn, 0.0);   // the second: each lake's own total (m^3)
  std::vector<double>& under_since = sp.under_since;      // by node (first_ground)
  under_since.resize(grounds_in_all);                      // (not filled: LakeWalkSpace)
  const auto went_under = [&](const int k, const std::size_t g) { under_since[first_ground[k] + g] = clock[k]; };
  const auto came_out = [&](const int k, const std::size_t g) {     // hand the ground's cells what they evaporated under water
    const double time_under = clock[k] - under_since[first_ground[k] + g];
    if (time_under > 0.0) {
      group(k, g, [&](const std::size_t c) { reach(c); E[c] += over_rate(k, c) * time_under; });
      const LakeNode& nd = net.nodes[k];
      lake_evaporated[k] += time_under * (nd.ground_z[g] >= nd.sill - tie ? nd.ground_land[g] : nd.ground_open[g]);
    }
    under_since[first_ground[k] + g] = clock[k];
  };
  std::vector<std::size_t>* settle_log = nullptr;   // the standing-water phase notes the cells it brings up to date
  const auto settle = [&](const int k, const std::size_t c) {   // bring a dry cell to now; true up what it shed
    if (settle_log) settle_log->push_back(c);
    reach(c);
    const double dur = t - base_t[c];
    if (dur > 0.0 && pin[c]) {
      S[c] = surf[c];
      E[c] += net.land[c] * dur;
    } else if (dur > 0.0 && shed.arrives(c) <= t) {
      // THE PLAN ALREADY HOLDS THIS CHANGEOVER: the cell reached its surface at its arrival and has
      // stood there since, shedding its feed (which its lake has had) and evaporating as land. It
      // is used, not derived again: a second integration up to this moment lands a rounding error
      // short of the surface, the ground's pores read as "not yet full", and the walk goes round
      // on the spot (12 of 2955 walks on Corsica at 10-yr steps).
      S[c] = surf[c];
      E[c] += plan_E[c] - net.land[c] * (tau - t);
    } else if (dur > 0.0) {
      const EvapPath p = own_path(c, S[c], inflow[c] + give[c], dur);
      run[k].W += net.area[c] * std::max(0.0, p.stored_end - surf[c]) - shed.feed(c) * std::max(0.0, t - std::max(shed.arrives(c), base_t[c]));
      S[c] = std::min(p.stored_end, surf[c]);
      E[c] += p.evaporated;
    }
    base_t[c] = t; shed_set(c, 0.0, never);
  };
  const auto target_of = [&](const int k) {  // where a full lake's surplus goes: a lake, or -1 for the ocean
    const int leaf = net.nodes[k].spill_leaf;
    if (leaf < 0) return -1;
    const int a = active_over(leaf);
    return (a == k) ? -1 : a;
  };

  // A lake takes more water than the level it had: go up through the grounds it now covers,
  // filling their pores on the way. Stops in GIVING if the water does not fill a ground's pores.
  const auto relevel = [&](const int k) {
    Run& r = run[k];
    while (r.mg < r.gs && r.W > volume_at(k, zg(k, r.mg), r.mg) + 1e-12) {
      const double spare = r.W - volume_at(k, zg(k, r.mg), r.mg);
      double need = 0.0, ag = 0.0;
      group(k, r.mg, [&](const std::size_t c) { settle(k, c); need += net.area[c] * (surf[c] - S[c]); ag += net.area[c]; });
      if (need <= spare) {
        r.W -= need;
        group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] = surf[c]; wet[c] = 1; held[c] = 0; give[c] = 0.0; pin[c] = 0; });
        went_under(k, r.mg);
        r.mg++;
      } else {
        r.W -= spare;
        group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] += (spare * (surf[c] - S[c]) * net.area[c] / need) / net.area[c]; });
        set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;   // (1) shares out what the lake has, cell by cell
        return;
      }
    }
    if (r.regime != FULL) set_regime(k, MOVING);
  };

  // THE ACTIVE LAKES OF THE UNIT NOW WALKED, AS A LIST (2026-12-23). The rules, and every other sweep of a
  // turn, concern the lakes that stand; the nodes of a unit are about four times as many (on the Minneopa
  // watershed from a saturated start a round of the rules went over 36 nodes of which 9 held a lake:
  // benchmark/minneopa/results.txt, section 22b). `act` holds the unit's active lakes in the unit's own
  // order, so that a sweep over it does what a sweep over the unit did, in the same order: the same sums
  // added in the same sequence, the same lake found first. It is made when a unit's walk begins and
  // changed only here, at the event that makes a node a lake or ends it (a merge, a split).
  //   A node that is not a lake keeps, for the sweeps, what they used to write to it every round: it sends
  // nothing, to no one, has no partner and is sent nothing. Those are set here once, when it stops being a
  // lake, so that a node that becomes a lake again starts from them.
  std::vector<double> spill(nn, 0.0), in_others(nn, 0.0);
  std::vector<int>    dest(nn, -1), partner(nn, -1);
  std::vector<int>    act, place_in_unit(nn, 0);
  const auto set_active = [&](const int k, const bool on) {
    run[k].active = on;
    rules.spills_changed();                                  // which nodes are lakes is what the spills are made from
    if (!on) { spill[k] = 0.0; in_others[k] = 0.0; dest[k] = -1; partner[k] = -1; }
    if (walking < 0) return;                                 // no unit is walked yet: its list is made when its walk begins
    const auto at = std::lower_bound(act.begin(), act.end(), k, [&](const int a, const int b) { return place_in_unit[a] < place_in_unit[b]; });
    const bool listed = at != act.end() && *at == k;
    if (listed == on) throw std::logic_error("lake_network_path: a node made a lake twice, or ended as one twice");
    if (on) act.insert(at, k); else act.erase(at);
  };

  lap(LakeWalkTiming::SETUP);
  mt_last = lap_last;
  // ---- the start: every leaf is a lake, holding the standing water of its own cells ----
  // THE CELLS ARE READ ONCE, ON THE WAY IN (2026-12-21), as FillSpillMerge reads them once when it
  // moves their water to the pits: one pass over each leaf's cells, ground by ground, takes
  // everything the walk needs from a cell. Its stored water at the surface, the standing water it
  // brings its lake, its own path through the stage, and its part of its ground's inflow and of
  // its leaf's direct runoff. From here on the walk works with grounds and lakes, and comes back
  // to a cell only where an event concerns that cell. (These were four passes: one over every cell
  // for the surface, one a leaf for water and paths, and one a leaf each for the two sums, made
  // when the leaf's rate was first asked for.) The sums are made in the order they were, so they
  // are the same to the last bit. It is here for its shape and not for speed: measured, it costs
  // the same (benchmark/red_lakes/results_profile.txt).
  {
    double por_last = NaN, surf_last = 0.0;                 // most cells share a porosity with the one before
    for (std::size_t c = 0; c < ncell; c++) {
      if (!(net.porosity[c] == por_last)) { por_last = net.porosity[c]; surf_last = storedVolume(0.0, por_last); }
      surf[c] = surf_last;
    }
  }
  mt_to(MarginTrial::T_START_SURFACE);
  // MARGIN TRIAL: the pass over each leaf's cells, as FIVE passes over all the leaves, one for each thing it
  // takes from a cell, so that each can be timed. Each sum is of the same numbers in the same order as in the
  // one pass (a leaf's standing water and its direct runoff over all its cells in the order of its list; a
  // ground's inflow over its own), and what is written for a cell depends on that cell alone (plan(c) reads
  // S[c], which the pass before it wrote; the dry cells' sums are not yet made, so shed_set only writes the cell).
  const auto is_leaf = [&](const int k) { const LakeNode& nd = net.nodes[k]; return !(nd.lchild >= 0 || nd.rchild >= 0 || nd.cells.empty()); };
  long mt_leaves = 0, mt_leaf_grounds = 0, mt_leaf_cells = 0, mt_standing = 0;
  for (int k = 0; k < nn; k++) {                             // (1) the standing water each leaf's cells bring it
    if (!is_leaf(k)) continue;
    const LakeNode& nd = net.nodes[k];
    Run& r = run[k];
    set_active(k, true);
    const std::size_t G = nd.ground_start.size() - 1;
    ground_in_made[k] = 1;
    mt_leaves++; mt_leaf_grounds += static_cast<long>(G); mt_leaf_cells += static_cast<long>(nd.cells.size());
    for (std::size_t g = 0; g < G; g++)
      for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
        const std::size_t c = nd.cells[q];
        r.W += net.area[c] * std::max(0.0, stored0[c] - surf[c]);
        if (stored0[c] > surf[c]) { reach(c); mt_standing++; }   // its standing water goes to its lake
      }
  }
  mt_to(MarginTrial::T_START_STANDING_SUM);
  for (int k = 0; k < nn; k++) {                             // (2) each cell's stored water at the surface
    if (!is_leaf(k)) continue;
    const LakeNode& nd = net.nodes[k];
    const std::size_t G = nd.ground_start.size() - 1;
    for (std::size_t g = 0; g < G; g++)
      for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
        const std::size_t c = nd.cells[q];
        S[c] = std::min(stored0[c], surf[c]);
      }
  }
  mt_to(MarginTrial::T_START_STORED_WRITE);
  for (int k = 0; k < nn; k++) {                             // (3) each cell's own path, and what it sheds from when
    if (!is_leaf(k)) continue;
    const LakeNode& nd = net.nodes[k];
    const std::size_t G = nd.ground_start.size() - 1;
    for (std::size_t g = 0; g < G; g++)
      for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) plan(nd.cells[q]);
  }
  mt_to(MarginTrial::T_START_PLAN);
  for (int k = 0; k < nn; k++) {                             // (4) each leaf ground's inflow
    if (!is_leaf(k)) continue;
    const LakeNode& nd = net.nodes[k];
    const std::size_t G = nd.ground_start.size() - 1;
    for (std::size_t g = 0; g < G; g++) {
      double in_g = 0.0;
      for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
        const std::size_t c = nd.cells[q];
        in_g += net.area[c] * inflow[c];
      }
      ground_in[first_ground[k] + g] = in_g;
    }
  }
  mt_to(MarginTrial::T_START_GROUND_IN);
  for (int k = 0; k < nn; k++) {                             // (5) each leaf's direct runoff
    if (!is_leaf(k)) continue;
    const LakeNode& nd = net.nodes[k];
    const std::size_t G = nd.ground_start.size() - 1;
    if (direct)
      for (std::size_t g = 0; g < G; g++)
        for (std::size_t q = nd.ground_start[g]; q < nd.ground_start[g + 1]; q++) {
          const std::size_t c = nd.cells[q];
          direct_all[k] += net.area[c] * (*direct)[c];
        }
    direct_done[k] = 1;
  }
  mt_to(MarginTrial::T_START_DIRECT);
  if (mt) {
    mt->v[MarginTrial::WALKS]++;
    mt->v[MarginTrial::CELLS] = static_cast<double>(ncell); mt->v[MarginTrial::NODES] = nn;
    mt->v[MarginTrial::LEAVES] = static_cast<double>(mt_leaves); mt->v[MarginTrial::LEAF_GROUNDS] = static_cast<double>(mt_leaf_grounds);
    mt->v[MarginTrial::LEAF_CELLS] = static_cast<double>(mt_leaf_cells); mt->v[MarginTrial::GROUNDS_ALL] = static_cast<double>(grounds_in_all);
    mt->walk_count(MarginTrial::STANDING_START, MarginTrial::STANDING_START_MAX, static_cast<double>(mt_standing));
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
  // THE LAKE GIVES TO THE GROUND AT ITS LEVEL, CELL BY CELL. Each cell of that ground is groundwater
  // with its own budget:
  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   at its surface, losing                          the lake makes up what it lacks, and it stays;
  //   below its surface                               it takes its share of what the lake has left.
  // If the lake cannot make up all that the losing cells lack, it gives them what it has in
  // proportion and they sink, each by its own path; a gaining cell never sinks for another. If the
  // lake has nothing to give, the ground is let go. When every cell is full and held, the ground
  // has joined the lake's edge and the lake rests on it (STAYING).
  const auto partition = [&](const int k) {
    Run& r = run[k];
    group(k, r.mg, [&](const std::size_t c) {
      reach(c);                                               // every cell of the ground the lake gives to, here and below
      if (held[c]) { held[c] = 0; base_t[c] = t; S[c] = surf[c]; }
      else settle(k, c);
    });
    // A CELL THAT REACHES ITS SURFACE THE INSTANT IT IS PLANNED IS FULL, NOT ROOM. A cell a rounding
    // error below its surface (3e-17 m, left by a pro-rata fill) was counted as room and handed all
    // the lake's surplus; its own path stood at its surface at once and shed that surplus straight
    // back, so the lake's rate was no longer what it gave. Held at its ground, the lake then gained
    // the difference for the rest of the stage, and the end of the stage dropped what stood above
    // its top (benchmark/red_lakes: 1.7e-04 of the recharge in 20 yr on one rank; found by an agent
    // with a per-walk ledger). Such a cell is brought to its surface out of the lake's water and the
    // ground is shared out again; each round takes at least one cell out of the room, so they end.
    for (;;) {
      double R = lake_without_ground(k), lack = 0.0, room_area = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        if (S[c] < surf[c]) room_area += net.area[c];
        else if (inflow[c] >= net.land[c]) R += net.area[c] * (inflow[c] - net.land[c]);
        else lack += net.area[c] * (net.land[c] - inflow[c]);
      });
      const bool gives = R > 0.0, covers = gives && R >= lack;
      if (covers && room_area <= 0.0) {                       // every cell full and held: the lake's edge
        group(k, r.mg, [&](const std::size_t c) { reach(c); give[c] = 0.0; pin[c] = 0; held[c] = 1; S[c] = surf[c]; shed_set(c, 0.0, never); });
        r.giving = 0.0; set_regime(k, STAYING); res.stays++;
        return;
      }
      r.giving = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        reach(c);
        give[c] = 0.0; pin[c] = 0;
        if (gives) {
          if (S[c] < surf[c]) { if (covers) give[c] = (R - lack) / room_area; }
          else if (inflow[c] < net.land[c]) {
            if (covers) pin[c] = 1;
            give[c] = (net.land[c] - inflow[c]) * (covers ? 1.0 : R / lack);
          }
        }
        r.giving += net.area[c] * give[c];
        base_t[c] = t; plan(c);
      });
      bool full_at_once = false;
      group(k, r.mg, [&](const std::size_t c) {
        if (S[c] < surf[c] && shed.arrives(c) <= t) { reach(c); r.W -= net.area[c] * (surf[c] - S[c]); S[c] = surf[c]; full_at_once = true; }
      });
      if (full_at_once) continue;
      if (!gives) { set_regime(k, MOVING); r.giving = 0.0; return; }   // nothing to give: the ground is let go
      r.R_at = pooled(k);
      return;
    }
  };

  // MARGIN TRIAL, F4 (VALUES): when a merge or a split has counted a lake's grounds under water by each
  // ground's first cell, are the lake's wet cells exactly the cells of those grounds?
  const auto mt_prefix = [&](const int k) {
    if (!mt || !mt->values) return;
    mt_own([&] {
      const auto&       cl = net.nodes[k].cells;
      const std::size_t P  = run[k].ng == 0 ? 0 : run[k].g0[run[k].mg];
      bool              bad = false;
      for (std::size_t q = 0; q < cl.size(); q++) bad = bad || ((wet[cl[q]] != 0) != (q < P));
      mt->v[MarginTrial::F4_MERGE_CHECKS]++;
      if (bad) mt->v[MarginTrial::F4_MERGE_BAD]++;
    });
  };
  const auto merge_into = [&](const int p, const int a, const int b) {
    Run& r = run[p];
    shape++;
    set_active(p, true);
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
    while (r.mg < r.gs && wet[net.nodes[p].cells[r.g0[r.mg]]]) { went_under(p, r.mg); r.mg++; }
    mt_prefix(p);
    if (shed.made()) dry_rate_read(p);   // the two parts' dry cells are its own now: one range of the sums
    relevel(p);
    res.merges++;
  };
  const auto split = [&](const int p) {
    Run& r = run[p];
    for (std::size_t g = 0; g < r.mg; g++) came_out(p, g);
    for (const int ch : {net.nodes[p].lchild, net.nodes[p].rchild}) {
      if (ch < 0 || !net.nodes[ch].contained) continue;
      Run& c = run[ch];
      // Each part stands at its sill. Its ground AT the sill may already have come out of the
      // water on the way down; then the part is a lake at that ground's level, not a full one.
      set_active(ch, true);
      c.giving = 0.0; c.in = 0.0; c.carry = 0.0;
      c.mg = 0;
      while (c.mg < c.gs && wet[net.nodes[ch].cells[c.g0[c.mg]]]) { went_under(ch, c.mg); c.mg++; }
      mt_prefix(ch);
      set_regime(ch, (c.mg == c.gs) ? FULL : MOVING);
      c.W = cap_of(ch);
      dry_rate_read(ch);                 // each part's own range of the sums
    }
    // the ocean share stays with one part; it is only a sum
    const int keep = net.nodes[p].lchild >= 0 ? net.nodes[p].lchild : net.nodes[p].rchild;
    if (keep >= 0) { run[keep].to_ocean += r.to_ocean; lake_evaporated[keep] += lake_evaporated[p]; lake_evaporated[p] = 0.0; }
    set_active(p, false);
    r.W = 0.0; r.to_ocean = 0.0;
    shape++;
    res.splits++;
  };

  // ---- the walk ----
  // THE GUARD. Each ground of each lake can be reached, left, filled or stayed on a few times in a
  // stage, and each node can fill, merge or split a few times. Forty turns for each is far more
  // than any walk that ends needs; a walk that uses them all is going round and is reported.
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
  std::vector<char>   leaves_unit(nn, 0);   // does the node's overflow leave the unit now walked? It is the map's, fixed for the walk
  // ONE UNIT AT A TIME, UPSTREAM FIRST (LakeNetwork::units). What a unit sends over a sill into
  // another unit is kept as it happened: the rate from each moment it changed (Flow), and any lump
  // handed over at an instant. The receiving unit, walked later, takes these as inflows of the lake
  // that holds the named leaf, and their moments as events of its own. `together`: every lake in
  // one walk, as before the units; the two must agree, and a unit case holds them to it.
  using Flow = LakeFlow; using Sent = LakeSent;
  std::vector<std::vector<Sent>> into(nn);               // by receiving leaf
  std::vector<int>               sent_as(nn, -1);        // a sending node's entry in into[its spill leaf]
  std::vector<Sent>              far_out(nn);            // what a node sent to a leaf of another part
  std::vector<char>              far_used(nn, 0);
  std::vector<std::vector<int>>  all_together;
  if (together) { all_together.emplace_back(); for (int k = 0; k < nn; k++) if (!net.nodes[k].cells.empty()) all_together.back().push_back(k); }
  const std::vector<std::vector<int>>& walk_units = together ? all_together : net.units;
  const auto outside = [&](const int k, const std::vector<int>& unit_now) {   // does k's overflow leave this unit?
    const int l = net.nodes[k].spill_leaf;
    if (net.nodes[k].spill_far >= 0) return true;
    return !together && l >= 0 && net.unit_of[l] != net.unit_of[unit_now.front()];
  };
  const auto sent_of = [&](const int k) -> Sent& {
    const int l = net.nodes[k].spill_leaf;
    if (net.nodes[k].spill_far >= 0) { far_used[k] = 1; return far_out[k]; }
    if (sent_as[k] < 0) { sent_as[k] = static_cast<int>(into[l].size()); into[l].emplace_back(); }
    return into[l][sent_as[k]];
  };
  // THE EXCHANGE IS CALLED ONCE FOR EVERY LEVEL OF THE LANDSCAPE, 0 to far_levels - 1, whether or not
  // this part has a unit of that level: every part must make the same calls in the same order (in
  // the model each call is collective). It is made before the first unit of a higher level.
  int level_next = 0;
  const auto exchange_through = [&](const int upto) {   // the calls for levels level_next .. upto
    for (; far && !together && level_next <= upto; level_next++) {
      std::vector<LakeFar> going;
      for (int k = 0; k < nn; k++)
        if (far_used[k]) {
          // WHAT CROSSES TO ANOTHER PART IS WRITTEN OUT, change by change, as entries of its own (LakeSeries::plain):
          // the other part cannot stand on entries this one holds.
          if (far_out[k].rate.windows() > 0) far_out[k].rate = far_out[k].rate.plain();
          going.push_back({net.nodes[k].spill_far, std::move(far_out[k])}); far_out[k] = Sent{}; far_used[k] = 0;
        }
      for (LakeFar& a : (*far)(level_next, going))
        if (a.to_leaf >= 0 && a.to_leaf < nn) { a.sent.rate.rewind(); a.sent.li = 0; into[a.to_leaf].push_back(std::move(a.sent)); }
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
  lap(LakeWalkTiming::START);
  const bool memo_fits = memo && memo->valid && memo->built == net.built && memo->together == together &&
                         memo->far == (far != nullptr) && memo->stored0 == stored0;
  // MARGIN TRIAL, F1: is the starting water the kept one exactly when no stage switch has been passed? The
  // comparison is the memo's own (memo_fits); the cells are counted only in a walk whose starting water differs.
  mt_own([&] {
    const bool moved = mt->stage_mark != mt->mark_at_last_walk;
    mt->mark_at_last_walk = mt->stage_mark;
    if (memo_fits) {
      mt->v[MarginTrial::F1_MEMO_FIT]++;
      if (moved) mt->v[MarginTrial::F1_SWITCH_SAME_START]++;
    } else if (memo && memo->valid && memo->built == net.built && memo->together == together && memo->far == (far != nullptr) &&
               memo->stored0.size() == stored0.size()) {
      double differ = 0.0;
      for (std::size_t c = 0; c < ncell; c++) differ += memo->stored0[c] != stored0[c] ? 1.0 : 0.0;
      if (moved) {
        mt->v[MarginTrial::F1_CHANGED_AT_SWITCH]++;
        mt->walk_count(MarginTrial::F1_CELLS_CHANGED_AT_SWITCH, MarginTrial::F1_CELLS_CHANGED_AT_SWITCH_MAX, differ);
      } else {
        mt->v[MarginTrial::F1_CHANGED_NO_SWITCH]++;
        mt->v[MarginTrial::F1_CELLS_CHANGED_NO_SWITCH] += differ;
      }
    } else {
      mt->v[MarginTrial::F1_MEMO_NEW]++;
    }
  });
  if (memo_fits) {
    for (int k = 0; k < nn; k++) {
      Run& r = run[k];
      r.active = memo->active[k] != 0; r.mg = memo->mg[k]; set_regime(k, static_cast<Regime>(memo->regime[k])); r.W = memo->W[k];
      r.giving = memo->giving[k]; r.R_at = memo->R_at[k]; r.carry = memo->carry[k]; r.to_ocean = memo->to_ocean[k]; r.in = 0.0;
      if (r.active) for (std::size_t g = 0; g < r.mg; g++) went_under(k, g);   // the grounds it covers went under at the first instant
    }
    for (std::size_t i = 0; i < memo->cells.size(); i++) {
      const std::size_t c = memo->cells[i];
      reach(c);
      S[c] = memo->S[i]; base_t[c] = memo->base_t[i]; shed_set(c, memo->feed[i], memo->arrives[i]); give[c] = memo->give[i];
      wet[c] = memo->wet[i]; held[c] = memo->held[i]; pin[c] = memo->pin[i];
    }
    into = memo->into; sent_as = memo->sent_as; far_out = memo->far_out; far_used = memo->far_used;
    shape++;   // (res.merges counts the merges this walk MADE: the kept ones are not among them)
    memo->taken++;
  } else {
    std::vector<std::size_t> touched;
    settle_log = &touched;
    for (int k = 0; k < nn; k++)
      if (net.nodes[k].lchild < 0 && net.nodes[k].rchild < 0 && !net.nodes[k].cells.empty()) relevel(k);
    for (const std::vector<int>& unit : walk_units) {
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
      memo->valid = true; memo->built = net.built; memo->together = together; memo->far = far != nullptr; memo->stored0 = stored0;
      memo->active.resize(nn); memo->mg.resize(nn); memo->regime.resize(nn); memo->W.resize(nn); memo->giving.resize(nn);
      memo->R_at.resize(nn); memo->carry.resize(nn); memo->to_ocean.resize(nn);
      for (int k = 0; k < nn; k++) {
        const Run& r = run[k];
        memo->active[k] = r.active ? 1 : 0; memo->mg[k] = r.mg; memo->regime[k] = static_cast<int>(r.regime); memo->W[k] = r.W;
        memo->giving[k] = r.giving; memo->R_at[k] = r.R_at; memo->carry[k] = r.carry; memo->to_ocean[k] = r.to_ocean;
      }
      std::sort(touched.begin(), touched.end());
      touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
      const std::size_t m = touched.size();
      memo->cells = touched; memo->S.resize(m); memo->base_t.resize(m); memo->feed.resize(m); memo->arrives.resize(m);
      memo->give.resize(m); memo->wet.resize(m); memo->held.resize(m); memo->pin.resize(m);
      for (std::size_t i = 0; i < m; i++) {
        const std::size_t c = touched[i];
        memo->S[i] = S[c]; memo->base_t[i] = base_t[c]; memo->feed[i] = shed.feed(c); memo->arrives[i] = shed.arrives(c); memo->give[i] = give[c];
        memo->wet[i] = wet[c]; memo->held[i] = held[c]; memo->pin[i] = pin[c];
      }
      // What is kept of what the units send is LUMPS: no rate has been written yet. (A copy of a series shows
      // the same entries as the series; one that held a rate would have to be written out first.)
      for (const Sent& sd : far_out) if (!sd.rate.empty()) throw std::logic_error("lake_network_path: a rate was sent before the standing water was settled");
      for (const std::vector<Sent>& to : into)
        for (const Sent& sd : to) if (!sd.rate.empty()) throw std::logic_error("lake_network_path: a rate was sent before the standing water was settled");
      memo->into = into; memo->sent_as = sent_as; memo->far_out = far_out; memo->far_used = far_used;
      memo->merges = res.merges;   // how many lakes the standing water merged, for the record
      memo->made++;
    }
  }

  lap(LakeWalkTiming::STANDING);
  // MARGIN TRIAL: the cells under a lake now that the standing water is settled, and (VALUES) every cell's state.
  const long mt_margin0 = timing ? timing->margin_cells : 0;
  mt_own([&] {
    long under = 0;
    for (std::size_t c = 0; c < ncell; c++) under += wet[c] ? 1 : 0;
    mt->walk_count(MarginTrial::WET_AFTER_STANDING, MarginTrial::WET_AFTER_STANDING_MAX, static_cast<double>(under));
    if (memo_fits) mt->walk_count(MarginTrial::MEMO_CELLS, MarginTrial::MEMO_CELLS_MAX, static_cast<double>(memo->cells.size()));
    if (!mt->values) return;
    mt->snap_S = S; mt->snap_base_t = base_t; mt->snap_give = give; mt->snap_E = E; mt->snap_plan_S = plan_S; mt->snap_plan_E = plan_E;
    mt->snap_wet = wet; mt->snap_held = held; mt->snap_pin = pin;
    mt->snap_feed.resize(ncell); mt->snap_arrives.resize(ncell);
    for (std::size_t c = 0; c < ncell; c++) { mt->snap_feed[c] = shed.feed(c); mt->snap_arrives[c] = shed.arrives(c); }
  });
  if (timing && timing->unit_seconds.size() != walk_units.size()) {
    timing->unit_seconds.assign(walk_units.size(), 0.0); timing->unit_turns.assign(walk_units.size(), 0); timing->unit_events.assign(walk_units.size(), 0);
    timing->unit_shed_writes.assign(walk_units.size(), 0);
  }
  // THE DRY CELLS' SUMS ARE MADE HERE, ONCE: the standing water is settled, every cell has its plan, and from
  // here on the lakes' rates are asked for. Every lake that stands reads its rate from them; after this they
  // follow each change as it is made (shed_set, take_arrivals, merge_into, split).
  shed.make(net.shed_slot, net.shed_slots, walk_units.size(), t,
            [&](const std::size_t c) { return together ? std::size_t(0) : static_cast<std::size_t>(net.unit_of[net.leaf_of[c]]); });
  for (int k = 0; k < nn; k++) if (run[k].active) dry_rate_read(k);
  if (timing) timing->shed_made_cells += static_cast<long>(net.shed_slots);
  lap(LakeWalkTiming::SHEDDING);
  bool finished = true;
  margin_on = true;
  for (std::size_t ui = 0; ui < walk_units.size(); ui++) {
  walking = static_cast<long>(ui);
  const std::vector<int>& U = walk_units[ui];
  const int nU = static_cast<int>(U.size());
  if (!together) exchange_through(net.unit_level[ui] - 1);
  lap(LakeWalkTiming::EXCHANGE);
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
  std::vector<int> senders;                              // this unit's nodes whose overflow leaves it: the map's, fixed for the walk
  for (const int k : U) if (leaves_unit[k]) senders.push_back(k);
  std::vector<int> at_event;                             // step (4): the lakes as they were when the clock was moved
  const auto check_list = [&]() {                        // LakeWalkCheck: the active list, from the unit's nodes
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
  // THE ONE PLACE THE CLOCK OF A UNIT'S WALK IS MOVED. What other units send is part of what the spills are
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
  // LakeWalkCheck: the spills that stand, against making them again.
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
        else { run[j].W += r.carry; relevel(j); }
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
        group(k, r.mg, [&](const std::size_t c) { reach(c); held[c] = 0; base_t[c] = t; S[c] = surf[c]; give[c] = 0.0; pin[c] = 0; plan(c); });
        split_at[k] = t; split(k);
        return true;
      }
      if (balance < 0.0) {
        if (look_only) return true;
        set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN; fired = true;
      } else if (aq + below > aopen || aopen <= aland) {
        if (look_only) return true;
        group(k, r.mg, [&](const std::size_t c) { reach(c); wet[c] = 1; held[c] = 0; });
        went_under(k, r.mg);
        r.mg++; set_regime(k, MOVING); fired = true;
      }
    } else if (r.regime == GIVING) {
      // Shared out again whenever the lake's rate is no longer the one it was shared out at
      // (a cell of the ground has reached its surface, or the lake's own inflow has changed).
      if (!(pooled(k) == r.R_at)) {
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
    if (check) {                                             // LakeWalkCheck: the same moment, from the cells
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
  lap(LakeWalkTiming::UNIT_SETUP);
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
    lap(LakeWalkTiming::LUMPS);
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
      lap(LakeWalkTiming::RULES_SPILLS);
      // The lakes in the unit's order, to the first at which a rule applies: the round then begins again
      // (a merge or a split has changed the list, and any change may have changed what the others are sent).
      for (std::size_t q = 0; q < act.size() && !changed; q++) changed = rules_of(act[q], false);
      if (timing && changed) timing->rule_rounds_changed++;
      if (check) check_list();
      lap(LakeWalkTiming::RULES_LAKES);
    }
    note_sends();
    lap(LakeWalkTiming::SENDS);
    if (t >= tau) { finished_unit = true; break; }

    // QUIET MOMENTS NEED NO RULES, AND TOUCH ONLY THE LAKES THE CHANGE REACHES (2026-12-21).
    // Most moments of a walk are a rate changing: another unit sends more or less, or a cell reaches
    // its surface and starts to shed. Where every lake of the unit is full or simply rising or
    // falling, such a moment changes no lake's state. It changes the rate of the lake it reaches,
    // and, if that lake is full, what it sends on, and so the rate of the lake below it, down the
    // chain. FillSpillMerge follows water down such a chain and touches nothing else; so does this.
    // (On benchmark/red_lakes 75 % of the walk's turns ended at a rate sent in from another unit,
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
      bool moved_on = false;
      // THE PLAIN MOMENTS (2026-12-23). A unit at the foot of a chain of lakes is, as a rule, ONE lake that is
      // full, and what happens to it is that the rate it is sent changes: every change of a rate anywhere
      // upstream comes down through every full lake below. On the Minneopa watershed run to equilibrium on 16
      // ranks, the rank that held the 89 units at the foot of the chains took 636 million quiet moments, 2,288
      // for each walk of each unit; in 99.99 % the unit had one active lake, and in 99.6 % a rate sent in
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
      const bool plain = quiet && nA == 1 && run[q_act[0]].regime == FULL && run[q_act[0]].ng != 0;
      double     lump_at = never;
      q_feed.clear();
      if (plain)
        for (std::size_t f = 0; f < q_fed_l.size(); f++) {
          q_feed.push_back(&into[q_fed_l[f]][q_fed_i[f]]);
          const Sent& sd = *q_feed.back();
          if (sd.li < sd.lump.size()) lump_at = std::min(lump_at, sd.lump[sd.li].t);
        }
      // `most`: no more moments than this (LakeWalkCheck takes them one at a time). WENT_ON: that many were taken.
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
      // It leaves the walk at the last change it took, as plain_moments would after that many moments, to
      // rounding: the lake's time under water and what it sent to the ocean are one product and one difference
      // of running sums where they were sums of steps, and what it sends is (own + offset) + entry where it was
      // ((own + sent) - sent) + sent. Returns the changes taken.
      std::vector<LakeSeries::Place> q_place;
      std::vector<double>            q_sent, q_next;
      const auto windows = [&](const int k) -> long {
        // (A feed may hold lumps only and no rate: what another part handed over before it walked the unit. It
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
            if (!feed.ahead(t_now, std::min(bound, other), s)) throw std::logic_error("lake_network_path: a feed's next change is not ahead of its place");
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
      // A PLAIN STRETCH, AS THE WALK TAKES IT: the windows as far as they go, then the moment they stopped before
      // (it is not plain, or the lake would fall at it: plain_moments says which). Where the windows took
      // nothing, plain_moments takes every plain moment there is, one after another, as before the windows.
      const auto plain_stretch = [&](const int k) -> int {
        for (;;) {
          const long took = windows(k);
          const int  how = plain_moments(k, took > 0 ? 1 : std::numeric_limits<long>::max());
          if (how != WENT_ON) return how;
        }
      };
      // LakeWalkCheck: what a moment leaves, and one plain moment held against the full one from the same state.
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
      // LakeWalkCheck: A PLAIN STRETCH TAKEN WITH WINDOWS, HELD AGAINST THE SAME STRETCH TAKEN MOMENT BY MOMENT from
      // the same state. The moments first (plain_moments, every one of them), put back, then the stretch as
      // the walk takes it; the walk goes on from the second. The two must leave the SAME, to the last bit: the
      // moment, what the lake is sent, its rate, the place in every rate sent in and its amount, whether the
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
      bool held_now = false;                                  // LakeWalkCheck: the moment below is one that was just taken the short way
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
      if (moved_on) { lap(LakeWalkTiming::QUIET); continue; }
    }
    lap(LakeWalkTiming::QUIET);

    // (2) The earliest event anywhere, at the rates that now hold.
    double dt = next_from_outside(tau - t);                // a moment at which another unit's sending changes
    for (const int k : act) {
      next_dt[k] = std::numeric_limits<double>::infinity();
      Run& r = run[k];
      if (r.regime == MOVING) next_dt[k] = next_event_of(k, pooled(k));
      dt = std::min(dt, next_dt[k]);
    }
    dt = before_next_arrival(dt);

    lap(LakeWalkTiming::NEXT);
    // (3) Advance every lake to that moment.
    for (const int k : act) {
      Run&         r = run[k];
      const double R = pooled(k);
      clock[k] += dt;                                       // its grounds under water evaporate; assigned when they come out
      if (r.regime == MOVING) r.W += R * dt;
      else if (r.regime == FULL) { if (dest[k] == -1) r.to_ocean += spill[k] * dt; }
      else if (r.regime == STAYING) {
        double aq = 0.0, aland = 0.0, aspan = 0.0;
        group(k, r.mg, [&](const std::size_t c) {
          aq += net.area[c] * inflow[c]; aland += net.area[c] * net.land[c]; aspan += net.area[c] * (over_rate(k, c) - net.land[c]);
        });
        const double f = aspan > 0.0 ? std::min(1.0, std::max(0.0, (aq + R - aland) / aspan)) : 0.0;
        group(k, r.mg, [&](const std::size_t c) { reach(c); E[c] += (net.land[c] + f * (over_rate(k, c) - net.land[c])) * dt; });
      } else if (r.regime == GIVING) {
        r.W += (R - r.giving) * dt;                         // nothing, while all it has is given
      }
    }
    clock_to(t + dt);
    take_arrivals(no_note);
    lap(LakeWalkTiming::ADVANCE);
    if (t >= tau * (1.0 - 1e-15)) { clock_to(tau); take_arrivals(no_note); continue; }   // one more turn of (1), then out

    // (4) What happened where the event was. A split here makes two nodes lakes and changes the list; they
    //     have no event of their own at this moment, so the lakes gone over are those of step (2).
    at_event = act;
    if (check) check_list();
    for (const int k : at_event) {
      if (!run[k].active || next_dt[k] > dt * (1.0 + 1e-12) + 1e-300) continue;
      Run& r = run[k];
      res.events++;
      if (r.regime == MOVING) {
        const double R = pooled(k);
        if (R > 0.0) {
          const double at_top = volume_at(k, top_of(k, r.mg), r.mg);
          r.W = at_top;
          if (r.mg == r.gs) { set_regime(k, FULL); res.spills++; continue; }
          // Bring the ground's cells to now. What they really shed since their plan was made is
          // trued up in W, so the level may be a hair above or below their ground.
          double need = 0.0;
          group(k, r.mg, [&](const std::size_t c) { settle(k, c); need += net.area[c] * (surf[c] - S[c]); });
          double over = r.W - at_top;
          if (over < -1e-12 * (1.0 + at_top)) { group(k, r.mg, [&](const std::size_t c) { plan(c); }); continue; }   // not there yet
          over = std::max(0.0, over);
          if (need > over) {
            // the pores take what is above their ground; from here the lake gives, cell by cell
            group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] += (over * (surf[c] - S[c]) * net.area[c] / need) / net.area[c]; });
            r.W = at_top; set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;
          } else if (over - need > 1e-12 * (1.0 + at_top)) {
            // water stands above full ground: it is under water now, and falls back if it cannot stay
            r.W -= need;
            group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] = surf[c]; wet[c] = 1; held[c] = 0; give[c] = 0.0; pin[c] = 0; });
            went_under(k, r.mg);
            r.mg++;
          } else {
            r.W = at_top;
            group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] = surf[c]; held[c] = 1; });
            set_regime(k, STAYING); res.stays++;                 // (1) decides: under, stay, or off the surface
          }
        } else if (R < 0.0 && r.mg > 0) {
          const double bot = std::max(zg(k, r.mg - 1), r.floor);
          r.W = volume_at(k, bot, r.mg);
          if (zg(k, r.mg - 1) < r.floor) { split(k); continue; }
          r.mg--;
          came_out(k, r.mg);
          group(k, r.mg, [&](const std::size_t c) { reach(c); wet[c] = 0; S[c] = surf[c]; base_t[c] = t; shed_set(c, 0.0, never); held[c] = 1; });
          set_regime(k, STAYING); res.stays++;                   // (1) decides: back under, stay, or off the surface
        }
      }
    }
    if (check) check_list();
    lap(LakeWalkTiming::EVENT);
  }
  if (timing) {
    lap(LakeWalkTiming::SENDS);
    timing->unit_seconds[ui] += std::chrono::duration<double>(lap_last - unit_t0).count();
    timing->unit_turns[ui] += unit_turns; timing->unit_events[ui] += res.events - unit_events0;
  }
  finished = finished && finished_unit;
  }   // the units
  margin_on = false;
  walking = -1;
  exchange_through(far_levels - 1);
  lap(LakeWalkTiming::EXCHANGE);
  res.ran_out = !finished;
  // MARGIN TRIAL: the cells an event wrote while the units were walked, and (VALUES) the cells whose state is
  // not, bit for bit, what it was when the standing water was settled; of those, the ones reach() did not note.
  mt_own([&] {
    mt->walk_count(MarginTrial::MARGIN, MarginTrial::MARGIN_MAX, static_cast<double>(timing->margin_cells - mt_margin0));
    if (!mt->values) return;
    const auto same = [](const double a, const double b) { return std::memcmp(&a, &b, sizeof a) == 0; };
    long changed = 0, unnoted = 0;
    for (std::size_t c = 0; c < ncell; c++) {
      const bool as_it_was = same(mt->snap_S[c], S[c]) && same(mt->snap_base_t[c], base_t[c]) && same(mt->snap_give[c], give[c]) &&
                             same(mt->snap_E[c], E[c]) && same(mt->snap_plan_S[c], plan_S[c]) && same(mt->snap_plan_E[c], plan_E[c]) &&
                             same(mt->snap_feed[c], shed.feed(c)) && same(mt->snap_arrives[c], shed.arrives(c)) &&
                             mt->snap_wet[c] == wet[c] && mt->snap_held[c] == held[c] && mt->snap_pin[c] == pin[c];
      if (as_it_was) continue;
      changed++;
      if (timing->margin_walk[c] != timing->walks) unnoted++;
    }
    mt->walk_count(MarginTrial::CHANGED, MarginTrial::CHANGED_MAX, static_cast<double>(changed));
    mt->walk_count(MarginTrial::CHANGED_NOT_REACHED, MarginTrial::CHANGED_NOT_REACHED_MAX, static_cast<double>(unnoted));
  });

  // ---- the end of the stage ----
  // MARGIN TRIAL: the end as PASSES over all the lakes, one for each thing it does, so that each can be timed
  // with one clock reading a walk. The lakes that stand hold no cell in common, each pass keeps the order of
  // the lakes, and what was dropped is summed in that order: the same numbers. The cells are first put in three
  // lists by what the end does with them (under water; on a ground the level stays on; neither: the own path),
  // which is the trial's own work (t_end_classify), and each list is then written by itself.
  mt_last = lap_last;
  std::vector<double>& end_h = sp.end_h;
  std::vector<double>& end_awet = sp.end_awet;
  end_h.assign(nn, NaN); end_awet.assign(nn, 0.0);
  sp.end_wet.clear(); sp.end_held.clear(); sp.end_dry.clear(); sp.end_span.clear();
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    for (std::size_t g = 0; g < run[k].mg; g++) came_out(k, g);
  }
  mt_to(MarginTrial::T_END_CAME_OUT);
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    Run& r = run[k];
    double h = NaN;
    if (r.mg > 0) {
      const double W = std::max(0.0, std::min(r.W, cap_of(k)));
      res.dropped += std::max(0.0, r.W - volume_at(k, top_of(k, r.mg), r.mg) * (1.0 + 1e-12) - 1e-9);
      h = std::min(top_of(k, r.mg), std::max(zg(k, r.mg - 1), level_at(k, W, r.mg)));   // one level over one area
    }
    end_h[k] = h;
  }
  mt_to(MarginTrial::T_END_LEVEL);
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    const auto& cl = net.nodes[k].cells;
    double awet = 0.0;
    for (const std::size_t c : cl) if (wet[c]) awet += net.area[c];
    end_awet[k] = awet;
  }
  mt_to(MarginTrial::T_END_AWET);
  long mt_lakes = 0, mt_lakes_water = 0, mt_f4_lakes = 0, mt_f4_wet_out = 0, mt_f4_dry_in = 0;
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    const Run&  r  = run[k];
    const auto& cl = net.nodes[k].cells;
    sp.end_span.push_back({k, sp.end_wet.size(), sp.end_held.size(), sp.end_dry.size()});
    const std::size_t P = r.ng == 0 ? 0 : r.g0[r.mg];        // the cells of the grounds under water: the prefix
    long wet_out = 0, dry_in = 0;
    for (std::size_t q = 0; q < cl.size(); q++) {
      const std::size_t c = cl[q];
      if (wet[c] || held[c]) reach(c);
      if (timing && wet[c]) timing->wet_cells++;
      if (wet[c]) { sp.end_wet.push_back(c); if (q >= P) wet_out++; }
      else {
        if (q < P) dry_in++;
        if (held[c]) sp.end_held.push_back(c); else sp.end_dry.push_back(c);
      }
    }
    mt_lakes++; mt_lakes_water += r.mg > 0 ? 1 : 0;
    mt_f4_wet_out += wet_out; mt_f4_dry_in += dry_in; mt_f4_lakes += (wet_out > 0 || dry_in > 0) ? 1 : 0;
  }
  sp.end_span.push_back({-1, sp.end_wet.size(), sp.end_held.size(), sp.end_dry.size()});
  mt_to(MarginTrial::T_END_CLASSIFY);
  for (std::size_t i = 0; i + 1 < sp.end_span.size(); i++) {
    const int    k = sp.end_span[i].k;
    const Run&   r = run[k];
    const double h = end_h[k], awet = end_awet[k];
    for (std::size_t j = sp.end_span[i].w; j < sp.end_span[i + 1].w; j++) {
      const std::size_t c = sp.end_wet[j];
      res.stored_end[c] = surf[c] + standing(c, h); res.evaporated[c] = E[c]; if (awet > 0.0) res.shed[c] = r.to_ocean / awet;
    }
  }
  mt_to(MarginTrial::T_END_WET);
  for (const std::size_t c : sp.end_held) { res.stored_end[c] = S[c]; res.evaporated[c] = E[c]; }
  mt_to(MarginTrial::T_END_HELD);
  for (const std::size_t c : sp.end_dry) { res.stored_end[c] = plan_S[c]; res.evaporated[c] = E[c] + plan_E[c]; }
  mt_to(MarginTrial::T_END_DRY);
  for (int k = 0; k < nn; k++) {
    if (!run[k].active) continue;
    Run& r = run[k];
    const auto&  cl = net.nodes[k].cells;
    const double h = end_h[k], awet = end_awet[k];
    if (r.mg > 0) {                                          // the lake, as one object, and its cells' tags
      const LakeNode& nd = net.nodes[k];
      Lake lake;
      lake.name = nd.deepest_leaf; lake.node = k; lake.level = h; lake.volume = std::max(0.0, std::min(r.W, cap_of(k)));
      lake.evaporated = lake_evaporated[k];
      lake.area = nd.up_area[r.mg];
      for (std::size_t q = 0; q < r.g0[r.mg]; q++) res.lake[cl[q]] = lake.name;
      res.lakes.push_back(lake);
    }
    if (awet <= 0.0 && r.to_ocean > 0.0 && !cl.empty()) { reach(cl.front()); res.shed[cl.front()] += r.to_ocean / net.area[cl.front()]; }
  }
  mt_to(MarginTrial::T_END_LAKES);
  if (mt) {
    mt->walk_count(MarginTrial::WET_END, MarginTrial::WET_END_MAX, static_cast<double>(sp.end_wet.size()));
    mt->walk_count(MarginTrial::HELD_END, MarginTrial::HELD_END_MAX, static_cast<double>(sp.end_held.size()));
    mt->walk_count(MarginTrial::DRY_END, MarginTrial::DRY_END_MAX, static_cast<double>(sp.end_dry.size()));
    mt->walk_count(MarginTrial::LAKES_END, MarginTrial::LAKES_END_MAX, static_cast<double>(mt_lakes));
    mt->walk_count(MarginTrial::LAKES_WATER_END, MarginTrial::LAKES_WATER_END_MAX, static_cast<double>(mt_lakes_water));
    mt->v[MarginTrial::F4_LAKES_CHECKED] += static_cast<double>(mt_lakes);
    mt->v[MarginTrial::F4_LAKES_BAD] += static_cast<double>(mt_f4_lakes);
    mt->v[MarginTrial::F4_WALKS_BAD] += mt_f4_lakes > 0 ? 1.0 : 0.0;
    mt->v[MarginTrial::F4_WET_OUTSIDE] += static_cast<double>(mt_f4_wet_out);
    mt->v[MarginTrial::F4_DRY_INSIDE] += static_cast<double>(mt_f4_dry_in);
  }
  lap(LakeWalkTiming::END);
  return res;
}

}  // namespace wtm

#endif

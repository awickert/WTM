// THE DEPRESSION HIERARCHY OF ANY NETWORK OF CELLS (issue #23). The raster hierarchy (GetDepressionHierarchy,
// src/dephier.hpp) floods the land from its pits and the ocean upward, and joins depressions where their waters meet.
// None of that needs rows and columns: it needs, for each cell, its ground, its area and the cells water can run to. That
// is what this takes. It returns the same Depression records, so whatever reads the raster's (lakes_from_hierarchy, for
// one) reads these.
//
// It follows GetDepressionHierarchy step for step, the order of its seeds and its choices between equals included: given
// the network of a full raster with its ocean cells (src/network_of_cells.hpp) it is meant to give the same hierarchy to
// the last bit. Two things have another form here. A cell's flow direction is the cell that receives its water. And water
// can leave a network that holds no ocean cells, by its exits.
#pragma once

#include "dephier.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

using NetworkCell = richdem::dephier::flat_c_idx;

// WTM's depressions, as both models keep them: the integrated model's network and model: separate's raster.
using DepressionHierarchy = richdem::dephier::DepressionHierarchy<float>;

// What a cell's receiver can be other than a cell: none (a pit, or the ocean), or the outside, by the cell's exit.
constexpr NetworkCell NO_RECEIVER = richdem::dephier::NO_VALUE;
constexpr NetworkCell DRAINS_OUT  = NO_RECEIVER - 1;

// AN EXIT is where water leaves the network at a cell, once it stands above the exit's level. It acts as an ocean cell of
// that elevation beside the cell would: the sill is the higher of the level and the cell's ground. The kind says which
// outflow the water is to be booked under. Both are given with the network; the hierarchy has no rule of its own.
//   COAST:               to the sea, at sea level.
//   CATCHMENT_BOUNDARY:  over the edge of the study area, at the cell's own ground. Where the ground falls inward from the
//                        edge the water runs inward, and leaves only when it has filled what is there up to the edge.
//   OUTLET:              through an outlet cell of the mask, at the outlet's own ground. Where the mask has an outlet,
//                        the rest of the outline is closed: no exit is a CATCHMENT_BOUNDARY (network_of_study_area.hpp).
enum class ExitKind : std::uint8_t { NONE, COAST, CATCHMENT_BOUNDARY, OUTLET };

// WHICH OF THE TWO OUTFLOWS water that leaves by `by` is booked under: over the catchment boundary (true) or to the sea.
// What leaves through an outlet is booked with what leaves over the boundary: both leave the study area on land.
inline constexpr bool booked_over_boundary(const ExitKind by) {
  return by == ExitKind::CATCHMENT_BOUNDARY || by == ExitKind::OUTLET;
}

// The cells are 0 .. cells()-1. The order of a cell's neighbors decides between equals (which of two cells at one
// elevation is flooded first), and nothing else.
struct SurfaceNetwork {
  std::vector<float>        elevation;    // m
  std::vector<double>       area;         // m2
  std::vector<std::uint8_t> ocean;        // 1: an ocean cell, where the flooding starts. A network may have none.
  std::vector<ExitKind>     exit_kind;    // NONE where water cannot leave
  std::vector<float>        exit_level;   // m; read only where there is an exit
  std::vector<std::size_t>  first;        // cells() + 1 of them: cell c's neighbors are neighbor[first[c]] up to
  std::vector<NetworkCell>  neighbor;     // but not including neighbor[first[c + 1]]

  std::size_t cells() const { return elevation.size(); }
  std::span<const NetworkCell> neighbors_of(const std::size_t c) const {
    return {neighbor.data() + first[c], first[c + 1] - first[c]};
  }
};

struct NetworkHierarchy {
  richdem::dephier::DepressionHierarchy<float> deps;          // deps[0] is the ocean, and everything outside
  std::vector<richdem::dephier::dh_label_t>    label;         // per cell: its leaf depression, or OCEAN
  std::vector<richdem::dephier::dh_label_t>    final_label;   // per cell: the smallest depression that floods it, or OCEAN
  std::vector<NetworkCell>                     receiver;      // per cell: where its water runs, or NO_RECEIVER, DRAINS_OUT

  // WHICH WAY THE WATER LEAVES, for the two outflows to be booked apart. An ocean cell counts as the coast.
  std::vector<ExitKind> cell_leaves_by;    // per cell: how what runs off it leaves; NONE where that ends in a depression
  std::vector<ExitKind> spill_leaves_by;   // per depression: how what spills from it leaves; NONE where that goes to another
};

// Refuses a network the flooding cannot be right on. Water that can run from a to b must be able to run from b to a:
// the flood climbs a connection in the direction opposite to the one the water takes down it, so a connection written at
// one end only would be used or missed by which end is lower.
inline void check_network(const SurfaceNetwork& net) {
  const std::size_t n = net.cells();
  if (n >= DRAINS_OUT) throw std::runtime_error("depression hierarchy: too many cells for a 32-bit cell number");
  if (net.area.size() != n || net.ocean.size() != n || net.exit_kind.size() != n ||
      net.exit_level.size() != n || net.first.size() != n + 1 ||
      net.first[0] != 0 || net.first[n] != net.neighbor.size())
    throw std::runtime_error("depression hierarchy: the network's arrays do not have one entry for each cell");
  for (std::size_t c = 0; c < n; c++)
    if (net.first[c] > net.first[c + 1])
      throw std::runtime_error("depression hierarchy: the neighbor list of cell " + std::to_string(c) + " ends before it starts");
  for (const NetworkCell b : net.neighbor)
    if (b >= n) throw std::runtime_error("depression hierarchy: a neighbor list names cell " + std::to_string(b) + ", which does not exist");
  for (std::size_t c = 0; c < n; c++)
    for (const NetworkCell b : net.neighbors_of(c)) {
      bool back = false;
      for (const NetworkCell a : net.neighbors_of(b)) back = back || a == c;
      if (!back)
        throw std::runtime_error("depression hierarchy: cell " + std::to_string(c) + " has " + std::to_string(b) +
                                 " as a neighbor, but not the other way around");
    }
}

inline NetworkHierarchy hierarchy_of_network(const SurfaceNetwork& net) {
  namespace dh = richdem::dephier;
  check_network(net);
  const std::size_t n = net.cells();
  const auto&       z = net.elevation;

  NetworkHierarchy out;
  auto&            deps = out.deps;
  auto&            label = out.label;
  label.resize(n);
  for (std::size_t c = 0; c < n; c++) label[c] = net.ocean[c] ? dh::OCEAN : dh::NO_DEP;
  out.final_label = label;
  out.receiver.assign(n, NO_RECEIVER);
  out.cell_leaves_by.assign(n, ExitKind::NONE);
  for (std::size_t c = 0; c < n; c++)
    if (net.ocean[c]) out.cell_leaves_by[c] = ExitKind::COAST;

  // The queue gives the lowest first and, of equals, the one added last. An exit is in it as n + its cell, at its level.
  dh::PriorityQueue<float> pq;

  // The ocean cells that border land, then the pits, each in the order of the cells, as the raster has them. Then the
  // exits: added last, an exit at the level of a flat is taken before the flat's pits, so the flat drains by it and does
  // not become a depression of no depth.
  std::size_t ways_out = 0;
  for (std::size_t c = 0; c < n; c++) {
    if (!net.ocean[c]) continue;
    for (const NetworkCell b : net.neighbors_of(c))
      if (!net.ocean[b]) {
        pq.emplace(z[c], c);
        ways_out++;
        break;
      }
  }
  std::size_t pits = 0;
  for (std::size_t c = 0; c < n; c++) {
    if (net.ocean[c]) continue;
    bool has_lower = net.exit_kind[c] != ExitKind::NONE && net.exit_level[c] <= z[c];
    for (const NetworkCell b : net.neighbors_of(c)) has_lower = has_lower || z[b] < z[c];
    if (has_lower) continue;
    pq.emplace(z[c], c);
    pits++;
  }
  for (std::size_t c = 0; c < n; c++)
    if (!net.ocean[c] && net.exit_kind[c] != ExitKind::NONE) {
      pq.emplace(net.exit_level[c], n + c);
      ways_out++;
    }
  if (ways_out == 0)
    throw std::runtime_error("depression hierarchy: no land cell borders an ocean cell or has an exit, so water has nowhere to go");

  // Depression 0 is the ocean.
  {
    auto& ocean     = deps.emplace_back();
    ocean.pit_elev  = -std::numeric_limits<float>::infinity();
    ocean.pit_cell  = dh::NO_VALUE;
    ocean.dep_label = dh::OCEAN;
  }

  // THE LINKS between depressions that meet, the lowest for each pair. The table's size is the raster's too: with it the
  // order in which the table is read out, which decides between outlets at one elevation.
  dh::OutletDatabase<float> outlets;
  outlets.reserve(3 * (pits + 1));
  const auto meet = [&](const dh::dh_label_t mine, const dh::dh_label_t theirs, const NetworkCell cell, const float level) {
    const dh::OutletLink link(mine, theirs);
    const auto           known = outlets.find(link);
    if (known == outlets.end()) {
      outlets[link] = dh::Outlet<float>(mine, theirs, cell, level);
    } else if (known->second.out_elev > level) {
      known->second.out_cell = cell;
      known->second.out_elev = level;
    }
  };

  // THE FLOOD, from the lowest cell up. A cell is labeled by the first neighbor that reaches it, and drains to it.
  while (!pq.empty()) {
    const std::uint64_t taken = pq.top_value();
    const float         level = pq.top_key();
    pq.pop();

    if (taken >= n) {
      // An exit: the outside, seen from its one cell. The cell is the sill whether its ground or the level is the higher,
      // for there is no cell outside to name.
      const auto c = static_cast<NetworkCell>(taken - n);
      if (label[c] == dh::NO_DEP) {
        label[c]        = dh::OCEAN;
        out.receiver[c] = DRAINS_OUT;
        out.cell_leaves_by[c] = net.exit_kind[c];
        pq.emplace(z[c], c);
      } else if (label[c] != dh::OCEAN) {
        meet(dh::OCEAN, label[c], c, std::max(z[c], level));
      }
      continue;
    }

    const auto c = static_cast<NetworkCell>(taken);
    if (label[c] == dh::NO_DEP) {
      // Nothing has reached it, so it is a pit, and the first of its flat to be taken.
      label[c]      = static_cast<dh::dh_label_t>(deps.size());
      auto& dep     = deps.emplace_back();
      dep.pit_cell  = c;
      dep.pit_elev  = level;
      dep.dep_label = label[c];
    }
    // Lowest first. A cell of a flat can be taken twice, as a pit and from its neighbor, and is then listed twice, as the
    // raster hierarchy lists it; lakes_from_hierarchy drops the second.
    if (label[c] != dh::OCEAN) deps[label[c]].my_cells.push_back(c);

    for (const NetworkCell b : net.neighbors_of(c)) {
      if (label[b] == dh::NO_DEP) {
        label[b]        = label[c];
        out.receiver[b] = c;
        out.cell_leaves_by[b] = out.cell_leaves_by[c];
        pq.emplace(z[b], b);
      } else if (label[b] != label[c]) {
        // Two depressions meet, at the higher of the two cells.
        if (z[b] > level) meet(label[c], label[b], b, z[b]);
        else meet(label[c], label[b], c, level);
      }
    }
  }

  dh::BuildHierarchyFromOutlets(deps, outlets);

  // Every depression must have found its way out. On a raster with an ocean each does; a piece of a network that is
  // joined to no ocean cell and has no exit has none, and its lake would have no sill and no volume.
  for (std::size_t d = 1; d < deps.size(); d++)
    if (deps[d].out_cell == dh::NO_VALUE)
      throw std::runtime_error("depression hierarchy: water at cell " + std::to_string(deps[d].pit_cell) +
                               " can reach neither an ocean cell nor an exit (a coast, an outlet, or a catchment boundary "
                               "that is open: where the mask has an outlet, the rest of its outline is closed)");

  // HOW THE SPILL OF A DEPRESSION LEAVES, for those that spill to the outside and not into another. Its sill is one of two
  // cells that touch, whichever is higher. If that is the outer one the spill runs on as that cell's own water does. If it
  // is the depression's own cell, the spill takes the lowest way on from it: its exit, or a neighbor that drains out.
  out.spill_leaves_by.assign(deps.size(), ExitKind::NONE);
  for (std::size_t d = 1; d < deps.size(); d++) {
    if (!deps[d].ocean_parent || deps[d].parent != dh::OCEAN) continue;
    const NetworkCell sill = deps[d].out_cell;
    if (label[sill] == dh::OCEAN) {
      out.spill_leaves_by[d] = out.cell_leaves_by[sill];
      continue;
    }
    ExitKind by     = net.exit_kind[sill];
    float    lowest = by == ExitKind::NONE ? std::numeric_limits<float>::infinity() : net.exit_level[sill];
    for (const NetworkCell b : net.neighbors_of(sill))
      if (label[b] == dh::OCEAN && z[b] < lowest) {
        lowest = z[b];
        by     = out.cell_leaves_by[b];
      }
    out.spill_leaves_by[d] = by;
  }

  // THE VOLUMES. Each cell goes to the smallest depression that floods it, and adds there the water that stands on it when
  // that depression is full; then each depression adds what its children hold.
  for (std::size_t c = 0; c < n; c++) {
    dh::dh_label_t l = label[c];
    while (l != dh::OCEAN && z[c] > deps[l].out_elev) l = deps[l].ocean_parent ? dh::OCEAN : deps[l].parent;
    out.final_label[c] = l;
    if (l == dh::OCEAN) continue;
    deps[l].dep_area += net.area[c];
    deps[l].dep_vol += (deps[l].out_elev - static_cast<double>(z[c])) * net.area[c];
    deps[l].cell_count++;
  }
  dh::CalculateTotalVolumes(deps);
  return out;
}

}  // namespace wtm

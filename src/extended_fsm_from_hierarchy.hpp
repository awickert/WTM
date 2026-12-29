// THE LAKE NETWORK, FROM THE DEPRESSION HIERARCHY. One node per depression of the hierarchy, with the same index
// (node 0 is the ocean and holds nothing):
//   a leaf holds EVERY cell the hierarchy gives it, slopes above its sill included, in the hierarchy's
//          filling order (dephier/filling_order.hpp: the lowest first, cells of one elevation by cell
//          number, each cell once). Its GROUNDS are the hierarchy's levels: cells whose elevations are
//          equal as numbers, which the hierarchy marks (`new_level`) and wtm::FillingRule finds again on
//          the network's own ground; the two are held to each other here, cell by cell;
//   sill        the depression's outlet elevation;
//   neighbor    the depression it overflows into as a whole (the hierarchy's odep);
//   spill_leaf  the leaf an overflow first runs into (geolink), or the ocean;
//   parent      the depression that holds it and its neighbor once both are full. A depression that
//               only drains THROUGH another on its way to the ocean (ocean_parent) has none and
//               never merges.
// The one definition of it: the model (build_lake_set, WTM.cpp), the unit tests and the partition tool's
// benchmark/region_partition/hierarchy_export.cpp all call this.
#pragma once

#include "network_hierarchy.hpp"
#include "extended_fsm.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

// What was made, counted.
struct HierarchyCounts {
  std::size_t leaves = 0, cells_in_lakes = 0;
  std::size_t inner = 0;       // depressions formed by merging
  std::size_t through = 0;     // depressions that drain through another
  std::size_t tag_differs = 0; // land cells whose leaf differs from the hierarchy's label array
  // WHICH NETWORK THIS IS: a fingerprint of every node (its place in the tree, where it spills, its sill) and of every
  // leaf's cells in filling order, each with its ground. Two builds with one fingerprint made the same lakes. The counts
  // above cannot tell: a pit that moves within its depression keeps every one of them. (Until 2026-12-29 the line below
  // ended with a count of repeated entries in the hierarchy's lists, an accident of the old flood that happened to move
  // with the pit, and tests/lake_in_solve_transient told its builds apart by it.)
  std::uint64_t fingerprint = 0;

  std::string said() const {
    char mark[17];
    std::snprintf(mark, sizeof mark, "%016llx", static_cast<unsigned long long>(fingerprint));
    return "lakes in the solve: " + std::to_string(leaves) + " leaf depressions with " + std::to_string(cells_in_lakes) +
           " cells, " + std::to_string(inner) + " depressions formed by merging, " + std::to_string(through) +
           " that drain through another; land cells whose leaf differs from the hierarchy's label array: " +
           std::to_string(tag_differs) + "; fingerprint of the network " + mark;
  }
};

// Makes the nodes of `net` and finishes it. The cell arrays of `net` (z, area, porosity, open, land) are the
// caller's, filled before the call. `deps` and `order` are the hierarchy's records and its leaves' cells in filling
// order (wtm::NetworkHierarchy, or wtm::DepressionHierarchy of a raster), `label` is its label array, and `is_land(c)`
// says whether cell c is land, all by the hierarchy's cell number.
template <class Label, class IsLand>
HierarchyCounts lakes_from_hierarchy(const Depressions& deps, const FillingOrder& order, const Label* label,
                                     const IsLand& is_land, ExtendedFsm& net) {
  namespace dh = richdem::dephier;
  if (order.first.size() != deps.size() + 1)
    throw std::logic_error("lakes_from_hierarchy: the filling order is not of these depressions");
  const auto id = [](const dh::dh_label_t v) { return (v == dh::NO_VALUE || v == dh::OCEAN) ? -1 : static_cast<int>(v); };
  HierarchyCounts   count;
  const FillingRule rule{net.z};
  net.nodes.assign(deps.size(), LakeNode{});
  for (std::size_t d = 0; d < deps.size(); d++) {
    const auto& dep = deps[d];
    LakeNode&   nd  = net.nodes[d];
    if (dep.dep_label == dh::OCEAN) continue;
    nd.sill       = dep.out_elev;
    nd.lchild     = id(dep.lchild);
    nd.rchild     = id(dep.rchild);
    nd.contained  = !dep.ocean_parent;
    nd.parent     = (dep.ocean_parent || dep.parent == dh::NO_PARENT) ? -1 : id(dep.parent);
    nd.neighbor   = id(dep.odep);
    nd.spill_leaf = id(dep.geolink);
    if (dep.ocean_parent) count.through++;
    if (nd.lchild >= 0 || nd.rchild >= 0) { count.inner++; continue; }
    count.leaves++;
    // THE HIERARCHY'S LEVELS ARE THE LAKE'S GROUNDS. ExtendedFsm::finish finds every node's grounds, a merged
    // lake's too, with one rule on the network's ground (wtm::FillingRule on net.z). Here that rule is held to the
    // hierarchy's own order and its marks of a new level, for every leaf: they differ only if net.z is not the ground
    // the hierarchy was made of, and then nothing made from the two can be trusted.
    bool level_begun = false;   // has a level begun since the last cell kept?
    for (std::size_t i = order.first[d]; i < order.first[d + 1]; i++) {
      level_begun         = level_begun || order.new_level[i] != 0;
      const std::size_t c = order.cell[i];
      if (!is_land(c)) continue;
      if (!nd.cells.empty() && (!rule.before(nd.cells.back(), c) || rule.one_ground(nd.cells.back(), c) == level_begun))
        throw std::logic_error("lakes_from_hierarchy: at cell " + std::to_string(c) + " the lake network's ground (ExtendedFsm::z) "
                               "gives another filling order, or other levels, than the depression hierarchy's: it is not "
                               "the ground the hierarchy was made of");
      nd.cells.push_back(c);
      level_begun = false;
    }
    count.cells_in_lakes += nd.cells.size();
  }
  net.finish();
  // THE TAG ARRAY IS THE HIERARCHY'S: the network's leaf_of (made from the leaves' cell lists) must
  // be the label array the depression hierarchy wrote, with its ocean label read as "none". Counted
  // and said, so that the two can never part unnoticed.
  for (std::size_t c = 0; c < net.z.size(); c++) {
    if (!is_land(c)) continue;
    const auto lab    = label[c];
    const int  theirs = (lab == dh::OCEAN || lab == dh::NO_DEP) ? -1 : static_cast<int>(lab);
    if (net.leaf_of[c] != theirs) count.tag_differs++;
  }
  // The fingerprint (FNV-1a, 64 bits) of what was made.
  std::uint64_t mark = 1469598103934665603ULL;
  const auto    in   = [&](const std::uint64_t x) { mark = (mark ^ x) * 1099511628211ULL; };
  const auto    bits = [](const double v) { std::uint64_t b; std::memcpy(&b, &v, sizeof b); return b; };
  for (const LakeNode& nd : net.nodes) {
    for (const int link : {nd.parent, nd.lchild, nd.rchild, nd.neighbor, nd.spill_leaf, nd.contained ? 1 : 0})
      in(static_cast<std::uint64_t>(static_cast<std::int64_t>(link)));
    in(bits(nd.sill));
    if (nd.lchild >= 0 || nd.rchild >= 0) continue;
    in(nd.cells.size());
    for (const std::size_t c : nd.cells) { in(c); in(bits(net.z[c])); }
  }
  count.fingerprint = mark;
  return count;
}

}  // namespace wtm

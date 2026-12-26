// THE LAKE NETWORK, FROM THE DEPRESSION HIERARCHY. One node per depression of the hierarchy, with the same index
// (node 0 is the ocean and holds nothing):
//   a leaf holds EVERY cell the hierarchy gives it, slopes above its sill included, each once (the
//          hierarchy's lists can name a cell twice: 127 entries for 124 cells on tests/marginal_lake,
//          which left 3.9% of recharge unaccounted until they were dropped);
//   sill        the depression's outlet elevation;
//   neighbor    the depression it overflows into as a whole (the hierarchy's odep);
//   spill_leaf  the leaf an overflow first runs into (geolink), or the ocean;
//   parent      the depression that holds it and its neighbor once both are full. A depression that
//               only drains THROUGH another on its way to the ocean (ocean_parent) has none and
//               never merges.
// The one definition of it: the model (build_lake_set, WTM.cpp), the unit tests and the partition tool's
// benchmark/region_partition/hierarchy_export.cpp all call this.
#pragma once

#include "dephier.hpp"
#include "extended_fsm.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace wtm {

// What was made, counted.
struct HierarchyCounts {
  std::size_t leaves = 0, cells_in_lakes = 0;
  std::size_t inner = 0;       // depressions formed by merging
  std::size_t through = 0;     // depressions that drain through another
  std::size_t repeated = 0;    // repeated entries in the hierarchy's lists, dropped
  std::size_t tag_differs = 0; // land cells whose leaf differs from the hierarchy's label array

  std::string said() const {
    return "lakes in the solve: " + std::to_string(leaves) + " leaf depressions with " + std::to_string(cells_in_lakes) +
           " cells, " + std::to_string(inner) + " depressions formed by merging, " + std::to_string(through) +
           " that drain through another (" + std::to_string(repeated) +
           " repeated entries in the hierarchy's lists dropped); land cells whose leaf differs from the hierarchy's label "
           "array: " + std::to_string(tag_differs);
  }
};

// Makes the nodes of `net` and finishes it. The cell arrays of `net` (z, area, porosity, open, land) are the
// caller's, filled before the call. `label` is the hierarchy's label array and `is_land(c)` says whether grid
// cell c is land, both by row-major index.
template <class Label, class IsLand>
HierarchyCounts lakes_from_hierarchy(const richdem::dephier::DepressionHierarchy<float>& deps, const Label* label,
                                     const IsLand& is_land, LakeNetwork& net) {
  namespace dh = richdem::dephier;
  const auto id = [](const dh::dh_label_t v) { return (v == dh::NO_VALUE || v == dh::OCEAN) ? -1 : static_cast<int>(v); };
  HierarchyCounts count;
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
    for (const auto c : dep.my_cells)
      if (is_land(c)) nd.cells.push_back(c);
    std::sort(nd.cells.begin(), nd.cells.end(),
              [&](const std::size_t a, const std::size_t b) { return net.z[a] < net.z[b] || (net.z[a] == net.z[b] && a < b); });
    const std::size_t listed = nd.cells.size();
    nd.cells.erase(std::unique(nd.cells.begin(), nd.cells.end()), nd.cells.end());
    count.repeated += listed - nd.cells.size();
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
  return count;
}

}  // namespace wtm

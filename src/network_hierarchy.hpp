// WTM'S ADAPTER TO THE DEPRESSION HIERARCHY (issue #23). The hierarchy itself is the vendored copy in src/dephier/
// (VENDORED.md): GetNetworkDepressionHierarchy floods any network of cells from its pits, its ocean cells and its exits
// upward, joins depressions where their waters meet, and weights the volumes by each cell's area. A full depression
// spills over its lowest sill and, where sills tie, toward the lower ground beyond, then by cell number, whatever box
// the terrain was cut out with (src/dephier/sill.hpp).
//
// What is WTM's, and kept here:
//   ExitKind           what an exit's kind means: which outflow the water that leaves by it is booked under;
//   Depression         the vendored NetworkDepression, with what model: sequentially_coupled's FillSpillMerge keeps for each one;
//   hierarchy_of_network   the vendored build with WTM's record, and WTM's hint where water has no way out.
#pragma once

#include "dephier/network_hierarchy.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

using richdem::dephier::DRAINS_OUT;
using richdem::dephier::NO_RECEIVER;
using richdem::dephier::NetworkCell;
using richdem::dephier::SurfaceNetwork;
using richdem::dephier::exit_kind_t;

// AN EXIT is where water leaves the network at a cell, once it stands above the exit's level (src/dephier/
// network_hierarchy.hpp). The hierarchy carries its kind as a small number and only passes it through. Here is what the
// number means: which outflow the water is to be booked under. Both are given with the network; the hierarchy has no
// rule of its own.
//   COAST:               to the sea, at sea level. An ocean cell counts as the coast (SurfaceNetwork::ocean_kind).
//   CATCHMENT_BOUNDARY:  over the edge of the study area, at the cell's own ground. Where the ground falls inward from the
//                        edge the water runs inward, and leaves only when it has filled what is there up to the edge.
//   OUTLET:              through an outlet cell of the mask, at the outlet's own ground. Where the mask has an outlet,
//                        the rest of the outline is closed: no exit is a CATCHMENT_BOUNDARY (network_of_study_area.hpp).
// Of two ways out that agree in level and cell, the hierarchy takes the smaller kind: the coast.
enum class ExitKind : exit_kind_t { NONE = richdem::dephier::NO_EXIT, COAST, CATCHMENT_BOUNDARY, OUTLET };

inline constexpr exit_kind_t tag(const ExitKind kind) { return static_cast<exit_kind_t>(kind); }
inline constexpr ExitKind    kind_of(const exit_kind_t tag) { return static_cast<ExitKind>(tag); }
inline std::vector<ExitKind> kinds_of(const std::vector<exit_kind_t>& tags) {
  std::vector<ExitKind> kinds(tags.size());
  for (std::size_t k = 0; k < tags.size(); k++) kinds[k] = kind_of(tags[k]);
  return kinds;
}

// WHICH OF THE TWO OUTFLOWS water that leaves by `by` is booked under: over the catchment boundary (true) or to the sea.
// What leaves through an outlet is booked with what leaves over the boundary: both leave the study area on land.
inline constexpr bool booked_over_boundary(const ExitKind by) {
  return by == ExitKind::CATCHMENT_BOUNDARY || by == ExitKind::OUTLET;
}

// WTM'S RECORD OF A DEPRESSION: the network's (its cells, their area, the area-weighted volume, and the vendored
// Depression's tree), and what model: sequentially_coupled's FillSpillMerge keeps for each one. The fully coupled model reads none of
// these three.
struct Depression : richdem::dephier::NetworkDepression {
  // wtd_vol is the dep_vol plus any additional water which may be stored as groundwater. When groundwater is fully
  // saturated, wtd_vol == dep_vol.
  double wtd_vol = 0;
  // extra parameter used to help calculate wtd_vol. This is the difference between wtd_vol and dep_vol, i.e. the amount
  // of below-ground storage space available.
  double wtd_only = 0;
  // FSM fullness walk (WTM, #122): set each FillSpillMerge call by MarkFullness() -- true when the depression is filled
  // to capacity (water_vol >= wtd_vol, within fp tolerance). Foundation for later skipping the overflow/fill descent
  // into full subtrees; currently informational only (nothing consumes it yet).
  bool is_full = false;
};

// WTM's depressions, as both models keep them: the fully coupled model's network and model: sequentially_coupled's raster.
using DepressionHierarchy = std::vector<Depression>;
using NetworkHierarchy    = richdem::dephier::NetworkHierarchy<Depression>;

// THE HIERARCHY OF A NETWORK, with WTM's record. Where water can reach neither an ocean cell nor an exit, the refusal
// says what that means on WTM's study area: which exits there are, and that an outlet closes the rest of the outline.
inline NetworkHierarchy hierarchy_of_network(const SurfaceNetwork& net) {
  try {
    return richdem::dephier::GetNetworkDepressionHierarchy<Depression>(net);
  } catch (const std::runtime_error& e) {
    const std::string why = e.what();
    if (why.find("can reach neither an ocean cell nor an exit") == std::string::npos) throw;
    throw std::runtime_error(why + " (a coast, an outlet, or a catchment boundary that is open: where the mask has an "
                                   "outlet, the rest of its outline is closed)");
  }
}

}  // namespace wtm

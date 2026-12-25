// WHAT LIES ACROSS A FACE of a cell: the one list of kinds. The face rule (face_flux.hpp) decides from it what crosses,
// and the layout's faces carry it.
#pragma once

#include <cstdint>

namespace wtm {

// WITH A CELL ACROSS (has_cell):
//   CELL                another land cell;
//   OCEAN               an ocean cell of the map. It stands at head 0, and 1/T there is its own.
// WITH NONE:
//   COAST               the sea, where the model has no cell for it: head 0, and 1/T with the cell's own water table at the
//                       surface. The coast of a cell list, and the map's edge under boundaries.land: dirichlet_sea_level;
//   CATCHMENT_BOUNDARY  the outline of the study area where it is not a coast, and the map's edge under boundaries.land:
//                       catchment_boundary. No groundwater crosses it;
//   EDGE_TOPOSLOPE      the map's edge under boundaries.land: neumann_toposlope. The ghost node beyond it stands at the
//                       cell's own depth to water, on ground that goes on rising as it does from the opposite neighbor.
enum class Across : std::uint8_t { CELL, OCEAN, COAST, CATCHMENT_BOUNDARY, EDGE_TOPOSLOPE };

inline constexpr bool has_cell(const Across kind) { return kind == Across::CELL || kind == Across::OCEAN; }

// WHAT COVERS A CELL OF THE MAP, as a number, so that a field can hold it: land, the ocean, or nothing of this model's,
// outside the study area. Every question asked of such a field is one of these.
inline constexpr double LAND = 1.0, SEA = 0.0, OUTSIDE = -1.0;
inline constexpr bool   is_land(const double cover) { return cover > 0.0; }
inline constexpr bool   is_outside(const double cover) { return cover < 0.0; }

}  // namespace wtm

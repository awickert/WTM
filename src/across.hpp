// WHAT LIES ACROSS A FACE of a cell: the one list of kinds. The face rule (face_flux.hpp) decides from it what crosses,
// and the layout's faces carry it.
#pragma once

#include <cstdint>

namespace wtm {

//   CELL            another cell of the map;
//   OCEAN           a cell outside the mask;
//   EDGE_TOPOSLOPE  the map's edge under boundaries.land: neumann_toposlope. The ghost node beyond it stands at the
//                   cell's own depth to water, on ground that goes on rising as it does from the opposite neighbor;
//   EDGE_SEA_LEVEL  the map's edge under boundaries.land: dirichlet_sea_level. The ghost node is an ocean cell: head 0,
//                   and 1/T with the water table at the surface.
enum class Across : std::uint8_t { CELL, OCEAN, EDGE_TOPOSLOPE, EDGE_SEA_LEVEL };

}  // namespace wtm

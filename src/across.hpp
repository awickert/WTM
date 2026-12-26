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
//                       cell's own depth to water, on ground that goes on rising as it does from the opposite neighbor;
//   OUTLET              an outlet cell of the mask (2), just beyond the watershed: it stands at a fixed head, its own
//                       ground (the face's `level`), and 1/T there is the cell's own with its water table at the surface.
//                       A coast at another level than the sea's.
enum class Across : std::uint8_t { CELL, OCEAN, COAST, CATCHMENT_BOUNDARY, EDGE_TOPOSLOPE, OUTLET };

inline constexpr bool has_cell(const Across kind) { return kind == Across::CELL || kind == Across::OCEAN; }

// WHAT COVERS A CELL OF THE MAP, as a number, so that a field can hold it: land, the ocean, or nothing of this model's,
// outside the study area. An outlet is outside the study area too, and one with a fixed water level: so is_outside is
// true of it, and whatever must tell the two apart asks is_outlet first. Every question asked of such a field is one of
// these.
inline constexpr double LAND = 1.0, SEA = 0.0, OUTSIDE = -1.0, OUTLET_COVER = -2.0;
inline constexpr bool   is_land(const double cover) { return cover > 0.0; }
inline constexpr bool   is_outside(const double cover) { return cover < 0.0; }
inline constexpr bool   is_outlet(const double cover) { return cover == OUTLET_COVER; }

// THE CELLS THE WATER BOOKS COUNT, the one definition (2026-12-26): the land of the study area, a cell whose land mask
// (ArrayPack::land_mask on rank 0, its copy AppCtx::mask in the solve) is not 0. Every sum of the books asks this: the
// stored water of the run log (ComputeStoredVolume, irf.cpp) and the traces' (WTM.cpp), and the fluxes in and out of
// the solve (transient_groundwater.cpp), so that the water held and the water that crossed are counted on one set of
// cells and the closure stays exact. The sea, the cells outside the study area and the outlets are none of them: each
// holds its table at 0, and water that reaches one has left the model (set_starting_values books it so). Until
// 2026-12-26 the stored water of the run log was summed over every place of a raster, so on parallel.layout:
// rectangles it counted those cells too, each at 0.5 L (1 - porosity) of water under the surface taper: on Minneopa at
// 1200 cells a degree (REPORTTRACE, Agate job 11228200), 1.0916e+06 m3 that never changed, against -7.6823e+06 m3 on the
// land. A list of cells (parallel.layout: regions) holds land alone, and its books were already the land's.
inline constexpr bool in_the_books(const double land_mask) { return land_mask != 0.0; }

}  // namespace wtm

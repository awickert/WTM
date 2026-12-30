// THE SURFACE NETWORK OF RECTANGULAR CELLS IN A LIST, WITH WTM'S KINDS OF EXIT. The networks themselves are made by the
// depression hierarchy's builders (dephier/network_of_cells.hpp, in common/dephier): a cell's neighbors are those of its
// eight that are in the list, in the order the raster code visits them, and a place beside a cell with no cell is an
// exit of the kind and level the caller says, or none. A full raster is the list that holds every cell.
//
// What is WTM's, and kept here: the exits by kind (coast, catchment_boundary, outlet), that an ocean cell counts as the
// coast, and model: sequentially_coupled's hierarchy of a raster (hierarchy_of_raster), which is the hierarchy of the raster as a
// network, written into the raster's arrays as any hierarchy of the raster's cells is (write_hierarchy_to_raster).
#pragma once

#include "network_hierarchy.hpp"
#include <dephier/network_of_cells.hpp>

#include <richdem/common/array2d.hpp>
#include <richdem/common/constants.hpp>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wtm {

using richdem::dephier::Exit;
using richdem::dephier::ListedCells;

inline Exit coast(const float sea_level) { return {tag(ExitKind::COAST), sea_level}; }
inline Exit catchment_boundary(const float ground) { return {tag(ExitKind::CATCHMENT_BOUNDARY), ground}; }
inline Exit outlet(const float level) { return {tag(ExitKind::OUTLET), level}; }

// THE NEIGHBORS AND EXITS OF RECTANGULAR CELLS (richdem::dephier::NetworkOfPlaces): cell c is at place(c), its column
// and row; at(x, y) is the cell at a place or -1, and outside(c, x, y) the exit from c towards a place with no cell.
// A cell beside several such places has one exit, the lowest, and of equals the coast: a cell that touches both the sea
// and the edge of the study area, and stands above the sea, drains to the sea. An ocean cell counts as the coast.
//
// THE CELLS MUST BE NUMBERED BY POSITION: from north to south, and along each row from west to east. Where the ground
// ties, the hierarchy decides by cell number, which is "the northernmost, then the westernmost" only for cells numbered
// so (common/dephier/RULES.md, rule 4). The hierarchy's builder takes any numbering; WTM means its ties to go by
// position, so every network WTM makes comes through here (a list of cells, network_of_list; a full map,
// network_of_map) and another numbering is refused.
template <class PlaceOf, class CellAt, class Outside>
SurfaceNetwork network_of_places(std::vector<float> elevation, std::vector<double> area, std::vector<std::uint8_t> ocean,
                                 const PlaceOf& place, const CellAt& at, const Outside& outside) {
  if (!richdem::dephier::NumberedNorthThenWest(elevation.size(), place))
    throw std::logic_error("network of places: the cells are not numbered from north to south and, in each row, from west "
                           "to east, so the depression hierarchy's ties would not go by position");
  return richdem::dephier::NetworkOfPlaces<richdem::Topology::D8>(std::move(elevation), std::move(area), std::move(ocean),
                                                                  tag(ExitKind::COAST), place, at, outside);
}

// The same of a list in the raster's order. `outside(x, y, ground)`: the exit from a listed cell, whose ground is given,
// towards a place that is not in the list.
template <class Outside>
SurfaceNetwork network_of_cells(ListedCells cells, const Outside& outside) {
  cells.ocean_kind = tag(ExitKind::COAST);
  return richdem::dephier::NetworkOfCells<richdem::Topology::D8>(std::move(cells), outside);
}

// Every cell of a raster, row-major, its ocean cells with it, and nothing beyond the map's edge: water does not leave
// there. `row_area` is a cell's area by row.
template <class IsOcean>
SurfaceNetwork network_of_raster(const int nx, const int ny, const float* elevation, const std::vector<double>& row_area,
                                 const IsOcean& is_ocean) {
  return richdem::dephier::NetworkOfRaster<richdem::Topology::D8>(nx, ny, elevation, row_area, is_ocean, tag(ExitKind::COAST));
}

// The raster's arrays that FillSpillMerge reads, each of the ground's size, or a refusal.
inline void require_raster_arrays(const richdem::Array2D<float>& dem, const richdem::Array2D<richdem::dephier::dh_label_t>& label,
                                  const richdem::Array2D<richdem::dephier::dh_label_t>& final_label,
                                  const richdem::Array2D<richdem::flowdir_t>& flowdirs) {
  const int nx = dem.width(), ny = dem.height();
  if (label.width() != nx || label.height() != ny || final_label.width() != nx || final_label.height() != ny ||
      flowdirs.width() != nx || flowdirs.height() != ny)
    throw std::runtime_error("hierarchy of a raster: the label, final_label and flowdirs arrays differ in size from the ground");
}

// THE HIERARCHY OF A NETWORK OF THE RASTER'S CELLS, numbered row by row, written as the raster's arrays FillSpillMerge
// reads: `label` each cell's leaf depression or OCEAN, `final_label` the smallest depression that floods it or OCEAN,
// and `flowdirs` the direction (1 to 8) of the neighbor that receives its water, or NO_FLOW for a pit, the ocean, a
// cell that is not in the network, and a cell whose water leaves by an exit (FillSpillMerge sends the water of an
// OCEAN cell with no flow to the ocean, fill_spill_merge.hpp, MoveWaterIntoPits).
inline void write_hierarchy_to_raster(const NetworkHierarchy& h, const richdem::Array2D<float>& dem,
                                      richdem::Array2D<richdem::dephier::dh_label_t>& label,
                                      richdem::Array2D<richdem::dephier::dh_label_t>& final_label,
                                      richdem::Array2D<richdem::flowdir_t>& flowdirs) {
  require_raster_arrays(dem, label, final_label, flowdirs);
  const int         nx = dem.width();
  const std::size_t n  = dem.size();
  if (h.label.size() != n || h.final_label.size() != n || h.receiver.size() != n)
    throw std::logic_error("hierarchy of a raster: the hierarchy is not of the raster's cells");
  constexpr auto dx = richdem::get_dx_for_topology<richdem::Topology::D8>();
  constexpr auto dy = richdem::get_dy_for_topology<richdem::Topology::D8>();
  for (std::size_t c = 0; c < n; c++) {
    label(c)       = h.label[c];
    final_label(c) = h.final_label[c];
    flowdirs(c)    = richdem::NO_FLOW;
    const NetworkCell to = h.receiver[c];
    if (to == NO_RECEIVER || to == DRAINS_OUT) continue;
    const int x = static_cast<int>(c % static_cast<std::size_t>(nx)), y = static_cast<int>(c / static_cast<std::size_t>(nx));
    for (int k = 1; k <= 8; k++)
      if (dem.in_grid(x + dx[k], y + dy[k]) && static_cast<std::size_t>(dem.xy_to_i(x + dx[k], y + dy[k])) == to)
        flowdirs(c) = static_cast<richdem::flowdir_t>(k);
    if (flowdirs(c) == richdem::NO_FLOW)
      throw std::logic_error("hierarchy of a raster: a cell's water runs to a cell that does not touch it");
  }
}

// MODEL: SEQUENTIALLY_COUPLED'S HIERARCHY OF A RASTER: the hierarchy of the raster as a network (network_of_raster), its volumes
// weighted by `row_area`, written back as the raster's arrays (write_hierarchy_to_raster). What comes back is the
// records and, with them, each leaf's cells in filling order by raster index (wtm::DepressionHierarchy). On entry
// `label` holds OCEAN where the ocean is and NO_DEP elsewhere. Every cell that is not land is an ocean cell here, those
// outside the study area with the sea, and the map's own edge is closed.
inline DepressionHierarchy hierarchy_of_raster(const richdem::Array2D<float>& dem, const std::vector<double>& row_area,
                                               richdem::Array2D<richdem::dephier::dh_label_t>& label,
                                               richdem::Array2D<richdem::dephier::dh_label_t>& final_label,
                                               richdem::Array2D<richdem::flowdir_t>& flowdirs) {
  namespace dh = richdem::dephier;
  require_raster_arrays(dem, label, final_label, flowdirs);
  const std::size_t n = dem.size();
  for (std::size_t c = 0; c < n; c++)
    if (label(c) != dh::OCEAN && label(c) != dh::NO_DEP)
      throw std::runtime_error("Label array given to the hierarchy of a raster must contain only NO_DEP and OCEAN labels!");

  NetworkHierarchy h = hierarchy_of_network(network_of_raster(dem.width(), dem.height(), dem.data(), row_area,
                                                              [&](const std::size_t c) { return label(c) == dh::OCEAN; }));
  write_hierarchy_to_raster(h, dem, label, final_label, flowdirs);
  return records_and_order(std::move(h));
}

}  // namespace wtm

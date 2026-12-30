#include "ArrayPack.hpp"
#include "grid_geometry.hpp"
#include "network_of_cells.hpp"   // wtm::hierarchy_of_raster
#include "parameters.hpp"
#include "study_area.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/common/progress_bar.hpp>
#include <richdem/common/timer.hpp>
#include <richdem/io/raster.hpp>

namespace rd = richdem;
namespace dh = richdem::dephier;

constexpr double deg_to_rad = M_PI / 180.0;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Syntax: " << argv[0] << " <Configuration File>" << std::endl;
    return -1;
  }

  ArrayPack arp;
  std::cerr << "Argv" << argv << std::endl;
  Parameters params(argv[1]);

  // load in the data files: topography and mask.
  const rd::Raster<float>   topo_file = rd::read_raster<float>(params.get_path(params.time_start, "topography"));
  const rd::Array2D<float>& topo      = topo_file.grid;

  // width and height in number of cells in the array
  params.ncells_x = topo.width();
  params.ncells_y = topo.height();
  arp.frame       = {params.ncells_x, params.ncells_y, topo_file.meta.geotransform, topo_file.meta.projection};

  read_mask(params.get_path(params.time_start, "mask"), params, arp);

  // initialise the label and flow direction arrays:
  rd::Array2D<dh::dh_label_t> label(params.ncells_x, params.ncells_y, dh::NO_DEP);  // No cells are part of a depression

  rd::Array2D<dh::dh_label_t> final_label(
      params.ncells_x, params.ncells_y, dh::NO_DEP);  // No cells are part of a depression

  rd::Array2D<rd::flowdir_t> flowdirs(params.ncells_x, params.ncells_y, rd::NO_FLOW);  // No cells flow anywhere

  // GRID GEOMETRY -- from the shared translation unit, NOT computed here.
  //
  // This block used to be an inline copy of irf.cpp's cell_size_area, and it never used
  // ew_deg_per_cell: it assumed E-W spacing equals N-S spacing. On a non-square tile (dx != |dy|,
  // which is exactly what the GDAL geotransform work #124 added support for) that made every cell
  // area wrong by the aspect ratio -- measured 2.000x at ns_deg=0.1, ew_deg=0.2. cell_area is passed
  // straight into the hierarchy below, so every depression VOLUME in the hierarchy this
  // tool built was wrong by that factor, silently, on any clipped tile.
  //
  // Two implementations of one piece of geometry is what caused it, so there is now exactly one.
  derive_grid_geometry(params, arp);   // ns/ew_deg_per_cell + southern_edge, from the geotransform
  cell_size_area(params, arp);         // per-row cell sizes, areas, and the FV face factors

  // Label the ocean cells. This is a precondition for using
  // the hierarchy of a raster (wtm::hierarchy_of_raster, src/network_of_cells.hpp).
#pragma omp parallel for default(none) shared(arp, final_label, label)
  for (unsigned int i = 0; i < label.size(); i++) {
    if (arp.land_mask(i) == 0) {
      label(i)       = dh::OCEAN;
      final_label(i) = dh::OCEAN;
    }
  }

  // Generate flow directions, label all the depressions, and get the hierarchy
  // connecting them
  std::cout << "going to do depression hierarchy" << std::endl;
  auto deps = wtm::hierarchy_of_raster(topo, arp.cell_area, label, final_label, flowdirs);

  // We are finished, save the result.
  std::cout << "done with processing" << std::endl;

  // Written with no georeference, as they always were.
  rd::write_raster("label.tif", label, rd::RasterMetadata{}, "dephier.x");
  rd::write_raster("final_label.tif", final_label, rd::RasterMetadata{}, "dephier.x");

  return 0;
}

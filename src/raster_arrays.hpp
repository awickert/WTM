// THE FIELDS OF AN ArrayPack SEEN AS RASTERS, for the code that walks a raster by column and row: FillSpillMerge and
// GetDepressionHierarchy. A view holds no values of its own: what is written to it is in the field. It lives no longer than
// the ArrayPack, and not past a field that is given another size. Of a run on a list of cells there is no such view.
#pragma once

#include "ArrayPack.hpp"

#include <richdem/common/Array2D.hpp>

#include <stdexcept>
#include <vector>

namespace wtm {

template <class T>
richdem::Array2D<T> as_raster_view(const ArrayPack& arp, CellField<T>& field) {
  if (arp.cells)
    throw std::logic_error(
        "this run holds its fields on a list of the study area's cells (parallel.layout: regions), and a step that needs the "
        "whole raster was asked of it");
  if (field.empty()) return {};   // a field that is off in this run
  if (field.size() != static_cast<std::size_t>(arp.frame.columns) * static_cast<std::size_t>(arp.frame.rows))
    throw std::logic_error("a field does not have the raster's size");
  richdem::Array2D<T> view(field.data(), arp.frame.columns, arp.frame.rows);
  view.geotransform = arp.frame.geotransform;
  view.projection   = arp.frame.projection;
  return view;
}

// What FillSpillMerge and GetDepressionHierarchy read and write, under the ArrayPack's own names.
struct RasterArrays {
  explicit RasterArrays(ArrayPack& arp)
      : topo(as_raster_view(arp, arp.topo)),
        porosity(as_raster_view(arp, arp.porosity)),
        slope(as_raster_view(arp, arp.slope)),
        vert_ksat(as_raster_view(arp, arp.vert_ksat)),
        fdepth(as_raster_view(arp, arp.fdepth)),
        infiltration_array(as_raster_view(arp, arp.infiltration_array)),
        runoff(as_raster_view(arp, arp.runoff)),
        wtd(as_raster_view(arp, arp.wtd)),
        label(as_raster_view(arp, arp.label)),
        final_label(as_raster_view(arp, arp.final_label)),
        flowdirs(as_raster_view(arp, arp.flowdirs)),
        cell_area(arp.cell_area),
        cellsize_e_w_metres(arp.cellsize_e_w_metres),
        total_loss_to_ocean(arp.total_loss_to_ocean),
        fsm_n_depressions(arp.fsm_n_depressions),
        fsm_n_full_depressions(arp.fsm_n_full_depressions) {}
  RasterArrays(const RasterArrays&)            = delete;
  RasterArrays& operator=(const RasterArrays&) = delete;

  richdem::Array2D<float>                        topo, porosity, slope, vert_ksat;
  richdem::Array2D<double>                       fdepth, infiltration_array, runoff, wtd;
  richdem::Array2D<richdem::dephier::dh_label_t> label, final_label;
  richdem::Array2D<richdem::flowdir_t>           flowdirs;

  std::vector<double>& cell_area;   // m2, by row
  std::vector<double>& cellsize_e_w_metres;
  double&              total_loss_to_ocean;
  int&                 fsm_n_depressions;
  int&                 fsm_n_full_depressions;
};

}  // namespace wtm

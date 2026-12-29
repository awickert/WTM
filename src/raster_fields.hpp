// BETWEEN THE FILES AND THE FIELDS. Every file is a raster on the topography's grid; a field has one value for each cell the
// run holds (cell_field.hpp). Here, and nowhere else, one becomes the other: by the list of cells where the run is on one,
// and place by place where the fields are of the whole raster. Rank 0. One raster at a time is in memory: each is let go
// when its cells' values are taken.
#pragma once

#include "ArrayPack.hpp"
#include "cell_list.hpp"
#include "parameters.hpp"

#include <richdem/common/array2d.hpp>
#include <richdem/io/raster.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace wtm {

// The size and the place on the Earth of the raster in a file. Its values are not read. A file with no georeference
// gives a frame with none (RasterFrame::geotransform).
inline RasterFrame read_frame(const std::string& path) {
  const richdem::RasterFileInfo info = richdem::read_raster_info(path);
  return {info.width, info.height, info.meta.geotransform, info.meta.projection};
}

// The frame's georeference in the form RichDEM writes a raster with. Nothing else of the topography's file goes into
// a file the model writes: not its tags, and not its processing history.
inline richdem::RasterMetadata georeference_of(const RasterFrame& frame) {
  richdem::RasterMetadata meta;
  meta.geotransform = frame.geotransform;
  meta.projection   = frame.projection;
  return meta;
}

// `what`: the raster's name in the message, with its path.
inline void require_frame_size(const RasterFrame& frame, const std::int64_t columns, const std::int64_t rows, const std::string& what) {
  if (columns == frame.columns && rows == frame.rows) return;
  throw std::runtime_error(what + " is " + std::to_string(columns) + " x " + std::to_string(rows) +
                           " cells and the topography is " + std::to_string(frame.columns) + " x " + std::to_string(frame.rows) + ".");
}

// The cells' values out of a raster's, which are arp.frame.columns * arp.frame.rows, row by row.
template <class T>
CellField<T> of_the_cells(const ArrayPack& arp, const T* raster) {
  if (arp.cells) return CellField<T>(arp.cells->take_from(raster, arp.frame.columns));
  const std::size_t places = static_cast<std::size_t>(arp.frame.columns) * static_cast<std::size_t>(arp.frame.rows);
  return CellField<T>(std::vector<T>(raster, raster + places));
}

template <class T>
CellField<T> read_field(const ArrayPack& arp, const std::string& path, const std::string& what = "the raster") {
  const richdem::Array2D<T> raster = richdem::read_raster<T>(path).grid;
  require_frame_size(arp.frame, raster.width(), raster.height(), what + " " + path);
  return of_the_cells(arp, raster.data());
}

// A field on the whole raster, place by place: `outside` where the run holds no cell.
template <class T>
std::vector<T> on_the_raster(const ArrayPack& arp, const std::vector<T>& field, const T outside) {
  if (!arp.cells) return field;
  std::vector<T> raster(static_cast<std::size_t>(arp.frame.columns) * static_cast<std::size_t>(arp.frame.rows), outside);
  arp.cells->put_into(field, raster.data(), arp.frame.columns);
  return raster;
}

// The column and row of a cell, on any rank: for messages and traces.
inline CellList::Place place_of(const Parameters& params, const ArrayPack& arp, const std::int64_t cell) {
  if (arp.cells) return arp.cells->place(cell);
  return {static_cast<std::int32_t>(cell % params.ncells_x), static_cast<std::int32_t>(cell / params.ncells_x)};
}

// Writes a field as a GeoTIFF on the topography's grid, with the frame's georeference.
template <class T>
void write_field(const ArrayPack& arp, const CellField<T>& field, const T no_data, const std::string& path) {
  std::vector<T>      values = on_the_raster(arp, field.values(), no_data);
  richdem::Array2D<T> raster(values.data(), arp.frame.columns, arp.frame.rows);
  raster.set_no_data(no_data);
  richdem::write_raster(path, raster, georeference_of(arp.frame), "wtm.x");
}

}  // namespace wtm

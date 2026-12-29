// THE RASTER THE RUN IS ON, AND WHERE IT LIES ON THE EARTH: the topography's. Every input is read on it and every
// output is written on it, so its size and its georeference are held here, once (ArrayPack::frame, rank 0), and
// whatever writes a file takes them from here. RichDEM's Array2D holds cells alone since its version 3, so no array
// in the model carries a georeference of its own.
#pragma once

#include <array>
#include <optional>
#include <string>

struct RasterFrame {
  int columns = 0, rows = 0;
  // GDAL's six numbers, [x0, dx, 0, y0, 0, dy]. NONE where the file has no georeference: a file written on such a
  // frame gets none either, and the model itself refuses a topography without one (derive_grid_geometry).
  std::optional<std::array<double, 6>> geotransform;
  std::string                          projection;   // WKT, or empty
};

// THE RASTER THE RUN IS ON, AND WHERE IT LIES ON THE EARTH: the topography's. Every input is read on it and every
// output is written on it, so its size and its georeference are held here, once (ArrayPack::frame, rank 0), and
// whatever writes a file takes them from here.
#pragma once

#include <string>
#include <vector>

struct RasterFrame {
  int                 columns = 0, rows = 0;
  std::vector<double> geotransform;   // GDAL's six numbers
  std::string         projection;
};

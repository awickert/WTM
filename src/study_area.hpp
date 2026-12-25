// THE MASK AND THE STUDY AREA. The mask's raster says of each cell what covers it: 1 land, 0 ocean, and NO DATA (the value
// the file itself declares) a cell outside the study area. A cell outside is none of the model's: no groundwater crosses
// into it (Across::CATCHMENT_BOUNDARY), and surface water that reaches it has left the model.
#pragma once

#include "ArrayPack.hpp"
#include "across.hpp"
#include "parameters.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// Takes the cells without data out of a mask: puts 0 in each, and returns the mark of each cell, 1 where it had no data,
// or nothing where every cell has data. 1 and 0 are land and ocean also in a file that calls one of them its no-data value.
inline std::vector<unsigned char> take_out_cells_without_data(richdem::Array2D<float>& mask) {
  const float                no_data = mask.noData();
  std::vector<unsigned char> outside;
  for (std::size_t k = 0; k < mask.size(); k++) {
    float& m = mask.data()[k];
    if (m == 0.f || m == 1.f || !(m == no_data || (std::isnan(m) && std::isnan(no_data)))) continue;
    if (outside.empty()) outside.assign(mask.size(), 0);
    outside[k] = 1;
    m          = 0.f;
  }
  return outside;
}

// Reads the mask into arp.land_mask, 0 wherever there is no land, and says in arp.outside_study_area which of those cells
// are outside, for every place of the raster. So whatever asks land_mask for 0 or not 0 has its answer, and only what must tell the sea from the outside
// asks cover_of. Rank 0, after the grid's size is known.
void read_mask(const std::string& path, const Parameters& params, ArrayPack& arp);
// The same of a mask that is read already.
void take_mask(richdem::Array2D<float> mask, const Parameters& params, ArrayPack& arp);

// Cell k's cover (across.hpp).
inline double cover_of(const ArrayPack& arp, const std::size_t k) {
  if (!arp.outside_study_area.empty() && arp.outside_study_area[k]) return wtm::OUTSIDE;
  return arp.land_mask.data()[k] != 0 ? wtm::LAND : wtm::SEA;
}

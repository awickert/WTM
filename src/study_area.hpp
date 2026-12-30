// THE MASK AND THE STUDY AREA. The mask's raster says of each cell what covers it: 1 land, 0 ocean, 2 an outlet, and NO
// DATA (the value the file itself declares) a cell outside the study area. A cell outside is none of the model's: no
// groundwater crosses into it (Across::CATCHMENT_BOUNDARY), and surface water that reaches it has left the model.
// AN OUTLET is outside the study area, just beyond the watershed, and its own ground is a fixed water level for the
// groundwater and the surface water of the land beside it (Across::OUTLET, ExitKind::OUTLET), like the sea at another
// level. Where the mask has an outlet, the rest of the outline is closed to surface water as it is to groundwater, and
// water stands against it until it spills towards an outlet or the coast. Both models take outlets (model: sequentially_coupled
// since 2026-12-27, on the fully coupled model's network of the study area); neither takes one with surface_water.routing:
// off, which routes no surface water to them.
#pragma once

#include "ArrayPack.hpp"
#include "across.hpp"
#include "parameters.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// The marks of take_out_cells_without_data.
inline constexpr unsigned char NO_DATA_MARK = 1, OUTLET_MARK = 2;
inline constexpr float         OUTLET_IN_MASK = 2.f;   // the mask's value of an outlet

// Takes the cells without data and the outlets out of a mask: puts 0 in each, and returns the mark of each cell,
// NO_DATA_MARK where it had no data and OUTLET_MARK at an outlet, or nothing where every cell has data and none is an
// outlet. 1 and 0 are land and ocean, and 2 an outlet, also in a file that calls one of them its no-data value.
// Which value is no data is the mask's own to say (richdem::Array2D::is_no_data_value: the declared value, a NaN
// where that is NaN). A mask that declares none has no cell without data.
inline std::vector<unsigned char> take_out_cells_without_data(richdem::Array2D<float>& mask) {
  std::vector<unsigned char> outside;
  for (std::size_t k = 0; k < mask.size(); k++) {
    float&     m      = mask.data()[k];
    const bool outlet = m == OUTLET_IN_MASK;
    if (m == 0.f || m == 1.f || (!outlet && !mask.is_no_data_value(m))) continue;
    if (outside.empty()) outside.assign(mask.size(), 0);
    outside[k] = outlet ? OUTLET_MARK : NO_DATA_MARK;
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
  if (!arp.outside_study_area.empty() && arp.outside_study_area[k])
    return arp.outside_study_area[k] == OUTLET_MARK ? wtm::OUTLET_COVER : wtm::OUTSIDE;
  return arp.land_mask.data()[k] != 0 ? wtm::LAND : wtm::SEA;
}

// Whether cell k of the raster is an outlet. Rank 0; a run on a list of cells holds its outlets in the list's edges
// instead, and this is false everywhere once the list is made.
inline bool is_outlet_cell(const ArrayPack& arp, const std::size_t k) { return wtm::is_outlet(cover_of(arp, k)); }

// Whether the mask has an outlet anywhere, which closes the rest of the outline. Rank 0, on the raster: false once a list
// of cells is made (as is_outlet_cell).
inline bool has_outlet(const ArrayPack& arp) {
  return std::any_of(arp.outside_study_area.begin(), arp.outside_study_area.end(),
                     [](const unsigned char mark) { return mark == OUTLET_MARK; });
}

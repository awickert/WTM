#include "study_area.hpp"

#include <algorithm>
#include <richdem/io/raster.hpp>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

// Under boundaries.land: neumann_toposlope the ground beyond the map's edge goes on rising as it does from the neighbor
// opposite, so that neighbor must have ground.
static void require_ground_behind_the_edge(const ArrayPack& arp, const int nx, const int ny) {
  const auto cover = [&](const int x, const int y) { return cover_of(arp, static_cast<std::size_t>(y) * nx + x); };
  const auto ask   = [&](const int x, const int y, const int behind_x, const int behind_y) {
    if (!wtm::is_land(cover(x, y)) || !wtm::is_outside(cover(behind_x, behind_y)) || wtm::is_outlet(cover(behind_x, behind_y)))
      return;   // an outlet has ground
    throw std::runtime_error(
        "the land cell at column " + std::to_string(x) + ", row " + std::to_string(y) +
        " is at the edge of the raster, and the cell opposite that edge (column " + std::to_string(behind_x) + ", row " +
        std::to_string(behind_y) +
        ") has no data in the mask. Under boundaries.land: neumann_toposlope the ground goes on beyond the edge with the slope "
        "between these two cells, and there is none. Leave a row or column of cells without data between the study area and "
        "the edge of the raster, which makes that edge a catchment boundary, or give the cell opposite its data.");
  };
  if (ny > 1)
    for (int x = 0; x < nx; x++) {
      ask(x, 0, x, 1);
      ask(x, ny - 1, x, ny - 2);
    }
  if (nx > 1)
    for (int y = 0; y < ny; y++) {
      ask(0, y, 1, y);
      ask(nx - 1, y, nx - 2, y);
    }
}

void read_mask(const std::string& path, const Parameters& params, ArrayPack& arp) {
  richdem::Array2D<float> mask = richdem::read_raster<float>(path).grid;
  if (mask.width() != params.ncells_x || mask.height() != params.ncells_y)
    throw std::runtime_error("the mask " + path + " is " + std::to_string(mask.width()) + " x " + std::to_string(mask.height()) +
                             " cells and the topography is " + std::to_string(params.ncells_x) + " x " +
                             std::to_string(params.ncells_y) + ".");
  take_mask(std::move(mask), params, arp);
}

void take_mask(richdem::Array2D<float> mask, const Parameters& params, ArrayPack& arp) {
  arp.outside_study_area = take_out_cells_without_data(mask);
  arp.land_mask          = mask;
  // The no-data value for the messages below, printed as a float is, or the words for a file that declares none.
  const std::string no_data = [&] {
    if (!mask.has_no_data()) return std::string("the file declares none");
    std::ostringstream s;
    s << mask.no_data();
    return s.str();
  }();
  const auto  outside   = std::count(arp.outside_study_area.begin(), arp.outside_study_area.end(), NO_DATA_MARK);
  const auto  outlets    = std::count(arp.outside_study_area.begin(), arp.outside_study_area.end(), OUTLET_MARK);
  long        other      = 0;
  for (std::size_t k = 0; k < arp.land_mask.size(); k++) other += arp.land_mask.data()[k] != 0.f && arp.land_mask.data()[k] != 1.f;
  // Both models take outlets (model: sequentially_coupled since 2026-12-27), and route the surface water to them. Without routing
  // (surface_water.routing: off) no surface water reaches them: what reaches the surface leaves the model where it is,
  // and the outline the outlets close would be open to it.
  if (outlets > 0 && !params.fsm_on)
    throw std::runtime_error(
        "the mask has " + std::to_string(outlets) +
        " outlet cells (2), and surface_water.routing is off: an outlet closes the rest of the outline to the surface "
        "water that the model routes, and with routing off none is routed. Give the outlets 0 (ocean, at sea level) or "
        "the no-data value, or route the surface water (model: sequentially_coupled, routing: continuous or impulse; model: "
        "fully_coupled, no routing key).");
  if (outside > 0 && outlets == 0) {
    std::cout << "p " << outside << " of " << arp.land_mask.size() << " cells have no data in the mask (" << no_data
              << "): they are outside the study area. No groundwater crosses its outline there, and surface water that "
                 "reaches it leaves the model, booked "
              << (params.lake_path ? "as loss over a catchment boundary." : "with the loss to the ocean.") << std::endl;
  }
  if (outlets > 0) {
    std::cout << "p " << outlets << " cells of the mask are outlets (2), and " << outside << " have no data (" << no_data
              << "). Each outlet's ground is a fixed water level for the groundwater and the surface water of the land "
                 "beside it. The rest of the outline is CLOSED to both: no groundwater crosses it, and surface water "
                 "stands against it until it spills towards an outlet. What leaves through an outlet is booked: "
                 "groundwater with the groundwater that leaves to the ocean, surface water "
              << (params.lake_path ? "as loss over a catchment boundary." : "with the loss to the ocean, as all surface water that leaves model: sequentially_coupled.")
              << " In a transient run the outlets keep the levels of the starting topography." << std::endl;
  }
  if (outside + outlets > 0 && params.land_edge == wtm::Across::EDGE_TOPOSLOPE)
    require_ground_behind_the_edge(arp, mask.width(), mask.height());
  if (other > 0)
    std::cout << "p " << other << " cells of the mask are neither 1 (land), 0 (ocean), 2 (an outlet), nor the file's no-data "
              << "value (" << no_data << "): they are taken for land." << std::endl;
}

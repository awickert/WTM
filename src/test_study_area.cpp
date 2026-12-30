// THE MASK'S THREE ANSWERS (study_area.hpp): land, ocean, and no data for a cell outside the study area.
#include "doctest.h"

#include "study_area.hpp"
#include "irf.hpp"                            // ComputeStoredVolume, ModelStoredVolume: the books' stored water
#include "update_effective_storativity.hpp"   // storedVolume and the law's switches

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// '#' land, '.' ocean, 'x' no data.
richdem::Array2D<float> mask_of(const std::vector<std::string>& map, const float no_data) {
  richdem::Array2D<float> m(static_cast<int>(map[0].size()), static_cast<int>(map.size()), 0.f);
  m.set_no_data(no_data);
  for (std::size_t y = 0; y < map.size(); y++)
    for (std::size_t x = 0; x < map[y].size(); x++)
      m(static_cast<int>(x), static_cast<int>(y)) = map[y][x] == '#' ? 1.f : map[y][x] == '.' ? 0.f : no_data;
  return m;
}

const std::vector<std::string> MAP = {
    "xxxxxx",
    "x###..",
    "x#x##.",
    "xx##..",
    "xxxxxx"};

}  // namespace

TEST_CASE("study area: a cell without data is no land, and it is told from the ocean") {
  Parameters p;
  for (const float no_data : {-9999.f, -1.f, 255.f, std::numeric_limits<float>::quiet_NaN()}) {
    CAPTURE(no_data);
    ArrayPack arp;
    take_mask(mask_of(MAP, no_data), p, arp);
    for (std::size_t k = 0; k < arp.land_mask.size(); k++) {
      const char what = MAP[k / 6][k % 6];
      CAPTURE(k);
      CHECK(arp.land_mask.data()[k] == (what == '#' ? 1.f : 0.f));
      CHECK(cover_of(arp, k) == (what == '#' ? wtm::LAND : what == '.' ? wtm::SEA : wtm::OUTSIDE));
    }
  }
}

TEST_CASE("study area: 1 and 0 keep their meaning in a file that calls one of them its no-data value") {
  Parameters p;
  for (const float no_data : {0.f, 1.f}) {
    ArrayPack arp;
    take_mask(mask_of({"##", "#."}, no_data), p, arp);
    CHECK(arp.outside_study_area.empty());
    CHECK((cover_of(arp, 0) == wtm::LAND && cover_of(arp, 3) == wtm::SEA));
  }
}

TEST_CASE("study area: ground that goes on beyond the raster's edge needs ground opposite the edge") {
  const std::vector<std::string> map = {
      "#...",
      "x...",
      "...."};
  Parameters p;
  ArrayPack  arp;
  p.land_edge = wtm::Across::EDGE_TOPOSLOPE;
  CHECK_THROWS_AS(take_mask(mask_of(map, -9999.f), p, arp), std::runtime_error);
  for (const wtm::Across edge : {wtm::Across::COAST, wtm::Across::CATCHMENT_BOUNDARY}) {
    p.land_edge = edge;
    CHECK_NOTHROW(take_mask(mask_of(map, -9999.f), p, arp));
  }
}

// WHICH RUNS TAKE AN OUTLET (2026-12-27). (1) The quantity the code touches: take_mask's refusal of a mask with an outlet.
// (2) The quantity read here: whether take_mask throws. (3) The same object. Both models take one where they route their
// surface water: model: sequentially_coupled is lake_path false with fsm_on 1, the case refused until 2026-12-27, so this case fails
// on fork-master 359c3580 (the refusal was `!params.lake_path`). Neither takes one with surface_water.routing: off
// (fsm_on 0), whatever lake_path says.
TEST_CASE("study area: both models take an outlet where they route surface water, and neither with routing off") {
  const auto mask = [] {
    richdem::Array2D<float> m(4, 3, 0.f);
    m.set_no_data(-9999.f);
    const std::vector<std::string> map = {"x##x", "x##x", "xxox"};
    for (int y = 0; y < 3; y++)
      for (int x = 0; x < 4; x++) {
        const char c = map[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)];
        m(x, y)      = c == '#' ? 1.f : c == 'o' ? OUTLET_IN_MASK : -9999.f;
      }
    return m;
  };
  for (const bool integrated : {false, true}) {
    CAPTURE(integrated);
    Parameters p;
    p.lake_path = integrated;
    p.fsm_on    = 1;
    ArrayPack arp;
    CHECK_NOTHROW(take_mask(mask(), p, arp));
    CHECK(has_outlet(arp));
    p.fsm_on    = 0;
    p.lake_path = false;   // as resolve_defaults leaves it with routing off
    ArrayPack   off;
    std::string why;
    try {
      take_mask(mask(), p, off);
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    CHECK(why.find("surface_water.routing is off") != std::string::npos);
  }
}

// THE BOOKS COUNT THE LAND ALONE (wtm::in_the_books, across.hpp). (1) The quantity the code touches: the stored water the
// run log reports, ComputeStoredVolume and ModelStoredVolume (irf.cpp), column 14. (2) The quantity read here: the same
// two functions. (3) They are the same object. The fixture is a raster as parallel.layout: rectangles holds it: an
// outline of cells without data, a hole without data inside the land, the sea, and an outlet; every cell that is not land
// holds its table at 0, as the model holds it (InitialiseBoth, set_starting_values), and so 0.5 L (1 - porosity) of water
// under the surface taper. The reported water must be the land's alone, summed here from the map's characters rather
// than from the mask. Before 2026-12-26 it was the sum over every place of the raster.
TEST_CASE("study area: the stored water the books report is the land's alone, on a raster with cells outside") {
  struct Law {
    bool   taper = g_surface_taper;
    double eps   = g_storativity_surface_smoothing_width;
    Law() { g_surface_taper = true; g_storativity_surface_smoothing_width = 0.01; }
    ~Law() { g_surface_taper = taper; g_storativity_surface_smoothing_width = eps; }
  } law;
  // '#' land, '.' sea, 'x' no data (the outline, and a hole at row 2, column 2), 'o' an outlet.
  const std::vector<std::string> map = {
      "xxxxxx",
      "x###..",
      "x#x##.",
      "xx##..",
      "xxxoxx"};
  richdem::Array2D<float> mask(6, 5, 0.f);
  mask.set_no_data(-9999.f);
  for (int y = 0; y < 5; y++)
    for (int x = 0; x < 6; x++) {
      const char c = map[y][x];
      mask(x, y)   = c == '#' ? 1.f : c == '.' ? 0.f : c == 'o' ? OUTLET_IN_MASK : -9999.f;
    }
  Parameters p;   // routes its surface water (fsm_on), so it takes an outlet, in either model
  ArrayPack arp;
  take_mask(mask, p, arp);
  arp.frame.columns = 6;
  arp.frame.rows    = 5;
  arp.cell_area     = {1000.0, 1100.0, 1210.0, 1331.0, 1464.1};   // m2, by row
  arp.wtd.resize(30, 0.0);
  arp.porosity.resize(30, 0.25f);
  // The land: deep, inside the taper, at the surface, and standing water, with porosities of their own.
  const double land_wtd[]  = {-3.0, -0.004, 0.0, 0.5, -0.02, -1.25, 0.012, -0.0099};
  const float  land_poro[] = {0.25f, 0.3f, 0.1f, 0.4f, 0.25f, 0.35f, 0.2f, 0.45f};
  double land = 0.0, off_land = 0.0;
  int    n    = 0;
  for (std::size_t k = 0; k < 30; k++) {
    const double area = arp.cell_area[k / 6];
    if (map[k / 6][k % 6] == '#') {
      arp.wtd(k)      = land_wtd[n];
      arp.porosity(k) = land_poro[n];
      n++;
      land += storedVolume(arp.wtd(k), arp.porosity(k)) * area;
    } else {
      off_land += storedVolume(arp.wtd(k), arp.porosity(k)) * area;
    }
  }
  REQUIRE(n == 8);
  // GUARD: the 22 cells off the land hold water by the law, so a sum over every place would differ from the land's.
  CHECK(off_land == doctest::Approx(0.5 * 0.01 * 0.75 * (6 * 1000.0 + 3 * 1100.0 + 3 * 1210.0 + 4 * 1331.0 + 6 * 1464.1)));
  CHECK(off_land > 0.0);
  CHECK(ComputeStoredVolume(arp) == land);
  arp.water_in_transit = 6253.5498657226562;
  CHECK(ModelStoredVolume(p, arp) == land + 6253.5498657226562);
}

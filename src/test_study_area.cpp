// THE MASK'S THREE ANSWERS (study_area.hpp): land, ocean, and no data for a cell outside the study area.
#include "doctest.h"

#include "study_area.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// '#' land, '.' ocean, 'x' no data.
richdem::Array2D<float> mask_of(const std::vector<std::string>& map, const float no_data) {
  richdem::Array2D<float> m(static_cast<int>(map[0].size()), static_cast<int>(map.size()), 0.f);
  m.setNoData(no_data);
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

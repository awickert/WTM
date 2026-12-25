// Unit tests for a cell's head against its four neighbors' (src/neighbor_heads.hpp), which decides whether a step is
// rejected because a cell crossed its neighbors, and which cells are counted as left below them.
//
// WHAT THE RULE RETURNS IS WHAT IS READ HERE: the class of a cell from the heads at a step's two ends.
//   LOW, HIGH   the lowest and highest of the four neighbors, whichever side each stands on; the cell's own head and
//               the diagonal cells play no part.
//   ASKED OF    a land cell inside the grid with land on all four sides, and no other.
//   REFUSED     from above all to below all, at any depth; from between them to below all, beyond evaporation's reach.
//   LEFT ALONE  from between within that reach; from below all or level with the lowest; a cell that did not fall; one
//               that ends within CROSSING_MARGIN of its lowest neighbor.
#include "doctest.h"

#include <limits>
#include <vector>

#include "grid_geometry.hpp"
#include "neighbor_heads.hpp"
#include "raster_faces.hpp"
#include "test_shapes.hpp"

using wtm::crossing;
using wtm::Crossing;

TEST_CASE("neighbor heads: the lowest and the highest of the four, from any side") {
  const int side[4][2] = {{0, 1}, {2, 1}, {1, 0}, {1, 2}};
  for (int lo = 0; lo < 4; lo++)
    for (int hi = 0; hi < 4; hi++) {
      if (lo == hi) continue;
      double h[3][3] = {{-99, 5, 99}, {5, 1000, 5}, {99, 5, -99}};   // corners and the cell itself: never read
      h[side[lo][0]][side[lo][1]] = 2;
      h[side[hi][0]][side[hi][1]] = 9;
      const auto n = wtm::neighbor_heads([&](const int j, const int i) { return h[j][i]; }, 1, 1);
      CHECK(n.low == 2);
      CHECK(n.high == 9);
    }
}

TEST_CASE("neighbor heads: asked of inner land cells with land on all four sides") {
  std::vector<std::vector<int>> m(4, std::vector<int>(5, 1));
  for (int j = 0; j < 4; j++)
    for (int i = 0; i < 5; i++) CHECK(wtm::all_land_around(m, j, i, 4, 5) == (j > 0 && j < 3 && i > 0 && i < 4));
  m[1][2] = 0;   // ocean
  CHECK(!wtm::all_land_around(m, 1, 2, 4, 5));
  CHECK(!wtm::all_land_around(m, 1, 1, 4, 5));
  CHECK(!wtm::all_land_around(m, 1, 3, 4, 5));
  CHECK(!wtm::all_land_around(m, 2, 2, 4, 5));
  CHECK(wtm::all_land_around(m, 2, 1, 4, 5));   // the ocean is at its corner
  // Over faces, of which a cell may have any number. One with none has no neighbor to be compared with.
  struct Face { wtm::Across kind; };
  CHECK(wtm::all_land_around(std::vector<Face>(6, Face{wtm::Across::CELL})));
  CHECK(!wtm::all_land_around(std::vector<Face>{}));
}

// The two forms of the question must have one answer: over a cell's faces (what the layout's loops ask) and by row and
// column. Every cell of every shape, the map's edge among them, whichever kind of edge it is.
TEST_CASE("neighbor heads: the same cells and the same heads over a cell's faces as by row and column") {
  int asked = 0;
  for (const wtm::Across edge : {wtm::Across::EDGE_TOPOSLOPE, wtm::Across::EDGE_SEA_LEVEL})
    for (const test_shapes::Shape& s : test_shapes::all()) {
      CAPTURE(s.name);
      Parameters p;
      ArrayPack  a;
      p.southern_edge   = 41.3;
      p.ns_deg_per_cell = 0.5;
      p.ew_deg_per_cell = 0.7;
      p.ncells_y        = s.rows();
      p.ncells_x        = s.cols();
      cell_size_area(p, a);
      const wtm::RasterFaces raster(p, a, edge);
      std::vector<std::vector<int>> land(s.rows(), std::vector<int>(s.cols()));
      for (int j = 0; j < s.rows(); j++)
        for (int i = 0; i < s.cols(); i++) land[j][i] = s.land(j, i);
      const auto z = [&](const int j, const int i) { return test_shapes::ground(s, j, i); };
      const auto at = [&](const auto& of) {   // the same of a cell's number
        return [&](const std::int64_t c) { return of(static_cast<int>(c / s.cols()), static_cast<int>(c % s.cols())); };
      };
      std::vector<wtm::SuppliedFace> faces;
      for (int j = 0; j < s.rows(); j++)
        for (int i = 0; i < s.cols(); i++) {
          CAPTURE(j);
          CAPTURE(i);
          raster.faces_of(j * s.cols() + i, at([&](const int jj, const int ii) { return land[jj][ii]; }), at(z), faces);
          const bool ask = wtm::all_land_around(land, j, i, s.rows(), s.cols());
          CHECK((s.land(j, i) && wtm::all_land_around(faces)) == ask);
          if (!ask) continue;
          asked++;
          const auto by_row  = wtm::neighbor_heads(z, j, i);
          const auto by_face = wtm::neighbor_heads(at(z), faces);
          CHECK(by_face.low == by_row.low);
          CHECK(by_face.high == by_row.high);
        }
    }
  CHECK(asked > 0);
}

TEST_CASE("neighbor heads: which cells crossed") {
  const wtm::NeighborHeads n{10, 20};
  const double reach = 8, deep = 30, shallow = 3;
  CHECK(crossing(25, n, 5, n, deep, reach) == Crossing::FROM_ABOVE);
  CHECK(crossing(25, n, 5, n, shallow, reach) == Crossing::FROM_ABOVE);
  CHECK(crossing(15, n, 5, n, deep, reach) == Crossing::FROM_BETWEEN);
  CHECK(crossing(15, n, 5, n, shallow, reach) == Crossing::NONE);
  CHECK(crossing(15, n, 5, n, deep, std::numeric_limits<double>::max()) == Crossing::NONE);   // evaporation has no end
  CHECK(crossing(9, n, 5, n, deep, reach) == Crossing::NONE);    // began below them all
  CHECK(crossing(10, n, 5, n, deep, reach) == Crossing::NONE);   // began level with the lowest
  CHECK(crossing(20, n, 5, n, deep, reach) == Crossing::FROM_BETWEEN);   // level with the highest is not above it
  CHECK(crossing(25, n, 10, n, deep, reach) == Crossing::NONE);          // came down to the lowest
  CHECK(crossing(25, n, 10 - 0.5 * wtm::CROSSING_MARGIN, n, deep, reach) == Crossing::NONE);
  CHECK(crossing(25, n, 10 - 2.0 * wtm::CROSSING_MARGIN, n, deep, reach) == Crossing::FROM_ABOVE);
  // the neighbors rose past a cell that stood still, and past one that rose less
  const wtm::NeighborHeads risen{40, 50};
  CHECK(crossing(25, n, 25, risen, deep, reach) == Crossing::NONE);
  CHECK(crossing(25, n, 26, risen, deep, reach) == Crossing::NONE);
  // the neighbors fell too: what counts at the end is where they ended
  const wtm::NeighborHeads fallen{1, 2};
  CHECK(crossing(25, n, 5, fallen, deep, reach) == Crossing::NONE);
}

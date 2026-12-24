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

#include "neighbor_heads.hpp"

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

// Small maps for the unit cases of the faces and the layout (test_raster_faces.cpp, test_layout.cpp): a plain
// rectangle, and land of the shapes that a mistake at a coast or at the map's edge would show in. '#' is land, '.' is
// ocean. Row 0 is the first line. Every number that goes with a map differs from cell to cell, so a wrong neighbor
// changes the answer.
#pragma once

#include <cmath>
#include <string>
#include <vector>

namespace test_shapes {

struct Shape {
  std::string              name;
  std::vector<std::string> map;
  int  rows() const { return static_cast<int>(map.size()); }
  int  cols() const { return static_cast<int>(map[0].size()); }
  bool land(const int j, const int i) const { return map[j][i] == '#'; }
};

// The ground at a cell (m): no two cells alike, and no two neighbors' differences alike.
inline double ground(const Shape& s, const int j, const int i) {
  return 100.0 * std::sin(1.0 + 12.9898 * (j * s.cols() + i)) + 0.37 * j - 0.11 * i;
}

inline const std::vector<Shape>& all() {
  static const std::vector<Shape> shapes = {
      {"plain rectangle, land to every edge",
       {"#######",
        "#######",
        "#######",
        "#######",
        "#######"}},
      {"island one cell wide",
       {"......",
        "..#...",
        "..#...",
        "..###.",
        "....#.",
        "......"}},
      {"a single land cell",
       {".....",
        ".....",
        "..#..",
        "....."}},
      {"a single land cell in the map's corner",
       {"....",
        "....",
        "...#"}},
      {"a one-cell inlet",
       {"........",
        ".######.",
        "....###.",
        ".######.",
        ".######.",
        "........"}},
      {"a one-cell strait",
       {"........",
        ".###.##.",
        ".###.##.",
        ".###.##.",
        ".###.##.",
        "........"}},
      {"land at the map's edges and corners",
       {"##....#",
        "#......",
        "...#...",
        "......#",
        "#..#..#"}},
      {"an enclosed patch of ocean",
       {"########",
        "#......#",
        "#.####.#",
        "#.#..#.#",
        "#.####.#",
        "#......#",
        "########"}},
      // Land across the middle of the map, where 2 ranks and 4 ranks are cut (test_layout.cpp asks that it is).
      {"land cut by the ranks",
       {"........",
        "...##...",
        "..#####.",
        ".######.",
        ".#####..",
        "..###...",
        "...#....",
        "........"}},
      // Land in one corner of the map only: at 2 and at 4 ranks some rank holds none (asked there too).
      {"a rank without land",
       {".##.....",
        "###.....",
        ".#......",
        "........",
        "........",
        "........",
        "........",
        "........"}}};
  return shapes;
}

}  // namespace test_shapes

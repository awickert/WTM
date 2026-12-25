// Small maps for the unit cases of the faces and the layout (test_raster_faces.cpp, test_layout.cpp): a plain
// rectangle, and land of the shapes that a mistake at a coast or at the map's edge would show in. '#' is land, '.' is
// ocean. Row 0 is the first line. Every number that goes with a map differs from cell to cell, so a wrong neighbor
// changes the answer. With them the landscapes of tests/landscapes, each with its own ground.
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace test_shapes {

struct Shape {
  std::string              name;
  std::vector<std::string> map;
  std::vector<double>      z = {};   // the ground, row by row, where the shape has one of its own
  int  rows() const { return static_cast<int>(map.size()); }
  int  cols() const { return static_cast<int>(map[0].size()); }
  bool land(const int j, const int i) const { return map[j][i] == '#'; }
};

// The ground at a cell (m). Where it is made up here: no two cells alike, and no two neighbors' differences alike.
inline double ground(const Shape& s, const int j, const int i) {
  if (!s.z.empty()) return s.z[static_cast<std::size_t>(j * s.cols() + i)];
  return 100.0 * std::sin(1.0 + 12.9898 * (j * s.cols() + i)) + 0.37 * j - 0.11 * i;
}

// tests/landscapes/<name>.asc: six lines of a name and a value (ncols and nrows first, NODATA_value last), then the
// ground, with NODATA outside the mask. landscapes.py there says what each one is.
inline Shape landscape(const std::string& name) {
  std::ifstream in(std::string(WTM_LANDSCAPES) + "/" + name + ".asc");
  std::string   key;
  double        value, outside = 0.0;
  int           rows = 0, cols = 0;
  for (int line = 0; line < 6 && in >> key >> value; line++) {
    if (key == "nrows") rows = static_cast<int>(value);
    if (key == "ncols") cols = static_cast<int>(value);
    if (key == "NODATA_value") outside = value;
  }
  Shape s{"landscape " + name, std::vector<std::string>(rows, std::string(cols, '.'))};
  for (int j = 0; j < rows; j++)
    for (int i = 0; i < cols && in >> value; i++) {
      s.z.push_back(value);
      if (value != outside) s.map[j][i] = '#';
    }
  if (rows == 0 || s.z.size() != static_cast<std::size_t>(rows) * cols)
    throw std::runtime_error("tests/landscapes/" + name + ".asc cannot be read");
  return s;
}

// tests/landscapes/<name>.owner_<regions>.asc: the region of each land cell, cut along the drainage basins (partition.py),
// and -1 outside the mask. Row by row.
inline std::vector<std::int32_t> landscape_owners(const std::string& name, const int regions) {
  const std::string path = std::string(WTM_LANDSCAPES) + "/" + name + ".owner_" + std::to_string(regions) + ".asc";
  std::ifstream     in(path);
  std::string       key;
  double            value, cells = 1.0;
  for (int line = 0; line < 6 && in >> key >> value; line++)
    if (key == "nrows" || key == "ncols") cells *= value;
  std::vector<std::int32_t> owner;
  for (int r; in >> r;) owner.push_back(r);
  if (owner.empty() || static_cast<double>(owner.size()) != cells) throw std::runtime_error(path + " cannot be read");
  return owner;
}

inline std::vector<Shape> with_landscapes(std::vector<Shape> shapes) {
  for (const char* name : {"round", "valley", "crescent", "one_cell", "coast", "merging", "nested", "chain", "no_lake", "minneopa8",
                           "minneopa16", "corsica4", "sines_low", "sines_mid", "sines_high"})
    shapes.push_back(landscape(name));
  return shapes;
}

inline const std::vector<Shape>& all() {
  static const std::vector<Shape> shapes = with_landscapes({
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
        "........"}}});
  return shapes;
}

}  // namespace test_shapes

// THE FACES AND AREAS OF A RASTER'S CELLS: the full raster as a supply of cells (cell_supply.hpp). Its cells are all of
// the map's, land or not, numbered row by row: j * columns + i.
//
// The lengths and areas are those of cell_size_area (grid_geometry.cpp), entry for entry; nothing is worked out again
// here. No PETSc and no MPI in this file: src/test_raster_faces.cpp holds it.
#pragma once

#include "ArrayPack.hpp"
#include "across.hpp"
#include "cell_supply.hpp"
#include "parameters.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wtm {

// THE FOUR WAYS OUT OF A RECTANGULAR CELL, in the order its faces have: E, W, y+1, y-1. The opposite of WAYS[k] is
// WAYS[k ^ 1].
struct Way {
  int dy, dx;
};
inline constexpr std::array<Way, 4> WAYS = {{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}};

// What the cells of a row have in common: the area (m2), and G through each of the four ways.
class RowGeometry {
 public:
  RowGeometry() = default;
  // After cell_size_area. The area is arp.cell_area, the one the books and FillSpillMerge use too.
  explicit RowGeometry(const ArrayPack& arp)
      : area_(arp.cell_area), ew_(arp.geom_ew), jp1_(arp.geom_jp1), jm1_(arp.geom_jm1) {}

  int    rows() const { return static_cast<int>(area_.size()); }
  double area(const std::int64_t y) const { return area_[static_cast<std::size_t>(y)]; }
  double G(const std::int64_t y, const std::size_t way) const {
    return (way < 2 ? ew_ : way == 2 ? jp1_ : jm1_)[static_cast<std::size_t>(y)];
  }

 private:
  std::vector<double> area_, ew_, jp1_, jm1_;
};

// A raster's cells and which lie beside which.
inline std::string at_row_and_column(const std::int64_t y, const std::int64_t x) {
  return "row " + std::to_string(y) + ", column " + std::to_string(x);
}
// The cell a way out of cell (j, i) leads to, or -1 off the map.
inline std::int64_t raster_neighbor(const int rows, const int cols, const std::int64_t j, const std::int64_t i, const Way way) {
  const std::int64_t to_j = j + way.dy, to_i = i + way.dx;
  return to_j < 0 || to_j >= rows || to_i < 0 || to_i >= cols ? -1 : to_j * cols + to_i;
}
class RasterGrid : public CellNeighbors {
 public:
  RasterGrid(const int rows, const int cols) : rows_(rows), cols_(cols) {}
  std::int64_t cells() const override { return static_cast<std::int64_t>(rows_) * cols_; }
  void neighbors(const std::int64_t cell, std::vector<std::int64_t>& to) const override {
    for (const Way way : WAYS)
      if (const std::int64_t other = raster_neighbor(rows_, cols_, cell / cols_, cell % cols_, way); other >= 0) to.push_back(other);
  }
  std::string name(const std::int64_t cell) const override { return at_row_and_column(cell / cols_, cell % cols_); }

 private:
  int rows_, cols_;
};

class RasterFaces : public CellSupply {
 public:
  // After cell_size_area. `edge`: what boundaries.land puts beyond the map's edge.
  RasterFaces(const Parameters& params, const ArrayPack& arp, const Across edge)
      : rows_(params.ncells_y), cols_(params.ncells_x), edge_(edge), grid_(rows_, cols_), by_row_(arp) {
    if (edge != Across::EDGE_TOPOSLOPE && edge != Across::EDGE_SEA_LEVEL)
      throw std::invalid_argument("RasterFaces: the map's edge must be EDGE_TOPOSLOPE or EDGE_SEA_LEVEL");
    // The rise is taken from the neighbor opposite the edge. On a map one cell wide that neighbor is off the map too.
    if (edge == Across::EDGE_TOPOSLOPE && (rows_ < 2 || cols_ < 2))
      throw std::invalid_argument(
          "RasterFaces: boundaries.land: neumann_toposlope needs a map at least two cells wide and two high");
  }

  std::int64_t cells() const override { return grid_.cells(); }
  void         neighbors(const std::int64_t cell, std::vector<std::int64_t>& to) const override { grid_.neighbors(cell, to); }
  std::string  name(const std::int64_t cell) const override { return grid_.name(cell); }
  double       area(const std::int64_t cell) const override { return by_row_.area(cell / cols_); }

 private:
  // Four at every cell, in the order of WAYS.
  void faces(const std::int64_t cell, std::vector<SuppliedFace>& out) const override {
    const std::int64_t j = cell / cols_, i = cell % cols_;
    for (std::size_t k = 0; k < WAYS.size(); k++) {
      SuppliedFace f{.other = raster_neighbor(rows_, cols_, j, i, WAYS[k]), .G = by_row_.G(j, k)};
      if (f.other < 0) {
        f.kind = edge_;
        if (edge_ == Across::EDGE_TOPOSLOPE) f.rise_from = raster_neighbor(rows_, cols_, j, i, WAYS[k ^ 1]);
      }
      out.push_back(f);
    }
  }

  int         rows_, cols_;
  Across      edge_;
  RasterGrid  grid_;
  RowGeometry by_row_;
};

}  // namespace wtm

// THE FACES AND AREAS OF A RASTER'S CELLS: what the layout (layout.hpp) is given of the grid. For a cell it says which
// cell lies across each face, the face's geometry, what kind of thing is there (across.hpp), and at the map's edge how
// far the ground rises to the cell; and it gives the cell's area. A mesh of another shape would supply the same.
//
// The lengths and areas are those of cell_size_area (grid_geometry.cpp), entry for entry; nothing is worked out again
// here. No PETSc and no MPI in this file: src/test_raster_faces.cpp holds it.
#pragma once

#include "ArrayPack.hpp"
#include "across.hpp"
#include "parameters.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace wtm {

// One face of a raster cell. (j, i): the cell across it, which is off the map where `kind` is one of the EDGE kinds.
// G: the wall's length over the distance between the two centers. rise: at an EDGE_TOPOSLOPE face, how far the ground
// rises to the cell from its opposite neighbor (m), which is the rise that goes on past the map's edge; 0 elsewhere.
struct RasterFace {
  int    j, i;
  Across kind;
  double G;
  double rise;
};

class RasterFaces {
 public:
  // After cell_size_area. `edge`: what boundaries.land puts beyond the map's edge.
  RasterFaces(const Parameters& params, const ArrayPack& arp, const Across edge)
      : rows_(params.ncells_y),
        cols_(params.ncells_x),
        edge_(edge),
        cellsize_ns_squared_(params.cellsize_n_s_metres * params.cellsize_n_s_metres),
        area_(arp.cell_area),
        ew_(arp.geom_ew),
        jp1_(arp.geom_jp1),
        jm1_(arp.geom_jm1) {
    if (edge != Across::EDGE_TOPOSLOPE && edge != Across::EDGE_SEA_LEVEL)
      throw std::invalid_argument("RasterFaces: the map's edge must be EDGE_TOPOSLOPE or EDGE_SEA_LEVEL");
    // The rise is taken from the neighbor opposite the edge. On a map one cell wide that neighbor is off the map too.
    if (edge == Across::EDGE_TOPOSLOPE && (rows_ < 2 || cols_ < 2))
      throw std::invalid_argument(
          "RasterFaces: boundaries.land: neumann_toposlope needs a map at least two cells wide and two high");
  }

  int rows() const { return rows_; }
  int cols() const { return cols_; }

  // The faces of (j, i), always E, W, j+1, j-1: a sum over them is taken in this order, and the order is part of the
  // answer's last bits. mask(j, i) is 0 outside the mask and ground(j, i) is the topography (m). Both are asked one
  // cell away from (j, i), on the map only.
  template <class Mask, class Ground>
  std::array<RasterFace, 4> faces(const int j, const int i, const Mask& mask, const Ground& ground) const {
    const auto face = [&](const int to_j, const int to_i, const double G) {
      const bool off_map = to_j < 0 || to_j >= rows_ || to_i < 0 || to_i >= cols_;
      if (off_map && edge_ == Across::EDGE_TOPOSLOPE)
        return RasterFace{to_j, to_i, edge_, G, ground(j, i) - ground(2 * j - to_j, 2 * i - to_i)};
      if (off_map) return RasterFace{to_j, to_i, edge_, G, 0.0};
      return RasterFace{to_j, to_i, mask(to_j, to_i) == 0 ? Across::OCEAN : Across::CELL, G, 0.0};
    };
    return {face(j, i + 1, ew_[row(j)]), face(j, i - 1, ew_[row(j)]), face(j + 1, i, jp1_[row(j)]),
            face(j - 1, i, jm1_[row(j)])};
  }

  // A cell's area (m2), in the two forms the model computes it in. They are one quantity, but a product and a quotient
  // round differently, so each site keeps its own form as long as its answer must not move by a bit.
  double area(const int j) const { return area_[row(j)]; }                                 // the books: arp.cell_area
  double area_in_solve(const int j) const { return cellsize_ns_squared_ / ew_[row(j)]; }   // the solver's operators

 private:
  static std::size_t row(const int j) { return static_cast<std::size_t>(j); }

  int                 rows_, cols_;
  Across              edge_;
  double              cellsize_ns_squared_;
  std::vector<double> area_, ew_, jp1_, jm1_;   // by row
};

}  // namespace wtm

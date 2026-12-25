// WHAT THE LAYOUT IS GIVEN OF THE GRID (layout.hpp): the model's cells as a list, 0 .. cells() - 1, and for each cell the
// cells beside it, its faces and its area. How many faces a cell has is the supply's to say. Two make one:
//   RasterFaces (raster_faces.hpp)   a full raster, its cells numbered row by row;
//   CellList    (cell_list.hpp)      the cells of a study area and no others, each with its column and row.
// The layout, the face table, the loops and the matrices ask this and nothing else, so none of them knows of rows.
//
// THE SAME ON EVERY RANK: a rank asks it for its own cells, which any cell may be. No PETSc and no MPI in this file.
#pragma once

#include "across.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace wtm {

// One face of a cell. `other`: the cell across it, or -1 where there is no such cell; `kind` then says what is there
// instead, and where there is one, whether it is land (faces_of, below). G: the wall's length over the distance between
// the two centers. rise: at an EDGE_TOPOSLOPE face, how far the ground rises to the cell from the cell `rise_from` (m),
// which is the rise that goes on past the edge; 0 elsewhere. level: at an OUTLET face, the fixed head there, the outlet's
// own ground (m); 0 elsewhere.
struct SuppliedFace {
  std::int64_t other     = -1;
  Across       kind      = Across::CELL;
  double       G         = 0.0;
  std::int64_t rise_from = -1;   // the opposite neighbor. It must be one of the cell's neighbors(): a rank holds those alone
  double       rise      = 0.0;
  double       level     = 0.0;
};

// Which cells lie beside which. It is all that the numbering of the cells among the ranks needs (region_cells.hpp).
class CellNeighbors {
 public:
  virtual ~CellNeighbors() = default;
  virtual std::int64_t cells() const = 0;
  // Adds to `to` the cells across the cell's faces, where there are cells. If a is b's neighbor, b is a's.
  virtual void neighbors(std::int64_t cell, std::vector<std::int64_t>& to) const = 0;
  // Where a cell is, in words that a user can look up in the inputs.
  virtual std::string name(std::int64_t cell) const = 0;
};

class CellSupply : public CellNeighbors {
 public:
  // The cell's area (m2).
  virtual double area(std::int64_t cell) const = 0;

  // `out`: the cell's faces, always in the same order: a sum over them is taken in it, and the order is part of the
  // answer's last bits. cover(c) is LAND, SEA, OUTSIDE or OUTLET_COVER (across.hpp) and ground(c) is the topography (m); both are asked
  // of the cell and its neighbors alone. THE ONE PLACE THAT SAYS WHAT KIND A FACE IS.
  //
  // A cell outside the study area is no cell of the model's, so the face towards one is a catchment boundary with no cell
  // across, from whichever side it is asked: a matrix that keeps a row for it (over the DMDA) stays symmetric. An outlet
  // is outside too, but the face of a land cell towards one is an OUTLET at the outlet's ground, with no cell across. The
  // outlet's own faces are catchment boundaries, as an outside cell's are, and so is the ocean's face towards it.
  template <class Cover, class Ground>
  void faces_of(const std::int64_t cell, const Cover& cover, const Ground& ground, std::vector<SuppliedFace>& out) const {
    out.clear();
    faces(cell, out);
    const bool outside = is_outside(cover(cell));
    const bool land    = is_land(cover(cell));
    for (SuppliedFace& f : out) {
      if (land && f.other >= 0 && is_outlet(cover(f.other)))
        f = {.kind = Across::OUTLET, .G = f.G, .level = ground(f.other)};
      else if (outside || (f.other >= 0 && is_outside(cover(f.other)))) f = {.kind = Across::CATCHMENT_BOUNDARY, .G = f.G};
      else if (f.other >= 0) f.kind = is_land(cover(f.other)) ? Across::CELL : Across::OCEAN;
      else if (f.kind == Across::EDGE_TOPOSLOPE) f.rise = ground(cell) - ground(f.rise_from);
    }
  }

 private:
  // Adds the cell's faces to `out`: `other` and G, and where there is no cell across, the kind and what the kind needs.
  virtual void faces(std::int64_t cell, std::vector<SuppliedFace>& out) const = 0;
};

}  // namespace wtm

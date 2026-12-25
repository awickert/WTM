#ifndef WTM_PASS_ROWS_HPP
#define WTM_PASS_ROWS_HPP

// THE STRETCH OF EACH ROW THAT THE RESIDUAL'S PASS OVER A RANK'S CELLS COMPUTES (2026-12-24;
// benchmark/minneopa/results.txt, section 50).
//
// A rank holds a rectangle of the grid, and where the land is a watershed inside a rectangle of cells outside
// the mask, much of a rank's rectangle is such cells. The pass over the cells in the residual
// (transient_groundwater.cpp, FormFunctionLocal) went over all of them: 1/T at every cell of the rectangle with
// its border of ghost cells, and then the mask asked at every cell. A cell outside the mask cost about a
// fourteenth of a land cell (section 47), which is why the grid could not be cut among the ranks by land
// cells alone.
//
// WHAT A CELL OUTSIDE THE MASK NEEDS. Its own residual is its own head (f = x: the row that holds it at the
// head it has), which is a copy and needs nothing computed. Its 1/T is read by nobody but a land cell beside
// it, for the face they share. So for each row of the rank's rectangle this holds the columns of its first and
// last land cell, and the pass computes that stretch only:
//   computed(j)        row j of the rank's own cells: from its first land cell to its last. Cells outside the
//                      mask BETWEEN land cells of a row are inside the stretch, and are visited as before.
//                      Outside the stretch the caller copies x to f.
//   transmissivity(j)  row j of the rectangle with its ghost cells: every cell whose 1/T a computed cell
//                      reads, which is a cell of a stretch or a cell beside one (left, right, above, below).
// The mask does not change in a run: the rows are built once, where the mask is filled (WTM.cpp), and
// every_cell() is the same type holding every row whole, which is the pass as it was.
//
// ONE DEFINITION: both loops of the pass ask this type which cells to visit, and nothing else works a
// stretch out of the mask. No PETSc and no MPI in this file.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

// Columns first .. end - 1 of a row; none when end <= first.
struct Stretch {
  int  first = 0, end = 0;
  bool none() const { return end <= first; }
  int  cells() const { return none() ? 0 : end - first; }
};

// A rectangle of cells: columns xs .. xs + xm - 1 of rows ys .. ys + ym - 1.
struct CellBox {
  int xs = 0, ys = 0, xm = 0, ym = 0;
};

class PassRows {
 public:
  PassRows() = default;

  // `own` is the rank's own cells, `ghosted` the same with its border of ghost cells (which is absent on a
  // side at the edge of the grid). land(j, i) says whether own cell (j, i) is inside the mask.
  template <class Land>
  PassRows(const CellBox& own, const CellBox& ghosted, Land&& land) : own_(own), ghosted_(ghosted) {
    computed_.assign(static_cast<std::size_t>(own.ym), Stretch{own.xs, own.xs});
    for (int j = own.ys; j < own.ys + own.ym; j++) {
      Stretch& s = computed_[static_cast<std::size_t>(j - own.ys)];
      for (int i = own.xs; i < own.xs + own.xm; i++)
        if (land(j, i)) {
          if (s.none()) s.first = i;
          s.end = i + 1;
        }
    }
    // What the computed cells read: their own stretch one cell wider, and the stretches of the rows above
    // and below, kept inside the ghosted rectangle.
    read_.assign(static_cast<std::size_t>(ghosted.ym), Stretch{ghosted.xs, ghosted.xs});
    for (int j = ghosted.ys; j < ghosted.ys + ghosted.ym; j++) {
      Stretch& r = read_[static_cast<std::size_t>(j - ghosted.ys)];
      const auto take = [&](const int row, const int wider) {
        if (row < own.ys || row >= own.ys + own.ym) return;
        const Stretch& s = computed_[static_cast<std::size_t>(row - own.ys)];
        if (s.none()) return;
        const int first = std::max(s.first - wider, ghosted.xs), end = std::min(s.end + wider, ghosted.xs + ghosted.xm);
        if (r.none()) r = Stretch{first, end};
        else r = Stretch{std::min(r.first, first), std::max(r.end, end)};
      };
      take(j, 1);
      take(j - 1, 0);
      take(j + 1, 0);
    }
  }

  // Every row whole, and 1/T at every cell of the ghosted rectangle: the pass as it was before the stretches.
  static PassRows every_cell(const CellBox& own, const CellBox& ghosted) {
    PassRows all;
    all.own_ = own;
    all.ghosted_ = ghosted;
    all.computed_.assign(static_cast<std::size_t>(own.ym), Stretch{own.xs, own.xs + own.xm});
    all.read_.assign(static_cast<std::size_t>(ghosted.ym), Stretch{ghosted.xs, ghosted.xs + ghosted.xm});
    return all;
  }

  // Row j of the rank's own cells: the cells the pass computes.
  const Stretch& computed(const int j) const { return computed_[static_cast<std::size_t>(j - own_.ys)]; }
  // Row j of the ghosted rectangle: the cells whose 1/T the computed cells read.
  const Stretch& transmissivity(const int j) const { return read_[static_cast<std::size_t>(j - ghosted_.ys)]; }

  const CellBox& own() const { return own_; }
  const CellBox& ghosted() const { return ghosted_; }
  long computed_cells() const {
    long n = 0;
    for (const Stretch& s : computed_) n += s.cells();
    return n;
  }
  long transmissivity_cells() const {
    long n = 0;
    for (const Stretch& s : read_) n += s.cells();
    return n;
  }

 private:
  CellBox              own_, ghosted_;
  std::vector<Stretch> computed_, read_;
};

}  // namespace wtm

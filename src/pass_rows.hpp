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
// stretch out of the mask. No PETSc and no MPI in this file: src/test_pass_rows.cpp holds it.
//
// PassCheck, below, is the identity that holds the pass over the stretches against the pass over every cell,
// entry by entry and bit by bit (output.trace.pass_check).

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

// THE PASS OVER THE STRETCHES HELD AGAINST THE PASS OVER EVERY CELL (output.trace.pass_check). An identity at
// the place the stretches act: in every evaluation of the residual, on every rank, the pass is made over the
// stretches, what it wrote is kept, the arrays are put back as they were, the pass is made again over every
// cell (PassRows::every_cell, the loops as they were), and every entry of every array the pass writes is
// compared with what was kept, bit for bit. A difference is counted, by array, and the run says the count in
// its ordinary output and ends as failed. The run goes on with what the pass over every cell wrote.
//
// How an array is held depends on what the pass owes it:
//   whole     every entry must be written by the pass (the residual f). Filled with NaN before the pass over
//             the stretches, so an entry it leaves out cannot agree by having been right the last time.
//   where     as `whole`, but only the entries marked are owed and compared: 1/T, which the pass over the
//             stretches computes where a land cell reads it and nowhere else. The marks are made here from
//             the mask itself (read_by_land), not from the stretches under test.
//   in_place  the pass writes some entries and leaves the others as they are (what a land cell alone is
//             given: exfiltration, evaporation along the path, the lake fields, the scale). Put back to what
//             it held before the first pass, so both passes start from the same array.
// output.trace.layout_check holds the same pass, by the same type, against the pass as it was before the layout.
class PassCheck {
 public:
  bool on = false;
  long evaluations = 0;                  // evaluations of the residual held against each other (this rank)
  long compared = 0, differences = 0;    // entries, summed over the evaluations
  std::vector<std::string> names;        // the arrays, in the order first met, and each one's differences
  std::vector<long>        differences_by_array;
  std::string              first;        // the first difference met: its array, row and column, and the evaluation

  // The cells whose 1/T a land cell of `own` reads: itself and its four neighbors, inside `ghosted`. One
  // char a cell of `ghosted`, row by row.
  template <class Land>
  static std::vector<char> read_by_land(const CellBox& own, const CellBox& ghosted, Land&& land) {
    std::vector<char> read(static_cast<std::size_t>(ghosted.xm) * static_cast<std::size_t>(ghosted.ym), 0);
    const auto mark = [&](const int j, const int i) {
      if (j < ghosted.ys || j >= ghosted.ys + ghosted.ym || i < ghosted.xs || i >= ghosted.xs + ghosted.xm) return;
      read[static_cast<std::size_t>(j - ghosted.ys) * static_cast<std::size_t>(ghosted.xm) + static_cast<std::size_t>(i - ghosted.xs)] = 1;
    };
    for (int j = own.ys; j < own.ys + own.ym; j++)
      for (int i = own.xs; i < own.xs + own.xm; i++)
        if (land(j, i)) { mark(j, i); mark(j, i - 1); mark(j, i + 1); mark(j - 1, i); mark(j + 1, i); }
    return read;
  }

  void begin() { held_.clear(); }
  void whole(const char* name, double** a, const CellBox& box) { hold(name, a, box, nullptr, true); }
  void where(const char* name, double** a, const CellBox& box, const std::vector<char>* marks) { hold(name, a, box, marks, true); }
  void in_place(const char* name, double** a, const CellBox& box) { hold(name, a, box, nullptr, false); }

  // After the pass over the stretches: keep what it wrote, and put back what was there before it.
  void taken() {
    for (Held& h : held_) {
      copy_out(h, h.taken);
      if (!h.poisoned) copy_in(h, h.before);
    }
  }

  // After the pass over every cell: every owed entry against what was kept.
  void compare() {
    evaluations++;
    for (const Held& h : held_) {
      std::size_t q = 0;
      long        differ = 0;
      for (int j = h.box.ys; j < h.box.ys + h.box.ym; j++)
        for (int i = h.box.xs; i < h.box.xs + h.box.xm; i++, q++) {
          if (h.marks && !(*h.marks)[q]) continue;
          compared++;
          if (std::memcmp(&h.a[j][i], &h.taken[q], sizeof(double)) == 0) continue;
          differ++;
          if (first.empty())
            first = std::string(h.name) + " at row " + std::to_string(j) + ", column " + std::to_string(i) + ", evaluation " + std::to_string(evaluations);
        }
      differences += differ;
      std::size_t k = 0;
      while (k < names.size() && names[k] != h.name) k++;
      if (k == names.size()) { names.emplace_back(h.name); differences_by_array.push_back(0); }
      differences_by_array[k] += differ;
    }
    held_.clear();
  }

 private:
  struct Held {
    const char*              name = "";
    double**                 a = nullptr;
    CellBox                  box;
    const std::vector<char>* marks = nullptr;
    bool                     poisoned = false;
    std::vector<double>      before, taken;
  };
  std::vector<Held> held_;

  static void copy_out(const Held& h, std::vector<double>& to) {
    to.resize(static_cast<std::size_t>(h.box.xm) * static_cast<std::size_t>(h.box.ym));
    std::size_t q = 0;
    for (int j = h.box.ys; j < h.box.ys + h.box.ym; j++)
      for (int i = h.box.xs; i < h.box.xs + h.box.xm; i++) to[q++] = h.a[j][i];
  }
  static void copy_in(const Held& h, const std::vector<double>& from) {
    std::size_t q = 0;
    for (int j = h.box.ys; j < h.box.ys + h.box.ym; j++)
      for (int i = h.box.xs; i < h.box.xs + h.box.xm; i++) h.a[j][i] = from[q++];
  }
  void hold(const char* name, double** a, const CellBox& box, const std::vector<char>* marks, const bool poison) {
    Held h;
    h.name = name; h.a = a; h.box = box; h.marks = marks; h.poisoned = poison;
    if (poison) {
      for (int j = box.ys; j < box.ys + box.ym; j++)
        for (int i = box.xs; i < box.xs + box.xm; i++) a[j][i] = std::numeric_limits<double>::quiet_NaN();
    } else {
      copy_out(h, h.before);
    }
    held_.push_back(std::move(h));
  }
};

}  // namespace wtm

#endif  // WTM_PASS_ROWS_HPP

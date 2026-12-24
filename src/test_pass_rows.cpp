// Unit tests for the row stretches of the residual's pass over the cells (src/pass_rows.hpp): of each row of a
// rank's rectangle, the stretch from its first land cell to its last, which is all the pass computes.
//
// WHAT THE STRETCHES TOUCH IS WHAT IS READ HERE: the stretches PassRows returns, and the arrays a pass over
// them writes, held entry by entry and bit by bit against the same pass over every cell (wtm::PassCheck, the
// identity the model itself runs under output.trace.pass_check). The pass here is a small one of the model's
// form: 1/T at the cells the rows name, then each land cell from its own 1/T and head and its four neighbors',
// a cell outside the mask given its own head.
//
// THE FIXTURE (12 columns by 9 rows) has, in one mask: land that starts and ends at different columns in
// different rows; rows with no land; a row that is all land; cells outside the mask BETWEEN land cells of a
// row; land at all four edges of the grid; and, cut among ranks, rectangles that hold no land at all.
//   STRETCH    each row's stretch runs from its first land cell to its last, to the cell: both ends are land,
//              no land lies outside it, a row without land has none.
//   BETWEEN    the cells outside the mask between land cells of a row are inside the stretch (they are still
//              visited), and the pass gives them their own head.
//   READ       1/T is computed at every cell a land cell reads, itself and its four neighbors, ghost cells
//              among them, and each row's stretch of it is no wider than those cells reach (the marks are made
//              from the mask by PassCheck::read_by_land, not from the stretches).
//   SAME       over the whole grid and over every rectangle of several cuts among ranks, the pass over the
//              stretches writes what the pass over every cell writes: PassCheck counts no difference, and a
//              guard assertion says the rectangles it ran on include some with no land and some that are
//              mostly cells outside the mask.
//   NO LAND    a rectangle with no land computes nothing, and its residual is its heads.
//   SEES       PassCheck counts a pass that stops one cell short of a stretch, at either end, in the residual
//              and in 1/T; and a pass that leaves out what it writes at land cells only.
// SHOWN TO BITE (2026-12-24, Agate, benchmark/minneopa/results.txt section 50): with a stretch of several cells
// ended one cell short in PassRows, STRETCH, BETWEEN, READ, SAME and SEES fail (5 of the 6 cases, 199
// assertions); with 1/T not computed beside the ends of a stretch, READ and SAME fail (179 assertions).
//
// Pure arithmetic (no PETSc, no MPI); compiled into test_dmda.x and run by tests/run_unit_tests.sh. doctest's
// main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "pass_rows.hpp"

#include <cmath>
#include <cstddef>
#include <algorithm>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {

const int NX = 12, NY = 9;
// '#' land, '.' outside the mask. Row 0 is the first row.
const char* const FIXTURE[NY] = {
    "............",   // no land
    "...#####....",   // land in the middle
    ".###..####..",   // two cells outside the mask between land cells
    "############",   // all land, both edges of the grid
    "#...........",   // one land cell, at the left edge
    "............",   // no land
    "..........##",   // land at the right edge
    ".....#......",   // one land cell
    "###.....#.##",   // the last row of the grid; cells outside the mask between land cells twice
};
bool fixture_land(const int j, const int i) { return FIXTURE[j][i] == '#'; }

// An array held by [j][i] over a box of cells, as the model's arrays are.
struct Field {
  wtm::CellBox         box;
  std::vector<double>  values;
  std::vector<double*> row;
  Field(const wtm::CellBox& b, const double fill) : box(b), values(static_cast<std::size_t>(b.xm) * b.ym, fill) {
    for (int j = 0; j < b.ym; j++) row.push_back(values.data() + static_cast<std::ptrdiff_t>(j) * b.xm - b.xs);
  }
  double** at() { return row.data() - box.ys; }
};

// The ghosted rectangle of `own`: one cell wider on every side that is not an edge of the grid.
wtm::CellBox with_ghosts(const wtm::CellBox& own) {
  const int x0 = std::max(own.xs - 1, 0), y0 = std::max(own.ys - 1, 0);
  const int x1 = std::min(own.xs + own.xm + 1, NX), y1 = std::min(own.ys + own.ym + 1, NY);
  return {x0, y0, x1 - x0, y1 - y0};
}

double head_at(const int j, const int i) { return 3.0 + std::sin(1.7 * i + 0.3 * j) + 0.01 * i * j; }

// A pass of the model's form over the cells `rows` names. `stretch` and `read` stand between the rows and the
// loops so that SEES can hand in stretches that are wrong; the model's loops ask the rows directly.
using RowOf = std::function<wtm::Stretch(int)>;
void pass(const wtm::CellBox& own, const wtm::CellBox& ghosted, const RowOf& stretch, const RowOf& read, double** x,
          double** T, double** f, double** at_land, const bool write_at_land = true) {
  for (int j = ghosted.ys; j < ghosted.ys + ghosted.ym; j++) {
    const wtm::Stretch along = read(j);
    for (int i = along.first; i < along.end; i++) T[j][i] = 1.0 / (1.0 + x[j][i] * x[j][i]);
  }
  for (int j = own.ys; j < own.ys + own.ym; j++) {
    const auto         outside_the_mask = [&](const int ii) { f[j][ii] = x[j][ii]; };
    const wtm::Stretch along = stretch(j);
    for (int i = own.xs; i < along.first; i++) outside_the_mask(i);
    for (int i = along.end; i < own.xs + own.xm; i++) outside_the_mask(i);
    for (int i = along.first; i < along.end; i++) {
      if (!fixture_land(j, i)) { outside_the_mask(i); continue; }
      double out = 0.0;
      const auto face = [&](const int nj, const int ni) {
        if (nj < 0 || nj >= NY || ni < 0 || ni >= NX) return;   // off the grid: no flow
        out += (2.0 / (T[j][i] + T[nj][ni])) * (x[j][i] - x[nj][ni]);
      };
      face(j, i + 1); face(j, i - 1); face(j + 1, i); face(j - 1, i);
      f[j][i] = x[j][i] + 0.25 * out;
      if (write_at_land) at_land[j][i] = out;
    }
  }
}

// The pass over `stretch` and `read`, then over every cell, held against each other. Returns the differences.
long differences(const wtm::CellBox& own, const RowOf& stretch, const RowOf& read, const bool write_at_land = true,
                 std::vector<double>* residual = nullptr) {
  const wtm::CellBox ghosted = with_ghosts(own);
  Field x(ghosted, 0.0), T(ghosted, -7.0), f(own, -7.0), at_land(own, 0.125);
  for (int j = ghosted.ys; j < ghosted.ys + ghosted.ym; j++)
    for (int i = ghosted.xs; i < ghosted.xs + ghosted.xm; i++) x.at()[j][i] = head_at(j, i);
  const wtm::PassRows     every = wtm::PassRows::every_cell(own, ghosted);
  const std::vector<char> marks = wtm::PassCheck::read_by_land(own, ghosted, fixture_land);
  wtm::PassCheck          check;
  check.begin();
  check.whole("f", f.at(), own);
  check.where("1/T", T.at(), ghosted, &marks);
  check.in_place("at_land", at_land.at(), own);
  pass(own, ghosted, stretch, read, x.at(), T.at(), f.at(), at_land.at(), write_at_land);
  check.taken();
  pass(own, ghosted, [&](const int j) { return every.computed(j); }, [&](const int j) { return every.transmissivity(j); },
       x.at(), T.at(), f.at(), at_land.at());
  check.compare();
  CHECK(check.evaluations == 1);
  CHECK(check.compared > 0);
  if (residual) *residual = f.values;
  return check.differences;
}

// The rectangles of a cut of the fixture into columns of widths lx and rows of heights ly.
std::vector<wtm::CellBox> rectangles(const std::vector<int>& lx, const std::vector<int>& ly) {
  std::vector<wtm::CellBox> out;
  int ys = 0;
  for (const int h : ly) {
    int xs = 0;
    for (const int w : lx) { out.push_back({xs, ys, w, h}); xs += w; }
    ys += h;
  }
  return out;
}
const std::vector<std::pair<std::vector<int>, std::vector<int>>> CUTS = {
    {{12}, {9}}, {{6, 6}, {5, 4}}, {{4, 4, 4}, {3, 3, 3}}, {{3, 3, 3, 3}, {9}}, {{12}, {1, 1, 1, 1, 1, 1, 1, 1, 1}},
    {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {9}}, {{5, 7}, {1, 4, 1, 3}}, {{2, 3, 7}, {2, 7}}};

long land_in(const wtm::CellBox& b) {
  long n = 0;
  for (int j = b.ys; j < b.ys + b.ym; j++)
    for (int i = b.xs; i < b.xs + b.xm; i++) n += fixture_land(j, i) ? 1 : 0;
  return n;
}

}  // namespace

TEST_CASE("pass rows: a row's stretch runs from its first land cell to its last") {
  const wtm::CellBox  grid{0, 0, NX, NY};
  const wtm::PassRows rows(grid, with_ghosts(grid), fixture_land);
  const int first[NY] = {0, 3, 1, 0, 0, 0, 10, 5, 0}, end[NY] = {0, 8, 10, 12, 1, 0, 12, 6, 12};
  for (int j = 0; j < NY; j++) {
    CAPTURE(j);
    const wtm::Stretch s = rows.computed(j);
    if (j == 0 || j == 5) { CHECK(s.none()); continue; }   // the rows with no land
    CHECK(s.first == first[j]);
    CHECK(s.end == end[j]);
  }
  CHECK(rows.computed(3).cells() == NX);   // the row that is all land
  // and the same asked of every rectangle of every cut: both ends are land, no land lies outside
  int rectangles_seen = 0;
  for (const auto& [lx, ly] : CUTS)
    for (const wtm::CellBox& own : rectangles(lx, ly)) {
      const wtm::PassRows part(own, with_ghosts(own), fixture_land);
      rectangles_seen++;
      for (int j = own.ys; j < own.ys + own.ym; j++) {
        const wtm::Stretch s = part.computed(j);
        long outside = 0;
        for (int i = own.xs; i < own.xs + own.xm; i++)
          if (fixture_land(j, i) && (s.none() || i < s.first || i >= s.end)) outside++;
        CHECK(outside == 0);
        if (!s.none()) {
          CHECK(fixture_land(j, s.first));
          CHECK(fixture_land(j, s.end - 1));
          CHECK(s.first >= own.xs);
          CHECK(s.end <= own.xs + own.xm);
        }
      }
    }
  CHECK(rectangles_seen > 40);
}

TEST_CASE("pass rows: cells outside the mask between land cells of a row stay visited and take their own head") {
  const wtm::CellBox  grid{0, 0, NX, NY};
  const wtm::PassRows rows(grid, with_ghosts(grid), fixture_land);
  // row 2 holds two such cells (columns 4 and 5), row 8 holds six (3 to 7, and 9)
  long between = 0;
  for (int j = 0; j < NY; j++) {
    const wtm::Stretch s = rows.computed(j);
    for (int i = s.first; i < s.end; i++) between += fixture_land(j, i) ? 0 : 1;
  }
  CHECK(between == 8);
  CHECK(rows.computed_cells() == land_in(grid) + between);
  CHECK(rows.computed(2).first <= 4);
  CHECK(rows.computed(2).end > 5);
  std::vector<double> f;
  CHECK(differences(grid, [&](const int j) { return rows.computed(j); }, [&](const int j) { return rows.transmissivity(j); },
                    true, &f) == 0);
  for (const int i : {4, 5}) CHECK(f[static_cast<std::size_t>(2) * NX + i] == head_at(2, i));
  for (const int i : {3, 4, 5, 6, 7, 9}) CHECK(f[static_cast<std::size_t>(8) * NX + i] == head_at(8, i));
  CHECK(f[static_cast<std::size_t>(2) * NX + 3] != head_at(2, 3));   // a land cell beside them is not given its head
}

TEST_CASE("pass rows: 1/T is computed at every cell a land cell reads, and each row of it no wider than that") {
  long ghost_cells_read = 0;
  for (const auto& [lx, ly] : CUTS)
    for (const wtm::CellBox& own : rectangles(lx, ly)) {
      const wtm::CellBox      ghosted = with_ghosts(own);
      const wtm::PassRows     rows(own, ghosted, fixture_land);
      const std::vector<char> marks = wtm::PassCheck::read_by_land(own, ghosted, fixture_land);
      for (int j = ghosted.ys; j < ghosted.ys + ghosted.ym; j++) {
        const wtm::Stretch s = rows.transmissivity(j);
        int first = -1, last = -1;
        for (int i = ghosted.xs; i < ghosted.xs + ghosted.xm; i++)
          if (marks[static_cast<std::size_t>(j - ghosted.ys) * ghosted.xm + (i - ghosted.xs)]) {
            if (first < 0) first = i;
            last = i;
            const bool outside_own = j < own.ys || j >= own.ys + own.ym || i < own.xs || i >= own.xs + own.xm;
            ghost_cells_read += outside_own ? 1 : 0;
          }
        if (first < 0) { CHECK(s.none()); continue; }
        CHECK(s.first == first);
        CHECK(s.end == last + 1);
      }
    }
  CHECK(ghost_cells_read > 100);   // the cuts do put land beside the edges of rectangles
}

TEST_CASE("pass rows: the pass over the stretches writes what the pass over every cell writes") {
  int rectangles_seen = 0, without_land = 0, mostly_outside = 0;
  for (const auto& [lx, ly] : CUTS)
    for (const wtm::CellBox& own : rectangles(lx, ly)) {
      const wtm::PassRows rows(own, with_ghosts(own), fixture_land);
      CAPTURE(own.xs); CAPTURE(own.ys); CAPTURE(own.xm); CAPTURE(own.ym);
      CHECK(differences(own, [&](const int j) { return rows.computed(j); },
                        [&](const int j) { return rows.transmissivity(j); }) == 0);
      rectangles_seen++;
      const long land = land_in(own);
      without_land += land == 0 ? 1 : 0;
      mostly_outside += (land > 0 && 2 * rows.computed_cells() < static_cast<long>(own.xm) * own.ym) ? 1 : 0;
    }
  CHECK(rectangles_seen > 40);
  CHECK(without_land >= 5);     // guard: rectangles with no land are among them
  CHECK(mostly_outside >= 3);   // guard: and rectangles whose stretches leave out more than half of their cells
}

TEST_CASE("pass rows: a rectangle with no land computes nothing, and its residual is its heads") {
  const wtm::CellBox  own{1, 5, 9, 1};   // row 5 of the fixture, which has no land; land lies above and below
  const wtm::PassRows rows(own, with_ghosts(own), fixture_land);
  CHECK(land_in(own) == 0);
  CHECK(rows.computed_cells() == 0);
  CHECK(rows.transmissivity_cells() == 0);
  std::vector<double> f;
  CHECK(differences(own, [&](const int j) { return rows.computed(j); }, [&](const int j) { return rows.transmissivity(j); },
                    true, &f) == 0);
  for (int i = own.xs; i < own.xs + own.xm; i++) CHECK(f[static_cast<std::size_t>(i - own.xs)] == head_at(5, i));
}

TEST_CASE("pass rows: the check counts a pass that stops a cell short, and one that leaves out what it writes at land") {
  const wtm::CellBox  grid{0, 0, NX, NY};
  const wtm::PassRows rows(grid, with_ghosts(grid), fixture_land);
  const RowOf stretch = [&](const int j) { return rows.computed(j); }, read = [&](const int j) { return rows.transmissivity(j); };
  CHECK(differences(grid, stretch, read) == 0);   // as it is
  const auto shorter = [](const RowOf& of, const int at_first, const int at_end) {
    return [=](const int j) {
      wtm::Stretch s = of(j);
      if (!s.none()) { s.first += at_first; s.end -= at_end; }
      return s;
    };
  };
  CHECK(differences(grid, shorter(stretch, 0, 1), read) > 0);   // the residual, one cell short at the end of each row
  CHECK(differences(grid, shorter(stretch, 1, 0), read) > 0);   // and at its start
  CHECK(differences(grid, stretch, shorter(read, 0, 1)) > 0);   // 1/T, one cell short at the end
  CHECK(differences(grid, stretch, shorter(read, 1, 0)) > 0);   // and at its start
  CHECK(differences(grid, stretch, read, false) > 0);           // what a land cell alone is given, not written
}

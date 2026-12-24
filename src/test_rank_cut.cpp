// Unit tests for the land cut (src/rank_cut.hpp; parallel.rank_cut: land | work): the grid cut among the ranks so
// that the fullest rank's rectangle holds as few land cells as straight cuts allow.
//
// WHAT THE CUT TOUCHES IS WHAT IS READ HERE: the widths and heights balanced_cut() returns, and the loads of
// the rectangles they make, summed by the one function the model uses (rank_loads). Nothing is derived.
//   WHOLE      the widths sum to the grid's width and the heights to its height; m * n is the number of ranks.
//   WIDE ENOUGH no column and no row is thinner than the least width asked for, at 1, 2 and 3 cells, on a
//              fixture where the cut WANTS a thinner one (a guard assertion says it does at least width 1).
//   NO WORSE   on a fixture whose land is lopsided, the fullest rectangle holds FEWER land cells than under
//              the equal cut of the same shape, for every shape; on a grid that is all land, the same number.
//   EXACT ONE WAY  with the other direction not cut at all the problem is one-directional, and the answer is
//              compared with the best of EVERY placing of the cuts, tried one by one.
//   COUNTED    the counts by rank add up to the land, and rank py * m + px is the rectangle in column px, row py.
//   WEIGHTS    a cell's weight counts as that many cells: a cut by weights 14 and 1 evens what a cut by land
//              cells alone leaves uneven, on a fixture where one strip is mostly cells outside the mask.
// SHOWN TO BITE (2026-12-24, Agate, benchmark/minneopa/results.txt section 47): with balanced_cut() made to return
// the equal cut, NO WORSE fails; with the least width left out of the placing, WIDE ENOUGH fails; with the
// search for the least ceiling stopped one short, EXACT ONE WAY fails.
//
// Pure arithmetic (no PETSc, no MPI); compiled into test_dmda.x and run by tests/run_unit_tests.sh. doctest's
// main lives in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"
#include "rank_cut.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Mask = std::vector<unsigned char>;

// A watershed in a corner of its rectangle: land inside an ellipse centered off the middle, and a thin arm of
// land along one edge. 48 by 30 cells; most rows and columns of an equal cut hold little or no land.
Mask lopsided(const int nx, const int ny) {
  Mask land(static_cast<std::size_t>(nx) * ny, 0);
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      const double x = (i - 0.30 * nx) / (0.26 * nx), y = (j - 0.64 * ny) / (0.30 * ny);
      if (x * x + y * y < 1.0 || (j == 2 && i > nx / 2)) land[static_cast<std::size_t>(j) * nx + i] = 1;
    }
  return land;
}

long fullest(const Mask& land, const int nx, const int ny, const std::vector<int>& lx, const std::vector<int>& ly) {
  const auto c = wtm::rank_loads(land, nx, ny, lx, ly);
  return *std::max_element(c.begin(), c.end());
}

// The least fullest run over EVERY way of cutting `profile` into `parts` runs of at least `min_width`.
long best_by_trying_all(const std::vector<long>& profile, const int parts, const int min_width) {
  const int L = static_cast<int>(profile.size());
  long      best = -1;
  std::function<void(int, int, long)> place = [&](const int at, const int left, const long most) {
    if (left == 1) {
      if (L - at < min_width) return;
      const long all = std::max(most, std::accumulate(profile.begin() + at, profile.end(), 0L));
      if (best < 0 || all < best) best = all;
      return;
    }
    long run = 0;
    for (int len = 1; at + len <= L - (left - 1) * min_width; len++) {
      run += profile[static_cast<std::size_t>(at + len - 1)];
      if (len >= min_width) place(at + len, left - 1, std::max(most, run));
    }
  };
  place(0, parts, 0);
  return best;
}

}   // namespace

TEST_CASE("rank cut: the land cut is whole, wide enough, and no fuller than the equal cut") {
  const int  nx = 48, ny = 30;
  const Mask land = lopsided(nx, ny);
  const long total = std::count(land.begin(), land.end(), static_cast<unsigned char>(1));
  REQUIRE(total > 300);
  for (const int ranks : {4, 6, 8, 12, 16}) {
    for (const auto& [m, n] : wtm::rank_shapes(nx, ny, ranks, 1)) {
      CAPTURE(ranks); CAPTURE(m); CAPTURE(n);
      const wtm::RankCut cut = wtm::balanced_cut(land, nx, ny, m, n, 1);
      // WHOLE
      CHECK(cut.m * cut.n == ranks);
      CHECK(static_cast<int>(cut.lx.size()) == m);
      CHECK(static_cast<int>(cut.ly.size()) == n);
      CHECK(std::accumulate(cut.lx.begin(), cut.lx.end(), 0) == nx);
      CHECK(std::accumulate(cut.ly.begin(), cut.ly.end(), 0) == ny);
      CHECK(*std::min_element(cut.lx.begin(), cut.lx.end()) >= 1);
      CHECK(*std::min_element(cut.ly.begin(), cut.ly.end()) >= 1);
      // COUNTED
      const auto c = wtm::rank_loads(land, nx, ny, cut.lx, cut.ly);
      CHECK(static_cast<int>(c.size()) == ranks);
      CHECK(std::accumulate(c.begin(), c.end(), 0L) == total);
      // NO WORSE, and on this fixture better. The guard first: the fixture IS lopsided for this shape.
      const long equal = fullest(land, nx, ny, wtm::equal_widths(nx, m), wtm::equal_widths(ny, n));
      const long mine  = fullest(land, nx, ny, cut.lx, cut.ly);
      REQUIRE(equal * ranks > total + total / 2);   // the equal cut's fullest is over 1.5 times the mean
      CHECK(mine < equal);
      CHECK(mine * ranks >= total);                 // and no cut is below the mean
    }
  }
}

TEST_CASE("rank cut: rank py * m + px is the rectangle in column px and row py") {
  const int nx = 7, ny = 5;
  Mask      land(static_cast<std::size_t>(nx) * ny, 0);
  land[static_cast<std::size_t>(4) * nx + 6] = 1;   // one land cell, in the last column and the last row
  land[static_cast<std::size_t>(0) * nx + 3] = 1;   // and one in the first row, second column of the cut below
  const std::vector<int> lx = {3, 2, 2}, ly = {2, 3};
  const auto c = wtm::rank_loads(land, nx, ny, lx, ly);
  REQUIRE(c.size() == 6);
  CHECK(c[1] == 1);          // row 0, column 1
  CHECK(c[1 * 3 + 2] == 1);  // row 1, column 2
  CHECK(std::accumulate(c.begin(), c.end(), 0L) == 2);
}

TEST_CASE("rank cut: no column or row is thinner than the least width") {
  // All the land in three columns and three rows at one corner: left to itself the cut makes rectangles one
  // cell wide there, which the guard assertion shows; asked for 2 or 3 it must not.
  const int nx = 30, ny = 30;
  Mask      land(static_cast<std::size_t>(nx) * ny, 0);
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++) land[static_cast<std::size_t>(j) * nx + i] = 1;
  const wtm::RankCut thin = wtm::balanced_cut(land, nx, ny, 3, 3, 1);
  REQUIRE(*std::min_element(thin.lx.begin(), thin.lx.end()) == 1);   // guard: the land asks for one-cell columns
  REQUIRE(*std::min_element(thin.ly.begin(), thin.ly.end()) == 1);
  CHECK(fullest(land, nx, ny, thin.lx, thin.ly) == 1);
  for (const int w : {2, 3}) {
    CAPTURE(w);
    const wtm::RankCut cut = wtm::balanced_cut(land, nx, ny, 3, 3, w);
    CHECK(*std::min_element(cut.lx.begin(), cut.lx.end()) >= w);
    CHECK(*std::min_element(cut.ly.begin(), cut.ly.end()) >= w);
    CHECK(std::accumulate(cut.lx.begin(), cut.lx.end(), 0) == nx);
    CHECK(std::accumulate(cut.ly.begin(), cut.ly.end(), 0) == ny);
  }
  // A shape that cannot be made at that width is refused, with the sizes named.
  std::string said;
  try { wtm::balanced_cut(land, nx, ny, 16, 1, 2); } catch (const std::runtime_error& e) { said = e.what(); }
  CHECK(said.find("16 columns by 1 rows") != std::string::npos);
  CHECK(said.find("do not fit in a grid of 30 by 30 cells") != std::string::npos);
}

TEST_CASE("rank cut: cut one way only, the fullest run is the least of every placing") {
  const int  nx = 48, ny = 30;
  const Mask land = lopsided(nx, ny);
  std::vector<long> columns(nx, 0), rows(ny, 0);
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++)
      if (land[static_cast<std::size_t>(j) * nx + i]) { columns[i]++; rows[j]++; }
  for (const int parts : {2, 3, 4, 5})
    for (const int w : {1, 2, 4}) {
      CAPTURE(parts); CAPTURE(w);
      const wtm::RankCut across = wtm::balanced_cut(land, nx, ny, parts, 1, w);
      CHECK(fullest(land, nx, ny, across.lx, across.ly) == best_by_trying_all(columns, parts, w));
      const wtm::RankCut down = wtm::balanced_cut(land, nx, ny, 1, parts, w);
      CHECK(fullest(land, nx, ny, down.lx, down.ly) == best_by_trying_all(rows, parts, w));
    }
}

TEST_CASE("rank cut: on a grid that is all land the land cut gains nothing and loses nothing") {
  const int  nx = 21, ny = 13;
  const Mask land(static_cast<std::size_t>(nx) * ny, 1);
  for (const auto& [m, n] : wtm::rank_shapes(nx, ny, 12, 1)) {
    CAPTURE(m); CAPTURE(n);
    const wtm::RankCut cut = wtm::balanced_cut(land, nx, ny, m, n, 1);
    CHECK(fullest(land, nx, ny, cut.lx, cut.ly) == fullest(land, nx, ny, wtm::equal_widths(nx, m), wtm::equal_widths(ny, n)));
  }
}

TEST_CASE("rank cut: the shape taken is the one whose fullest rectangle holds the fewest land cells") {
  const int  nx = 48, ny = 30;
  const Mask land = lopsided(nx, ny);
  for (const int ranks : {4, 6, 16}) {
    CAPTURE(ranks);
    std::vector<wtm::RankShapeTried> tried;
    const wtm::RankCut cut = wtm::balanced_cut(land, nx, ny, ranks, 1, &tried);
    REQUIRE(tried.size() == wtm::rank_shapes(nx, ny, ranks, 1).size());
    REQUIRE(tried.size() >= 3);
    const long mine = fullest(land, nx, ny, cut.lx, cut.ly);
    long least = tried.front().fullest, most = tried.front().fullest;
    for (const auto& t : tried) {
      least = std::min(least, t.fullest); most = std::max(most, t.fullest);
      const wtm::RankCut same = wtm::balanced_cut(land, nx, ny, t.m, t.n, 1);   // what is reported for a shape is that shape's cut
      CHECK(fullest(land, nx, ny, same.lx, same.ly) == t.fullest);
    }
    REQUIRE(most > least);   // guard: on this fixture the shapes differ, so the choice is one
    CHECK(mine == least);
    CHECK(cut.m * cut.n == ranks);
  }
  // On a square grid that is all land the shapes tie two by two at best, and the shortest cuts decide: 2 by 2.
  const Mask all(static_cast<std::size_t>(16) * 16, 1);
  const wtm::RankCut square = wtm::balanced_cut(all, 16, 16, 4, 1);
  CHECK(square.m == 2);
  CHECK(square.n == 2);
  CHECK(square.lx == std::vector<int>{8, 8});
  CHECK(square.ly == std::vector<int>{8, 8});
}

TEST_CASE("rank cut: a cell's weight counts, so the cut by work evens what the cut by land cells leaves uneven") {
  // Land in the left third of a wide grid, the rest outside the mask. By land cells alone the columns are cut
  // inside the land and the last column takes all the cells outside it, which cost nothing by that count. With
  // a land cell at 14 and any other at 1 those cells count, and the fullest rectangle BY WORK is lighter.
  const int nx = 90, ny = 10;
  Mask      land(static_cast<std::size_t>(nx) * ny, 0), work(static_cast<std::size_t>(nx) * ny, 1);
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < 30; i++) { land[static_cast<std::size_t>(j) * nx + i] = 1; work[static_cast<std::size_t>(j) * nx + i] = 14; }
  const wtm::RankCut by_land = wtm::balanced_cut(land, nx, ny, 3, 1, 1);
  const wtm::RankCut by_work = wtm::balanced_cut(work, nx, ny, 3, 1, 1);
  CHECK(fullest(land, nx, ny, by_land.lx, by_land.ly) == 100);              // 300 land cells in three columns of 10
  REQUIRE(by_land.lx.back() >= 60);                                         // guard: the last column holds every cell outside the mask
  const long work_of_land_cut = fullest(work, nx, ny, by_land.lx, by_land.ly);
  const long work_of_work_cut = fullest(work, nx, ny, by_work.lx, by_work.ly);
  CHECK(work_of_land_cut >= 10 * 14 * 10 + 600);                            // that column: its land and 600 cells outside
  CHECK(work_of_work_cut < work_of_land_cut);
  CHECK(work_of_work_cut * 3 >= 300 * 14 + 600);                            // no cut is below the mean
  // the sums are of weights, not of cells
  const auto loads = wtm::rank_loads(work, nx, ny, by_work.lx, by_work.ly);
  CHECK(std::accumulate(loads.begin(), loads.end(), 0L) == 300 * 14 + 600);
}

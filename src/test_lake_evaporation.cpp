// Unit tests for the one-equation-per-lake evaporation (src/lake_evaporation.hpp).
//
// What the lake equation promises, checked here on lakes small enough to do by hand and on random
// ones: the budget closes (standing water plus evaporation equals what the lake had); every cell's
// rate lies between the land and the open-water rate; a lake whose budget cannot keep its top ring
// under water sits ON that ring with a partial rate; and a lake whose level falls below an internal
// sill is solved as two lakes.
//
// Pure functions (no PETSc/MPI/IO); compiled into test_dmda.x and run by tests/run_unit_tests.sh.
// doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"
#include "lake_evaporation.hpp"

#include <random>

namespace {

using wtm::LakeCell;

// Three rings at 0, 1 and 2 m, one cell each, unit area; open-water 2.0, land 0.1 over the step.
// `water` is the lake's water above the "every cell exactly at the surface" state, spread evenly as
// each cell's budget together with the land rate, so that budget = water + what a dry lake evaporates.
std::vector<LakeCell> three_rings(const double total) {
  std::vector<LakeCell> c;
  for (int k = 0; k < 3; k++) c.push_back({static_cast<std::size_t>(k), static_cast<double>(k), 1.0, 2.0, 0.1, total / 3.0, 0.0});
  return c;
}

// Standing water at the solution's level plus the evaporation charged, against the lake's budget.
double balance_gap(const std::vector<LakeCell>& cells, const std::vector<double>& rate, const wtm::LakeSolution& sol) {
  double have = 0.0, used = 0.0;
  for (std::size_t c = 0; c < cells.size(); c++) {
    have += cells[c].budget * cells[c].area;
    used += rate[c] * cells[c].area;
    if (sol.n_wet + sol.n_partial > 0) used += std::max(0.0, sol.level - cells[c].z) * cells[c].area;
  }
  return used - have;
}

}  // namespace

TEST_CASE("lake level: a full lake, every cell under water") {
  // All three wet: evaporation 6.0; standing water 3h - 3. Budget 12 -> h = 3.
  auto cells = three_rings(12.0);
  std::vector<double> rate; std::vector<char> state;
  const auto sol = wtm::solve_lake_level(cells, rate, state);
  CHECK(sol.level == doctest::Approx(3.0));
  CHECK(sol.n_wet == 3);
  CHECK(sol.n_partial == 0);
  for (double r : rate) CHECK(r == doctest::Approx(2.0));
  CHECK(balance_gap(cells, rate, sol) == doctest::Approx(0.0).epsilon(1e-12));
}

TEST_CASE("lake level: the level falls between two rings") {
  // Two lowest wet (evaporation 4.0), top dry (0.1). Standing 2h - 1. Budget 6.1 -> h = 1.5.
  auto cells = three_rings(6.1);
  std::vector<double> rate; std::vector<char> state;
  const auto sol = wtm::solve_lake_level(cells, rate, state);
  CHECK(sol.level == doctest::Approx(1.5));
  CHECK(sol.n_wet == 2);
  CHECK(sol.n_partial == 0);
  CHECK(rate[2] == doctest::Approx(0.1));
  CHECK(balance_gap(cells, rate, sol) == doctest::Approx(0.0).epsilon(1e-12));
}

TEST_CASE("lake level: a ring that cannot stay wet for the whole step takes a partial rate") {
  // Budget 4.0. With the middle ring wet (two wet, 4.1 evaporated): 2h - 1 = 4.0 - 4.1, so h = 0.45,
  // which is BELOW that ring at 1 m. With it dry (one wet, 2.2 evaporated): h = 4.0 - 2.2 = 1.8,
  // which is ABOVE it. Neither is consistent, so the lake sits ON the ring at 1 m: standing water
  // 1.0, the bottom cell at 2.0, the top at 0.1, and the middle ring takes the rest, 0.9.
  auto cells = three_rings(4.0);
  std::vector<double> rate; std::vector<char> state;
  const auto sol = wtm::solve_lake_level(cells, rate, state);
  CHECK(sol.level == doctest::Approx(1.0));
  CHECK(sol.n_wet == 1);
  CHECK(sol.n_partial == 1);
  CHECK(rate[0] == doctest::Approx(2.0));
  CHECK(rate[1] == doctest::Approx(0.9));
  CHECK(rate[2] == doctest::Approx(0.1));
  CHECK(sol.partial_fraction == doctest::Approx((0.9 - 0.1) / (2.0 - 0.1)));
  CHECK(balance_gap(cells, rate, sol) == doctest::Approx(0.0).epsilon(1e-12));
}

TEST_CASE("lake level: a lake with nothing above the surface is all land") {
  auto cells = three_rings(0.2);     // less than the land rate alone would take (0.3)
  std::vector<double> rate; std::vector<char> state;
  const auto sol = wtm::solve_lake_level(cells, rate, state);
  CHECK(sol.n_wet == 0);
  CHECK(sol.n_partial == 0);
  for (double r : rate) CHECK(r == doctest::Approx(0.1));
}

TEST_CASE("lake level: cells at the same elevation share a partial rate") {
  // The bowl of GitHub issue 6 in miniature: 2 cells at 0 m and a ring of 4 at 1 m.
  std::vector<LakeCell> cells;
  for (int k = 0; k < 2; k++) cells.push_back({static_cast<std::size_t>(k), 0.0, 1.0, 2.0, 0.1, 0.0, 0.0});
  for (int k = 2; k < 6; k++) cells.push_back({static_cast<std::size_t>(k), 1.0, 1.0, 2.0, 0.1, 0.0, 0.0});
  // Budget 9.0 in all: bottom cells 4.0 evaporated + 2.0 standing at h = 1; ring gets 3.0 over 4 cells.
  for (auto& c : cells) c.budget = 9.0 / 6.0;
  std::vector<double> rate; std::vector<char> state;
  const auto sol = wtm::solve_lake_level(cells, rate, state);
  CHECK(sol.level == doctest::Approx(1.0));
  CHECK(sol.n_partial == 4);
  for (int c = 2; c < 6; c++) CHECK(rate[c] == doctest::Approx(0.75));
  CHECK(balance_gap(cells, rate, sol) == doctest::Approx(0.0).epsilon(1e-12));
}

TEST_CASE("lake level: empty pore space counts only where the lake reaches") {
  // The three rings again, budget 6.1: two wet, level 1.5 m, top ring dry (see the case above).
  SUBCASE("a dry cell above the level, with its table meters down, does not lower the lake") {
    auto cells = three_rings(6.1);
    cells[2].deficit = 4.0;                       // the top ring: far more empty pore space than the lake has water
    std::vector<double> rate; std::vector<char> state;
    const auto sol = wtm::solve_lake_level(cells, rate, state);
    CHECK(sol.level == doctest::Approx(1.5));
    CHECK(sol.n_wet == 2);
  }
  SUBCASE("a cell the lake does cover has its pore space filled first") {
    auto cells = three_rings(6.1);
    cells[1].deficit = 0.5;                       // the middle ring, under water: 2h - 1 = 6.1 - 4.1 - 0.5 -> h = 1.25
    std::vector<double> rate; std::vector<char> state;
    const auto sol = wtm::solve_lake_level(cells, rate, state);
    CHECK(sol.level == doctest::Approx(1.25));
    CHECK(sol.n_wet == 2);
  }
  SUBCASE("a ring the lake reaches but cannot saturate: the level stands on it and it stays land") {
    // Budget 4.0 put the level ON the middle ring with 0.8 to spare (the partial case above). Give
    // that ring 1.5 of empty pore space: the 0.8 goes into the ground there and it evaporates as land.
    auto cells = three_rings(4.0);
    cells[1].deficit = 1.5;
    std::vector<double> rate; std::vector<char> state;
    const auto sol = wtm::solve_lake_level(cells, rate, state);
    CHECK(sol.level == doctest::Approx(1.0));
    CHECK(sol.n_wet == 1);
    CHECK(sol.n_partial == 0);
    CHECK(rate[1] == doctest::Approx(0.1));
  }
}

TEST_CASE("lake level: random lakes close their budget, respect the two rates, and rise with more water") {
  std::mt19937 gen(20261218);
  std::uniform_real_distribution<double> uz(0.0, 5.0), ua(0.5, 2.0), ub(-1.0, 6.0);
  for (int trial = 0; trial < 200; trial++) {
    const int n = 2 + trial % 30;
    std::vector<LakeCell> base;
    for (int k = 0; k < n; k++) {
      // every third cell repeats the previous elevation, to exercise ties
      const double z = (k % 3 == 2) ? base.back().z : uz(gen);
      base.push_back({static_cast<std::size_t>(k), z, ua(gen), 2.0, 0.1, 0.0, 0.0});
    }
    double last_level = -1.0e30; int last_wet = -1;
    for (int step = 0; step < 6; step++) {
      auto cells = base;
      const double b = -0.5 + 1.2 * step;                 // an evenly spread budget, increasing
      for (auto& c : cells) c.budget = b;
      std::vector<double> rate; std::vector<char> state;
      const auto sol = wtm::solve_lake_level(cells, rate, state);
      for (std::size_t c = 0; c < cells.size(); c++) {
        CHECK(rate[c] >= cells[c].land - 1e-12);
        CHECK(rate[c] <= cells[c].open + 1e-12);
      }
      if (sol.n_wet + sol.n_partial > 0) {
        CHECK(std::abs(balance_gap(cells, rate, sol)) < 1e-9);
        CHECK(sol.level >= last_level - 1e-9);            // more water never lowers the lake
        last_level = sol.level;
      }
      CHECK(sol.n_wet + sol.n_partial >= last_wet);
      last_wet = sol.n_wet + sol.n_partial;
    }
  }
}

TEST_CASE("lakes on a grid: a lake that falls below its internal sill is solved as two") {
  // One row of five cells: pit (0 m), slope (1 m), SILL (3 m), slope (1 m), pit (0 m).
  const int nx = 5, ny = 1;
  const double z[5] = {0.0, 1.0, 3.0, 1.0, 0.0};
  std::vector<char> in_lake(5, 1);
  std::vector<LakeCell> cell(5);
  const auto fill = [&](const double left, const double right) {
    for (int k = 0; k < 5; k++) cell[k] = {static_cast<std::size_t>(k), z[k], 1.0, 2.0, 0.1, 0.0, 0.0};
    cell[0].budget = left; cell[4].budget = right;   // all the water starts in the pits
  };

  SUBCASE("plenty of water: one lake, one level, above the sill") {
    fill(15.0, 15.0);                                 // 30 - 10 evaporated = 20 standing: 5h - 5 = 20 -> h = 5
    wtm::LakeGridStats st;
    const auto L = wtm::solve_lakes_on_grid(nx, ny, in_lake, cell, &st);
    CHECK(st.lakes == 1);
    CHECK(st.splits == 0);
    for (int k = 0; k < 5; k++) CHECK(L[k] == doctest::Approx(2.0));
  }

  SUBCASE("little water, unevenly held: two lakes with different levels") {
    fill(9.0, 4.3);
    // As ONE lake: sill dry (0.1), four wet (8.0): 4h - 2 = 13.3 - 8.1 -> h = 1.8, below the 3 m sill.
    // So it splits. Left (pit, slope, and the sill it touches first): 2h - 1 = 9.0 - 4.1 -> h = 2.95.
    // Right (slope, pit): 2h - 1 = 4.3 - 4.0 -> h = 0.65, below its slope cell at 1 m, so that cell
    // goes partial or dry: with the pit alone wet, h = 4.3 - 2.0 - 0.1 = 2.2 > 1 m, so the level sits
    // ON the slope cell at 1 m and it takes 4.3 - 2.0 - 1.0 = 1.3.
    wtm::LakeGridStats st;
    const auto L = wtm::solve_lakes_on_grid(nx, ny, in_lake, cell, &st);
    CHECK(st.splits == 1);
    CHECK(st.lakes == 2);
    CHECK(L[0] == doctest::Approx(2.0));
    CHECK(L[1] == doctest::Approx(2.0));
    CHECK(L[2] == doctest::Approx(0.1));              // the sill stays dry
    CHECK(L[3] == doctest::Approx(1.3));              // partial
    CHECK(L[4] == doctest::Approx(2.0));
  }
}

TEST_CASE("lakes on a grid: cells that are not candidates are left to the caller") {
  std::vector<char> in_lake{1, 0, 1};
  std::vector<LakeCell> cell{{0, 0.0, 1.0, 2.0, 0.1, 5.0, 0.0}, {1, 9.0, 1.0, 2.0, 0.1, 0.0, 0.0}, {2, 0.0, 1.0, 2.0, 0.1, 0.05, 0.0}};
  wtm::LakeGridStats st;
  const auto L = wtm::solve_lakes_on_grid(3, 1, in_lake, cell, &st);
  CHECK(st.lakes == 2);                               // not joined: the cell between them is not a candidate
  CHECK(L[0] == doctest::Approx(2.0));
  CHECK(std::isnan(L[1]));
  CHECK(L[2] == doctest::Approx(0.1));
}

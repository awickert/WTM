// Unit tests for a lake's path through a stage (src/extended_fsm_one_lake.hpp).
//
// What it promises: water is conserved (what the cells held, plus their inflow, equals what they
// hold at the end plus evaporation plus what went over the sill); a lake that cannot keep its top
// ring under water ends WITH ITS LEVEL ON that ring, the ring at a rate between land and open
// water; a lake that dries past a ring charges it open water only until the level left it; and
// the whole path agrees with a brute-force march in tiny steps that levels the lake every step.
//
// Pure functions (no PETSc/MPI/IO); compiled into test_dmda.x and run by tests/run_unit_tests.sh.

#include "doctest.h"
#include "extended_fsm_one_lake.hpp"

#include <cmath>
#include <vector>

namespace {
using wtm::LakePathCell;
const double OPEN = 2.0, LAND = 0.1, POR = 0.25, DEXT = 8.0;
const auto ramp = [](const double w) { return std::max(0.0, std::min(1.0, 1.0 + w / DEXT)); };
struct Sharp {   // storedVolume without its surface smoothing, so the brute-force march can use plain depths
  double saved;
  Sharp() : saved(g_storativity_surface_smoothing_width) { g_storativity_surface_smoothing_width = 0.0; }
  ~Sharp() { g_storativity_surface_smoothing_width = saved; }
};

// Rings at the given ground elevations, unit area, every cell with the same inflow; the lake starts
// level at `h0` (cells above it start with their table at the surface).
std::vector<LakePathCell> rings(const std::vector<double>& z, const double h0, const double inflow) {
  std::vector<LakePathCell> c;
  for (const double zz : z) c.push_back({zz, 1.0, std::max(0.0, h0 - zz), inflow, OPEN, LAND, POR});
  return c;
}
double total(const std::vector<LakePathCell>& c, const wtm::LakePathResult& r, const double tau) {
  double in = 0.0, out = 0.0;
  for (std::size_t k = 0; k < c.size(); k++) {
    in  += c[k].area * (c[k].stored0 + c[k].inflow * tau);
    out += c[k].area * (r.stored_end[k] + r.evaporated[k] + r.shed[k]);
  }
  return in - out;
}
// Brute force: tiny explicit steps; each step every cell takes its inflow and its evaporation (open
// water if it holds water, else land with the ramp, else its inflow if that lies between the two at
// the surface), then all standing water is leveled over the lowest cells and capped at the sill.
struct Brute { std::vector<double> S; double evap = 0.0, shed = 0.0; };
Brute brute(const std::vector<LakePathCell>& c, const double sill, const double tau, const int nstep = 400000) {
  const std::size_t n = c.size();
  Brute b; b.S.resize(n);
  for (std::size_t k = 0; k < n; k++) b.S[k] = c[k].stored0;
  const double h = tau / nstep;
  for (int s = 0; s < nstep; s++) {
    for (std::size_t k = 0; k < n; k++) {
      double e;
      if (b.S[k] > 0.0) e = c[k].open;
      else if (b.S[k] == 0.0 && c[k].inflow >= c[k].land) e = c[k].land;   // surplus runs to the lake below
      else e = c[k].land * ramp(b.S[k] / c[k].porosity);
      const double before = b.S[k];
      b.S[k] += h * (c[k].inflow - e);
      if (before > 0.0 && b.S[k] < 0.0) b.S[k] = 0.0;                      // lands on the surface
      if (before < 0.0 && b.S[k] > 0.0) b.S[k] = 0.0;
      b.evap += before + h * c[k].inflow - b.S[k];
    }
    // level: pool the standing water and lay it over the lowest cells, filling the pores of each
    // cell the water reaches before it may stand there
    double W = 0.0;
    for (std::size_t k = 0; k < n; k++) if (b.S[k] > 0.0) { W += b.S[k]; b.S[k] = 0.0; }
    if (W > 0.0) {
      std::size_t m = 0;              // cells under (or at) the level
      while (m < n && c[m].z < sill) {
        double at_m = 0.0;            // water the lower cells hold with the level on cell m's ground
        for (std::size_t k = 0; k < m; k++) at_m += c[m].z - c[k].z;
        if (W <= at_m) break;         // the level does not reach cell m
        const double spare = W - at_m;
        if (b.S[m] < 0.0) {
          const double x = std::min(-b.S[m], spare);
          b.S[m] += x; W -= x;
          if (b.S[m] < 0.0) break;    // its pores are not full: the level stays on its ground
        }
        m++;
      }
      if (m > 0) {
        double lvl = W; for (std::size_t k = 0; k < m; k++) lvl += c[k].z;
        lvl /= static_cast<double>(m);
        if (lvl > sill) { double cap = 0.0; for (std::size_t k = 0; k < m; k++) cap += sill - c[k].z; b.shed += W - cap; lvl = sill; }
        for (std::size_t k = 0; k < m; k++) b.S[k] = std::max(0.0, lvl - c[k].z);
      }
    }
  }
  return b;
}
}  // namespace

TEST_CASE("lake path: water is conserved in every regime") {
  Sharp sharp;
  const std::vector<double> z{0.0, 1.0, 2.0, 3.0};
  for (const double h0 : {0.5, 1.5, 2.5, 3.5})
    for (const double q : {-0.5, 0.05, 0.5, 1.2, 2.6})
      for (const double tau : {0.25, 1.0, 5.0}) {
        const auto c = rings(z, h0, q);
        const auto r = wtm::lake_path(c, 4.0, tau, ramp);
        CAPTURE(h0); CAPTURE(q); CAPTURE(tau);
        CHECK(total(c, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
        for (std::size_t k = 0; k < c.size(); k++) CHECK(r.evaporated[k] >= -1e-12);
      }
}

TEST_CASE("lake path: a lake that cannot keep its top ring under water ends with its level on that ring") {
  Sharp sharp;
  // Three rings. Inflow 0.9 per cell: with two rings wet the pooled rate is 2*(0.9-2.0) < 0, with one
  // ring wet and the others shedding to it, (0.9-2.0) + 2*(0.9-0.1) > 0. So the level settles on ring 1.
  const auto c = rings({0.0, 1.0, 2.0}, 1.6, 0.9);
  const auto r = wtm::lake_path(c, 3.0, 4.0, ramp);
  CHECK(r.stays_on_group);
  CHECK(r.level == doctest::Approx(1.0).epsilon(1e-9));
  CHECK(r.wet_groups == 1);
  // Ring 1 evaporated more than land and less than open water over the time the level stayed on it.
  CHECK(r.evaporated[1] > LAND * 4.0);
  CHECK(r.evaporated[1] < OPEN * 4.0);
  CHECK(r.stored_end[1] == doctest::Approx(0.0).epsilon(1e-12));
}

TEST_CASE("lake path: a level rising onto ground that is not full fills its pores first, and agrees with the march") {
  Sharp sharp;
  // Ring 1 starts 0.2 m of water short of full; the lake below is rising. The level must wait on
  // ring 1's ground while its pores fill, then go on.
  for (const double tau : {0.5, 2.0}) {
    auto c = rings({0.0, 1.0, 2.0}, 0.8, 2.4);
    c[1].stored0 = -0.2;
    const auto r = wtm::lake_path(c, 3.0, tau, ramp);
    const auto b = brute(c, 3.0, tau);
    CAPTURE(tau);
    CHECK(total(c, r, tau) == doctest::Approx(0.0).epsilon(1e-9).scale(1.0));
    for (std::size_t i = 0; i < c.size(); i++) CHECK(r.stored_end[i] == doctest::Approx(b.S[i]).epsilon(5e-3).scale(1.0));
  }
}

TEST_CASE("lake path: agrees with a brute-force march that levels the lake every tiny step") {
  Sharp sharp;
  struct Case { std::vector<double> z; double h0, q, sill, tau; };
  const std::vector<Case> cases{
      {{0.0, 1.0, 2.0, 3.0}, 2.5, 0.05, 4.0, 1.0},    // drying past a ring
      {{0.0, 1.0, 2.0, 3.0}, 2.5, 0.05, 4.0, 4.0},    // drying to nothing
      {{0.0, 1.0, 2.0}, 1.6, 0.9, 3.0, 4.0},          // settles with its level on a ring
      {{0.0, 1.0, 2.0, 3.0}, 0.5, 2.6, 4.0, 2.0},     // filling over two rings
      {{0.0, 1.0, 2.0}, 1.5, 3.5, 2.6, 3.0},          // filling to the sill and over
      {{0.0, 1.0, 2.0, 3.0}, -1.0, 1.4, 4.0, 3.0},    // no lake at the start: born from the runoff of the cells above
      {{0.0, 1.0, 2.0, 3.0}, -1.0, 0.6, 4.0, 4.0},    // no lake, and the lowest ground takes all that reaches it
  };
  for (const auto& k : cases) {
    const auto c = rings(k.z, k.h0, k.q);
    const auto r = wtm::lake_path(c, k.sill, k.tau, ramp);
    const auto b = brute(c, k.sill, k.tau);
    CAPTURE(k.h0); CAPTURE(k.q); CAPTURE(k.tau);
    double evap = 0.0, shed = 0.0;
    for (std::size_t i = 0; i < c.size(); i++) {
      CHECK(r.stored_end[i] == doctest::Approx(b.S[i]).epsilon(2e-3).scale(1.0));
      evap += r.evaporated[i]; shed += r.shed[i];
    }
    CHECK(evap == doctest::Approx(b.evap).epsilon(2e-3).scale(1.0));
    CHECK(shed == doctest::Approx(b.shed).epsilon(2e-3).scale(1.0));
  }
}

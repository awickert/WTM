// Unit tests for evaporation along a cell's path through a stage (src/evaporation_path.hpp).
//
// What the function promises: water is conserved along the path (start + inflow - evaporation =
// end); a pond that dries is charged the open-water rate up to the moment it dries and no longer;
// a cell whose inflow lies between the land rate and the open-water rate ends AT the surface
// having evaporated its inflow; a cell that may not hold standing water has no switch; and the
// end state never falls as the inflow rises. The closed forms are for the sharp surface, so the
// surface smoothing of storedVolume is switched off for the cases that use them.
//
// Pure function (no PETSc/MPI/IO); compiled into test_dmda.x and run by tests/run_unit_tests.sh.
// doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"
#include "evaporation_path.hpp"

#include <cmath>

namespace {
const double OPEN = 2.0, LAND = 0.1, POR = 0.25, DEXT = 8.0;
const auto   linear_ramp = [](const double w) { return std::max(0.0, std::min(1.0, 1.0 + w / DEXT)); };
struct SharpSurface {   // storedVolume without its smoothing, for the closed forms
  double saved;
  SharpSurface() : saved(g_storativity_surface_smoothing_width) { g_storativity_surface_smoothing_width = 0.0; }
  ~SharpSurface() { g_storativity_surface_smoothing_width = saved; }
};
}  // namespace

TEST_CASE("evaporation path: a pond that dries is charged open water only until it dries") {
  SharpSurface sharp;
  // 0.6 m of water, inflow 0.05, over 1: dry at t = 0.6 / 1.95, then land with the ramp. The stretch
  // below ground obeys por dw/dt = q - land (1 + w / dext), an exponential toward w_inf.
  const double S0 = 0.6, q = 0.05, tau = 1.0;
  const wtm::EvapPath p = wtm::evaporation_path(S0, q, tau, OPEN, LAND, POR, true, linear_ramp, 64);
  const double tc = S0 / (OPEN - q), left = tau - tc;
  const double lam = LAND / (POR * DEXT), winf = (q - LAND) * DEXT / LAND;
  const double w1 = winf + (0.0 - winf) * std::exp(-lam * left);
  CHECK(p.stored_end == doctest::Approx(POR * w1).epsilon(1e-6));
  CHECK(p.evaporated == doctest::Approx(S0 + q * tau - POR * w1).epsilon(1e-6));
  CHECK(S0 + q * tau - p.evaporated == doctest::Approx(p.stored_end).epsilon(1e-12));   // conserved
}

TEST_CASE("evaporation path: inflow between the two rates leaves the cell at the surface, evaporating its inflow") {
  SharpSurface sharp;
  const double S0 = 0.6, q = 0.5, tau = 4.0;
  const wtm::EvapPath p = wtm::evaporation_path(S0, q, tau, OPEN, LAND, POR, true, linear_ramp);
  CHECK(p.stored_end == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(p.evaporated == doctest::Approx(S0 + q * tau).epsilon(1e-12));    // 0.6 it held + all of its inflow
  // From below: reaches the surface and stays.
  const wtm::EvapPath r = wtm::evaporation_path(-0.05, q, tau, OPEN, LAND, POR, true, linear_ramp);
  CHECK(r.stored_end == doctest::Approx(0.0).epsilon(1e-9));
}

TEST_CASE("evaporation path: a cell that stays ponded, and one that fills and ponds") {
  SharpSurface sharp;
  const wtm::EvapPath a = wtm::evaporation_path(3.0, 0.5, 1.0, OPEN, LAND, POR, true, linear_ramp);
  CHECK(a.evaporated == doctest::Approx(OPEN).epsilon(1e-12));
  CHECK(a.stored_end == doctest::Approx(1.5).epsilon(1e-12));
  // Starts 0.3 m of water short, inflow above the open-water rate: fills, then ponds at q - open.
  const double S0 = -0.3, q = 2.6, tau = 1.0;
  const wtm::EvapPath b = wtm::evaporation_path(S0, q, tau, OPEN, LAND, POR, true, linear_ramp, 256);
  const double lam = LAND / (POR * DEXT), winf = (q - LAND) * DEXT / LAND, w0 = S0 / POR;
  const double tc = -std::log((0.0 - winf) / (w0 - winf)) / lam;
  CHECK(b.stored_end == doctest::Approx((q - OPEN) * (tau - tc)).epsilon(1e-5));
}

TEST_CASE("evaporation path: no standing water allowed means no switch") {
  SharpSurface sharp;
  // At the surface with inflow between the rates: a lake cell sits; a cell that cannot pond rises at
  // q - land (and the solve's ceiling sheds it).
  const wtm::EvapPath lake = wtm::evaporation_path(0.0, 0.5, 2.0, OPEN, LAND, POR, true, linear_ramp);
  const wtm::EvapPath seep = wtm::evaporation_path(0.0, 0.5, 2.0, OPEN, LAND, POR, false, linear_ramp);
  CHECK(lake.stored_end == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(seep.stored_end == doctest::Approx((0.5 - LAND) * 2.0).epsilon(1e-12));
  CHECK(seep.evaporated == doctest::Approx(LAND * 2.0).epsilon(1e-12));
}

TEST_CASE("evaporation path: more inflow never ends lower, with the model's smooth storage") {
  // This is what gives the solve one answer. Swept across the land rate, the open-water rate and
  // both crossings, from a start above and a start below the surface.
  const auto ramp = [](const double w) { return std::max(0.0, std::min(1.0, 1.0 + w / DEXT)); };
  for (const double S0 : {0.6, 0.0, -0.4})
    for (const bool pond : {true, false}) {
      double last = -1e300;
      for (int k = 0; k <= 4000; k++) {
        const double q = -3.0 + 6.0 * k / 4000.0;
        const wtm::EvapPath p = wtm::evaporation_path(storedVolume(0.0, POR) + S0, q, 1.0, OPEN, LAND, POR, pond, ramp);
        CHECK(p.stored_end >= last - 1e-9);
        CHECK(p.evaporated >= -1e-12);
        last = p.stored_end;
      }
    }
}

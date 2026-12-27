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
#include "runoff_split.hpp"

#include "et_access_ramp.hpp"

#include <cmath>

namespace {
const double OPEN = 2.0, LAND = 0.1, POR = 0.25, DEXT = 8.0;
// No precipitation: the met part of the land rate is 0 and the ramp gates all of it (wtm::land_rate), the rule the
// cases written before 2026-12-26 were written for. The cases with precipitation are at the end.
const double DRY = 0.0;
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
  const wtm::EvapPath p = wtm::evaporation_path(S0, q, tau, OPEN, LAND, DRY, POR, true, linear_ramp, 64);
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
  const wtm::EvapPath p = wtm::evaporation_path(S0, q, tau, OPEN, LAND, DRY, POR, true, linear_ramp);
  CHECK(p.stored_end == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(p.evaporated == doctest::Approx(S0 + q * tau).epsilon(1e-12));    // 0.6 it held + all of its inflow
  // From below: reaches the surface and stays.
  const wtm::EvapPath r = wtm::evaporation_path(-0.05, q, tau, OPEN, LAND, DRY, POR, true, linear_ramp);
  CHECK(r.stored_end == doctest::Approx(0.0).epsilon(1e-9));
}

TEST_CASE("evaporation path: a cell that stays ponded, and one that fills and ponds") {
  SharpSurface sharp;
  const wtm::EvapPath a = wtm::evaporation_path(3.0, 0.5, 1.0, OPEN, LAND, DRY, POR, true, linear_ramp);
  CHECK(a.evaporated == doctest::Approx(OPEN).epsilon(1e-12));
  CHECK(a.stored_end == doctest::Approx(1.5).epsilon(1e-12));
  // Starts 0.3 m of water short, inflow above the open-water rate: fills, then ponds at q - open.
  const double S0 = -0.3, q = 2.6, tau = 1.0;
  const wtm::EvapPath b = wtm::evaporation_path(S0, q, tau, OPEN, LAND, DRY, POR, true, linear_ramp, 256);
  const double lam = LAND / (POR * DEXT), winf = (q - LAND) * DEXT / LAND, w0 = S0 / POR;
  const double tc = -std::log((0.0 - winf) / (w0 - winf)) / lam;
  CHECK(b.stored_end == doctest::Approx((q - OPEN) * (tau - tc)).epsilon(1e-5));
}

TEST_CASE("evaporation path: no standing water allowed means no switch") {
  SharpSurface sharp;
  // At the surface with inflow between the rates: a lake cell sits; a cell that cannot pond rises at
  // q - land (and the solve's ceiling sheds it).
  const wtm::EvapPath lake = wtm::evaporation_path(0.0, 0.5, 2.0, OPEN, LAND, DRY, POR, true, linear_ramp);
  const wtm::EvapPath seep = wtm::evaporation_path(0.0, 0.5, 2.0, OPEN, LAND, DRY, POR, false, linear_ramp);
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
        const wtm::EvapPath p = wtm::evaporation_path(storedVolume(0.0, POR) + S0, q, 1.0, OPEN, LAND, DRY, POR, pond, ramp);
        CHECK(p.stored_end >= last - 1e-9);
        CHECK(p.evaporated >= -1e-12);
        last = p.stored_end;
      }
    }
}

// ---- the straight-line ramp: the path below ground written down (wtm::LineRamp) ----

namespace {
// The same line as a function of the water table, for the STEPPED path: an independent integrator.
// It is the model's own etAccessRampLine (the shape the shipped model takes under
// evaporation.extinction.shape: line), so this case also holds that function and wtm::LineRamp together.
struct LineAsFunction {
  double por;
  double operator()(const double w) const { return wtm::etAccessRampLine(w, DEXT, por); }
};
}  // namespace

TEST_CASE("depth ramp: the line is 0 at the extinction depth, 1 at the surface, straight in stored water; the config's shape is the one used") {
  for (const double por : {0.1, 0.25, 0.5}) {
    const double vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por);
    CHECK(wtm::etAccessRampLine(0.0, DEXT, por) == 1.0);
    CHECK(wtm::etAccessRampLine(0.3, DEXT, por) == 1.0);
    CHECK(wtm::etAccessRampLine(-DEXT, DEXT, por) == 0.0);
    CHECK(wtm::etAccessRampLine(-DEXT - 2.0, DEXT, por) == 0.0);
    CHECK(wtm::etAccessRampLine(-1e-9, DEXT, por) == doctest::Approx(1.0).epsilon(1e-8));          // no jump at the surface
    CHECK(wtm::etAccessRampLine(-DEXT + 1e-9, DEXT, por) == doctest::Approx(0.0).epsilon(0).scale(1.0).epsilon(1e-8));   // nor at the extinction depth
    // straight in stored water: equal steps of stored water are equal steps of the ramp, through the storage corner too
    for (const double share : {0.001, 0.2, 0.5, 0.9, 0.9999}) {
      const double w = wtdFromStoredVolume(vx + share * (vs - vx), por);
      CHECK(wtm::etAccessRampLine(w, DEXT, por) == doctest::Approx(share).epsilon(1e-11));
    }
    // and, away from the last centimeter, straight in depth to the 0.2 % the header states
    CHECK(wtm::etAccessRampLine(-4.0, DEXT, por) == doctest::Approx(0.5).epsilon(0).scale(1.0).epsilon(vs / (vs - vx)));
  }
  const wtm::DepthRamp saved = wtm::g_depth_ramp;
  wtm::g_depth_ramp = wtm::DepthRamp::curve;
  CHECK(wtm::depthRamp(-2.0, DEXT, POR) == wtm::etAccessRampCurve(-2.0, DEXT));
  wtm::g_depth_ramp = wtm::DepthRamp::line;
  CHECK(wtm::depthRamp(-2.0, DEXT, POR) == wtm::etAccessRampLine(-2.0, DEXT, POR));
  CHECK(wtm::etAccessRampCurve(-2.0, DEXT) - wtm::etAccessRampLine(-2.0, DEXT, POR) > 0.05);   // guard: the shapes do differ here
  wtm::g_depth_ramp = saved;
}

TEST_CASE("evaporation path, line ramp: the written path is the stepped path of the same line") {
  // What is tested: the closed forms. Against: Runge-Kutta steps through the same ramp, which know
  // nothing of exponentials or logarithms. The stepped path is held to PATH_TOL a step, and its
  // estimate is too small by up to 17 times where a step leaves the storage corner
  // (benchmark/red_lakes/results_path_why.txt), so the two may differ by 100 x PATH_TOL.
  const double yr = 1.0;
  double       worst = 0.0;
  long         n = 0, reached = 0, went_dry = 0;
  for (const double por : {0.1, 0.25, 0.5}) {
    const double vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por);
    for (const double tau : {0.4 * yr, 1.0 * yr, 7.0 * yr, 60.0 * yr})
      for (const double w0 : {-12.0, -8.5, -8.0, -7.9, -4.0, -1.0, -0.1, -0.011, -0.004, -1e-6, 0.0})
        for (int b = -30; b <= 30; b++) {
          const double q = LAND * (1.0 + b / 6.0) + (b % 5) * 1e-9;
          const double s0 = storedVolume(w0, por);
          const wtm::EvapPath exact   = wtm::evaporation_path(s0, q, tau, OPEN, LAND, DRY, por, false, wtm::LineRamp{DEXT});
          const wtm::EvapPath stepped = wtm::evaporation_path(s0, q, tau, OPEN, LAND, DRY, por, false, LineAsFunction{por}, 64);
          worst = std::max({worst, std::fabs(exact.stored_end - stepped.stored_end), std::fabs(exact.evaporated - stepped.evaporated)});
          CHECK(exact.stored_end == doctest::Approx(stepped.stored_end).epsilon(0).scale(1.0).epsilon(100.0 * wtm::PATH_TOL));
          CHECK(exact.evaporated == doctest::Approx(stepped.evaporated).epsilon(0).scale(1.0).epsilon(100.0 * wtm::PATH_TOL));
          CHECK((exact.at_surface >= 0.0) == (stepped.at_surface >= 0.0));
          n++; reached += (exact.at_surface > 0.0); went_dry += (s0 > vx && exact.stored_end < vx);
          (void)vs;
        }
  }
  MESSAGE("line ramp: " << n << " paths; largest difference from the stepped path " << worst << " m; " << reached
                        << " reached the surface, " << went_dry << " fell through the extinction depth");
  CHECK(reached > 100);     // guard: the sweep does cross both switches
  CHECK(went_dry > 100);
}

TEST_CASE("evaporation path, line ramp: a stage taken whole is the stage taken in two parts") {
  // An IDENTITY of an exact path, and one a stepped path does not have: stop anywhere, go on from
  // there, and land where the whole stage lands, with the same evaporation. It crosses the
  // switches wherever they fall, in either part.
  double worst = 0.0;
  long   n = 0;
  for (const double por : {0.1, 0.25})
    for (const double tau : {1.0, 9.0, 80.0})
      for (const double w0 : {-12.0, -8.0, -5.0, -0.3, -0.005, 0.0})
        for (int b = -12; b <= 24; b++)
          for (const double cut : {0.013, 0.5, 0.97}) {
            const double        q = LAND * b / 6.0 + 1e-7, s0 = storedVolume(w0, por);
            const wtm::EvapPath whole = wtm::evaporation_path(s0, q, tau, OPEN, LAND, DRY, por, false, wtm::LineRamp{DEXT});
            const wtm::EvapPath one   = wtm::evaporation_path(s0, q, cut * tau, OPEN, LAND, DRY, por, false, wtm::LineRamp{DEXT});
            const wtm::EvapPath two   = wtm::evaporation_path(one.stored_end, q, (1.0 - cut) * tau, OPEN, LAND, DRY, por, false, wtm::LineRamp{DEXT});
            const double scale = 1.0 + std::fabs(s0) + std::fabs(q) * tau;
            worst = std::max({worst, std::fabs(two.stored_end - whole.stored_end) / scale,
                              std::fabs(one.evaporated + two.evaporated - whole.evaporated) / scale});
            n++;
          }
  MESSAGE("line ramp: " << n << " stages cut in two; largest difference, as a fraction of the water in play: " << worst);
  CHECK(worst < 1e-12);     // rounding of a handful of operations; the stepped path's is PATH_TOL
}

TEST_CASE("evaporation path, line ramp: the balance level, the two arrival times, and the water budget") {
  const double por = POR, vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por), span = vs - vx, T = span / LAND;
  const wtm::LineRamp line{DEXT};
  // (1) An inflow between nothing and the land rate: the cell goes to where evaporation equals it.
  for (const double share : {0.1, 0.5, 0.9})
    for (const double w0 : {-7.0, -0.2}) {
      const wtm::EvapPath p = wtm::evaporation_path(storedVolume(w0, por), share * LAND, 60.0 * T, OPEN, LAND, DRY, por, false, line);
      CHECK(p.stored_end == doctest::Approx(vx + share * span).epsilon(1e-12));
      CHECK(p.at_surface < 0.0);
    }
  // (2) After one time T the distance to that level is 1/e of what it was.
  {
    const double s0 = storedVolume(-6.0, por), eq = vx + 0.5 * span;
    const wtm::EvapPath p = wtm::evaporation_path(s0, 0.5 * LAND, T, OPEN, LAND, DRY, por, false, line);
    CHECK((p.stored_end - eq) / (s0 - eq) == doctest::Approx(std::exp(-1.0)).epsilon(1e-12));
  }
  // (3) More than the land rate: the surface is reached at T ln((eq - s0) / (eq - vs)), and a stage
  //     of exactly that length ends exactly on it.
  {
    const double q = 1.5 * LAND, s0 = storedVolume(-3.0, por), eq = vx + span * q / LAND, t_hit = T * std::log((eq - s0) / (eq - vs));
    const wtm::EvapPath longer = wtm::evaporation_path(s0, q, 3.0 * t_hit, OPEN, LAND, DRY, por, false, line);
    CHECK(longer.at_surface == doctest::Approx(t_hit).epsilon(1e-12));
    CHECK(longer.stored_end == doctest::Approx(vs + (q - LAND) * 2.0 * t_hit).epsilon(1e-12));   // no pond allowed: it rises at q - land
    const wtm::EvapPath pond = wtm::evaporation_path(s0, q, 3.0 * t_hit, OPEN, LAND, DRY, por, true, line);
    CHECK(pond.stored_end == vs);                          // between the land and the open-water rate: it sits
    CHECK(pond.evaporated == doctest::Approx(q * 3.0 * t_hit - (vs - s0)).epsilon(1e-12));
  }
  // (4) Losing water: the extinction depth is reached at T ln((s0 - eq) / (vx - eq)); below it the
  //     cell falls in a straight line and evaporates nothing more.
  {
    const double q = -0.4 * LAND, s0 = storedVolume(-2.0, por), eq = vx + span * q / LAND, t_hit = T * std::log((s0 - eq) / (vx - eq));
    const wtm::EvapPath at  = wtm::evaporation_path(s0, q, t_hit, OPEN, LAND, DRY, por, false, line);
    const wtm::EvapPath on  = wtm::evaporation_path(s0, q, t_hit + 5.0, OPEN, LAND, DRY, por, false, line);
    CHECK(at.stored_end == doctest::Approx(vx).epsilon(1e-13));
    CHECK(on.stored_end == doctest::Approx(vx + q * 5.0).epsilon(1e-12));
    CHECK(on.evaporated == doctest::Approx(at.evaporated).epsilon(1e-12));
    // and back: from below the extinction depth a gaining cell rises straight to it, then along the ramp
    const wtm::EvapPath up = wtm::evaporation_path(vx - 0.3, 0.5 * LAND, 0.3 / (0.5 * LAND), OPEN, LAND, DRY, por, false, line);
    CHECK(up.stored_end == doctest::Approx(vx).epsilon(1e-13));
    CHECK(up.evaporated == doctest::Approx(0.0).epsilon(0).scale(1.0).epsilon(1e-14));
  }
  // (5) The budget of every path with no pond: what came in, less what is stored, was evaporated;
  //     and evaporation is never negative and never more than the land rate for the whole stage.
  for (const double w0 : {-11.0, -8.0, -3.0, -0.004, 0.0})
    for (int b = -10; b <= 20; b++) {
      const double q = LAND * b / 5.0, tau = 13.0, s0 = storedVolume(w0, por);
      const wtm::EvapPath p = wtm::evaporation_path(s0, q, tau, OPEN, LAND, DRY, por, false, line);
      CHECK(p.evaporated == doctest::Approx(q * tau - (p.stored_end - s0)).epsilon(0).scale(1.0).epsilon(1e-12));
      CHECK(p.evaporated >= -1e-14);
      CHECK(p.evaporated <= LAND * tau * (1.0 + 1e-12));
    }
}

TEST_CASE("evaporation path, line ramp: more inflow never ends lower, and the end does not jump") {
  // Across both switches and the balance level, with the model's smooth storage.
  for (const double w0 : {-9.0, -8.0, -4.0, -0.006, 0.0})
    for (const bool pondable : {false, true}) {
      double prev = -1e300, biggest_step = 0.0;
      const double tau = 6.0, dq = 4.0 * LAND / 4000.0;
      for (int b = 0; b <= 4000; b++) {
        const double q = -1.0 * LAND + b * dq + (pondable ? OPEN - LAND : 0.0) * (b > 3000 ? (b - 3000) / 1000.0 : 0.0);
        const wtm::EvapPath p = wtm::evaporation_path(storedVolume(w0, POR), q, tau, OPEN, LAND, DRY, POR, pondable, wtm::LineRamp{DEXT});
        if (b > 0) { CHECK(p.stored_end >= prev - 1e-13); biggest_step = std::max(biggest_step, p.stored_end - prev); }
        prev = p.stored_end;
      }
      CHECK(biggest_step <= 30.0 * dq * tau);   // the end moves by no more than the inflow's own change over the stage, with room for the open-water sweep
    }
}


// THE BVP'S EVAPORATION IS THE PATH'S (run.type: bvp; wtm::steady_evaporation). An IDENTITY: a path
// started at stored water V with an inflow equal to steady_evaporation(V) neither rises nor falls, and evaporates
// that inflow over the whole stage, for any stage length. And a cell given a little more (less) than that rate
// rises (falls), so the steady rate is the balance and not merely a level the path passes through. The slope is
// the rate's own derivative. With the model's smooth storage, on every part of the line and at its two ends.
TEST_CASE("evaporation path, line ramp: the steady rate is where the path stands still") {
  const wtm::LineRamp line{DEXT};
  for (const double por : {0.05, 0.25, 0.4})
    for (const double w : {-12.0, -8.0, -7.999, -5.0, -1.5, -0.3, -0.009, -0.001, 0.0}) {
      const double                 v = storedVolume(w, por);
      const wtm::SteadyEvaporation e = wtm::steady_evaporation(v, LAND, DRY, por, line);
      CHECK(e.rate >= 0.0);
      CHECK(e.rate <= LAND);
      for (const double tau : {1.0, 1.0e3, 3.0e7}) {
        const wtm::EvapPath p = wtm::evaporation_path(v, e.rate, tau, OPEN, LAND, DRY, por, false, line);
        CHECK(p.stored_end == doctest::Approx(v).epsilon(0).scale(1.0).epsilon(1e-12 * (1.0 + e.rate * tau)));
        CHECK(p.evaporated == doctest::Approx(e.rate * tau).epsilon(1e-10));
      }
      if (w > -DEXT && w < 0.0) {   // on the line: a little more inflow rises, a little less falls
        const double dq = 1e-3 * LAND, tau = 1.0e3;
        CHECK(wtm::evaporation_path(v, e.rate + dq, tau, OPEN, LAND, DRY, por, false, line).stored_end > v);
        CHECK(wtm::evaporation_path(v, e.rate - dq, tau, OPEN, LAND, DRY, por, false, line).stored_end < v);
        const double dv = 1e-7, up = wtm::steady_evaporation(v + dv, LAND, DRY, por, line).rate,
                     dn = wtm::steady_evaporation(v - dv, LAND, DRY, por, line).rate;
        CHECK(e.slope == doctest::Approx((up - dn) / (2.0 * dv)).epsilon(1e-6));
      }
    }
}

// ---- THE RAMP GATES ONLY THE DEFICIT (Andy's July rule, 896ab5cb, awickert/WTM#4; restored 2026-12-26) ----
//
// Below ground a cell evaporates min(L, P) + (L - P)_+ A: what its precipitation meets at any depth, and only the
// rest by the depth ramp (wtm::land_rate). Each case below is written in the closed form the rule gives, so each
// fails on the rule of 2026-12-19 to 2026-12-26, which ramped all of L (L A). With the sharp surface, as above.

TEST_CASE("deficit ramp: a humid cell (P > L) below the extinction depth evaporates L, not nothing") {
  SharpSurface sharp;
  const double P = 3.0 * LAND, por = POR, vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por);
  const wtm::LineRamp line{DEXT};
  CHECK(wtm::land_rate(LAND, P).met == LAND);
  CHECK(wtm::land_rate(LAND, P).deficit == 0.0);
  // (1) Losing (inflow below L): from 12 m down it falls in a straight line at q - L and evaporates L the whole stage.
  {
    const double q = 0.4 * LAND, tau = 9.0, s0 = storedVolume(-12.0, por);
    const wtm::EvapPath p = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, line);
    CHECK(p.evaporated == doctest::Approx(LAND * tau).epsilon(1e-12));
    CHECK(p.stored_end == doctest::Approx(s0 + (q - LAND) * tau).epsilon(1e-12));
  }
  // (2) Gaining: from 12 m down it rises at q - L the whole way, through the extinction depth and the ramp, and reaches
  //     the surface at (V_s - V_0) / (q - L); evaporation is L until then.
  {
    const double q = 1.5 * LAND, s0 = storedVolume(-12.0, por), t_hit = (vs - s0) / (q - LAND);
    const wtm::EvapPath p = wtm::evaporation_path(s0, q, 2.0 * t_hit, OPEN, LAND, P, por, false, line);
    CHECK(p.at_surface == doctest::Approx(t_hit).epsilon(1e-12));
    CHECK(p.evaporated == doctest::Approx(LAND * 2.0 * t_hit).epsilon(1e-12));
    CHECK(p.stored_end == doctest::Approx(vs + (q - LAND) * t_hit).epsilon(1e-12));   // no pond allowed: on at q - L
  }
  // (3) The steady rate is L at every depth, and the path stands still on it.
  for (const double w : {-20.0, -8.0, -3.0, 0.0}) {
    const wtm::SteadyEvaporation e = wtm::steady_evaporation(storedVolume(w, por), LAND, P, por, line);
    CHECK(e.rate == doctest::Approx(LAND).epsilon(1e-15));
    CHECK(e.slope == 0.0);
  }
  (void)vx;
}

TEST_CASE("deficit ramp: an arid cell (L > P) clamps: its own rain holds it at the extinction depth") {
  SharpSurface sharp;
  const double P = 0.4 * LAND, por = POR, vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por), span = vs - vx;
  const double D = LAND - P, T = span / D;
  const wtm::LineRamp line{DEXT};
  CHECK(wtm::land_rate(LAND, P).met == P);
  CHECK(wtm::land_rate(LAND, P).deficit == doctest::Approx(D).epsilon(1e-15));
  // (1) Fed only its own rain (q = P): the balance level is the extinction depth itself. From 2 m down it falls towards
  //     it as exp(-t / T), T = span / (L - P), and never through it; the July rule's clamp.
  {
    const double s0 = storedVolume(-2.0, por), tau = 3.0 * T;
    const wtm::EvapPath p = wtm::evaporation_path(s0, P, tau, OPEN, LAND, P, por, false, line);
    CHECK(p.stored_end == doctest::Approx(vx + (s0 - vx) * std::exp(-3.0)).epsilon(1e-12));
    CHECK(p.evaporated == doctest::Approx(P * tau - (p.stored_end - s0)).epsilon(1e-12));
    // and below the extinction depth on its own rain it stays where it is, evaporating P
    const wtm::EvapPath deep = wtm::evaporation_path(storedVolume(-15.0, por), P, tau, OPEN, LAND, P, por, false, line);
    CHECK(deep.stored_end == doctest::Approx(storedVolume(-15.0, por)).epsilon(1e-12));
    CHECK(deep.evaporated == doctest::Approx(P * tau).epsilon(1e-12));
  }
  // (2) The balance level for an inflow between P and L: V_x + span (q - P) / (L - P).
  for (const double share : {0.1, 0.5, 0.9}) {
    const double q = P + share * D;
    const wtm::EvapPath p = wtm::evaporation_path(storedVolume(-7.0, por), q, 60.0 * T, OPEN, LAND, P, por, false, line);
    CHECK(p.stored_end == doctest::Approx(vx + share * span).epsilon(1e-12));
  }
  // (3) Losing below P (water taken laterally): it reaches the extinction depth at T ln((s0 - eq) / (vx - eq)), and
  //     below it falls in a straight line at q - P, evaporating P.
  {
    const double q = 0.2 * P, s0 = storedVolume(-2.0, por), eq = vx + span * (q - P) / D, t_hit = T * std::log((s0 - eq) / (vx - eq));
    const wtm::EvapPath at = wtm::evaporation_path(s0, q, t_hit, OPEN, LAND, P, por, false, line);
    const wtm::EvapPath on = wtm::evaporation_path(s0, q, t_hit + 5.0, OPEN, LAND, P, por, false, line);
    CHECK(at.stored_end == doctest::Approx(vx).epsilon(1e-13));
    CHECK(on.stored_end == doctest::Approx(vx + (q - P) * 5.0).epsilon(1e-12));
    CHECK(on.evaporated == doctest::Approx(at.evaporated + P * 5.0).epsilon(1e-12));
  }
  // (4) The steady rate: P at and below the extinction depth, L at the surface, the line between.
  CHECK(wtm::steady_evaporation(storedVolume(-12.0, por), LAND, P, por, line).rate == doctest::Approx(P).epsilon(1e-15));
  CHECK(wtm::steady_evaporation(vs, LAND, P, por, line).rate == doctest::Approx(LAND).epsilon(1e-15));
  CHECK(wtm::steady_evaporation(vx + 0.25 * span, LAND, P, por, line).rate == doctest::Approx(P + 0.25 * D).epsilon(1e-12));
  CHECK(wtm::steady_evaporation(vx + 0.25 * span, LAND, P, por, line).slope == doctest::Approx(D / span).epsilon(1e-12));
}

TEST_CASE("deficit ramp: P = L: the land rate at every depth, and nothing for the ramp") {
  SharpSurface sharp;
  const double P = LAND, por = POR;
  const wtm::LineRamp line{DEXT};
  CHECK(wtm::land_rate(LAND, P).met == LAND);
  CHECK(wtm::land_rate(LAND, P).deficit == 0.0);
  for (const double w0 : {-14.0, -8.0, -5.0, -0.5})
    for (const double q : {0.0, 0.5 * LAND, LAND}) {
      const double s0 = storedVolume(w0, por), tau = 4.0;
      const wtm::EvapPath p = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, line);
      CHECK(p.evaporated == doctest::Approx(LAND * tau).epsilon(1e-12));
      CHECK(p.stored_end == doctest::Approx(s0 + (q - LAND) * tau).epsilon(1e-12));
      CHECK(wtm::steady_evaporation(s0, LAND, P, por, line).rate == doctest::Approx(LAND).epsilon(1e-15));
    }
}

TEST_CASE("deficit ramp: with precipitation, the written path is still the stepped path, a stage cut in two is the stage whole, and the steady rate stands still") {
  // The identities of the line ramp above, again with the met part not zero: from none of the land rate to more than all
  // of it. The stepped path (Runge-Kutta through LineAsFunction) knows nothing of the closed forms.
  double worst_step = 0.0, worst_cut = 0.0;
  long   n = 0, reached = 0, went_dry = 0;
  for (const double pshare : {0.25, 0.7, 1.0, 1.6})
    for (const double por : {0.1, 0.25}) {
      const double P = pshare * LAND, vx = storedVolume(-DEXT, por);
      for (const double tau : {1.0, 7.0, 60.0})
        for (const double w0 : {-12.0, -8.0, -7.9, -4.0, -0.1, -0.004, 0.0})
          for (int b = -18; b <= 18; b++) {
            const double q = LAND * (1.0 + b / 6.0) + (b % 5) * 1e-9, s0 = storedVolume(w0, por);
            const wtm::EvapPath exact   = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, wtm::LineRamp{DEXT});
            const wtm::EvapPath stepped = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, LineAsFunction{por}, 64);
            worst_step = std::max({worst_step, std::fabs(exact.stored_end - stepped.stored_end), std::fabs(exact.evaporated - stepped.evaporated)});
            CHECK(exact.stored_end == doctest::Approx(stepped.stored_end).epsilon(0).scale(1.0).epsilon(100.0 * wtm::PATH_TOL));
            CHECK(exact.evaporated == doctest::Approx(stepped.evaporated).epsilon(0).scale(1.0).epsilon(100.0 * wtm::PATH_TOL));
            const wtm::EvapPath one = wtm::evaporation_path(s0, q, 0.37 * tau, OPEN, LAND, P, por, false, wtm::LineRamp{DEXT});
            const wtm::EvapPath two = wtm::evaporation_path(one.stored_end, q, 0.63 * tau, OPEN, LAND, P, por, false, wtm::LineRamp{DEXT});
            const double scale = 1.0 + std::fabs(s0) + std::fabs(q) * tau;
            worst_cut = std::max({worst_cut, std::fabs(two.stored_end - exact.stored_end) / scale,
                                  std::fabs(one.evaporated + two.evaporated - exact.evaporated) / scale});
            CHECK(exact.evaporated == doctest::Approx(q * tau - (exact.stored_end - s0)).epsilon(0).scale(1.0).epsilon(1e-12));
            n++; reached += (exact.at_surface > 0.0); went_dry += (s0 > vx && exact.stored_end < vx);
          }
      for (const double w : {-12.0, -8.0, -5.0, -0.3, -0.001, 0.0}) {
        const double v = storedVolume(w, por);
        const wtm::SteadyEvaporation e = wtm::steady_evaporation(v, LAND, P, por, wtm::LineRamp{DEXT});
        const wtm::EvapPath p = wtm::evaporation_path(v, e.rate, 1.0e3, OPEN, LAND, P, por, false, wtm::LineRamp{DEXT});
        CHECK(p.stored_end == doctest::Approx(v).epsilon(0).scale(1.0).epsilon(1e-12 * (1.0 + e.rate * 1.0e3)));
        CHECK(p.evaporated == doctest::Approx(e.rate * 1.0e3).epsilon(1e-10));
      }
    }
  MESSAGE("deficit ramp: " << n << " paths; largest difference from the stepped path " << worst_step << " m; stage cut in two "
                           << worst_cut << " of the water in play; " << reached << " reached the surface, " << went_dry
                           << " fell through the extinction depth");
  CHECK(worst_cut < 1e-12);
  CHECK(reached > 100);   // guard: the sweep crosses both switches
  CHECK(went_dry > 20);
}

// ---- THE MET PART IS THE RAIN THAT REACHES THE GROUND (Andy, 2026-12-26: "ET should apply only to what
// infiltrates"; wtm::split_rain under runoff_ratio_of: precipitation) ----
// A cell below the extinction depth with a runoff ratio r > 0 and L > (1 - r) P: its met part is (1 - r) P, not
// min(L, P), and on exactly that inflow its path stands still and evaporates it. The model-level check of the same
// rule, through the model's own call, is tests/met_below_extinction.
TEST_CASE("deficit ramp: below the extinction depth the met part is (1 - r) P, the rain that reaches the ground") {
  SharpSurface sharp;
  const double P = 0.5, L = 0.4, r = 0.5, por = POR;   // (1 - r) P = 0.25 < L < P
  const auto   by_rain = wtm::RunoffOf::precipitation;
  const double Pg = wtm::split_rain(P, L, r, by_rain).met;
  CHECK(Pg == doctest::Approx(0.25).epsilon(1e-15));
  CHECK(wtm::split_rain(P, L, 0.0, by_rain).met == P);          // no runoff ratio: all of it
  CHECK(wtm::split_rain(-0.1, L, r, by_rain).met == -0.1);      // no rain: nothing is split off (as build_cell)
  const wtm::LandRate lr = wtm::land_rate(L, Pg);
  CHECK(lr.met == doctest::Approx((1.0 - r) * P).epsilon(1e-15));
  CHECK(lr.met < wtm::land_rate(L, P).met);                 // guard: the raw P would meet more (0.4)
  const double s0 = storedVolume(-12.0, por), tau = 10.0;
  const wtm::EvapPath p = wtm::evaporation_path(s0, Pg, tau, OPEN, L, Pg, por, false, wtm::LineRamp{DEXT});
  CHECK(p.evaporated == doctest::Approx((1.0 - r) * P * tau).epsilon(1e-12));
  CHECK(p.stored_end == doctest::Approx(s0).epsilon(1e-12));
}

// ---- UNMET ET (Andy, 2026-12-26: "yes record it") ----
// Below ground a cell evaporates min(L, P_met) + (L - P_met)_+ A; the unmet ET is the rest of its land rate,
// (L - P_met)_+ (1 - A): the demand the extinction depth turned off. It is not water and enters no balance. The path
// makes it piece by piece with the evaporation (EvapPath::unmet), so that the two cannot disagree.
// Each case with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one object:
//   RATE      (1) LandRate::at and LandRate::unmet at one A; (2) the same two; (3) yes: met + unmet = L per cell.
//   IDENTITY  (1) the path's evaporated and unmet, made on the same pieces; (2) both from the returned EvapPath;
//             (3) yes: a path that stays below ground has unmet + evaporated = L tau, whatever its pieces.
//   INTEGRAL  (1) the path's unmet; (2) the same, against the closed-form integral of D (1 - A(V(t))) dt on the ramp,
//             written from the exponential and not from the path's own arithmetic; (3) yes.
//   DEEP      (1) the path's unmet below the extinction depth; (2) the same; (3) yes: (L - P_met) tau, with P_met
//             (1 - r) P from wtm::split_rain. With the raw P it reads (L - min(L, P)) tau.
//   ELSEWHERE a guard that the identity can see where unmet is made: the unmet a reader would make from the END state,
//             D (1 - A(V_end)) tau, breaks it on a path that moves along the ramp.
TEST_CASE("unmet ET: met + unmet is the land rate, below ground, cell by cell and along the path") {
  SharpSurface sharp;
  // RATE: the per-cell identity, at every share of the ramp, for P below, at and above L, and with the met part the
  // runoff split gives.
  for (const double L : {0.1, 0.4, 1.3})
    for (const double P : {0.0, 0.05, 0.4, 2.0})
      for (const double r : {0.0, 0.3})
        for (const double A : {0.0, 0.2, 0.5, 0.999, 1.0}) {
          const double        Pm = wtm::split_rain(P, L, r, wtm::RunoffOf::precipitation).met;
          const wtm::LandRate lr = wtm::land_rate(L, Pm);
          CHECK(lr.at(A) + lr.unmet(A) == doctest::Approx(L).epsilon(1e-15));
          CHECK(lr.unmet(A) >= 0.0);
          CHECK(lr.unmet(1.0) == 0.0);   // at the surface nothing is turned off
        }
  // IDENTITY over a sweep of paths, and how many of them stayed below ground (the ones it holds for).
  const wtm::LineRamp line{DEXT};
  long   below = 0, reached = 0;
  double worst = 0.0;
  for (const double pshare : {0.0, 0.25, 0.7, 1.0, 1.6})
    for (const double por : {0.1, 0.25}) {
      const double P = pshare * LAND;
      for (const double tau : {1.0, 7.0, 60.0})
        for (const double w0 : {-12.0, -8.0, -7.9, -4.0, -0.1, -0.004})
          for (int b = -18; b <= 18; b++) {
            const double q = LAND * (1.0 + b / 6.0), s0 = storedVolume(w0, por);
            const wtm::EvapPath p = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, line);
            CHECK(p.unmet >= -1e-15 * LAND * tau);
            CHECK(p.unmet <= LAND * tau * (1.0 + 1e-15));
            if (p.at_surface < 0.0 && p.stored_end < storedVolume(0.0, por)) {
              below++;
              const double off = std::fabs(p.unmet + p.evaporated - LAND * tau) / (LAND * tau);
              worst = std::max(worst, off);
              CHECK(off < 1e-13);
            } else {
              reached++;
            }
            // the stepped path (Runge-Kutta, an independent integrator) makes the same unmet
            const wtm::EvapPath st = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, LineAsFunction{por}, 64);
            CHECK(p.unmet == doctest::Approx(st.unmet).epsilon(0).scale(1.0).epsilon(100.0 * wtm::PATH_TOL));
          }
    }
  MESSAGE("unmet ET: " << below << " paths stayed below ground (largest |unmet + evaporated - L tau| / L tau " << worst
                       << "), " << reached << " reached the surface");
  CHECK(below > 300);   // guard: the identity was held on many paths
  CHECK(reached > 100);
  // INTEGRAL: on the ramp from 3 m down, fed a little more than its rain, the stored water goes as
  // V(t) = eq + (V0 - eq) e^{-t/T}; the unmet is D (tau - integral of (V - V_x) / span dt).
  {
    const double P = 0.4 * LAND, por = POR, vs = storedVolume(0.0, por), vx = storedVolume(-DEXT, por), span = vs - vx;
    const double D = LAND - P, T = span / D, q = P + 0.3 * D, eq = vx + span * (q - P) / D;
    const double s0 = storedVolume(-3.0, por), tau = 2.0 * T;
    const wtm::EvapPath p = wtm::evaporation_path(s0, q, tau, OPEN, LAND, P, por, false, line);
    const double integral_V = (eq - vx) * tau + (s0 - eq) * T * (1.0 - std::exp(-tau / T));
    const double want = D * (tau - integral_V / span);
    CHECK(p.unmet == doctest::Approx(want).epsilon(1e-12));
    // ELSEWHERE: the same column made from the end state alone breaks the identity by a share it can see
    const double from_end = D * (1.0 - (p.stored_end - vx) / span) * tau;
    CHECK(std::fabs(from_end + p.evaporated - LAND * tau) > 1e-3 * LAND * tau);
    MESSAGE("unmet ET from the end state alone misses L tau by " << std::fabs(from_end + p.evaporated - LAND * tau) / (LAND * tau)
                                                                 << " of it; the path's by "
                                                                 << std::fabs(p.unmet + p.evaporated - LAND * tau) / (LAND * tau));
  }
  // At and above the surface nothing is turned off: a pond, and a cell sitting at its surface.
  {
    const wtm::EvapPath pond = wtm::evaporation_path(0.6, 0.05, 0.2, OPEN, LAND, DRY, POR, true, line);
    CHECK(pond.stored_end > storedVolume(0.0, POR));   // guard: it stayed a pond
    CHECK(pond.unmet == 0.0);
    const wtm::EvapPath sits = wtm::evaporation_path(storedVolume(0.0, POR), 0.5, 4.0, OPEN, LAND, DRY, POR, true, line);
    CHECK(sits.unmet == 0.0);
  }
}

TEST_CASE("unmet ET: below the extinction depth it is (L - P_met) tau, with P_met the rain that reaches the ground") {
  SharpSurface sharp;
  const double P = 0.5, L = 0.4, r = 0.5, por = POR;   // (1 - r) P = 0.25 < L < P: tests/met_below_extinction's numbers
  const double Pg = wtm::split_rain(P, L, r, wtm::RunoffOf::precipitation).met;
  const double s0 = storedVolume(-12.0, por), tau = 10.0;
  const wtm::EvapPath p = wtm::evaporation_path(s0, Pg, tau, OPEN, L, Pg, por, false, wtm::LineRamp{DEXT});
  CHECK(p.unmet == doctest::Approx((L - (1.0 - r) * P) * tau).epsilon(1e-12));
  CHECK(p.unmet + p.evaporated == doctest::Approx(L * tau).epsilon(1e-15));
  // guard: with the raw P the unmet would be nothing here, so the case can tell the two apart
  const wtm::EvapPath raw = wtm::evaporation_path(s0, Pg, tau, OPEN, L, P, por, false, wtm::LineRamp{DEXT});
  CHECK(raw.unmet == 0.0);
}

TEST_CASE("unmet ET where the stored water stands still (run.type: bvp): the steady rate's, and the path's") {
  // (1) SteadyEvaporation::unmet; (2) the same, and the unmet of a path that stands still on the steady rate; (3) yes.
  SharpSurface sharp;
  const wtm::LineRamp line{DEXT};
  for (const double pshare : {0.0, 0.4, 1.0, 1.6})
    for (const double w : {-12.0, -8.0, -5.0, -0.3, 0.0, 0.2}) {
      const double P = pshare * LAND, v = storedVolume(w, POR);
      const wtm::SteadyEvaporation e = wtm::steady_evaporation(v, LAND, P, POR, line);
      CHECK(e.rate + e.unmet == doctest::Approx(LAND).epsilon(1e-15));
      if (w >= 0.0) CHECK(e.unmet == 0.0);
      const wtm::EvapPath p = wtm::evaporation_path(v, e.rate, 1.0e3, OPEN, LAND, P, POR, false, line);
      CHECK(p.unmet == doctest::Approx(e.unmet * 1.0e3).epsilon(0).scale(1.0).epsilon(1e-10 * LAND * 1.0e3));
    }
}

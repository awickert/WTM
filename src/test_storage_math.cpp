// Unit tests for the effective-storativity math (src/update_effective_storativity.{hpp,cpp}):
// storedVolume V(wtd), its tangent specificYield = dV/dwtd, and updateEffectiveStorativity (the
// SECANT of V used by the backward-Euler storage term). These are the functions at the heart of the
// water (volume) formulation -- and the surface transition in V is what drives the adaptive MAX-norm
// cold-start spike investigated in GH awickert/WTM#13, so pinning the contract here is well-motivated.
//
// Pure math (no MPI); compiled into test_dmda.x alongside the DMDA tests and run by
// tests/run_unit_tests.sh. doctest's main + PetscInitialize live in test_dmda_gather.cpp; this TU only
// registers TEST_CASEs.
//
// Contract (smoothed absolute-value form, smoothing width eps = g_storativity_surface_smoothing_width):
//   V(wtd)  = 0.5*( wtd*(1+phi) + sqrt(wtd^2 + eps^2)*(1-phi) )
//   Sy(wtd) = dV/dwtd = 0.5*( (1+phi) + wtd*(1-phi)/sqrt(wtd^2 + eps^2) )
//   -> slope phi far below the surface (wtd << 0), slope 1 far above (wtd >> 0, ponded water),
//      a smooth transition of half-width ~eps across wtd = 0.

#include "doctest.h"
#include "update_effective_storativity.hpp"
#include "tr_bdf2_coefficients.hpp"   // trbdf2::GAMMA, the first stage the estimate extrapolates from

#include <cmath>
#include <initializer_list>

namespace {

// Central finite difference of storedVolume -- the independent check that specificYield is its tangent.
double fd_dV(double wtd, double phi, double h = 1e-6) {
  return (storedVolume(wtd + h, phi) - storedVolume(wtd - h, phi)) / (2.0 * h);
}

// Restore the smoothing-width global on scope exit so a case that perturbs it cannot leak into later cases.
struct SmoothingWidthGuard {
  double saved;
  SmoothingWidthGuard() : saved(g_storativity_surface_smoothing_width) {}
  ~SmoothingWidthGuard() { g_storativity_surface_smoothing_width = saved; }
};

}  // namespace

TEST_CASE("storedVolume: asymptotic slopes, surface reference, monotonicity") {
  const double eps = g_storativity_surface_smoothing_width;  // default 0.01
  for (double phi : {0.05, 0.25, 0.40}) {
    // Far below the surface: V ~ phi*wtd (specific-yield storage). Far above: V ~ wtd (ponded, slope 1).
    CHECK(storedVolume(-100.0, phi) == doctest::Approx(phi * -100.0).epsilon(1e-6));
    CHECK(storedVolume(100.0, phi) == doctest::Approx(100.0).epsilon(1e-6));
    // Surface reference: V(0) = 0.5*eps*(1-phi) (small positive, the smoothed corner).
    CHECK(storedVolume(0.0, phi) == doctest::Approx(0.5 * eps * (1.0 - phi)));
    // Strictly increasing in wtd (physical: adding head never removes stored water).
    double prev = storedVolume(-50.0, phi);
    for (double w = -50.0 + 0.5; w <= 50.0; w += 0.5) {
      const double cur = storedVolume(w, phi);
      CHECK(cur > prev);
      prev = cur;
    }
  }
}

TEST_CASE("specificYield equals dV/dwtd (analytic tangent == finite difference of V)") {
  for (double phi : {0.05, 0.25, 0.40}) {
    for (double w : {-100.0, -1.0, -0.01, 0.0, 0.01, 1.0, 100.0})
      CHECK(specificYield(w, phi) == doctest::Approx(fd_dV(w, phi)).epsilon(1e-6));
    // Asymptotes and the exact surface midpoint.
    CHECK(specificYield(-1e4, phi) == doctest::Approx(phi).epsilon(1e-6));       // -> specific yield
    CHECK(specificYield(1e4, phi) == doctest::Approx(1.0).epsilon(1e-6));        // -> ponded (slope 1)
    CHECK(specificYield(0.0, phi) == doctest::Approx(0.5 * (1.0 + phi)));        // exact midpoint
  }
}

TEST_CASE("updateEffectiveStorativity is the secant of V with a tangent Delta->0 limit") {
  for (double phi : {0.05, 0.25, 0.40}) {
    // Finite step: the secant is exactly (V(w1) - V(w0)) / (w1 - w0).
    const double w0 = -2.3, w1 = 0.7;
    CHECK(updateEffectiveStorativity(w0, w1, phi)
          == doctest::Approx((storedVolume(w1, phi) - storedVolume(w0, phi)) / (w1 - w0)));
    // Straddling the surface (|w| >> eps): the secant is the average of the two slopes, 0.5*(1+phi).
    CHECK(updateEffectiveStorativity(-0.5, 0.5, phi) == doctest::Approx(0.5 * (1.0 + phi)).epsilon(1e-4));
    // Delta->0 limit (|dwtd| <= 1e-10) must return the TANGENT specificYield(w0), NOT 0/0. This guards the
    // historically-fixed factor-2 error in the small-step limit (see finding_analytic_jacobian_newton).
    for (double w : {-1.0, 0.0, 0.3}) {
      CHECK(updateEffectiveStorativity(w, w, phi) == doctest::Approx(specificYield(w, phi)));
      // Continuity across the 1e-10 branch: a tiny finite step matches the tangent it falls back to.
      CHECK(updateEffectiveStorativity(w, w + 1e-6, phi) == doctest::Approx(specificYield(w, phi)).epsilon(1e-4));
    }
  }
}

TEST_CASE("surface smoothing width sets the sharpness of the V transition (GH #13 kink)") {
  SmoothingWidthGuard guard;  // restore the default on exit
  const double phi = 0.25, w = 0.05;  // a point just above the surface, inside a wide transition
  g_storativity_surface_smoothing_width = 0.001;  // sharp: Sy near the ponded asymptote (1)
  const double sy_sharp = specificYield(w, phi);
  g_storativity_surface_smoothing_width = 0.5;     // wide: Sy pulled toward the midpoint 0.5*(1+phi)
  const double sy_wide = specificYield(w, phi);
  CHECK(sy_sharp > sy_wide);                                   // wider smoothing => gentler transition
  CHECK(sy_sharp == doctest::Approx(1.0).epsilon(0.05));       // sharp corner: essentially ponded at w>>eps
  CHECK(sy_wide < 0.5 * (1.0 + phi) + 0.05);                   // wide corner: still climbing out of the midpoint
}

TEST_CASE("wtdFromStoredVolume: inverts storedVolume across the surface, at several smoothing widths") {
  SmoothingWidthGuard guard;
  for (const double eps : {0.0, 1e-4, 0.01, 0.5}) {
    g_storativity_surface_smoothing_width = eps;
    for (const double phi : {0.05, 0.25, 0.6, 1.0}) {
      for (const double w : {-250.0, -8.0, -0.05, -1e-3, -1e-6, 0.0, 1e-6, 1e-3, 0.05, 3.0, 40.0}) {
        const double back = wtdFromStoredVolume(storedVolume(w, phi), phi);
        CHECK(back == doctest::Approx(w).epsilon(1e-9).scale(1.0));
      }
    }
  }
}

TEST_CASE("wtdFromStoredVolume: at zero width it is the sharp corner FillSpillMerge uses") {
  SmoothingWidthGuard guard;
  g_storativity_surface_smoothing_width = 0.0;
  CHECK(wtdFromStoredVolume(2.5, 0.25) == doctest::Approx(2.5));     // standing water: depth = volume
  CHECK(wtdFromStoredVolume(-0.5, 0.25) == doctest::Approx(-2.0));   // pore space: depth = volume / porosity
}

// THE ADAPTIVE ESTIMATE'S LINE IS DRAWN IN STORED WATER (est_line_volume; results.txt, 61). Two checks on the one
// definition, both where the mechanism acts: the stored water the line predicts.
//   (1) IDENTITY: a cell whose stored water is a straight line in time, V(t) = V0 - q t, sampled at t = 0 and at
//       t = gamma dt; the line through the two states, evaluated at t = dt, is V(dt) itself, and converted back to
//       a water table it lands where wtdFromStoredVolume(V(dt)) does. Across the surface (the cases start above,
//       at and below it and end on either side), at several widths, porosities and step lengths.
//   (2) NO FLOOR: the same cell starting AT the surface and draining far past the smoothing width. A line drawn in
//       HEAD misses the end of the step by (1/gamma - 1)(1 - p) eps / 2 of water whatever the step length
//       (2.652e-03 m at p = 0.25, eps = 0.01; Corsica's worst cell 2.4495e-03, tests/ghost_cell's 1.8e-03 to
//       2.5e-03): that is printed here as the reference, and the estimate's line must miss by nothing.
TEST_CASE("est_line_volume: a straight line in stored water is predicted exactly, across the surface") {
  SmoothingWidthGuard guard;
  const double g = trbdf2::GAMMA;
  for (const double eps : {1e-4, 0.01, 0.5}) {
    g_storativity_surface_smoothing_width = eps;
    for (const double phi : {0.05, 0.25, 0.6}) {
      for (const double w0 : {0.4, 0.0, -0.003, -2.0}) {
        for (const double drop : {1e-5, 0.003, 0.3, 4.0}) {   // water removed over the step [m]; q dt
          const double v0   = storedVolume(w0, phi);
          const double wa   = w0;
          const double wb   = wtdFromStoredVolume(v0 - g * drop, phi);
          const double vend = v0 - drop;
          const double vp   = est_line_volume(wa, wb, 1.0 / g, phi);
          CHECK(vp == doctest::Approx(vend).epsilon(1e-12).scale(1.0));
          CHECK(wtdFromStoredVolume(vp, phi) == doctest::Approx(wtdFromStoredVolume(vend, phi)).epsilon(1e-9).scale(1.0));
          // and on a line a cell rises along, by the same amount
          const double wb_up = wtdFromStoredVolume(v0 + g * drop, phi);
          CHECK(est_line_volume(wa, wb_up, 1.0 / g, phi) == doctest::Approx(v0 + drop).epsilon(1e-12).scale(1.0));
        }
      }
    }
  }
}

TEST_CASE("est_line_volume: no floor for a table leaving the surface (the head line's floor, for reference)") {
  SmoothingWidthGuard guard;
  const double g = trbdf2::GAMMA;
  g_storativity_surface_smoothing_width = 0.01;
  const double phi   = 0.25;
  const double floor = (1.0 / g - 1.0) * (1.0 - phi) * 0.01 / 2.0;   // 2.652e-03 m of water
  for (const double drop : {0.05, 0.5, 5.0}) {                      // the step's water, from short to long steps
    const double v0   = storedVolume(0.0, phi);                     // a saturated start: the table AT the surface
    const double wb   = wtdFromStoredVolume(v0 - g * drop, phi);
    const double wend = wtdFromStoredVolume(v0 - drop, phi);        // the solution: water linear in time
    // the line in head (the estimate before 2026-12-26), measured in water as the estimate measures it
    const double h_line_miss = std::abs(storedVolume(wend, phi) - storedVolume(0.0 + (wb - 0.0) / g, phi));
    MESSAGE("drop " << drop << " m of water: head line misses by " << h_line_miss << " (floor " << floor << ")");
    CHECK(h_line_miss > 0.5 * floor);                               // the fixture does show the floor
    // the estimate's line
    const double miss = std::abs(storedVolume(wend, phi) - est_line_volume(0.0, wb, 1.0 / g, phi));
    CHECK(miss < 1e-12);
  }
}

TEST_CASE("the surface taper: specific yield rises in a straight line to 1 at the surface, all of it underground") {
  // model: fully_coupled. Standing water is exactly its depth on top of a cell full to its surface, ground below the
  // taper is exactly porosity x depth, and the specific yield jumps nowhere.
  SmoothingWidthGuard guard;
  struct Taper { bool saved; Taper() : saved(g_surface_taper) {} ~Taper() { g_surface_taper = saved; } } taper;
  for (const double L : {0.01, 0.05})
    for (const double phi : {0.05, 0.25, 0.6}) {
      g_storativity_surface_smoothing_width = L;
      CAPTURE(L); CAPTURE(phi);
      g_surface_taper = false;
      const double blend_above = storedVolume(3.0, phi), blend_below = storedVolume(-0.3 * L, phi);
      g_surface_taper = true;
      CHECK(storedVolume(3.0, phi) != blend_above);            // guard: the sequentially coupled model's law is another
      CHECK(storedVolume(-0.3 * L, phi) != blend_below);
      const double surface = storedVolume(0.0, phi);
      CHECK(surface == doctest::Approx(0.5 * L * (1.0 - phi)));
      for (const double w : {-7.0, -2.0 * L, -L}) CHECK(storedVolume(w, phi) == phi * w);    // ground below the taper
      for (const double w : {1e-6, L, 7.0}) CHECK(storedVolume(w, phi) - surface == doctest::Approx(w).epsilon(1e-12));   // standing water: a depth
      double last = 0.0;
      for (int i = -200; i <= 100; i++) {
        const double w = 0.01 * i * L;
        CAPTURE(w);
        CHECK(wtdFromStoredVolume(storedVolume(w, phi), phi) == doctest::Approx(w).epsilon(1e-12).scale(1.0));
        CHECK(specificYield(w, phi) == doctest::Approx(fd_dV(w, phi, 1e-3 * L)).epsilon(1e-2));
        // no jump anywhere: neighboring samples differ by the line's own rise and no more
        if (i > -200) CHECK(specificYield(w, phi) - last <= (1.0 - phi) * 0.01 * (1.0 + 1e-9));
        last = specificYield(w, phi);
      }
      g_surface_taper = false;
      CHECK(storedVolume(3.0, phi) == blend_above);            // and off again: the sequentially coupled model's law
    }
  // A width of 0 is the sharp corner, as in the sequentially coupled model's law.
  g_storativity_surface_smoothing_width = 0.0;
  g_surface_taper = true;
  for (const double w : {-2.0, 0.0, 2.0}) {
    CHECK(storedVolume(w, 0.25) == (w > 0.0 ? w : 0.25 * w));
    CHECK(wtdFromStoredVolume(storedVolume(w, 0.25), 0.25) == w);
    CHECK(specificYield(w, 0.25) == (w >= 0.0 ? 1.0 : 0.25));
  }
}

// Unit tests for surface_water.runoff_ratio_of: how the runoff ratio splits the rain (src/runoff_split.hpp), where the
// split happens in the recharge build of both models (src/recharge_build.hpp, build_cell).
//
// IDENTITIES (both models, both modes): what runs off and what reaches the ground add up to the rain, and in the build
// the runoff, the recharge and the evaporation the build nets add up to the rain. BITES: each mode's own numbers on a
// cell with r > 0, which the other mode does not give (precipitation: r P runs off; surplus: r (P - E)).
//
// Pure functions (no PETSc/MPI/IO); compiled into test_dmda.x. doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"
#include "recharge_build.hpp"
#include "runoff_split.hpp"

#include <cmath>

namespace {
const double YR = wtm::RECHARGE_SECONDS_IN_A_YEAR, DT = YR;   // one year: depths equal rates in m/yr
const float  P = 0.5f, L = 0.25f, OWE = 1.0f, R = 0.25f;     // exact in float
const double DEXT = 8.0, POR = 0.25;
const auto   BY_RAIN = wtm::RunoffOf::precipitation, SURPLUS = wtm::RunoffOf::surplus;
}  // namespace

TEST_CASE("runoff_ratio_of: what runs off and what reaches the ground add up to the rain, in both modes") {
  long n = 0;
  for (const auto mode : {BY_RAIN, SURPLUS})
    for (const double p : {-0.2, 0.0, 0.1, 0.5, 2.0})
      for (const double e : {0.0, 0.05, 0.5, 3.0})
        for (const double r : {0.0, 0.3, 1.0}) {
          const wtm::RunoffSplit s = wtm::split_rain(p, e, r, mode);
          CHECK(s.runoff + s.ground == doctest::Approx(p).epsilon(1e-15));
          CHECK(s.runoff >= 0.0);
          n++;
        }
  CHECK(n == 120);
}

TEST_CASE("runoff_ratio_of: fully coupled model, one cell with r > 0: each mode's runoff and met share") {
  // model: fully_coupled, the build: bare P, the split against the land rate L (surplus), ET in the solve.
  for (const auto mode : {BY_RAIN, SURPLUS}) {
    const wtm::BuiltCell c = wtm::build_cell(P, L, OWE, R, -2.0, true, true, false, DEXT, DT, POR, true, mode, false);
    CHECK(c.ie + c.rech == doctest::Approx(0.5).epsilon(1e-15));   // IDENTITY: runoff + infiltration = P
    CHECK(c.et_eff == 0.0);
  }
  const wtm::BuiltCell rain = wtm::build_cell(P, L, OWE, R, -2.0, true, true, false, DEXT, DT, POR, true, BY_RAIN, false);
  const wtm::BuiltCell surp = wtm::build_cell(P, L, OWE, R, -2.0, true, true, false, DEXT, DT, POR, true, SURPLUS, false);
  CHECK(rain.ie == doctest::Approx(0.125).epsilon(1e-15));    // precipitation: r P = 0.25 x 0.5
  CHECK(surp.ie == doctest::Approx(0.0625).epsilon(1e-15));   // surplus: r (P - L) = 0.25 x 0.25
  // the same on a cell wet at the step's start: no wet/dry decision in the fully coupled model (a1, confirmed 2026-12-26)
  CHECK(wtm::build_cell(P, L, OWE, R, 0.7, true, true, false, DEXT, DT, POR, true, SURPLUS, false).ie == surp.ie);
  // the met share the cell path and the extended FSM take below ground
  CHECK(wtm::split_rain(0.5, 0.25, 0.25, BY_RAIN).met == doctest::Approx(0.375).epsilon(1e-15));   // (1 - r) P
  CHECK(wtm::split_rain(0.5, 0.25, 0.25, SURPLUS).met == 0.5);                                      // all of P
}

TEST_CASE("runoff_ratio_of: sequentially coupled model under et_iterated, one cell with r > 0: each mode's split and ET_eff") {
  const double w = -2.0, A = wtm::depthRamp(w, DEXT, POR);
  for (const auto mode : {BY_RAIN, SURPLUS}) {
    const wtm::BuiltCell c = wtm::build_cell(P, L, OWE, R, w, true, true, true, DEXT, DT, POR, false, mode, false);
    CHECK(c.ie + c.rech + c.et_eff == doctest::Approx(0.5).epsilon(1e-15));   // IDENTITY: runoff + infiltration = P
  }
  const wtm::BuiltCell rain = wtm::build_cell(P, L, OWE, R, w, true, true, true, DEXT, DT, POR, false, BY_RAIN, false);
  const wtm::BuiltCell surp = wtm::build_cell(P, L, OWE, R, w, true, true, true, DEXT, DT, POR, false, SURPLUS, false);
  // surplus, as before 2026-12-26: ET_eff tapers all of L, and r takes (P - ET_eff)
  CHECK(surp.et_eff == doctest::Approx(0.25 * A).epsilon(1e-15));
  CHECK(surp.ie == doctest::Approx(0.25 * (0.5 - 0.25 * A)).epsilon(1e-15));
  // precipitation: r P first; ET_eff (evaporation.extinction.acts_on: all, the default) tapers all of L, as under surplus
  CHECK(rain.ie == doctest::Approx(0.125).epsilon(1e-15));
  CHECK(rain.et_eff == doctest::Approx(0.25 * A).epsilon(1e-15));
  CHECK(A < 0.9);   // guard: the cell is on the ramp, where the two ET_eff differ
  // standing water at the step's start: open-water ET in both; the split as each mode says
  const wtm::BuiltCell wet = wtm::build_cell(P, L, OWE, R, 0.3, true, true, true, DEXT, DT, POR, false, SURPLUS, false);
  CHECK(wet.et_eff == 1.0);
  CHECK(wet.ie == 0.0);   // P - open-water ET < 0: nothing runs off
  CHECK(wtm::build_cell(P, L, OWE, R, 0.3, true, true, true, DEXT, DT, POR, false, BY_RAIN, false).ie == doctest::Approx(0.125).epsilon(1e-15));
}

TEST_CASE("runoff_ratio_of: sequentially coupled model with the tapers off, one cell with r > 0: v2.0.1 and the rain-first split") {
  const wtm::BuiltCell surp = wtm::build_cell(P, L, OWE, R, -2.0, true, false, false, DEXT, DT, POR, false, SURPLUS, false);
  const wtm::BuiltCell rain = wtm::build_cell(P, L, OWE, R, -2.0, true, false, false, DEXT, DT, POR, false, BY_RAIN, false);
  // surplus = v2.0.1: rech = max(0, P - ET), r of it runs off
  CHECK(surp.ie == doctest::Approx(0.0625).epsilon(1e-15));
  CHECK(surp.rech == doctest::Approx(0.1875).epsilon(1e-15));
  // precipitation: r P runs off, ET netted from the 0.375 that reaches the ground
  CHECK(rain.ie == doctest::Approx(0.125).epsilon(1e-15));
  CHECK(rain.rech == doctest::Approx(0.125).epsilon(1e-15));
  // IDENTITY: runoff + what reaches the ground = P, the netted ET taken from the latter
  for (const auto& c : {surp, rain}) CHECK(c.ie + c.rech + 0.25 == doctest::Approx(0.5).epsilon(1e-15));
}

// ---- evaporation.extinction.acts_on: deficit, the July rule in the sequentially coupled model (Andy, 2026-12-26: "The separate model can have
// the July rule as an option."), where ET_eff is built: build_cell under et_iterated. Below ground ET_eff is
// min(L, P_met) + (L - P_met)_+ A with P_met wtm::split_rain's met share, through the fully coupled model's own
// wtm::land_rate (et_eff_depth); standing water keeps open-water ET. Under acts_on: all (the default) ET_eff is L A, and
// every CHECK on the July numbers below fails.
TEST_CASE("evaporation.extinction.acts_on: deficit (the July rule), sequentially coupled model under method: iterated: what ET_eff is below ground") {
  const float  Pj = 0.5f, Lj = 0.375f, Rj = 0.5f;   // exact in float; P_met = (1 - r) P = 0.25 < L under precipitation
  const double deep = -12.0, mid = -2.0, A = wtm::depthRamp(mid, DEXT, POR);
  CHECK(wtm::depthRamp(deep, DEXT, POR) == 0.0);    // guard: -12 m is below the extinction depth
  CHECK(A > 0.05);
  CHECK(A < 0.95);                                    // guard: -2 m is on the ramp
  // precipitation: below the extinction depth the met part, P_met = 0.25; on the ramp the deficit 0.125 tapers by A
  const wtm::BuiltCell d = wtm::build_cell(Pj, Lj, OWE, Rj, deep, true, true, true, DEXT, DT, POR, false, BY_RAIN, true);
  const wtm::BuiltCell m = wtm::build_cell(Pj, Lj, OWE, Rj, mid, true, true, true, DEXT, DT, POR, false, BY_RAIN, true);
  CHECK(d.et_eff == doctest::Approx(0.25).epsilon(1e-15));
  CHECK(m.et_eff == doctest::Approx(0.25 + 0.125 * A).epsilon(1e-15));
  CHECK(d.ie == doctest::Approx(0.25).epsilon(1e-15));                                  // r P, untouched by the taper
  CHECK(d.ie + d.rech + d.et_eff == doctest::Approx(0.5).epsilon(1e-15));               // IDENTITY
  // surplus: P_met is all of P = 0.5 > L, so the cell evaporates L at every depth
  const wtm::BuiltCell s = wtm::build_cell(Pj, Lj, OWE, Rj, deep, true, true, true, DEXT, DT, POR, false, SURPLUS, true);
  CHECK(s.et_eff == doctest::Approx(0.375).epsilon(1e-15));
  CHECK(s.ie + s.rech + s.et_eff == doctest::Approx(0.5).epsilon(1e-15));
  // standing water keeps the sequentially coupled model's open-water ET
  CHECK(wtm::build_cell(Pj, Lj, OWE, Rj, 0.3, true, true, true, DEXT, DT, POR, false, BY_RAIN, true).et_eff == 1.0);
  // and the default, acts_on: all, is what it was: L A, nothing below the extinction depth
  CHECK(wtm::build_cell(Pj, Lj, OWE, Rj, deep, true, true, true, DEXT, DT, POR, false, BY_RAIN, false).et_eff == 0.0);
  CHECK(wtm::build_cell(Pj, Lj, OWE, Rj, mid, true, true, true, DEXT, DT, POR, false, BY_RAIN, false).et_eff ==
        doctest::Approx(0.375 * A).epsilon(1e-15));
}

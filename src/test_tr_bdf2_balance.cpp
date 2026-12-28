// Unit tests for the TR-BDF2 per-STEP water balance (src/tr_bdf2_coefficients.hpp).
//
// WHAT THESE PIN. TR-BDF2 takes two implicit stages per step, and each stage satisfies its own
// discrete balance. Neither stage balance is the step's. The header derives how the two combine --
// C1*(stage 1) + (stage 2) -- and these tests pin every identity that derivation leans on, so the
// combination cannot silently stop telescoping:
//
//   C1 - C2 == 1              the storage difference collapses to V(w^{n+1}) - V(w^n)
//   C1*gamma + C3 == 1        the recharge collapses to the step total
//   W_OLD + W_YGAMMA + W_NEW == 1      the flux quadrature is consistent (exact on a constant)
//   W_YGAMMA*gamma + W_NEW == 1/2      and second-order (exact on a linear integrand)
//
// WHY THEY EXIST. The exfiltration multiplier the active-set constraint hands to FillSpillMerge was
// read off the stage-2 residual alone, which recovers only C3 = 29.29% of the step. Measured on
// tests/multilake: 5.97e11 m^3 delivered against backward Euler's 2.00e12 m^3, and 9.5% of recharge
// lost from the physical budget. A bare stage coefficient was standing in for a step weight, and
// nothing in the build could see it. The BITES case below fails if that substitution is ever made
// again.
//
// Pure math (no MPI); compiled into test_dmda.x alongside the other unit tests and run by
// tests/run_unit_tests.sh. doctest's main + PetscInitialize live in test_dmda_gather.cpp; this TU
// only registers TEST_CASEs.

#include "doctest.h"
#include "tr_bdf2_coefficients.hpp"

#include <cmath>

using namespace trbdf2;

namespace {

// A manufactured step: arbitrary states and fluxes, with the two stage multipliers SOLVED from the
// stage equations rather than assumed. Nothing here is physical -- the point is that the algebra must
// hold for any values at all, so a coefficient typo cannot hide behind a plausible-looking fixture.
struct ManufacturedStep {
  // Stored volumes at the three step states, and the step-scaled flux F = dt*(net outflow/A + removal).
  // Chosen so both multipliers come out POSITIVE, i.e. both stages are genuinely pinned and shedding
  // water -- the case the active-set constraint exists for.
  double V0 = 3.25, Vg = 3.55, V1 = 3.7;
  double F0 = 0.9, Fg = 1.3, F1 = 1.8;
  double R  = 2.4;  // the step's recharge (a fixed volume)

  // SIGN. In the code the stage residual is f = storage + flux - recharge, and the pin discards it as
  // the multiplier E = max(0, -f*Sy). So E is MINUS the free residual: a cell the equation over-supplies
  // (f < 0) sheds E > 0. Each stage equation therefore closes as
  //   storage + flux - recharge + E = 0.
  //
  // stage 1:  V(Y_gamma) - V(w^n) + 0.5*gamma*(F(Y_gamma) + F(w^n)) - gamma*R + E1 = 0
  double E1() const { return -((Vg - V0) + 0.5 * GAMMA * (Fg + F0) - GAMMA * R); }

  // stage 2:  V(w^{n+1}) - C1*V(Y_gamma) + C2*V(w^n) + C3*F(w^{n+1}) - C3*R + E2 = 0
  double E2() const { return -((V1 - C1 * Vg + C2 * V0) + C3 * F1 - C3 * R); }

  // The step's flux quadrature, which is what the ocean-outflow and removal accumulators must total.
  double flux_over_step() const { return W_OLD * F0 + W_YGAMMA * Fg + W_NEW * F1; }
};

}  // namespace

TEST_CASE("TR-BDF2 coefficients: the identities the step balance rests on") {
  CHECK(GAMMA == doctest::Approx(2.0 - std::sqrt(2.0)));

  // Storage telescoping. Without this the step's storage term is not V(w^{n+1}) - V(w^n) and the
  // budget cannot be written against the stored volume at all.
  CHECK(C1 - C2 == doctest::Approx(1.0).epsilon(1e-14));

  // Recharge conservation over the step: stage 1 carries gamma*R weighted by C1, stage 2 carries C3*R.
  CHECK(C1 * GAMMA + C3 == doctest::Approx(1.0).epsilon(1e-14));

  // Flux quadrature consistency: exact for a constant integrand.
  CHECK(W_OLD + W_YGAMMA + W_NEW == doctest::Approx(1.0).epsilon(1e-14));

  // The two stages' shares of the step, quoted in the header and in WATER_BUDGET.md.
  CHECK(C1 * GAMMA == doctest::Approx(0.70710678).epsilon(1e-7));
  CHECK(C3 == doctest::Approx(0.29289322).epsilon(1e-7));
}

TEST_CASE("TR-BDF2 flux quadrature: second order, and no better") {
  // Nodes (0, gamma, 1) with weights (W_OLD, W_YGAMMA, W_NEW) as a rule for the integral over the
  // unit step. Exact on t^0 (checked above) and on t^1 -- the second-order condition.
  const double moment1 = W_YGAMMA * GAMMA + W_NEW * 1.0;  // W_OLD sits at t = 0
  CHECK(moment1 == doctest::Approx(0.5).epsilon(1e-14));

  // NOT exact on t^2. TR-BDF2 is a second-order method and this is the order barrier; pinning the
  // failure documents the order rather than leaving it to be assumed.
  const double moment2 = W_YGAMMA * GAMMA * GAMMA + W_NEW * 1.0;
  CHECK(moment2 != doctest::Approx(1.0 / 3.0).epsilon(1e-6));
  CHECK(moment2 == doctest::Approx(0.41421356).epsilon(1e-7));
}

TEST_CASE("TR-BDF2 stage 2: the BDF2 difference is exact through quadratics") {
  // V(w^{n+1}) - C1*V(Y_gamma) + C2*V(w^n) must equal C3*dt*V'(t=1) for V polynomial in t up to
  // degree 2, with t the fraction of the step and the nodes at (0, gamma, 1).
  const auto bdf2_diff = [](double at0, double at_g, double at_1) {
    return at_1 - C1 * at_g + C2 * at0;
  };

  // V = 1 (derivative 0)
  CHECK(bdf2_diff(1.0, 1.0, 1.0) == doctest::Approx(0.0).epsilon(1e-13).scale(1.0));
  // V = t (derivative 1)
  CHECK(bdf2_diff(0.0, GAMMA, 1.0) == doctest::Approx(C3 * 1.0).epsilon(1e-13));
  // V = t^2 (derivative 2t -> 2 at t = 1)
  CHECK(bdf2_diff(0.0, GAMMA * GAMMA, 1.0) == doctest::Approx(C3 * 2.0).epsilon(1e-13));
  // V = t^3 is NOT reproduced -- the order barrier again.
  CHECK(bdf2_diff(0.0, GAMMA * GAMMA * GAMMA, 1.0) != doctest::Approx(C3 * 3.0).epsilon(1e-6));
}

TEST_CASE("TR-BDF2 stage 1: the trapezoidal difference is exact through quadratics") {
  // V(Y_gamma) - V(w^n) must equal 0.5*gamma*(V'(gamma) + V'(0)) for V up to degree 2.
  const auto trap_gap = [](double v0, double vg) { return vg - v0; };
  const auto trap_rhs = [](double dv0, double dvg) { return 0.5 * GAMMA * (dvg + dv0); };

  // V = t
  CHECK(trap_gap(0.0, GAMMA) == doctest::Approx(trap_rhs(1.0, 1.0)).epsilon(1e-13));
  // V = t^2
  CHECK(trap_gap(0.0, GAMMA * GAMMA) == doctest::Approx(trap_rhs(0.0, 2.0 * GAMMA)).epsilon(1e-13));
  // V = t^3 is not reproduced (trapezoid is exact for a LINEAR integrand, i.e. quadratic V).
  CHECK(trap_gap(0.0, std::pow(GAMMA, 3)) != doctest::Approx(trap_rhs(0.0, 3.0 * GAMMA * GAMMA)).epsilon(1e-6));
}

TEST_CASE("TR-BDF2 step balance: C1*(stage 1) + (stage 2) telescopes exactly") {
  const ManufacturedStep s;

  // The fixture must actually exercise the constraint on BOTH stages, or the telescoping of the
  // multiplier terms is untested and the case passes for the wrong reason.
  CHECK(s.E1() > 0.0);
  CHECK(s.E2() > 0.0);

  // The step balance the water budget asserts:
  //   V(w^{n+1}) - V(w^n) = R - [step flux quadrature] - [C1*E1 + E2]
  const double storage_change = s.V1 - s.V0;
  const double exfiltration   = WE_STAGE1 * s.E1() + WE_STAGE2 * s.E2();
  const double residual       = storage_change - (s.R - s.flux_over_step() - exfiltration);

  CHECK(residual == doctest::Approx(0.0).epsilon(1e-13).scale(std::abs(s.R)));
}

TEST_CASE("TR-BDF2 step balance BITES: the stage-2 multiplier alone does not close") {
  // This is the defect the header describes, held in place so it cannot return. Using E2 as if it
  // were the step's exfiltration leaves exactly C1*E1 of water unaccounted for.
  const ManufacturedStep s;

  const double storage_change = s.V1 - s.V0;
  const double correct        = storage_change - (s.R - s.flux_over_step() - (WE_STAGE1 * s.E1() + s.E2()));
  const double stage2_only    = storage_change - (s.R - s.flux_over_step() - s.E2());

  CHECK(correct == doctest::Approx(0.0).epsilon(1e-13).scale(std::abs(s.R)));
  // Dropping C1*E1 makes the budget believe LESS water left than actually did, so it predicts a
  // LARGER remaining storage change than the true one and the residual is exactly -C1*E1. That sign
  // is the signature to look for in the field: an apparent SURPLUS of stored water, not a deficit.
  CHECK(stage2_only == doctest::Approx(-WE_STAGE1 * s.E1()).epsilon(1e-12));
  CHECK(std::abs(stage2_only) > 1e-6);  // the manufactured step really does expose the gap
}

TEST_CASE("TR-BDF2 exfiltration: a steady rate is recovered at C3 by stage 2 alone") {
  // The quantitative form of the same statement, and the one that predicts the measured factor. If a
  // cell exfiltrates at a constant rate through the step, each stage's multiplier is its own share of
  // the step, so the stage-2 multiplier alone recovers C3 = 29.29% and understates by 1/C3 = 3.4142.
  // Measured on tests/multilake: 2.00453e12 / 5.97221e11 = 3.356 against this predicted 3.414.
  const double rate = 1.0;                 // exfiltrated volume per unit of step
  const double E1   = GAMMA * rate;        // stage 1 spans gamma of the step
  const double E2   = C3 * rate;           // stage 2 contributes C3 of the step directly
  const double step = WE_STAGE1 * E1 + WE_STAGE2 * E2;

  CHECK(step == doctest::Approx(rate).epsilon(1e-13));
  CHECK(E2 / step == doctest::Approx(C3).epsilon(1e-13));
  CHECK(step / E2 == doctest::Approx(3.41421356).epsilon(1e-7));
}

TEST_CASE("TR-BDF2 skim debit: each stage is debited what it shed, and the step's recharge is untouched") {
  // One cell, one pass: recharge R0 over the step, and a solve that shed E1 in stage 1 and E2 in
  // stage 2 at UNEQUAL rates (E1/gamma != E2/C3). The coupling takes the step total off R.
  const double R0 = 0.9, E1 = 2.7475, E2 = 1.3400;
  SkimDebit d;
  d.take(C1 * E1 + E2, E1);
  const double R = R0 - d.step;
  // THE IDENTITY THE MECHANISM EXISTS FOR: stage 1 loses exactly E1 and stage 2 exactly E2.
  CHECK(stage1_source(R, d.shift()) == doctest::Approx(GAMMA * R0 - E1).epsilon(1e-13));
  CHECK(stage2_source(R, d.shift()) == doctest::Approx(C3 * R0 - E2).epsilon(1e-13));
  // An even debit does not: it is what this replaced, and it differs here.
  CHECK(std::abs(stage1_source(R, 0.0) - (GAMMA * R0 - E1)) > 1e-2);
  // The shift moves water between the stages only, whatever its value.
  for (const double shift : {0.0, d.shift(), -0.37, 12.5})
    CHECK(C1 * stage1_source(R, shift) + stage2_source(R, shift) == doctest::Approx(R).epsilon(1e-13));
  // A steady seep (equal stage rates) needs no shift.
  SkimDebit steady;
  steady.take(C1 * (GAMMA * 4.0) + C3 * 4.0, GAMMA * 4.0);
  CHECK(steady.shift() == doctest::Approx(0.0).epsilon(1e-13));
  // Passes add up.
  d.take(C1 * 0.02 + 0.0, 0.02);
  CHECK(d.stage1 == doctest::Approx(E1 + 0.02).epsilon(1e-14));
  CHECK(d.stage2() == doctest::Approx(E2).epsilon(1e-12));
}

TEST_CASE("TR-BDF2 skim debit: what is handed back, and to which stage") {
  const double tol = 0.01;
  // Shed in stage 1 only, dry by the end of the step: nothing is owed, however short the end is.
  SkimDebit a;
  a.take(C1 * 0.5, 0.5);
  CHECK(a.shortfall(0.0, 0.3) == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(a.give_back(0.0, 0.3, tol) == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(a.stage1 == doctest::Approx(0.5));
  // Below the ceiling after stage 1 and at it by the end (a lake rising within the step): nothing.
  SkimDebit lake;
  lake.take(C1 * 0.5 + 0.2, 0.5);
  CHECK(lake.give_back(0.8, 0.0, tol) == 0.0);
  CHECK(lake.stage1 == doctest::Approx(0.5));
  // Stage 2 debited too much: it gets back what fills it, no more than its debit; stage 1 keeps its own.
  SkimDebit b;
  b.take(C1 * 0.5 + 0.2, 0.5);
  CHECK(b.give_back(0.0, 0.05, tol) == doctest::Approx(0.05));
  CHECK(b.stage2() == doctest::Approx(0.15));
  CHECK(b.stage1 == doctest::Approx(0.5));
  CHECK(b.give_back(0.0, 1.0, tol) == doctest::Approx(0.15));      // capped at the debit
  // Short at both times, beyond what stage 2's debit covers: stage 2 first, then stage 1 for the rest.
  SkimDebit c;
  c.take(C1 * 0.5 + 0.2, 0.5);
  const double back = c.give_back(0.1, 0.2 + C1 * 0.04, tol);
  CHECK(back == doctest::Approx(0.2 + C1 * 0.04));
  CHECK(c.stage2() == doctest::Approx(0.0).epsilon(1e-12));
  CHECK(c.stage1 == doctest::Approx(0.46));
  // At or under the tolerance nothing moves.
  SkimDebit e;
  e.take(C1 * 0.5 + 0.2, 0.5);
  CHECK(e.give_back(tol, tol, tol) == 0.0);
  // A one-stage scheme (no stage-1 part): the whole debit answers to the end of the step.
  SkimDebit f;
  f.take(0.4, 0.0);
  CHECK(f.give_back(0.0, 0.25, tol) == doctest::Approx(0.25));
  CHECK(f.give_back(0.0, 0.25, tol) == doctest::Approx(0.15));
  CHECK(f.step == 0.0);
}

// THE WATER ONE LAKE MOVES TO ANOTHER, OVER A STEP (model: fully_coupled). A lake's step change is the sum of its two
// stages' changes; each stage's call of the extended FSM moves water between lakes, sends it to the ocean (shed) and evaporates it,
// and stage 2 starts from what lake_stage2_carried hands a lake cell. Whatever that carry is, the lake's step
// balance must read with ONE composition for each term: its own source as the step quadrature, the shed as
// C1*E1 + E2, and the moves as lake_moved_step. This is the identity between the carry and the composition the
// tally across rank links uses (WTM.cpp, link_step_sample): change one without the other and it fails.
// SHOWN TO BITE 2026-12-24 (job 11066723): with lake_moved_step composed as the shed, C1*stage1 + stage2, the
// balance reads 0.6401219331 against 0.6566904756 and the steady overflow 10372.2131779267 against 9250.0.
TEST_CASE("TR-BDF2 extended FSM calls: the water moved between lakes composes as lake_moved_step, with the carry") {
  const ManufacturedStep m;
  const double dt   = 3.7e6;
  const double tau1 = GAMMA * dt;
  // The lake's own source in each stage, from the stage equations: stage 1 the trapezoid's, stage 2 BDF2's.
  const double own1     = GAMMA * m.R - 0.5 * GAMMA * (m.F0 + m.Fg);
  const double own2     = C3 * m.R - C3 * m.F1;
  const double own_step = m.R - m.flux_over_step();
  // What the calls of the extended FSM moved in from another lake, sent on to another lake, shed to the ocean and evaporated, per
  // stage. Arbitrary and unequal between the stages: a lake whose overflow changes within the step.
  const double in1 = 0.31, in2 = 0.17, out1 = 0.23, out2 = 0.41, shed1 = 0.12, shed2 = 0.05, ev1 = 0.07, ev2 = 0.03;
  const double dV1       = own1 + in1 - out1 - shed1 - ev1;
  const double carried   = lake_stage2_carried({0.0, 0.0, ev1, own1 / tau1, shed1}, tau1);
  const double dV2       = carried + own2 + in2 - out2 - shed2 - ev2;
  const double shed_step = WE_STAGE1 * shed1 + WE_STAGE2 * shed2;
  const double balance = own_step + lake_moved_step(in1, in2) - lake_moved_step(out1, out2) - shed_step - (ev1 + ev2);
  CHECK(dV1 + dV2 == doctest::Approx(balance).epsilon(1e-14));
  // BITES: composed as the shed is, the moves leave the balance open by C2 x stage 1's net move.
  const double as_shed = own_step + (WE_STAGE1 * in1 + WE_STAGE2 * in2) - (WE_STAGE1 * out1 + WE_STAGE2 * out2)
                         - shed_step - (ev1 + ev2);
  CHECK(std::fabs((dV1 + dV2) - as_shed) == doctest::Approx(C2 * std::fabs(in1 - out1)).epsilon(1e-12));
  CHECK(std::fabs((dV1 + dV2) - as_shed) > 1e-3);
  // A steady overflow q through a full lake, across one link: stage 1 sends q*gamma*dt, stage 2 q*(1-gamma)*dt
  // (the carry hands stage 2 C2 x stage 1's own inflow, and C2*gamma + C3 == 1 - gamma). The step moved q*dt.
  const double q     = 2.5e-3;
  const double sent2 = lake_stage2_carried({0.0, 0.0, 0.0, q, 0.0}, tau1) + C3 * q * dt;
  CHECK(sent2 == doctest::Approx(q * (1.0 - GAMMA) * dt).epsilon(1e-14));
  CHECK(lake_moved_step(q * tau1, sent2) == doctest::Approx(q * dt).epsilon(1e-14));
}

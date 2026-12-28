#pragma once
///////////////////////////////////////////////////////////////////////////////////////////////////
// TR-BDF2 stage coefficients AND the step-quadrature weights the water budget needs.
//
// WHY THIS HEADER EXISTS. The stage coefficients used to be bare local constants, redeclared in each
// place that needed them (the residual, the embedded error estimate). That duplication is what let a
// STAGE weight be used where a STEP weight belonged: the active-set exfiltration multiplier was read
// off the stage-2 residual alone and handed to FillSpillMerge as if it were the step's exfiltrated
// water. Measured on tests/multilake (active_set, dt = 0.25 yr): 5.97e11 m^3 delivered against
// 2.00e12 m^3 under backward Euler, a factor of 3.36 low against the predicted 1/C3 = 3.414, and a
// physical budget residual of 9.5% of recharge (BDF2-on-V, also multi-level and also second order,
// closes at 0.2%, so this is the STAGING and not a multi-level startup gap). Naming the two kinds of
// weight separately is the structural fix; the tests in src/test_tr_bdf2_balance.cpp pin the
// identities that make them work.
//
// THE SCHEME. One step from t_n to t_n + dt, in stored-volume (depth) units per cell, with
// gamma = 2 - sqrt(2):
//
//   stage 1  (trapezoidal, t_n -> t_n + gamma*dt), solved for Y_gamma:
//     V(Y_gamma) - V(w^n) + 0.5*gamma*( F(Y_gamma) + F(w^n) ) - gamma*R - E1 = 0
//
//   stage 2  (BDF2 through w^n and Y_gamma, -> t_n + dt), solved for w^{n+1}:
//     V(w^{n+1}) - C1*V(Y_gamma) + C2*V(w^n) + C3*F(w^{n+1}) - C3*R - E2 = 0
//
// where F(w) = dt*( net outflow(w)/A + removal(w) ) is the step-scaled flux-plus-removal, R is the
// step's recharge (a fixed volume), and E1, E2 >= 0 are the active-set exfiltration multipliers each
// stage discards into its pin (max(0, -f*Sy); zero when the constraint is inactive).
//
// THE STEP BALANCE. Take C1 * (stage 1) + (stage 2). The storage terms telescope, because
// C1 - C2 == 1 exactly:
//
//     C1*[V(Y_gamma) - V(w^n)] + V(w^{n+1}) - C1*V(Y_gamma) + C2*V(w^n)
//   = V(w^{n+1}) - (C1 - C2)*V(w^n)  =  V(w^{n+1}) - V(w^n)
//
// and the recharge collapses to the step total, because C1*gamma + C3 == 1. What is left is
//
//   V(w^{n+1}) - V(w^n)  =  R  -  [ W_OLD*F(w^n) + W_YGAMMA*F(Y_gamma) + W_NEW*F(w^{n+1}) ]
//                              -  [ C1*E1 + E2 ]
//
// with W_OLD = W_YGAMMA = C1*gamma/2 and W_NEW = C3. So TR-BDF2's per-step balance is the backward-
// Euler balance with two substitutions, and NOTHING else:
//
//   (1) every FLUX and REMOVAL term becomes a three-point quadrature over the step, at the states
//       (w^n, Y_gamma, w^{n+1}) with weights (C1*gamma/2, C1*gamma/2, C3) that sum to 1;
//   (2) the exfiltration multiplier becomes E = C1*E1 + E2.
//
// The storage difference and the recharge are UNCHANGED from backward Euler -- they telescope
// exactly. That is why the storage and recharge halves of the budget were always right under TR-BDF2
// and only the flux/removal/exfiltration halves were wrong.
//
// WHY THE WEIGHTS ARE WHAT THEY ARE. (W_OLD, W_YGAMMA, W_NEW) is a quadrature rule on the nodes
// (0, gamma, 1) of the unit step. Summing to 1 makes it consistent (exact for a constant integrand);
// W_YGAMMA*gamma + W_NEW == 1/2 exactly makes it exact for a LINEAR integrand, which is the second-
// order condition and the reason TR-BDF2's budget is second-order accurate rather than merely
// conservative. It is NOT exact on a quadratic (it gives 0.414214 against 1/3), which is the
// expected order barrier. All three statements are pinned as tests.
//
// SHARE OF THE STEP. C1*gamma = 0.7071 of the step is carried by stage 1 and C3 = 0.2929 by stage 2.
// Using stage 2 alone therefore recovers 29.29% of the step, i.e. it understates by 1/C3 = 3.4142 --
// the factor measured above.
///////////////////////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cmath>

namespace trbdf2 {

// gamma = 2 - sqrt(2): the standard TR-BDF2 stage point, chosen so the two stages share a Jacobian
// and the method is L-stable.
inline const double GAMMA = 2.0 - std::sqrt(2.0);

// Stage-2 (BDF2) coefficients on the nodes (0, gamma, 1):
//   V(w^{n+1}) - C1*V(Y_gamma) + C2*V(w^n) = C3*dt*V'(t_n + dt) + O(dt^3)
// exact for V quadratic in t (pinned in test_tr_bdf2_balance.cpp).
inline const double C1 = 1.0 / (GAMMA * (2.0 - GAMMA));
inline const double C2 = (1.0 - GAMMA) * (1.0 - GAMMA) / (GAMMA * (2.0 - GAMMA));
inline const double C3 = (1.0 - GAMMA) / (2.0 - GAMMA);

// STEP weights for a per-stage FLUX or REMOVAL quantity evaluated at the three step states. Use these
// -- never a bare stage coefficient -- for anything that must total over the whole step: the ocean
// outflow, the taper removals, and any diagnostic that has to close against the storage change.
inline const double W_OLD    = 0.5 * C1 * GAMMA;  // at w^n
inline const double W_YGAMMA = 0.5 * C1 * GAMMA;  // at Y_gamma
inline const double W_NEW    = C3;                // at w^{n+1}

// STEP weights for the active-set exfiltration multiplier discarded by each stage's pin. Different
// from the flux weights above because E1 is already a gamma*dt-scaled quantity (it comes out of the
// stage-1 equation, which is itself scaled by gamma), whereas F is always dt-scaled.
inline const double WE_STAGE1 = C1;
inline const double WE_STAGE2 = 1.0;

// THE SKIM AS A DEBIT ON THE NEXT COUPLING PASS: PER STAGE, NEVER RE-SPREAD (2026-12-19).
//
// Under surface_water.routing: continuous each coupling pass takes what the solve skimmed off the
// cell's recharge R, and the next pass solves again. Until this date the debit was the step total
// E = C1*E1 + E2 and nothing else, so the stages took it in recharge's own shares: gamma*E in
// stage 1 and C3*E in stage 2. That is what the solve shed only when E1/gamma == E2/C3, a steady
// seep. Where the seep changes within the step it is not: on transient Corsica at 5-yr steps one
// cell shed at 4.690 and 4.575 m per step in the two stages, the even debit took too little in
// stage 1 and too much in stage 2, and the cell ended 0.038 m below the surface it had been held
// at (benchmark/first_steps/results_skim_cause_stages.txt). The stage weights lived here and the
// re-spreading lived in the coupling, and nothing tied them together.
//
// SkimDebit holds what the passes of one step have taken from one cell: the step total, which is
// what R already carries, and the part of it that stage 1 shed. The residual asks stage1_source
// and stage2_source for each stage's source and has no other way to get it; with the shift a debit
// gives, stage 1 loses exactly E1 and stage 2 exactly E2, so a pass that hands the skim back
// solves the same two stage equations as the pass that shed it. The shift moves water BETWEEN the
// stages only: C1*stage1_source + stage2_source == R whatever it is, so the step's recharge, and
// with it the budget, cannot change. Pinned in src/test_tr_bdf2_balance.cpp.
inline double stage1_source(const double R, const double shift) { return GAMMA * R + shift; }
inline double stage2_source(const double R, const double shift) { return C3 * R - C1 * shift; }

// WHAT STAGE 2 CARRIES OVER FROM STAGE 1 AT A CELL A LAKE ANSWERS FOR (model: fully_coupled; 2026-12-24).
//
// Under model: fully_coupled stage 2 is a call of the extended FSM through (1 - gamma) dt from Y_gamma, and a cell's inflow to it is
// what BDF2 carries over from stage 1 plus the stage's own source, Qend:
//     inflow = (carried + Qend) / ((1 - gamma) dt).
// For a cell on its own path, carried = C2 x (stage 1's change of stored water with its evaporation added back),
// which is C2 x what flowed into it in stage 1. For a cell a LAKE answers for, that change holds one thing more:
// what the lake moved into the cell, from its other cells, to keep one level. Over one lake those moves add up
// to nothing, so while the cells stay in one lake it does not matter which cell they are carried at. It matters
// when the lake SPLITS: the moves stage 1's merged lake made between its two parts were carried into stage 2 as
// each part's own inflow, after the parts were two lakes. On tests/lake_in_solve_evaporation the merged lake
// moved 7.805 m^3/s into bowl A; in the stage 2 after the split A was handed 146.681 m^3/s where its own supply
// is 144.395 (C2 x the stage-1 move, spread over stage 2), and the bowls ended 1.05e-03 m high and 1.72e-03 m
// low (job 11059405). The move is the extended FSM's: it is decided in each stage's call of it, by the lakes as they
// stand then.
// So what is carried is what the cell ITSELF took in through stage 1, its own inflow, less what it sent over the
// last sill (which the step books as C1 x stage 1's, WE_STAGE1, as it always was); every lake of stage 2 makes
// its own moves. Over a lake that stays one lake, and that neither takes in another lake's overflow nor sends one
// its own, the sum is what it was. Runoff that runs to a lake (the runoff split, the extended FSM's `direct`) is not the
// cell's own inflow: what BDF2 carries of it is handed to stage 2's extended FSM as runoff (transient_groundwater.cpp,
// where the extended FSM is called).
//   WHAT ONE LAKE SENDS ANOTHER IS NOT CARRIED, AND WHAT A LAKE SHEDS TO THE OCEAN IS. A full lake fed by another's
// overflow is so charged C2 x its stage-1 shed and not handed C2 x the inflow that shed was made of; the lake above
// carries that inflow as its own. While the lake above overflows through stage 2 it hands it on and nothing is
// lost. Where it stops within the step and evaporates, it keeps the water and the lake below is short by it: in the case
// measured, by up to 1.5e-02 of one step's supply. No water is lost from the budget; the two lakes divide it differently. A repair (one
// number per lake for all that goes over its sills) puts the lower lake on the exact line in that case and does not
// measure better in the model, so it is not adopted: benchmark/minneopa/results.txt, section 76.
struct LakeCellStage1 {
  double stored0    = 0.0;   // stored water at w^n (m)
  double stored_end = 0.0;   // stored water at the accepted Y_gamma (m)
  double evaporated = 0.0;   // what stage 1 evaporated at the cell (m)
  double inflow     = 0.0;   // the cell's own inflow through stage 1: recharge and flow through the ground (m/s)
  double shed       = 0.0;   // what stage 1 sent from the cell over the last sill to the ocean (m)
};
inline double lake_stage2_carried(const LakeCellStage1& s1, const double tau1) {
  return C2 * (s1.inflow * tau1 - s1.shed);
}

// THE STEP'S WATER MOVED FROM LAKE TO LAKE, FROM THE TWO STAGES' CALLS OF THE EXTENDED FSM (model: fully_coupled; 2026-12-24).
//
// A lake's step balance is the sum of its two stages' changes, V(w^{n+1}) - V(w^n) = (stage 1) + (stage 2), and
// stage 2 starts from what lake_stage2_carried hands it. Write a lake's stage-1 change as
//     own1 + moved_in1 - moved_out1 - shed1 - evaporated1
// (own1 the cells' own inflow over the stage, `inflow * tau1`; moved_in and moved_out what the extended FSM took from
// and sent to other lakes, across a rank link or not). Stage 2 carries C2 x (own1 - shed1) and nothing of the moves,
// and adds its own source and its own call of the extended FSM. With C1 - C2 == 1 the step is
//     C1*own1 + own2 + (moved_in1 + moved_in2) - (moved_out1 + moved_out2) - (C1*shed1 + shed2) - (evap1 + evap2).
// So the shed to the ocean composes with the step weights WE_STAGE1, WE_STAGE2 (it is subtracted from the carry),
// and the water moved between lakes composes as the PLAIN SUM of the two stages (it is not carried at all), as the
// extended FSM's evaporation does. Until lake_stage2_carried a lake cell carried C2 x its whole stage-1 change, moves
// included, and the moves then composed as C1*stage1 + stage2, like the shed; the tally across rank links kept
// that composition after the carry changed. Pinned in src/test_tr_bdf2_balance.cpp against lake_stage2_carried.
inline double lake_moved_step(const double stage1, const double stage2) { return stage1 + stage2; }

struct SkimDebit {
  double step   = 0.0;   // C1*E1 + E2 summed over the passes, net of what was given back; never negative
  double stage1 = 0.0;   // the E1 part of it; C1*stage1 <= step

  double stage2() const { return step - WE_STAGE1 * stage1; }

  // One pass's skim: its step total and what stage 1 shed of it.
  void take(const double e_step, const double e_stage1) {
    step   += e_step;
    stage1 += std::min(e_stage1, e_step / WE_STAGE1);
  }
  // WATER HANDED BACK, PER STAGE. A debit is what a stage shed while the cell was held at its
  // ceiling, so a cell that is BELOW the ceiling with a debit standing may have been debited too
  // much (its neighbors moved since the pass that shed it), and gets back what fills it, up to
  // the debit. short_mid and short_end are how far below its ceiling the cell stands after stage 1
  // and at the end of the step, in m of water; a shortfall at or under `tol` is not acted on.
  //
  // THE END OF THE STEP ANSWERS FOR STAGE 2'S DEBIT FIRST. Stage 1's debit comes back only for a
  // cell that is short at BOTH times, and only for what stage 2's debit could not cover. Both
  // halves were measured, not chosen:
  //   - A cell may shed in stage 1 and stand below its ceiling at the end: a seep that dries up
  //     within the step does exactly that, and nothing is owed to it. Handed water for it, the
  //     cell shed it again in stage 1 and the passes alternated without end (tests/skim_stage's
  //     fixture at 4-yr steps, 1.577e-02 m each way).
  //   - A cell may stand below its ceiling after stage 1 and reach it by the end: a lake that
  //     rises within the step does that at every one of its cells, because the ceiling is the
  //     lake's level at the END of the step. Handed water for it, tests/skim_return's lake
  //     (30 cells, 0.817 m short mid-step) took 12 passes on a step that had taken 7.
  // What stage 1 gets back reaches the end of the step C1 times over (stage 2 carries
  // C1*V(Y_gamma)). Returns the step total handed back. With no stage-1 debit (a one-stage
  // scheme) this is min(step, short_end).
  double give_back(const double short_mid, const double short_end, const double tol) {
    const double back2    = (short_end > tol) ? std::min(std::max(0.0, stage2()), short_end) : 0.0;
    const double end_left = short_end - back2;
    const double back1    = (short_mid > tol && end_left > tol)
                                ? std::min({stage1, short_mid, end_left / WE_STAGE1}) : 0.0;
    const double back     = WE_STAGE1 * back1 + back2;
    stage1 -= back1;
    step   -= back;
    if (!(step > 0.0)) step = stage1 = 0.0;
    return back;
  }
  // The shortfall give_back would act on, before it acts: zero when the cell is not short where
  // one of its debits answers.
  double shortfall(const double short_mid, const double short_end) const {
    if (stage2() > 0.0) return short_end;
    return (stage1 > 0.0) ? std::min(short_mid, short_end) : 0.0;
  }
  // What stage 1's source differs by from recharge's own share, given that R carries -step.
  double shift() const { return GAMMA * step - stage1; }
};

}  // namespace trbdf2

#pragma once

#include "lake_link_tally.hpp"
#include "left_to_finish.hpp"
#include "solve_mark.hpp"
#include "layout.hpp"
#include "parameters.hpp"
#include "solve_timing.hpp"

#include <petscdm.h>
#include <petscdmda.h>
#include <petscerror.h>
#include <petscsnes.h>

#include <cstdint>

namespace wtm { struct ExtendedFsm; enum class ExitKind : std::uint8_t; }

namespace wtm { struct ExtendedFsmParts; struct ExtendedFsmTiming; }

struct AppCtx {
  PetscReal deltat;
  SNES snes               = nullptr;
  DM da                   = nullptr;
  Vec x                   = nullptr;  // Solution vector
  Vec b                   = nullptr;  // RHS vector
  Vec residual_vec        = nullptr;  // where the solver has the residual written (SNESSetFunction)
  Vec head_local          = nullptr;  // scratch: a head with its ghost cells. Whoever reads it fills it first
  Vec fdepth_vec          = nullptr;
  Vec ksat_vec            = nullptr;
  Vec mask                = nullptr;
  Vec topo_vec            = nullptr;
  Vec rech_vec            = nullptr;
  Vec porosity_vec        = nullptr;
  double last_cycle_dw       = 1e30;  // MAX |wtd_cycleN - wtd_cycleN-1| over land (worst-cell per-cycle change)
  double last_cycle_rms      = 1e30;  // RMS |wtd change| over land (robust: bulk convergence, ignores outliers)
  double last_cycle_fracabove = 1.0;  // fraction of land cells with |wtd change| > eq_tol (for the -wtm_eq_metric frac stop)
  // PURE-WATER-DEPTH per-cycle change = |S*Δwtd| = |ΔV|/area (secant S makes S*Δh ≡ the water volume moved).
  // Weighting head change by storativity collapses deep low-S cells (huge head swing, ~zero water) so they
  // cannot dominate the metric -- the FV-consistent convergence measure. Reported/threshold-able in m of water.
  double last_cycle_dw_water  = 1e30;  // MAX |S*Δwtd| over land (worst-cell per-cycle water depth, m water)
  double last_cycle_rms_water = 1e30;  // RMS |S*Δwtd| over land (bulk per-cycle water depth, m water)
  Vec starting_wtd        = nullptr;

  // LAKE STAGE (depth above topo, m). The active-set obstacle used to INFER this as
  // max(0, starting_wtd) -- i.e. from the table FillSpillMerge overwrites each step -- which made the
  // pin silently depend on that overwrite happening. Carried explicitly so the obstacle has its own
  // source: the reader and the writer are no longer the same line of code.
  //
  // A DEPTH above topo, not an elevation, deliberately: topo cancels out of the residual, and a stored
  // elevation would go stale because transient runs re-interpolate topography every cycle. Those were
  // two of the three reasons the value was inferred rather than stored; storing a depth keeps both, and
  // pays only the third (one array).
  Vec lake_stage          = nullptr;

  // FSM-delta source carrier, held SEPARATE from rech_source, because rech_source serves two roles that
  // must diverge under fsm_continuous. It is (1) the solve's source term and (2) the quantity
  // set_starting_values books as total_recharge_direct -- columns 19 and 9, defined in
  // benchmark/WATER_BUDGET.md as the EXTERNAL water entering the domain. FSM's per-step delta belongs in
  // the first role and not the second: it is water already inside the domain being redistributed, so
  // booking it as external input makes column 9 report something that is not an input at all. Measured on
  // tests/fsm_consistency, 120 yr, active_set + FSM: cumulative column 9 reaches -6.34e13 at cycle 1 and
  // stays negative to cycle ~20 before climbing back to 1.81e11. A negative cumulative external input is
  // meaningless, and it corrupts everything derived from it (ocean_loss_closing, column 16).
  //
  // This is a REPORTING fix and deliberately NOT a conservation fix -- there is nothing to fix there.
  // accumulate_budget_terms reads rech_vec (transient_groundwater.cpp:843), the FULL source term, which is
  // Andy's semantics: once FSM's water arrives DURING the step rather than between steps, the scheme's own
  // conservation law counts it as an input. So column 17 is defined on the full source and must not move.
  // Verified before and after on the same fixture: |col17|/col19 = 1.8953e-07 overwrite, 3.3002e-07 source.
  //
  // Column 16 remains mismatched under source coupling by construction, because it is built on the
  // EXTERNAL definition; WATER_BUDGET.md ("Two definitions of recharge") already states this and calls it
  // a definitional mismatch, not a leak. Zero unless fsm_continuous is on, so no other path is touched.
  //
  // SINCE 2026-10-02 IT IS A DIAGNOSTIC, not a source, and what is above is how it came to be: the solver's source is
  // the one recharge grid (rech_source) alone. This is FillSpillMerge's per-cell volume change for THE CURRENT PASS.
  // Two readers, and nothing else may rely on it -- the adaptive estimator uses it to identify the cells
  // FillSpillMerge touched (transient_groundwater.cpp, the COUPLING population), and the trace reports what moved.
  // ASSIGNED every pass, so it carries no state between passes and has no lifetime to get wrong. Being part of the
  // source is what made its lifetime load-bearing and wrong.
  Vec fsm_delta_vec = nullptr;
  // THE CROSS-STEP HANDOFF: the coupling increment NO SOLVE HAS CONSUMED YET.
  //
  // A pass is solve -> skim -> FillSpillMerge -> update the recharge grid, so within a step the
  // increments from passes 1..k-1 have each been seen by a later solve and are already in the state.
  // Pass k's has not. That one, and only that one, is what the next step must be given.
  //
  // IT IS THE FILLSPILLMERGE LEG ONLY. The grid update inside a step is `- skim + FSM`, but the skim
  // debit belongs to a re-solve from the ROLLED-BACK state. Across the step boundary the state is
  // kept and the solve has already removed the skimmed water, so only FillSpillMerge's placement is
  // still owed (see the write site in couple_surface_and_recharge, WTM.cpp).
  //
  // WHICH IS WHY A ONE-PASS RUN NEEDS NO SPECIAL CASE (Andy, 2026-10-02: "a single-iteration run
  // should be a simple special case of a many-iteration run"). At iterations: 1 this holds the whole
  // of FillSpillMerge's redistribution -- that IS the lagged coupling. At iterations: 8 it holds the
  // small converged remainder. Same loop body either way, and the behaviour is continuous in the
  // pass count instead of having a cliff at 1.
  //
  // ASSIGNED each pass, never accumulated. Accumulating would re-deliver increments the solve has
  // already absorbed, and across steps it would park the one-time disposal of the initial condition's
  // surface water permanently -- both measured on abandoned variants, 2026-10-01.
  Vec coupling_handoff = nullptr;

  // Distributed forcing fields for the recharge computation. Scattered from
  // rank-0 arp at init (fill_vectors_at_start) so recharge can be computed over
  // each rank's owned cells rather than serially on rank 0. See DISTRIBUTED_ARP_DESIGN.md.
  Vec precip_vec          = nullptr;
  Vec evap_vec            = nullptr;
  Vec open_water_evap_vec = nullptr;
  Vec runoff_ratio_vec    = nullptr;

  // Local ghost vectors for fields accessed at neighbor indices in FormFunctionLocal
  Vec topo_local   = nullptr;
  Vec fdepth_local = nullptr;
  Vec ksat_local   = nullptr;
  Vec T_local      = nullptr;  // scratch: 1/T, computed each F eval where a land cell reads it (PassCells, src/layout.hpp); elsewhere left as its last writer left it
  Vec cover_local  = nullptr;  // what covers each cell (across.hpp), with ghosts: the face table is made from it
                               // at rank boundaries. Scattered once at init (static within a run).
  Vec starting_wtd_local = nullptr;  // ghost w^n (previous-step wtd), for the -wtm_Tbar time-averaged
                                     // interblock transmissivity T̄ = (Φ(w^{n+1})-Φ(w^n))/(w^{n+1}-w^n):
                                     // a neighbour's T̄ needs its w^n, so w^n must be ghosted. Re-
                                     // scattered each solve in update() (w^n changes per step). Only
                                     // used on the -wtm_Tbar path.

  // --- Semi-implicit Picard path (gated behind solver.method: picard; default off) ---
  // The row-scaled operator A(x) uses centre-cell storativity (so porosity and
  // starting_wtd are read owned-only, no ghosts); only the harmonic-mean T needs
  // neighbor heads, which come from ghost-scattering the iterate x each assembly.
  // See PICARD_MATH.md.
  bool use_picard = false;
  Mat picard_A    = nullptr;  // assembled SPD operator A(x) (also the GAMG preconditioner); made at its first solve
  Vec picard_r    = nullptr;  // residual work vector for SNESSetPicard

  // --- Newton-Krylov path (gated behind -wtm_newton; default off) ---
  // Opt-in true Newton on the matrix-free residual (FormFunctionLocal): registers the analytic
  // Jacobian FormJacobianLocal (∂F/∂x of the conservative-FV flux + secant storativity + sink/evap
  // tangents). NON-symmetric (dT/dw) → GMRES, not CG. For cold-start equilibrium where the frozen-
  // operator solvers (Anderson/Picard) diverge from far; see benchmark/EQUILIBRIUM_ROBUSTNESS.md.
  bool use_newton = false;
  Mat  newton_J   = nullptr;  // the Jacobian (GAMG preconditions with it too); made at its first solve

  // Scratch for the test of cells that crossed their neighbors (count_crossings); made at its first use.
  Vec step_start_head       = nullptr;
  Vec step_start_head_local = nullptr;

  // Volume-weighted per-solve convergence (#127): judge the SNES step in WATER (|S*Δwtd|) instead of head, so
  // the per-solve gate matches eq_tol / dt_tol (all water). DEFAULT ON since #61. DIAGNOSTIC when !govern
  // (prints head-vs-water step, defers the verdict to SNESConvergedDefault -- changes nothing); GOVERN swaps
  // the head stol test for the water one (atol/rtol/maxit unchanged). See VolumeStepConverged.
  // WHY IT IS THE DEFAULT (#61): a HEAD step tolerance is a length, and the budget it has to agree with is a
  // volume. Measured, 294 solves: 88% exited on the head stol test having reduced the residual by as little
  // as 1.8e-04, because on a warm step the update is already tiny at iteration 1 -- and the exact budget then
  // reports the un-driven residual as real unbalanced mass (worst per-step 9.4e-05 of recharge). In water the
  // same runs close to 3.9e-07..1.9e-06 for +1.8% wall. It also stops a few very deep cells, where a metre of
  // head is little water, from speaking for the whole grid.
  // TWO INDEPENDENT THINGS, and they used to be tangled. `vol_step_trace` only PRINTS; it cannot move
  // the answer. `snes_volume_conv_govern` swaps the per-solve stol test from head to water and DOES move
  // it. Previously the printing flag was force-set by governing, and the print was then gated on
  // `conv && !govern` -- so governing silently SUPPRESSED the trace and the two could never be had
  // together. Now output.trace: [water_step] drives the first and solver.convergence.metric the second.
  bool      vol_step_trace          = false;   // output.trace: [water_step] -- per-iteration line, answer-neutral
  bool      snes_volume_conv_govern = true;    // solver.convergence.metric: volume (DEFAULT) -- authoritative
  PetscReal residual_water_tol      = 0.0;     // solver.convergence.residual_water_share, resolved to m of water (0 = off)
  long      residual_water_stops    = 0;       // solves it ended
  double    stop_prev_rms           = -1.0;    // the last iteration's water step (root-mean-square); < 0: none yet in this solve
  double    stop_rate               = 1.0;     // the rate at which the water step shrinks
  PetscReal snes_volume_conv_tol    = 1e-8;    // -wtm_snes_vol_tol: relative water-step tolerance (matches snes_stol)
  // THE WATER-STEP TEST MAY NOT SPEAK UNTIL THE RESIDUAL HAS COME DOWN (#104). A relative STEP test
  // cannot tell "converged" from "stalled"; this gate supplies the missing half. The step verdict is
  // refused while fnorm > snes_residual_gate * fnorm_0, i.e. until the solve is demonstrably in its
  // asymptotic regime rather than sitting on a plateau. RELATIVE to the first residual on purpose --
  // an absolute bound would not carry from a 96-cell fixture to a 384k-cell domain.
  PetscReal snes_residual_gate = 1e-5;         // solver.convergence.residual_gate
  PetscReal snes_fnorm0        = -1.0;         // this solve's first residual; < 0 until it == 0 is seen
  // WHAT THIS RUN HAS DEMONSTRATED IT CAN REACH. Learned, not configured: every solve that converges
  // records the residual it settled at, and the running MAX is this problem's observed floor. The gate
  // below judges a solve against that rather than against a fixed reduction, because a fixed reduction
  // is unsatisfiable wherever the residual genuinely floors. Negative until the first solve converges.
  PetscReal snes_floor_ref = -1.0;
  // GROWTH BY COST (2026-12-18; the rule is in the adaptive loop of WTM.cpp). The controller's error
  // estimate says how long a step MAY be. In a settled state it allows any length, so something else
  // must decide, and that is cost: Anderson's iterations grow with the step, a longer step can need
  // one more coupling pass, and past a grid-dependent length a solve wanders for thousands of
  // iterations. The quantity to minimize is solver work per unit of model time, so that is what is
  // compared, directly: a longer step is taken as a trial and kept only if it did not cost more per
  // unit time than the step before it. Until this, growth was refused after any solve of more than
  // grow_if_niter_leq iterations, a number with no meaning in the problem: it held Esquibel at 16
  // days and left Corsica wherever its history put it (9.84 yr in one run, 4.35 yr in another).
  //   Growth is by the full factor `grow` or not at all (update(), where the factor is set), so a
  //   trial compares two clearly different lengths. Cost against length is not smooth: a slightly
  //   longer step that needs one more pass costs half as much again (Esquibel: 33 iterations at 18
  //   days, 49 to 67 at 19, 40 at 25), and a rule that crept upward stopped at the first such jump.
  //   After a failed trial the run waits before the next one, twice as long after each failure in
  //   a row, so in a state that does not change the trials die away.
  //   A trial is two steps, and it is compared with the mean of at least two steps at the length
  //   it grew from, because the cost at one length varies from step to step with the number of
  //   passes (Esquibel, settled, 92 days: 139 to 282 iterations).
  //   A trial step is stopped once it has spent twice what the same model time costs at the old
  //   length: giving up then and redoing the time at the old length costs at most three times
  //   the best, whatever the longer step would have gone on to cost (on Esquibel a 1-yr attempt
  //   wandered for more than 9000 iterations).
  //   dtc_its_step        solver iterations of the step attempt so far: every pass, every stage
  //   dtc_its_stage1      TR-BDF2 stage 1's iterations in the solve just made
  //   dtc_len_n, _its     full steps taken at the present length, and their iterations summed
  //   dtc_trial_left      trial steps still to take at the present length (0 = not on trial)
  //   dtc_trial_from_dt, _from_rate   the length it grew from; its mean iterations per second
  //   dtc_hold            growth proposals still to pass over before the next trial
  //   dtc_backoff         the wait that the last failed trial set (0 after a success)
  int    dtc_its_step        = 0;
  int    dtc_its_stage1      = 0;
  int    dtc_len_n           = 0;
  long   dtc_len_its         = 0;
  int    dtc_trial_left      = 0;
  double dtc_trial_from_dt   = 0.0;
  double dtc_trial_from_rate = 0.0;
  int    dtc_hold            = 0;
  int    dtc_backoff         = 0;
  //   dtc_step_cut        the attempt under way was cut to the end of a report: it is not a trial step, and the
  //                       trial's in-solve stop passes over it (a remainder's cost says where the report ended)
  bool   dtc_step_cut        = false;
  // A SOLVE THAT ENDS WITHOUT CONVERGING SAYS SO (Andy, 2026-12-26: "make noisy at least"). Until then a TR-BDF2
  // first stage that ran to the iteration cap under adaptive steps returned its reject without a line of any
  // kind (no CONVERGED or DIVERGED line, no DTTRACE), and the step was retried at a quarter: on Esquibel's
  // first step from saturation 182 of 307 s. Now every such solve is printed where it happens, traced (DTFAIL),
  // and counted, and the counts close the run (transient_groundwater.cpp, say_solve_stopped; WTM.cpp, run()).
  //   dtc_trial_stopped   the growth-by-cost rule stopped this solve (VolumeStepConverged), not the cap
  //   solve_stops_cap     solves that ended at the iteration cap (solver.max_iterations)
  //   solve_stops_trial   solves the growth-by-cost rule stopped at twice their worth
  //   solve_stops_other   solves that ended for any other reason short of converging
  //   solve_stops_worst   the largest residual norm one of them stopped at
  bool   dtc_trial_stopped   = false;
  long   solve_stops_cap     = 0;
  long   solve_stops_trial   = 0;
  long   solve_stops_other   = 0;
  double solve_stops_worst   = 0.0;
  // STEPS REJECTED BECAUSE A CELL CROSSED ITS NEIGHBORS (neighbor_heads.hpp; transient_groundwater.cpp,
  // reject_for_crossings): how many, the most cells in one of them, the furthest one ended under its lowest neighbor.
  long   crossing_rejects    = 0;
  long   crossing_cells_most = 0;
  double crossing_worst      = 0.0;
  // THE COUPLING PASSES AND THE SOLVE ARE ONE ITERATION (2026-12-18; benchmark/esquibel/passes).
  // A step is solved once per coupling pass. Until this, every pass began from the table at the
  // start of the step and was converged in full, so a pass cost a whole solve while the correction
  // between passes was four orders larger than what each solve was taken to. Now a pass begins
  // each stage from the previous pass's answer for that stage (the STARTING GUESS only: the
  // start-of-step table in the equation is untouched), every pass but the accepted one stops once
  // its residual is pass_loose_factor below where that solve began, and all passes of a step are
  // judged against the residual the step's first pass began with. take_step (WTM.cpp) sets these.
  bool      pass_guess_valid  = false;   // an earlier pass of this step attempt has left its answers
  Vec       pass_guess_stage1 = nullptr; // TR-BDF2: the previous pass's stage-1 answer
  Vec       pass_guess_final  = nullptr; // the previous pass's end-of-step answer
  bool      pass_warm_active  = false;   // this solve began from a previous pass's answer
  PetscReal pass_fnorm0[3]    = {-1.0, -1.0, -1.0};  // by tr_stage: the first pass's starting residual
  PetscReal pass_fnorm_start  = -1.0;    // this solve's own starting residual
  double    pass_loose_factor = 0.0;     // > 0: stop this solve that far below its own start
  bool   pass_wants_full = false;   // a loose pass saw an error the step controller would reject: solve the next pass in full and let it decide
  // Absolute escape, for the case the learned reference cannot cover: a run whose solves all exit on
  // the STEP test never records a residual verdict, so no reference is ever established, and a warm
  // solve starting at machine precision is then blocked by the bootstrap. RELEASES only.
  PetscReal snes_residual_floor = 1e-10;
  Vec       vol_prev_x              = nullptr;  // previous accepted iterate, to diff the step directly (Anderson's
                                               // SNESGetSolutionUpdate is NOT the accepted step -- ~10x larger)

  // --- Newton dt-continuation (gated behind -wtm_dt_continuation; needs -wtm_newton) ---
  // Pseudo-transient continuation for EQUILIBRIUM from a far guess: start deltat small (so the storage
  // term S/deltat keeps the Jacobian diagonally dominant -- a large step from far overshoots into a
  // SINGULAR Jacobian), and grow it geometrically after each converged step so it reaches a near-steady
  // large dt as the state warms. deltat persists across cycles, so it ramps toward equilibrium. GROW-
  // ONLY (no reject/retry yet), so it must be ramped gently enough not to overshoot. The per-step
  // recharge is rescaled to rate*deltat in update() (rech_source is baked at rate*params.deltat), so the
  // steady state is correct at ANY ramped dt (recharge and flux both scale with dt -> dt cancels at the
  // fixed point). See benchmark/EQUILIBRIUM_ROBUSTNESS.md.
  bool   use_newton_continuation = false;
  double dtc_dt0                 = 0.0;   // solver.newton.dt0 as RESOLVED [s]; 0 = the ramp is not in use
  double dtc_grow                = 1.5;   // dt growth when a step converges EASILY (-wtm_dtc_grow)
  double dtc_shrink              = 0.25;  // dt shrink on a REJECTED (non-converged) step (-wtm_dtc_shrink)
  double dtc_dt_max              = 0.0;   // cap on deltat [s]; 0 => set from params in InitialiseSNES
  // FLOOR on deltat [s]; 0 disables it. TWO DIFFERENT BEHAVIOURS, keyed on WHY dt is shrinking -- this
  // split is the convention in every adaptive integrator that implements a floor at all (SUNDIALS
  // CVODE/ARKODE/IDA, MODFLOW 6 ATS, PETSc TSAdapt, ParFlow):
  //   CONTROLLER path -- the PI law merely PROPOSES something smaller: CLAMP to the floor, take the
  //     step, accept the error. The run continues at known-degraded accuracy rather than stopping.
  //   FAILURE path -- a step was REJECTED while already at the floor: ABORT IMMEDIATELY, without
  //     consuming another retry. Clamping here would retry the identical step forever.
  // The asymmetry is deliberate and unanimous: SUNDIALS tests `(|h| <= hmin*ONEPSM) || (nef == maxnef)`
  // -- OR, not AND -- so a failure at the floor short-circuits the retry counter rather than exhausting
  // it. MODFLOW 6 has no retry counter at all; DTMIN *is* its terminator. The point is the DIAGNOSIS:
  // "rejected at the floor" names the cause, where "ran out of retries" names only the symptom.
  double dtc_dt_min              = 0.0;
  long   dt_floor_clamped        = 0;    // how many steps the floor CLAMPED (controller path). Reported
                                         // at the end of a run: a floor-clamped step ran at degraded
                                         // accuracy, and that must be visible without a verbose flag.
                                         // ParFlow is the precedent -- it logs a per-step reason code
                                         // for whatever constraint set dt.
  int    dtc_easy_iters          = 8;     // grow dt only if the step converged in <= this many Newton iters
                                          // (-wtm_dtc_easy_iters); otherwise hold dt (near the safe ceiling)
  int    dtc_max_retries         = 15;    // consecutive rejects before giving up (-wtm_dtc_max_retries)
  // Equilibrium detector: set by update() to the global max |w^{n+1}-w^n| this step; the continuation
  // reports it per cycle (→ 0 at steady state). A residual/state-change SER dt controller was tried and
  // is worse than growing on solve-ease (see WTM.cpp), so this is a diagnostic, not a step controller.
  double last_dh_max             = 0.0;
  std::int64_t last_dh_at        = -1;  // the place in the map, or the list, of the land cell of last_dh_max (diagnostic)
  int    last_dh_nflicker        = 0;   // # land cells with per-sub-step |Δw| > 1mm (within-cycle flicker diagnostic)
  // Convergence-based early stop (-wtm_eq_tol, metres OF WATER -- |S·Δwtd|, not head; 0 = off): stop the cycle loop once the PER-CYCLE
  // water-table change (last_cycle_dw = max|wtd_N - wtd_{N-1}| over land, the honest steady-state measure)
  // stays below eq_tol for two consecutive cycles, instead of always running the full total_time. The per-SUB-STEP
  // max|Δw| (last_dh_max) is NOT used for the stop: at lake/shore free boundaries it carries a cosmetic
  // within-cycle flicker that returns to the same value each cycle, so gating on it would never settle. The
  // achievable floor is set by that cosmetic lakeshore wiggle, so tighter tolerances need it excluded.
  // Default (resolved in InitialiseSNES): 0.01 m for equilibrium runs (~1 cm per ~1-yr cycle), 0 = off for
  // transient runs (which must play out in full). Pass -wtm_eq_tol 0 to disable it on an equilibrium run.
  double eq_tol                  = 0.0;  // pre-resolution sentinel; InitialiseSNES sets the run-type default
  int    settled_count           = 0;
  // -wtm_eq_metric: how the per-cycle change is aggregated for the equilibrium stop. 0=max (worst cell,
  // strict -- but worst-cell-hostage: one slow deep cell can keep it from ever firing), 1=rms (bulk),
  // 2=frac (DEFAULT: converged when < eq_frac of cells exceed eq_tol; robust + still precise -- the
  // measured best trade, see benchmark/adaptive_dt).
  int    eq_metric               = 2;      // frac (99.9% of cells) -- the measured default
  double eq_frac                 = 0.001;  // run.equilibrium_stop.frac: allowed fraction above eq_tol (0.1%)

  // --- BDF2 time integration (gated behind -wtm_bdf2; implies the Picard path) ---
  // Second-order backward differentiation: (3h^{n+1} - 4h^n + h^{n-1})/(2dt) = RHS.
  // vs backward Euler this doubles the diffusion coefficient (dt->2dt) and the storage
  // diagonal (S_c->3S_c), and the RHS becomes S_c*(4h^n - h^{n-1} + 2*rech). Needs the
  // previous-previous head h^{n-1} = starting_wtd_prev + topo (centre only, no ghosts);
  // step 0 has no h^{n-1} so it bootstraps with backward Euler. See BDF2_ADAPTIVE_DESIGN.md.
  bool   use_bdf2          = false;
  bool   bdf2_have_history = false;  // false until the first step has produced an h^{n-1}
  double bdf2_prev_dt      = 0.0;    // Δt_{n-1}: previous step size, for the variable-step
                                     // ratio ω = Δt_n/Δt_{n-1} (ω=1 when Δt is constant, i.e.
                                     // fixed-step BDF2). Set to the initial deltat at init.
  Vec    starting_wtd_prev = nullptr;  // h^{n-1} carrier (wtd), owned-range
  // model: fully_coupled with TR-BDF2: the first stage's solve starts from a line through the starts of
  // the last two steps (first_stage_from_line in transient_groundwater.cpp). It reads the same
  // h^{n-1} carrier and bdf2_prev_dt, which are kept for it too.
  bool   first_stage_from_line = false;

  // --- Adaptive time stepping (gated behind -wtm_dt_adaptive; implies BDF2 -> Picard) ---
  // After each step the local error is estimated from the deviation of the solution from a linear
  // extrapolation of the history (~O(dt^2)), and the step size is set to hold that near dt_tol.
  // A LARGE overshoot is REJECTED and retried at a smaller dt (up to dtc_max_retries); a mild one is
  // accepted and simply followed by a smaller step. The reject path returns before every accumulator,
  // so a thrown-away step books nothing -- #41 audited this and found the rollback already correct.
  // UNITS: dt_tol is in WATER, not head -- the estimate differences storedVolume() (stored water per
  // unit area, a water depth), so it shares eq_tol's units and the exact budget's. See CreateSNES.cpp
  // where the two are reconciled, and BDF2_ADAPTIVE_DESIGN.md.
  bool   use_dt_adaptive = false;
  double dt_tol          = 0.1;    // target per-step local error, in WATER (|ΔV| per unit area, metres of water)
  bool   dt_norm_rms     = true;   // adaptive error norm: RMS (DEFAULT; robust on cold spin-up) | MAX via -wtm_dt_norm_max.
                                   // Under the water (volume) step-error the MAX worst-cell norm is hostage to a few
                                   // surface-kink cells and can stall a cold start (GH #13); RMS averages them out.
  double dt_prev_est     = 0.0;    // previous accepted step's error estimate (PI-controller history; 0 = none)
  bool   fsm_trace       = false;  // output.trace: [fsm] -- the LAKE CONFIGURATION after each FSM call.
                                  // Answer-neutral. Exists because the lake configuration is the quantity
                                  // whose DISCRETE changes make the answer non-monotone in the time step
                                  // (see benchmark/BDF2_ADAPTIVE_DESIGN.md sec. 3.5): refining dt can settle
                                  // on a different set of wet cells and so a different -- occasionally worse
                                  // -- answer. Without this, that shows up only as an unexplained difference.
  bool   budget_trace    = false;  // output.trace: [budget] -- per-STEP identity terms, both storage
                                   // computations side by side. Answer-neutral. See #52.
  bool   dt_trace        = false;  // -wtm_dt_trace: report (dt, est, tol, factor, iters, accepted) for every
                                   // adaptive step, accepted or rejected. The local error estimate STEERS the
                                   // integration, but was computed every step and reported NOWHERE -- so no
                                   // test, no run log and no diagnostic could see whether it responded to dt
                                   // at all. That is how a generic-branch estimator with observed order
                                   // p = 0.00 (constant in dt) went unnoticed. Machine-readable
                                   // ("DTTRACE k=v ..."); consumed by tests/estimator_order.

  // Modeling options (metres, default 0): round the two C0 kinks in the depth-integrated
  // transmissivity, each independently -- -wtm_ksat_soilbottom_smoothing_width at -1.5 m (the
  // conductivity profile's constant->exponential-decay transition) and -wtm_ksat_surface_smoothing_width
  // at 0 m (the land surface). Both 0 keeps the exact production piecewise (C0) Fan S4/S6 form; a
  // positive width uses the smooth (C-inf) form in the Picard operator at that boundary. Physically
  // a sub-grid conductivity smoothing. Read directly from the options DB in FormPicardOperator (no
  // AppCtx flag). Note: smoothing does NOT by itself restore BDF2 order 2 -- the order-1 cause was
  // the storativity treatment; see BDF2_ADAPTIVE_DESIGN.md.

  // --- TR-BDF2 (solver.time_integration: tr-bdf2; matrix-free Anderson only) ---
  // L-stable, strongly (monotone) damped 2nd-order-in-time alternative to BDF2-on-V, for the matrix-free
  // Anderson residual. One step = TWO staged implicit solves: (1) a trapezoidal sub-step to t+gamma*dt
  // giving the intermediate Y_gamma, then (2) a BDF2 sub-step from (w^n, Y_gamma) to w^{n+1}. gamma=2-sqrt2;
  // both stages share the diagonal (SDIRK). Self-starting (no w^{n-1}). Unlike plain BDF2 its stiff-mode
  // damping is monotone (not oscillatory), so it is the safe choice if BDF2 rings on Anderson near the
  // step ceiling. tr_stage selects the residual branch; tr_ygamma carries Y_gamma between the two solves;
  // tr_expl caches the explicit old-state (w^n) flux+removal that the trapezoidal stage needs. See
  // benchmark/TBAR_TIME_AVERAGING.md.
  bool use_tr_bdf2 = false;
  int  tr_stage    = 0;        // 0 = n/a; 1 = trapezoidal stage; 2 = BDF2 stage

  Vec  tr_ygamma   = nullptr;  // intermediate Y_gamma (owned range; storage is centre-only)
  Vec  tr_expl     = nullptr;  // dt*(N(w^n)/A_j + removal(w^n)) per owned land cell (explicit TR half)
  // -wtm_active_set x TR-BDF2: the exfiltration multiplier is a PER-STAGE quantity, and the step's is
  // E = C1*E1 + E2 (src/tr_bdf2_coefficients.hpp). tr_exfil_stage1 parks E1, captured at the converged
  // Y_gamma, until stage 2 has produced E2. tr_fwork is the throwaway residual vector for the explicit
  // post-solve SNESComputeFunction calls that put each stage's multiplier at its ACCEPTED state rather
  // than at whichever trial iterate the solver happened to evaluate last. Allocated lazily (both flags
  // must be known); nullptr otherwise.
  Vec  tr_exfil_stage1 = nullptr;
  Vec  tr_fwork        = nullptr;
  // THE POINT OF THE LAST RESIDUAL EVALUATION (transient_groundwater.cpp, "evaluated_at_accepted"):
  // this rank's owned heads, the stage and the step length it was made at. After a solve the
  // residual is evaluated once more at the accepted iterate, so that what an evaluation writes
  // beside the residual (exfiltration, evaporation along the paths, the lakes) is that iterate's.
  // When the solver's own last evaluation was already there, that one is not made again.
  std::vector<double> last_eval_x;
  int                 last_eval_stage = -99;
  double              last_eval_dt    = 0.0;
  long                evals_made = 0, evals_spared = 0;   // for the run's report
  // What each stage's recharge differs by from its own share of the step, from the skim the
  // coupling passes of this step have debited (trbdf2::SkimDebit::shift; src/tr_bdf2_coefficients.hpp).
  // Zero at the start of every step, written by take_step after each pass; nullptr until a step
  // with more than one pass has run under TR-BDF2 with the active set.
  Vec  tr_stage_shift  = nullptr;
  // model: fully_coupled: what the last residual evaluation charged each cell as evaporation along
  // its path through the stage (m), and stage 1's value at its accepted state, parked for stage 2
  // and for the booking exactly as tr_exfil_stage1 is. nullptr unless the key is on.
  Vec  evap_path_vec   = nullptr;
  Vec  tr_evap_stage1  = nullptr;
  // ...and the unmet ET beside it (wtm::EvapPath::unmet: the land rate the depth ramp turned off), made by the same
  // evaluation from the same path, parked for the booking the same way. Not water: the books report it, in no balance.
  Vec  unmet_path_vec  = nullptr;
  Vec  tr_unmet_stage1 = nullptr;
  // model: fully_coupled: each cell's own stage-1 inflow (lake_q_vec) at the accepted Y_gamma, parked for stage 2:
  // what a cell a lake answers for carries over (trbdf2::lake_stage2_carried). nullptr unless the lakes are on.
  Vec  tr_lake_q_stage1 = nullptr;
  // model: fully_coupled: the lakes (rank 0; built with the depression hierarchy in WTM.cpp), and the
  // scratch the residual uses to hand each cell's stage inflow and starting stored water to the
  // lake paths on rank 0 and to take their answers back. All nullptr unless the key is on.
  const wtm::ExtendedFsm* lakes = nullptr;
  // ...and how the water each cell sheds leaves the model, to the sea or over a catchment boundary (rank 0; with the lakes)
  const std::vector<wtm::ExitKind>* leaves_by = nullptr;
  Vec  lake_q_vec = nullptr, lake_s0_vec = nullptr, lake_target_vec = nullptr, lake_evap_vec = nullptr,
       lake_shed_vec = nullptr, lake_unmet_vec = nullptr;
  // What the lake cells evaporated and shed (lake_evap_vec, lake_shed_vec, and the lake cells of evap_path_vec and
  // exfiltration_vec) is made once a solve, by the finish (transient_groundwater.cpp, finish_lake_fields), not at every
  // evaluation (2026-12-26). An evaluation leaves them to it, and a reader asks before it reads (wtm::LeftToFinish).
  wtm::LeftToFinish lake_fields;
  // THE SOLVE'S MARK (2026-12-26; src/solve_mark.hpp): moved at every SNESSolve. Each lake cell's stored water at the
  // start of the stage is fixed for a solve, so it is gathered to the lake cells once a mark (lake_s0_kept), and the
  // standing lakes kept from one call of the extended FSM to the next fit by the mark (wtm::LakeStandingMemo::mark).
  long              solve_mark = 0;
  wtm::GatheredOnce lake_s0_kept;
  // 1 where the lake network answers for the cell, 0 elsewhere; refilled when the network is rebuilt.
  Vec  lake_member_vec = nullptr;
  // 1 where the water a cell sheds leaves the model over a catchment boundary, 0 where it goes to the sea (leaves_by, on
  // the rank that has the cell); refilled with it.
  Vec  over_boundary_vec = nullptr;
  // each network cell's own path through the stage (wtm::lake_cell_own_path), computed where the cell lives
  Vec  lake_own_end_vec = nullptr, lake_own_evap_vec = nullptr, lake_own_at_vec = nullptr, lake_own_unmet_vec = nullptr;
  long lakes_version = 0, lake_member_version = -1;
  // model: fully_coupled with a runoff split: the rate (m/s) at which water runs off each cell without
  // entering its ground, on rank 0 for the extended FSM; empty when there is no split. Constant
  // through a solve, so it is gathered once before it.
  std::vector<double> lake_direct_full;
  // The lake network held in parts, each unit on the rank that holds it (src/extended_fsm_parts.hpp).
  wtm::ExtendedFsmParts* extended_fsm_parts = nullptr;
  bool                lake_direct_on = false;
  double              lake_direct_nominal_dt = 0.0;   // the step length infiltration_excess_dist_vec was built for (s)
  double lake_dropped = 0.0;   // water a call of the extended FSM found above a lake's top at the end of a stage (m^3); must stay 0
  // model: fully_coupled: the water this rank's units handed across rank links and were handed (wtm::LakeLinkTally,
  // src/lake_link_tally.hpp). link_eval is the last residual evaluation's, reset at the start of each; link_stage[0]
  // and [1] are each stage's at its accepted state, parked where that stage's exfiltration is (update()).
  // take_step composes the step from them as the step's exfiltration is composed and books it (WTM.cpp).
  wtm::LakeLinkTally link_eval, link_stage[2];
  double link_run_sent = 0.0, link_run_received = 0.0;   // this rank's, summed over the accepted steps (m^3)
  long   link_steps_apart = 0;                           // accepted steps whose totals over the ranks differ by more than rounding
  double link_worst_apart = 0.0;                         // the largest such difference, as a share of what was sent
  // Records the pipe between ranks refused (no link of the rank brings them, or they came after the extended FSM ran on
  // the unit they were for: wtm::ExtendedFsmPartsPipe), and their water (m^3): this rank's, over EVERY evaluation of the run, accepted or
  // not. Zero by construction; any is said at the end of the run.
  long   link_refused_records = 0;
  double link_refused_water = 0.0;
  // The cells the residual's pass visits (src/layout.hpp), made with the face table (scatter_static_fields).
  wtm::PassCells pass_cells;
  // dev.scaled_residual: each owned cell's scaling of the last residual evaluation (transient_groundwater.cpp).
  std::vector<double> residual_scale;
  // dev.scaled_residual: the damping of this solve, as a gain on the scaled residual. The solver
  // takes 0.5 of a correction (-snes_anderson_beta); the damping wanted is 1 / (1 + rho), rho the
  // mean over the land cells of 1 - 1/(a cell's scale), so the gain is 2 / (1 + rho): between 1
  // (cells ruled by their neighbors: half a correction) and 2 (cells independent: all of it). Set
  // at the first residual of a solve and held through it (transient_groundwater.cpp).
  double residual_gain = 1.0;
  double residual_rho  = 0.0;                    // that mean, for the run's report
  double residual_rho_min = 1.0, residual_rho_max = 0.0;   // its range over the run's solves
  // output.trace.timing: THIS RANK'S clock time in each part of the residual, summed over the run's
  // evaluations (transient_groundwater.cpp, FormFunctionLocal), reported rank by rank at the end of the
  // run as RANKTIME (WTM.cpp). The parts under model: fully_coupled: the lake fields brought to the extended FSM
  // (lake_in), the extended FSM on this rank's own lake units (efsm), the exchanges with other ranks inside the
  // extended FSM, where a rank also WAITS for the ranks upstream of it (exchange), and the answers taken back
  // (lake_out). `cells` is the pass over this rank's cells, from the entry into the evaluation to the end of
  // that pass, read by its own clock. (Until 2026-12-24 it was the evaluation less the four lake parts, and so
  // held whatever else the evaluation did: benchmark/minneopa/results.txt, section 47.) After the lakes: the
  // lake cells' residuals written (lake_resid), and the tail of the evaluation (tail), of which the time inside
  // the one call to all ranks made there, the sum for dev.scaled_residual's damping at the first evaluation of
  // a solve, is kept by itself (damping_wait). cells + lake_in + efsm + exchange + lake_out + lake_resid + tail
  // is the evaluation.
  long   lake_standing_taken = 0, lake_standing_made = 0;   // calls of the extended FSM that took up the kept standing lakes, and that made them (this rank)
  double rank_time_residual = 0.0, rank_time_lake_in = 0.0, rank_time_efsm = 0.0, rank_time_exchange = 0.0, rank_time_lake_out = 0.0;
  double rank_time_cells = 0.0, rank_time_lake_resid = 0.0, rank_time_tail = 0.0, rank_time_damping_wait = 0.0;
  // OUTSIDE THE RESIDUAL (2026-12-26): the lake cells' evaporation and shedding finished once a solve (lake_finish,
  // finish_lake_fields; `lake_finishes` of them).
  double rank_time_lake_finish = 0.0;
  long   lake_finishes = 0;
  long   rank_evaluations = 0;
  wtm::ExtendedFsmTiming* extended_fsm_timing = nullptr;   // output.trace.timing: the extended FSM's seconds by part and by unit (this rank); null when off
  wtm::SolveTiming solve_timing;   // output.trace.timing: this rank's seconds outside the residual, by part (SOLVETIME; src/solve_timing.hpp)
  long lake_calls = 0, lake_events = 0, lake_spills = 0, lake_merges = 0, lake_splits = 0, lake_ran_out = 0;
  long lake_sheet_steps = 0, lake_sheet_declined = 0;   // the shared flat clock: its starts and sharings, and its refusals   // summed over residual evaluations (rank 0)
  // w^n as a HEAD (ocean cells at the Dirichlet 0), so the step's land->ocean flux quadrature can be
  // evaluated at the old state. starting_wtd cannot be used directly: it stores 0 at ocean cells as a
  // MARKER rather than as a head. Lazily allocated under TR-BDF2 only.
  Vec  tr_head_old     = nullptr;
  // THE ACCEPTED STEP. One record of the interval the model has just committed to, written once when a
  // step is accepted and read by everything that accounts for it.
  //
  // It exists because `deltat` is MUTABLE and means different things at different moments: the adaptive
  // controller advances it to the NEXT step's size, and couple_surface_and_recharge runs after update()
  // returns, by which time `deltat` no longer describes the step being accounted for. Reading `deltat`
  // there is how the routed channel came to be scaled by the wrong interval. Anything that runs after
  // the solve and needs to know how long the step it is accounting for actually lasted must read THIS.
  //
  // `dt` equals params.deltat on every fixed-dt path. `elapsed_from`/`elapsed_to` bracket the interval
  // in simulated time, which is what a channel handed over at an irregular cadence needs -- the amount
  // to book is a rate times the interval SINCE THE LAST HANDOFF, not one step's worth.
  struct AcceptedStep {
    double dt           = 0.0;  // duration of the step just accepted
    double elapsed_from = 0.0;  // simulated time at its start
    double elapsed_to   = 0.0;  // and at its end
  };
  AcceptedStep step;

  // BDF2-on-V (solver.time_integration: bdf2; implies BDF2 -> Picard): discretize the nonlinear storage with the
  // 3-level BDF2 difference of the stored volume V ((3V^{n+1}-4V^n+V^{n-1})/2dt = flux), using the
  // TANGENT dV/dh on the operator diagonal -- instead of the 2-level backward-Euler secant
  // storativity, which caps the achieved order at 1. Restores genuine 2nd order, physics-preserving
  // (no fixed-point shift). See BDF2_ADAPTIVE_DESIGN.md.

  // Scratch global vector, for a field the model works on that is not yet a vector's own (WTM.cpp). Owned by the
  // context; destroyed in finalise() before PetscFinalize.
  Vec wtd_global = nullptr;

  // THE LAYOUT (src/layout.hpp): which of the grid's cells this rank holds and how they lie in its vectors; the
  // grid's faces and areas (src/cell_supply.hpp), a raster's; and the table of every own cell's faces, which the residual's pass walks. The first
  // two stay as they are through a run. THE TABLE HOLDS SOMETHING OF THE GROUND (its rise at the map's edge) and so it
  // is made where topo_local is filled and nowhere else (scatter_static_fields): at the start, and at each report of a
  // transient run. Released in finalise().
  std::unique_ptr<wtm::Layout>      layout;
  std::unique_ptr<wtm::CellSupply>  cell_supply;
  std::unique_ptr<wtm::FaceTable>   faces;

  // THE RECHARGE GRID, and the coupling iteration's ITERATE. Built once per step from the forcing
  // (build_step_recharge) and then updated IN PLACE by each pass as `-= skim; += FSM`. The outer
  // convergence residual is measured on THIS vector, because it is the thing being iterated. Not
  // rolled back between passes -- see coupling_snapshot.hpp.
  Vec rech_source = nullptr;

  // Distributed INFILTRATION EXCESS (runoff_ratio * rech), computed alongside the
  // distributed recharge and gathered to rank-0 arp.runoff for the next FillSpillMerge
  // when runoff_ratio_on. Unused when runoff is off. See DISTRIBUTED_ARP_DESIGN.md (2c).
  // It is rain that never enters the ground, so it is known from the FORCING alone and is debited
  // from rech_source at build time.
  Vec infiltration_excess_dist_vec = nullptr;

  // ET_eff (#137, evaporation.method: iterated): the phreatic-ET DEPTH that the recharge grid (rech_source)
  // currently has subtracted, per owned cell, for this step. ONE meaning and one lifetime: ASSIGNED by
  // the step's build, and changed only where the grid's ET leg is changed, so it always equals the ET
  // the next solve will integrate. Two readers: the exact budget adds it back to the solve's source,
  // because ET is booked as its own outflow (total_evap_removed) and the source must therefore be
  // counted gross of it; and the booking of the external input (column 19), for the same reason.
  // NOT in the coupling rollback list, for the same reason rech_source is not: it is a leg OF the
  // iterate, and rolling one back without the other would make the two disagree. Identically 0 unless
  // et_iterated is on.
  Vec et_eff_vec = nullptr;

  // Distributed SATURATION EXCESS: water that entered the ground, reached the surface, and was shed.
  // Knowable only from a SOLVED state, so it accumulates during the solve -- by whichever collector
  // is configured, the implicit sink of taper 1 or the active set -- and is debited from rech_source
  // once per pass. As produced by the implicit sub-surface sink (taper 1):
  // depth (m) accumulated per owned cell across the cycle's sub-steps, gathered to
  // rank-0 arp.runoff so this cycle's FillSpillMerge routes it. This is the smooth,
  // order-preserving replacement for FSM's hard wtd>0 -> runoff handoff: the sink holds
  // wtd<=0 in the solve, so the exfiltrated water leaves *here* instead. Zero (a no-op
  // gather) when the sink is off. See SURFACE_SINK_DESIGN.md and issue #4.
  Vec saturation_excess_dist_vec = nullptr;

  // -wtm_active_set: per-cell exfiltration depth (m) captured from the pinned-cell mass residual during the
  // final residual evaluation, transferred post-solve into saturation_excess_dist_vec (-> FSM) + total_surface_removed
  // so the active-set exfiltration is conserved (the semismooth constraint removes water INSIDE the solve, so nothing
  // remains above the surface for the post-solve collectors to see). Zero unless -wtm_active_set.
  Vec exfiltration_vec = nullptr;

  // The model's vectors are the layout's (src/layout.hpp): every one of them is made by its two makers, or is a
  // VecDuplicate of `x`.
  void make_global_vectors() {
    x = layout->make_vector();
    VecDuplicate(x, &b);
    VecDuplicate(x, &residual_vec);
    VecDuplicate(x, &fdepth_vec);
    VecDuplicate(x, &ksat_vec);
    VecDuplicate(x, &mask);
    VecDuplicate(x, &topo_vec);
    VecDuplicate(x, &rech_vec);
    VecDuplicate(x, &porosity_vec);
    VecDuplicate(x, &starting_wtd);
    VecDuplicate(x, &lake_stage);
    VecDuplicate(x, &fsm_delta_vec);
    VecSet(fsm_delta_vec, 0.0);
    VecDuplicate(x, &coupling_handoff);
    VecSet(coupling_handoff, 0.0);   // step 0 has no predecessor, so it is given nothing
    VecSet(lake_stage, 0.0);  // no lakes until FSM says otherwise
    VecDuplicate(x, &wtd_global);
    VecDuplicate(x, &rech_source);
    VecDuplicate(x, &infiltration_excess_dist_vec);
    VecSet(infiltration_excess_dist_vec, 0.0);  // read before the first distributed_recharge fills it
    VecDuplicate(x, &et_eff_vec);
    VecSet(et_eff_vec, 0.0);   // read by the budget on every path; written only under et_iterated
    VecDuplicate(x, &saturation_excess_dist_vec);
    VecDuplicate(x, &exfiltration_vec);
    VecSet(exfiltration_vec, 0.0);
    VecDuplicate(x, &precip_vec);
    VecDuplicate(x, &evap_vec);
    VecDuplicate(x, &open_water_evap_vec);
    VecDuplicate(x, &runoff_ratio_vec);
  }

  void make_local_vectors() {
    head_local         = layout->make_vector_with_ghosts();
    topo_local         = layout->make_vector_with_ghosts();
    fdepth_local       = layout->make_vector_with_ghosts();
    ksat_local         = layout->make_vector_with_ghosts();
    T_local            = layout->make_vector_with_ghosts();
    cover_local        = layout->make_vector_with_ghosts();
    starting_wtd_local = layout->make_vector_with_ghosts();  // ghost w^n for -wtm_Tbar (see field comment)
  }

  // What the solver works on besides the model's fields. Before PetscFinalize.
  void destroy_solver_work() {
    VecDestroy(&residual_vec);
    VecDestroy(&head_local);
    VecDestroy(&step_start_head);
    VecDestroy(&step_start_head_local);
    MatDestroy(&newton_J);
  }
};

// The DMDA's stencil width: how many cells of its neighbor's rectangle a rank holds as ghost cells. No rank's
// rectangle may be thinner, so it is also the least width the land cut is asked for (WTM.cpp, choose_rank_cut).
constexpr PetscInt kStencilWidth = 1;

void InitialiseSNES(AppCtx& user_context, Parameters& params);
double requested_accuracy(const AppCtx& user_context, const Parameters& params);   // m of water; CreateSNES.cpp

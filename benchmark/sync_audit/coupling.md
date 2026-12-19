STATUS: COMPLETE

# Coupling-loop audit: measured vs applied (time, state, weighting, level/increment)

Scope read: src/WTM.cpp 260-1870 (build_cell, et_eff_depth, distributed_recharge, FlowPlacement, LakeCarry,
solve_lake_rates, apply_carried_lake_rates, update_et_eff_for_next_pass, write/continue snapshot,
level_supplied_table, accelerate_placement, build_step_recharge, couple_surface_and_recharge),
1967-2002, 2184-2877 (take_step and the three step loops); src/coupling_snapshot.hpp 100-450;
src/transient_groundwater.cpp 1895-1945, 2381-2421, 2549, 2568-2658; src/tr_bdf2_coefficients.hpp header.
Line numbers are against HEAD f21da9e plus the uncommitted README change (WTM.cpp untouched).

## Findings (ranked, most likely real first)

### F1. ET_eff level: measured at the END-of-pass table, applied as an even part of R over both stages. CONFIRMED in code.
- Measure: WTM.cpp:770 `et_eff_depth(..., dmdapack.starting_wtd[j][i], ...)` (starting_wtd = the table the pass just
  solved, w^{n+1}); lake cells WTM.cpp:607,620 read arp.wtd_mid (same table, set at 1421 from the gather 2574).
- Apply: WTM.cpp:783 `rech_dist += (l_old - l_new) + ...`; rech_dist is R, a fixed step volume entering stage 1 as
  gamma*R and stage 2 as C3*R (tr_bdf2_coefficients.hpp header). So ET is integrated as L(w^{n+1}) * dt: a
  backward-Euler point, not the step quadrature (w^n, Y_gamma, w^{n+1}) with (C1*gamma/2, C1*gamma/2, C3) that the
  solve uses for its own flux/removal terms.
- Hard switch: et_eff_depth WTM.cpp:292 `wtd > 0` -> open-water rate for the WHOLE step if the cell ENDS ponded,
  land*ramp for the whole step if it ends below. A cell that ponds for part of the step gets one or the other.
- Agree: table steady over the step at that cell (seepage face settled, deep cell on a flat part of the ramp).
- Differ: cell crossing wtd = 0 inside the step, or moving on the ramp (-d_ext < wtd < 0) during a filling/draining
  transient. Same shape as the skim defect: the fixed point is L = ET(w_end(L)), so the cell's end state is
  consistent with a rate it did not have during the step.
- Cheapest check: at one cell that crosses the surface in a step (tests/marginal_lake or tests/et_eff), print
  L_applied and the stage-quadrature value C1*gamma/2*ET(w^n) + C1*gamma/2*ET(Y_gamma) + C3*ET(w^{n+1}) for the
  accepted pass; their difference times area is the misplaced ET volume. Then halve dt and see if it shrinks O(dt).

### F2. The time level of ET_eff and of the runoff split depends on the pass count. CONFIRMED in code.
- passes == 1: level from the build only, WTM.cpp:427 at starting_wtd = the START-of-step table (explicit).
  update_et_eff_for_next_pass is not called (et_per_pass false, WTM.cpp:2358), apply_carried_lake_rates is skipped
  (WTM.cpp:2311).
- passes > 1: level from the previous pass's END table (WTM.cpp:770, F1) (implicit).
- passes is forced to 1 whenever the step before left nothing owed (WTM.cpp:2245) and always at iterations: 1.
  So two steps of one run integrate ET at opposite ends of the step, and the switch between them is set by
  whether coupling_handoff was exactly nonzero (WTM.cpp:848-857), not by anything about ET.
- Agree: steady table. Differ: any transient cell on the ramp or at the surface; biggest where a run alternates
  between 1-pass and multi-pass steps.
- Cheapest check: tests/et_eff (or a drying fixture with no surface water so prev_step_consumed stays false) at
  iterations 1 vs 4; compare per-step BUDGETTRACE d_evap and the ETTRACE `level` on a deepening cell. With no
  owed water both arms are 1-pass, so force the comparison on a fixture with a lake elsewhere.

### F3. Lake ceiling (lake_stage): END-of-step level used as the obstacle in BOTH stages. CONFIRMED in code; effect INFERRED.
- Measure: WTM.cpp:1665-1667 stage = max(0, FSM table built from base + WHOLE placement dropped at once, solved
  table) -> the level at t_n + dt. Kept across passes (WTM.cpp:2420). Between steps: WTM.cpp:2298-2301 stage_acc
  (end of last accepted step) + max(0, rise * deltat/guess_dt) = an anticipated END-of-this-step level.
- Apply: transient_groundwater.cpp:2381-2395 and :3140 read the one lake_stage array whatever tr_stage is, so
  stage 1 (at t_n + gamma*dt = 0.586 dt) is held to the end-of-step ceiling.
- Agree: lake level steady (at its sill, or dry). Differ: rising lake -> stage 1 may store water above the
  mid-step lake (E1 too small, E2 too large); falling lake -> stage 1 sheds against a ceiling the lake has not yet
  fallen to (E1 too large). This changes how the step's skim splits between E1 and E2 (the measured cause of the
  original defect), and the lateral fluxes at Y_gamma.
- Cheapest check: tests/lake_fill at 2-4 passes, one lake-edge cell: print Y_gamma, lake_stage, E1, E2 on the
  accepted pass, and the lake stage FillSpillMerge would give at t_n + gamma*dt (linear between stage_acc and the
  new stage is enough for a first read).

### F4. Owed water: placed instantly on the table of record, delivered as an even rate over the NEXT step; and the
###     sites that need "the cell's water" disagree on whether to count it. CONFIRMED in code.
- Measure/record: WTM.cpp:1544-1556 report = solve table + (inc + returned) at t_n+1 (instant).
- Apply: handoff WTM.cpp:1833-1839 (inc, plus -saturation_excess where < 0), added to rech_dist at the next build
  WTM.cpp:1334, i.e. spread evenly over step n+1. The next step's solve starts from starting_wtd WITHOUT it.
- Readers of the cell's state, inconsistent with each other:
    next build's ET switch/ramp   WTM.cpp:427   starting_wtd (no owed)
    per-pass ET, non-lake cells   WTM.cpp:770   starting_wtd (no owed)
    lake equation budget          WTM.cpp:622   above + g_flow.owed + charged (owed YES, give-back `returned` NO)
    table of record / output      WTM.cpp:1554  inc + returned (both)
- Agree: owed ~ 0 (step converged and the following step steady). Differ: owed water of order the ponding depth at
  a cell near the surface, which is the case at passes == 1 or when `iterations` caps a step still moving; and,
  for the lake budget vs record, at any lake cell that received a skim give-back on the accepted pass.
- Cheapest check: on the accepted pass, count cells with starting_wtd <= 0 < report (ET branch differs between
  solve state and recorded state) and the sum of |returned| on cells in_lake; both are one loop over existing arrays.

### F5. Carried placement guess and ceiling rise rescaled as RATES. CONFIRMED in code; effect partly known.
- Measure: g_flow.pending = whole placement of the accepted step (WTM.cpp:1535), pending_dt = step.dt (1536);
  stage rise stage_acc - stage_acc_prev over that step.
- Apply: WTM.cpp:2268-2271 P = guess * deltat/guess_dt; WTM.cpp:2301 ceiling += rise * same factor.
- Agree: placement proportional to dt (leak-dominated lake, steady supply). Differ: a finite FILL (lake reaching
  its sill during the last step) carried into a step of another length; worst after an adaptive step cut to the
  report end (WTM.cpp:2693, small guess_dt) followed by a full step (large factor): ceiling can be raised above
  the sill and the guess overfills. Corrected inside the step only at passes > 1; at passes == 1 the error goes
  into the owed handoff (F4). Related to the "carried-placement guess defect" already in the project frame.
- Cheapest check: adaptive run with report-end cuts; log max(rate_scale) per step and max(ceiling - FSM stage after
  pass 1) over lake cells.

### F6. FSM off: infiltration excess debited per STEP, delivered/booked once per REPORT from the LAST step's level.
###     CONFIRMED in code. Reachable: et_iterated is the default since 2026-12-10 (parameters.cpp:627) and no refusal of
###     et_iterated with fsm_on: 0 was found in parameters.cpp (resolve_defaults.cpp has no et_iterated rule).
- Debit: each step's own IE, WTM.cpp:431,439 (col 27) and subtracted from rech_dist at build.
- Delivery: couple called once per report when fsm_off (WTM.cpp:2875-2877); arp.infiltration_excess_routed is
  cleared every take_step (2376), so gather_infiltration_excess_to_zero (transient_groundwater.cpp:2635-2648) sends
  the LAST step's IE * (report interval / last step.dt) to the ocean (WTM.cpp:1374-1387).
- Agree: IE per unit time identical in every step of the report (taper 2 on, et_iterated off, static forcing
  within a cycle). Differ: IE depends on state (et_iterated: P - ET_eff(wtd); taper off: P - owe vs P - ET on
  wtd > 0) with more than one step per report, or adaptive steps if IE depends on dt nonlinearly (it does not:
  linear), so state dependence is the trigger. Sum of col 27 over the report != col 20 / ocean booking.
- Cheapest check: fsm_off, runoff_ratio 0.3, et_iterated on, 4 steps per report on a fixture whose table moves;
  compare col 27 against col 20 per report.

## Checked and consistent
- Skim debit and skim offer are the same array: WTM.cpp:1817 (rech_dist -= saturation_excess_dist) and the
  gather into arp.runoff WTM.cpp:1419 / transient_groundwater.cpp:2801. (The C1*E1+E2 split itself is the known
  defect and is not re-reported.)
- Skim give-back measured against the ceiling the pass actually solved against: WTM.cpp:2511 reads lake_stage
  before couple overwrites it (1672). Give-back sign in the handoff (1838, only saturation_excess < 0) equals
  g_flow.returned (2515-2516) because the solve's E1, E2 >= 0 (tr_bdf2_coefficients.hpp; transient 1936).
- dt agreement: build at user_context.deltat (365, 1204, 658); solve sets step.dt = deltat
  (transient_groundwater.cpp:2549); per-pass ET at step.dt (734); IE handoff divides by step.dt (1386) with the
  interval restored each pass (coupling_snapshot.hpp:117), so dt_scale = 1 every pass.
- ET level vs increment: build ASSIGNS (430); per-pass update ADDS the change to R and ASSIGNS the level
  (783-785); apply_carried_lake_rates the same (674-676); bookings applied as CUMULATIVE change after each restore
  (2436-2440). The last pass's update is discarded with its debit (next build reassigns), so nothing is lost.
- IE within a step: routed only on a rise (transient 2635) and held non-decreasing (782), so routed = debited.
- Ocean spill: re-booked for the whole step from ocean0 (1447, 2275), matching the whole-step offer (1431-1432).
- Placement volume measures: delta measured in FillSpillMerge's own count (1510-1514) and delivered as a volume;
  base built by removing P through storedVolume (1434). Both treat P as a water volume. The depth FillSpillMerge
  sees for base differs from the solve's count by the smoothing corner (<= 3.75 mm at defaults): UNVERIFIED
  whether that matters to which room FillSpillMerge sees; not traced further.
- Secant step: x_now uses the P the solve carried (1542, before 1545 reassigns), extra added to both P and
  rech_dist (1155, 1159), residual re-measured after it (2620).
- Reject paths: coupling_handoff, lake_stage, saturation_excess in the rollback list (coupling_snapshot.hpp:311-317),
  full restore at pass > 1 (2468); rech_dist, et_eff, IE rebuilt by the retry's build (assign); g_flow.commit is
  set only on acceptance (2634) so guess/frac/stage_acc are promoted only from an accepted step (2261-2266);
  P, offer, trust, have_prev reset per attempt (2270-2274); skim_step is local; infiltration_excess_routed reset
  (2376); ceiling reassigned from stage_acc with the retry's rate_scale (2293-2303); accumulators restored by the
  caller (2718, 2843).
- pending_dt = step.dt (1536) is the length the placement was worked out for; ceiling rise uses the same factor.
- Lake fraction carry: dimensionless, applied with unramped land (670) as solve_lake_rates defines it (614, 631).

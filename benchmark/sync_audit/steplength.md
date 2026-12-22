STATUS: COMPLETE

# Step-length and time-bookkeeping audit (WTM src/), read only

Tree: /home/awickert/models/WTM, branch bdf2-adaptive-dt, HEAD f21da9e (as given at session start; not re-checked).
Method: read every site that reads or writes deltat, step.dt, params.deltat, bdf2_prev_dt, dt_prev_est,
guess_dt/pending_dt, runoff_booked_upto_s, elapsed_time_s, report_seconds/report_steps, seconds_in_a_year,
and the restart save/restore. Nothing was built or run.

## Findings (ranked, most likely real first)

### F1. With routing off, the routed infiltration excess is booked as the LAST step's depth times steps-per-report, while the grid was debited each step's own depth
- Producer: WTM.cpp:427-431 (distributed_recharge, every step) assigns infiltration_excess_dist = r * (P*dt - ET) for THIS step, from this step's starting_wtd; WTM.cpp:439/443 books the per-step debit into total_infiltration_excess_debited (col 27).
- Consumer: WTM.cpp:2875-2877 calls couple_surface_and_recharge ONCE per report when fsm_on is 0; WTM.cpp:1374-1387 sets interval = whole report, dt_built = step.dt (the last step), dt_scale = report/last-step; transient_groundwater.cpp:2635-2655 books fresh*dt_scale into total_loss_to_ocean and total_runoff_to_surface (col 20).
- Definitions: col 27 = sum over steps of IE_step; col 20 = IE_last * (report_seconds / dt_last).
- Agree: IE per unit time is the same on every step of the report (taper 2 on, where rech = P*dt, or a table that does not move across the surface / through the ET ramp). Under adaptive steps with a constant-rate IE they also agree (the scale is a rate times the interval).
- Differ: fsm_on 0 + runoff_ratio on + (taper off or evaporation.et_iterated) + more than one step per report + a table that moves (the build's evaporation rule reads wtd > 0 and the ET_eff ramp A(wtd)). Then col 20 and total_loss_to_ocean record a different volume than the grid gave up. The water itself is debited correctly per step; the error is in the booking of where it went, so the physical budget columns are wrong, not the table.
- Confidence: read and confirmed in code (both sites traced).
- Cheapest measurement: fsm off, runoff_ratio 0.3, taper off, a fixture whose table crosses the surface or the extinction ramp, report_interval = 4 steps; compare the per-report change in col 20 against col 27. They should be equal; any gap is this.

### F2. Transient forcing is interpolated by report INDEX, while a report under `mode: ramp` does not span report_seconds
- Producer of the time axis: transient_groundwater.cpp:2549-2552 (elapsed_time_s summed from the steps actually taken). Under ramp, WTM.cpp:2836-2862 runs report_steps ACCEPTED steps with dt growing from params.deltat/200 (CreateSNES.cpp:297) up to 1000*params.deltat (CreateSNES.cpp:302), so one report spans an arbitrary time.
- Consumer: irf.cpp:403 `f = cycles_done / total_reports`, which assumes each report spans report_seconds (total_reports = total_time/report_seconds, parameters.hpp:323).
- The same assumption was already removed from the snapshot filename (WTM.cpp:60-83: "derived label said 1140 yr where the model's own clock said 37670.6 yr"), but not from the forcing interpolation.
- Agree: fixed and adaptive (adaptive is clamped to report_seconds, WTM.cpp:2682-2693).
- Differ: run.type transient + solver.method newton with time_step.mode ramp (the default when the key is absent, parameters.cpp:767-770). No refusal of ramp under a transient run was found (grep of parameters.cpp / resolve_defaults.cpp / CreateSNES.cpp / WTM.cpp for run_type checks near the mode: none). The forcing and topography then advance on a clock that is not the model's.
- Confidence: both sites read; the absence of a refusal is from grep, so UNVERIFIED that no other layer refuses it.
- Cheapest measurement: transient fixture with differing start/end precipitation, solver.method newton, mode absent; print elapsed_time_s at each report next to f. They should match total_time * f.

### F3. ET_eff is evaluated at the START-of-step table on a one-pass step and at the END-of-pass table on a multi-pass step, and both are applied as a uniform source over the step
- Build site: WTM.cpp:427-428 (and serial twin WTM.cpp:1237-1239) evaluate A(wtd) at starting_wtd, the table the step begins from.
- Per-pass site: WTM.cpp:768-770 re-evaluates at starting_wtd after the pass, which then holds the table the pass solved (comment WTM.cpp:697-700), i.e. the end of the step.
- The solve applies rech_dist (which carries -ET_eff) as a constant source over the step in every integrator, including both TR-BDF2 stages (transient_groundwater.cpp:3057-3071: gamma*rech in stage 1, c3*rech in stage 2). Taper 2's in-solve evaporation, by contrast, is integrated with the TR-BDF2 three-point quadrature (transient_groundwater.cpp:763-775).
- Which weighting a step gets depends on its pass count, and passes is forced to 1 when the previous step consumed nothing (WTM.cpp:2245) or iterations is 1, so under the same configuration consecutive steps can switch between explicit (start-of-step) and implicit (end-of-step) ET_eff.
- Agree: table steady over the step (A constant), or A flat (well below -d_ext or above the surface).
- Differ: a table falling or rising through the ET ramp within the step; the error is first order in dt, under every integrator.
- Confidence: read in code. Whether it is a defect or a stated design choice is Andy's call: the code documents the end-of-pass evaluation as intended (WTM.cpp:690-700) but does not mention the one-pass start-of-step case or the TR-BDF2 order. Same class as the skim example in the brief.
- Cheapest measurement: et_iterated, a table draining through the ramp, iterations: 1 against iterations: 8 at two step lengths; if the difference halves with dt, it is this.

### F4. Owed water (coupling_handoff) is a volume worked out at the end of step n and delivered as a uniform source over step n+1, whatever that step's length
- Producer: WTM.cpp:1833-1839 assigns coupling_handoff = FillSpillMerge's last placement change (+ returned skim) at the end of the accepted pass of step n.
- Consumer: WTM.cpp:1330-1335 adds it whole to rech_dist at the build of step n+1; the solve spreads it at a constant rate over step n+1 (see F3 on the source form).
- Volume is conserved by design (WTM.cpp:2253-2255: "a volume and not rescaled: it is real water"). What depends on the step length is WHEN it arrives: it is delivered over the next step, so under adaptive stepping a short step cut to the report end (WTM.cpp:2692-2693) or a step after a reject receives the whole lag in a short interval, and a long step spreads it.
- Agree: fixed step, or owed volume small (passes converged so the last change is below surface_water.coupling.tolerance).
- Differ: adaptive or ramp with passes = 1 (the whole placement lag is owed), or a cap-limited step whose last change is large.
- Confidence: read in code; the size of the effect is UNVERIFIED.
- Cheapest measurement: adaptive run with iterations: 1 on tests/lake_fill; log coupling_handoff volume and the following step's dt; compare a lake cell's table after a cut step against a fixed-step run at the same elapsed time.

### F5. Restart does not carry the clock, so a continued transient run restarts its forcing and its time labels at zero
- Save: WTM.cpp:968 writes elapsed_years_of_that_run "for the reader, not for the run"; cycles_done and runoff_booked_upto_s are not saved.
- Restore: WTM.cpp:1014-1089 restores neither elapsed_time_s nor cycles_done.
- Consumers: irf.cpp:403 (forcing fraction from cycles_done), WTM.cpp:81-88 (snapshot names from elapsed_time_s).
- Agree: equilibrium runs (no forcing interpolation); a continued transient run whose config points time_start at the forcing for the continuation time.
- Differ: a continued transient run with the same time_start/time_end: it replays the forcing from the start and writes snapshot names from 0 yr.
- Internally consistent otherwise: runoff_booked_upto_s and elapsed_time_s both restart at 0, so the first handoff interval is one step (correct).
- Confidence: read in code; whether continuation of a transient run is a supported use is UNVERIFIED.
- Cheapest measurement: none needed beyond reading; a 2-report transient run split 1+1 against unbroken, compare report-2 precip used.

### F6. second_pass_change is a per-step depth carried across steps of different length (and across a restart)
- Producer: WTM.cpp:2590 stores pass 2's largest one-cell change (m of water over THAT step).
- Consumer: WTM.cpp:2448-2449 uses it at the next step's pass 2 to forecast whether to solve fully; saved/restored at WTM.cpp:949 and :1046/:1074 with no step length beside it.
- A change in water per step scales with step length, so after a growth or a shrink the forecast compares a stale magnitude against surface_water.coupling.tolerance.
- Effect bounded: rule 2 (accept only after a full solve, WTM.cpp:2593-2601) still holds, so a wrong forecast costs at most one extra pass or changes which pass is accepted. Answer sensitivity UNVERIFIED.
- Confidence: read in code; impact inferred small.
- Cheapest measurement: adaptive Esquibel/Corsica run with budget trace; count steps whose pass-2 forecast disagreed with the pass-2 outcome, before vs after a dt change.

### F7. Stale comments that state the old time basis (documentation of this exact class, not behavior)
- WTM.cpp:1180-1184 says the build is "BUILT AT params.deltat -- THE NOMINAL STEP -- DELIBERATELY"; the code builds at user_context.deltat (WTM.cpp:365, :1204, :658).
- WTM.cpp:1302-1305 "UNVERIFIED UNDER ADAPTIVE dt ... rech_dt_scale": rech_dt_scale no longer exists in code (grep: comments only), and the reject path restores all accumulators (WTM.cpp:2718) and rebuilds at the retry's dt (WTM.cpp:2250), so the booking does match the dt taken.
- WTM.cpp:2858-2860: "the coupling reads neither user_context.deltat nor user_context.step ... using the NOMINAL params.deltat instead" -- false: the coupling reads step.dt (WTM.cpp:1386, :1536, :2550) and take_step reads deltat (WTM.cpp:2268). Behavior is still consistent (growth happens after the step is accounted).
- transient_groundwater.cpp:2598-2604: "dt_scale = (elapsed since the last handoff) / params.deltat ... holds a NOMINAL step's depth" -- the divisor is step.dt and the depth is the actual step's.
- WTM.cpp:433-438, :1175-1178, :1249-1251, :1864-1866: "infiltration_excess_dist holds the NOMINAL depth" -- it holds the actual step's depth.
- coupling_snapshot.hpp:62-66: "/ params.deltat" and "falls through to a scale of exactly 1.0" -- the code divides by step.dt and the zero-interval fallback is now 0 (WTM.cpp:1387).
- ArrayPack.hpp:90-92: total_recharge_direct "scaled by rech_dt_scale" -- booked at the build at the actual dt.
- Confidence: read and confirmed. Risk: the next reader trusts the comment and reintroduces a nominal-step site.

### F8 (observation, not a two-site mismatch). Transient forcing is held at the report's START value for the whole report
- irf.cpp:403-416: f = cycles_done/total_reports, applied for all steps of report k; the end state (f = 1) is never reached (last report uses (N-1)/N).
- The solve treats it as a constant source over each step, which is consistent with itself; relative to a linear interpolation in time the forcing lags by half a report. Andy's call whether that is intended. Confidence: read.

## Checked and consistent

- Build dt = solve dt. distributed_recharge (WTM.cpp:365) and build_step_recharge serial (WTM.cpp:1204) read user_context.deltat; the solve reads the same user_context.deltat (transient_groundwater.cpp:3048-3102); nothing changes deltat between take_step's build (WTM.cpp:2250) and update()'s solve except reject paths, which return before use and are followed by a full rebuild. The adaptive cut to the report end (WTM.cpp:2693) happens before take_step.
- Infiltration-excess handoff with routing on: built at deltat (WTM.cpp:431), divided by step.dt (WTM.cpp:1386), and step.dt is written from the same deltat at commit (transient_groundwater.cpp:2549) before dt_next is applied (:2557). interval = elapsed - runoff_booked_upto_s = one step because both are rolled back per pass (coupling_snapshot.hpp:116-117) and the coupling runs once per accepted pass. dt_scale = 1 exactly.
- ET_eff per-pass update dt: update_et_eff_for_next_pass uses step.dt (WTM.cpp:734), the dt the build used; apply_carried_lake_rates uses deltat before the solve (WTM.cpp:658), which is also the build's dt; the one-pass lake solve uses step.dt (WTM.cpp:2550).
- Placement guess: stored with pending_dt = step.dt (WTM.cpp:1536), rescaled by deltat/guess_dt at the next attempt (WTM.cpp:2268-2271), including after a reject (commit stays false, same guess, new deltat).
- Lake ceiling anticipation: the rise stage_acc - stage_acc_prev happened over the step of length guess_dt, scaled by the same deltat/guess_dt (WTM.cpp:2299-2301); ASSIGNED, so a retry does not double it.
- Restart placement_guess + guess_dt saved together (WTM.cpp:939-942) and restored together (WTM.cpp:1042).
- Restart owed (coupling_handoff), placement (fsm_delta_dist), lake_ceiling, lake_evap_fraction: owed is a volume (no dt), placement is read only as a touched-cell indicator (transient_groundwater.cpp:2187) and nonzero test, ceiling is a height, fraction is dimensionless. None needs a step length.
- Restart deltat / dt_prev_est / dtc_*: restored only when the step mode matches and is not fixed (WTM.cpp:1029-1038, :1076-1086); a fixed run keeps its own dt.
- Restart bdf2_prev_dt + table_before: saved and restored as a pair (WTM.cpp:946, :957, :1063-1068); omega = deltat/bdf2_prev_dt is then the true ratio to the step that produced table_before, whatever the new run's dt.
- BDF2 omega in budget and residual: both read deltat/bdf2_prev_dt while deltat is still the step's (accumulate_budget_terms at transient_groundwater.cpp:2343 runs before :2557); bdf2_prev_dt is set at :2357 before deltat advances.
- Ocean outflow, boundary inflow, taper-2 evaporation, direct-to-runoff removal booked with user_context.deltat (transient_groundwater.cpp:645, :719, :2464) before the deferred advance at :2557 (the earlier defect, comment :2307-2314).
- Coupling passes: scal.restore puts back deltat, step.*, bdf2_prev_dt, bdf2_have_history, dt_prev_est, elapsed_time_s, runoff_booked_upto_s (coupling_snapshot.hpp:114-125), so every pass solves the same interval.
- Reject inside a later pass: full restore then deltat = the shrunk value (WTM.cpp:2465-2470); coupling_handoff and lake_stage restored (in WTM_COUPLING_ROLLBACK_LIST); accumulators restored by the caller (WTM.cpp:2718, :2843).
- External recharge booking (col 19) at the build: rolled back on reject and rebooked at the retry's dt; re-booked per pass with the cumulative ET change (WTM.cpp:2436-2440).
- Initial irf.cpp recharge at params.deltat (irf.cpp:261, :355-372) and its cycle-0 scatter (WTM.cpp:2127) and initial IE handoff (WTM.cpp:2173-2179): overwritten by the per-step build before any solve reads them (build assigns rech_dist on every cell, WTM.cpp:429 / :1275; infiltration_excess_dist on every cell, :431 / :1252).
- Report cadence: report_steps = llround(report_seconds/deltat), report_seconds = report_steps*deltat (parameters.cpp:807-812); total_time checked to be an integer number of reports (parameters.cpp:820-832). Adaptive loop covers exactly report_seconds (WTM.cpp:2682-2693); DTCARRY restores the pre-cut proposal (WTM.cpp:2805-2810).
- seconds_in_a_year: one value (31536000) in WTM.cpp:54, irf.cpp:31, transient_groundwater.cpp:261 (SECONDS_IN_A_YEAR); three separate definitions, same number.
- Snapshot time labels from elapsed_time_s, not cycles*report_seconds (WTM.cpp:81-88).
- surface_water.coupling.tolerance is an absolute depth per step (WTM.cpp:2340); it is compared only against changes within the same step, so it is consistent with itself. Its meaning per unit time does change with step length (a design point, not a mismatch).

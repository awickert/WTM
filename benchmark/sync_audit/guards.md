(2026-12-26: 'the lake walk' / 'the walk' here is the extended FSM; files renamed: lake_network.hpp
-> extended_fsm.hpp, lake_path.hpp -> extended_fsm_one_lake.hpp, lake_parts.hpp ->
extended_fsm_parts.hpp, extended_fsm.hpp -> fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME, UNITWORK ->
EFSMUNIT.)

STATUS: COMPLETE

# Hard-limit guard audit, WTM src/ and tests/*/run.sh (read only)

Each entry: location; guard; who chose the number; fate of the cut-off quantity; message; dangers (a)-(e); confidence; cheapest measurement.
Ranking is applied in the summary at the end; entries are in the order assessed.

## G1. Coupling pass cap: step accepted unconverged, silently
- src/WTM.cpp:2217 (passes = coupling_iterations), loop 2377-2629, `converged` set only at 2593-2598; after the loop (2630-2673) nothing reads `converged`.
- Guard: `for (pass = 1; pass <= passes; ...)`; on exit with converged == false the step is committed exactly like a converged one (`g_flow.commit = true`, solves_done++).
- Number: config key surface_water.coupling.iterations.
- Cut-off quantity: the remaining coupling change (max_cell_change >= coupling.tolerance) is simply left in the iterate; the accepted pass is a full solve (pass == passes forces full_pass, 2446), so the budget still closes for that pass, but the placement is unconverged. Not a leak; an unconverged result.
- Message: none unless output.trace (budget_trace) is on, which prints COUPLINGPASS lines (and the "COUPLING converged" line is then absent). Column 28 coupling_passes_total sums passes but cannot distinguish "converged on the cap pass" from "hit the cap".
- Dangers: (c) yes, directly. (b) the result then depends on the cap and on the step length (long steps are where passes creep; comment at 1094-1100 measured 0.93 ratio per pass). 
- Confidence: read and confirmed in code.
- Cheapest measurement: run with output.trace and count steps with no "COUPLING converged" line but passes_taken == cap (COUPLINGPASS pass=cap). A one-line counter `params.coupling_cap_hits++` beside 2636 would make it permanent.

## G2. Skim give-back only above coupling.tolerance, limited to min(skim_step, deficit)
- src/WTM.cpp:2509-2518 (inside 2497 gate).
- Guard: give back only if saturation_excess <= 0 and skim_step > 0 and deficit > COUPLING_CELL_TOL; back = min(skim_step[k], deficit).
- Number: config surface_water.coupling.tolerance (default 1 cm, comment 2340); the min() is a physical bound (never give back more than was skimmed this step).
- Cut-off quantity: a shortfall <= tolerance is not given back; that water stays skimmed and goes to FillSpillMerge for routing (conserved, routed elsewhere, not lost). The min() keeps net step skim >= 0; the rest of the deficit is just left as a deficit (not water).
- Message: SKIMBACK trace line only under output.trace, which prints `short` (the max shortfall before give-back) every pass.
- Dangers: (e) a cell whose shortfall straddles 1 cm flips between "give back" and "keep skimming" from pass to pass; the comment (2488-2492) chose the tolerance precisely to remove a (b) rank-count dependence at the 1e-5 m level. Residual (b): a shortfall near 1 cm may still be given back on one rank count and not another because loose-solve residues differ by rank; UNVERIFIED in magnitude. On the accepted pass a sub-tolerance shortfall is accepted while a cell has both a debit and stands below its ceiling, i.e. the "cannot both shed and stand short" invariant is only enforced to 1 cm.
- Also: the give-back runs only when passes > 1 && fsm_on && fsm_continuous && distribute_recharge (2497). The serial-recharge path and one-pass steps never give back, so the same physics differs by recharge path. Not a leak; a mode difference (confirmed in code).
- On the accepted pass the returned water goes into g_flow.returned (2527) and is owed to the next step. Whether couple_surface_and_recharge then books it was checked: see G2b.
- Confidence: guard read and confirmed; rank effect inferred.
- Cheapest measurement: output.trace SKIMBACK lines; on the accepted pass compare `short` to tolerance (tests/skim_return already reads it). Count SKIMBACK cells per pass on 1 vs 4 ranks.
- G2 follow-up (checked): the given-back water is not lost. couple_surface_and_recharge adds `-saturation_excess_dist` where negative into coupling_handoff (src/WTM.cpp:1836-1839), and into the table of record via g_flow.returned (1554). Conserved, deferred to the next step.

## G3. External-recharge booking still clips at the surface; the solve no longer does
- src/WTM.cpp:1318-1319: `if (starting_wtd >= 0 && starting_wtd + rech_step < 0) rech_count = -starting_wtd;` books into arp.total_recharge_direct (column 19).
- The comment at 1298 says "The per-cell clip mirrors add_recharge", but src/add_recharge.hpp now returns my_rech unclipped (comment there: "SIGNED, AND UNCLIPPED", 2026-10-03). So the solve receives rech_step while column 19 books at most -starting_wtd.
- Number: hard condition at wtd = 0, developer's choice (a fossil of the removed clip).
- Cut-off quantity: the net evaporation beyond the standing water is applied by the solve but not booked in column 19; it is unknown where (if anywhere) else it is booked. The exact budget (BUDGETTRACE d_rech) uses total_solver_recharge, a different accumulator, so the exact residual is probably unaffected and only column 19 and anything built on it is off. UNVERIFIED which budget columns consume total_recharge_direct.
- When it can fire: only where rech_step < 0 at a ponded cell. Under taper 2 the build is bare precipitation (>= 0) and under et_iterated the gross depth is >= 0 (comment 1311-1315), so never. Under taper off it fires where open_water_evaporation > precipitation and the standing water is thinner than (owe - P) dt (build_cell, 322).
- Message: none.
- Dangers: (a) as a booking leak (reported, not physical), (d) it hides the mismatch with the solve. (b) step-length dependent: a thin pond clips more at long dt.
- Confidence: clip and add_recharge read and confirmed; effect on the run-log budget inferred.
- Cheapest measurement: a taper-off ponded fixture with owe > P (tests/flicker_evap or tests/lake_evap_equals_et may qualify, UNVERIFIED) and compare column 19 against sum of rech_dist*area at build time; or add a counter of cells where rech_count != rech_step.

## G4. Leveling of the table of record: its ocean spill is not booked
- src/WTM.cpp:1568-1584 (continuous coupling, every coupling call): FillSpillMerge is run on the reported table g_flow.report with nothing offered; `arp.total_loss_to_ocean = ocean_booked` restores the accumulator after it, and the comment says "Its ocean spill, if any, is not booked."
- Guard: hard decision to discard the spill on this call; cells FSM changed are rewritten through storedVolume (1577-1579), so a cell that lost water to the ocean shows less water in the report.
- Number: developer's choice.
- Cut-off quantity: water that this leveling sends to the ocean leaves the REPORTED table (arp.wtd, written to rasters and read by the run log's stored-volume column if that reads arp.wtd; UNVERIFIED which table the log reads) but not the solve's state (starting_wtd). So the report and the state differ by that volume and no column records it.
- Message: none.
- Dangers: (a) in the reported quantity only; (d) a reported-vs-state gap would look like a budget residual. Whether it ever spills: owed water lands on the table of record at cells FillSpillMerge itself placed it, so a further spill should need an unlevel lake that overflows a sill to the ocean, plausible on a coastal lake; UNVERIFIED that it happens on any fixture.
- Confidence: code read and confirmed; occurrence unknown.
- Cheapest measurement: print `arp.total_loss_to_ocean - ocean_booked` just before line 1583 under output.trace; nonzero on any step = the gap.

## G5. Secant step: SECANT_MAX = 32, slope window (-2, 0), trust doubling, skip at |g| <= tolerance
- src/WTM.cpp:1123-1161 (accelerate_placement), called at 2617-2618 only when another pass follows.
- Guards: skip a cell if |g| <= coupling.tolerance (1137) or dx == 0 (1139) or slope outside (-2, 0) (1141); trust = same_way ? min(32, 2*trust) : 2 (1146); m = min(trust, -1/slope) (1147).
- Number: SECANT_MAX and the window are the developer's choice written in the code ("My choice", 1125); the skip threshold is surface_water.coupling.tolerance. Trust state is reset per step (2273-2274).
- Cut-off quantity: none is lost. The extra goes into both g_flow.P and rech_dist (1155, 1159), and the next coupling call sets owed = placement - P (1544), so an overshoot comes back as a negative owed and reaches the next step through coupling_handoff. Confirmed in code.
- Message: none; no counter of cells accelerated or capped.
- Dangers: (b) and (c) through G1. The trust ladder is indexed by pass number, so at the pass cap the accepted placement depends on how far up the ladder each cell has climbed, i.e. on the cap and the step. The comment's own measurement (1115-1117) is telling: on the settled Corsica table at 5-yr steps the first step's LAST pass still changed one cell by 0.11 m with this scheme, and 0.43, 0.008, 0.51, 0.63 m with fixed caps 4, 8, 16, 32. All but one exceed the 1 cm tolerance, so that step was accepted by the pass cap, not by convergence (inferred from the comment, consistent with G1). The non-monotone response to the cap (8 good, 4 and 16 bad) is the (e) signature of an iteration whose last iterate depends on parity rather than on convergence. A negative owed from an overshoot handed to the next step can also exceed what the cell can give, UNVERIFIED.
- Confidence: guards read and confirmed; consequences at the cap inferred.
- Cheapest measurement: output.trace COUPLINGPASS lines on benchmark/first_steps; any step whose last line has max_cell_change >= tolerance is a cap acceptance. Counting cells whose trust reached 32 needs one counter.

## G6. Loose passes: PASS_LOOSE = 10, forecast rho = min(0.9, ratio) else 0.4
- src/WTM.cpp:2339, 2445-2451; solver side src/transient_groundwater.cpp:1191-1193.
- Guards: a non-forecast pass stops its SNES once fnorm <= pass_fnorm_start / 10 (and it >= 1). The pass is forecast to be the accepted one if pass == cap, or need_full, or change_prev * rho < tolerance, or (pass 2 and last step's second-pass change < tolerance).
- Number: developer's choices measured on Esquibel (comment 2327-2338).
- Cut-off quantity: the residual left by a loose solve is carried into the next pass's source; it never becomes the accepted state, because a step is accepted only on a full pass (converged requires full_pass, 2594-2601; the cap pass is forced full, 2446). The budget closes on the accepted full pass.
- Message: COUPLINGPASS full_solve=0/1 under output.trace.
- Dangers: forecast errors cost extra passes but not correctness. Residual (b): where a loose solve stops depends on last digits of residual norms, so loose iterates differ by rank count and the accepted state inherits that difference up to the coupling tolerance (the comment at 2266-2272 measured this for the step controller). Bounded, not silent loss.
- Confidence: read and confirmed.
- Measurement: COUPLINGPASS lines; compare 1 vs 4 ranks max_cell_change per pass.

## G7. Loose passes may not reject a step (pass_wants_full)
- src/transient_groundwater.cpp:2274-2277 (dt_accept = !would_reject || loose_pass); src/WTM.cpp:2473.
- Guard: a loose pass whose integrator error exceeds error_tol is accepted for the pass and only sets need_full.
- Who: developer's choice (2026-12-19), to stop rank-count dependence of the reject factor.
- Fate: the next pass is solved in full and can reject; since the accepted pass is always full, no step is accepted on a loose pass's error estimate. If the full pass after it does not reject, the earlier would-be reject leaves no trace. Confirmed in code.
- Side effect, confirmed: the loose pass still sizes dt_next, updates dt_prev_est and can increment dt_floor_clamped (2317-2335); dt_prev_est and deltat are rolled back per pass by CouplingSnapshot (coupling_snapshot.hpp:105-124), but dt_floor_clamped is not, so the floor-clamp counter counts passes, not steps (reporting only).
- Message: DTTRACE loose=1 accepted=1 under -wtm_dt_trace.
- Dangers: none material; (b) mitigated by design.

## G8. One-pass gate: a step iterates only if the previous step left something in the handoff
- src/WTM.cpp:2245 and 2672, test at 849-857 (`coupling_handoff != 0.0`, exact).
- Who: developer's design (#112, amendment 17); exact-zero test.
- Fate: the step runs as the lagged scheme: its own surface water is delivered next step via the handoff. Conserved.
- Message: none; column 28 coupling_passes_total shows it in aggregate.
- Dangers: (b)/(e) at the onset of surface water. The first step on which the table reaches the surface follows a step with an empty handoff, so it takes one pass and is lagged, whatever the step length; it also gets no skim give-back (G2 needs passes > 1). The size of that one-step lag scales with dt. Rank-independent (exact zero, Allreduce MAX). Inferred, not measured.
- Confidence: gate read and confirmed; onset effect inferred.
- Measurement: under output.trace, steps with no COUPLINGPASS lines are one-pass; check whether such a step has a nonzero SKIM or FSM placement.

## G9. et_eff_depth: hard switch at wtd > 0 between open-water rate and ramped land rate
- src/WTM.cpp:290-294; used at 329 (build) and 770 (per pass).
- Who: Andy's decision of 2026-12-10 (comment 284-289); no blend width.
- Fate: none lost; whichever level applies is booked (total_evap_removed) and the grid moves by the change (783).
- Message: ETTRACE d_et_max under output.trace.
- Dangers: (e) a shoreline cell whose solved wtd crosses 0 between passes or steps jumps by (owe - evap)*dt. For lake cells under continuous routing the lake equation (solve_lake_rates) overrides it with a partial rate (768-770); everywhere else (one-pass steps, impulse/serial path, cells not flagged as lake) the hard switch acts. The partial-rate overrides are themselves gated: lake membership needs stage > 0 or charged > land*(1+1e-9)+1e-14 (615) and open > land (616); answer <= land*(1+1e-12) reverts to land (627); fraction capped at 1 (631, carry only).
- Confidence: read and confirmed.
- Measurement: ETTRACE d_et_max on the accepted pass; tests/marginal_lake and tests/flicker_evap already target this.

## G10. level_supplied_table: one-time leveling at t = 0
- src/WTM.cpp:983-1009, called 2122-2124.
- Guards: skipped for restart files (986); runs only for continuous routing + fsm_on + distributed recharge (2122-2123); ocean (land_mask == 0) cells changed by FillSpillMerge are reverted (999).
- Fate: ocean spill is booked by FillSpillMerge itself into total_loss_to_ocean (fill_spill_merge.hpp:350, 815, 1199), so reverting ocean-cell wtd loses nothing booked as land water. Moved cells are written through storedVolume. Conserved.
- Message: yes, stderr line when any cell moved (1006-1008).
- Dangers: none of (a)-(e) beyond the documented abrupt departure; under impulse routing the first step still disposes the initial surface water (different path, by design).
- Confidence: read and confirmed. SAFE.

## G11. Per-solve convergence gate: running-MAX floor reference x FLOOR_FACTOR 1e4, absolute floor 1e-10
- src/transient_groundwater.cpp:1145-1177 (VolumeStepConverged); same gate at 1238-1242 for the restart path.
- Guard: the water-step verdict (water_rel < water_volume_tol) is accepted if fnorm0 <= 0, or fnorm <= snes_residual_floor (1e-10, CreateSNES.hpp:217), or fnorm <= 1e4 * snes_floor_ref, where snes_floor_ref is the RUNNING MAXIMUM of every residual at which a solve in this run converged by atol/rtol (1157); before any such solve, fnorm <= residual_gate (1e-5) * fnorm0.
- Who: FLOOR_FACTOR is a developer constant ("not a user knob", 1143); residual_gate is config solver.convergence.residual_gate; the absolute floor is a code default, UNVERIFIED whether a config key sets it.
- Fate: a solve that passes is accepted as converged (reason SNORM_RELATIVE), committed, and the step proceeds.
- Message: none at acceptance; `[vol-conv diag]` lines only with the vol_step_trace option.
- Dangers: (c) and (b). The reference only ratchets up, and an rtol verdict lands at rtol*fnorm0, so one hard solve with a large fnorm0 early in a run (a cold start, the first step after a forcing change) raises the reference for the rest of the run, after which a stalled solve within 1e4 of that level is admitted. It also carries across restarts (solver_floor_reference, WTM.cpp:953, 1075), so a continued run inherits the loosest gate of its predecessor. The source comment itself (1070-1111) records #104 as KNOWN, MEASURED, OPEN: on the active-set path (the shipped default) this step test can declare convergence on a stalled solve, and the committed answer "is somewhere else", in bands of dt. Whether the ratchet has loosened the gate on a production run is UNVERIFIED.
- Confidence: code read and confirmed; the ratchet effect is inferred.
- Cheapest measurement: print snes_floor_ref with the existing "Number of nonlinear iterations" line (2000-2001), or read solver_floor_reference out of successive restart files; flag accepted solves with single-digit iteration counts on the active-set path (the tell the comment names).

## G12. Adaptive-restart Anderson: exhausted or stagnated phases marked CONVERGED with the best iterate
- src/transient_groundwater.cpp:1952-1985 (loop capped at ar_max_restarts = 30, each phase at ar_max_it = 40), and 1977-1984: if not true convergence and not hard failure, `SNESSetConvergedReason(..., SNES_CONVERGED_FNORM_RELATIVE)` with x = best iterate.
- Who: config solver.anderson.restart.{max_it, max_restarts}; the "accept best" policy is the developer's.
- Fate: an unconverged iterate becomes the accepted state; the update() check at 2003 then sees reason 3 and accepts; under adaptive dt the step is not rejected.
- Message: "solver.anderson.restart: best residual %g" always; "a phase diverged ... fell back" only on divergence. Stagnation and restart exhaustion say nothing that marks the step unconverged.
- Dangers: (c) directly. Opt-in only: use_adaptive_restart defaults false (CreateSNES.hpp:228), enabled by solver.anderson.restart.enabled.
- Confidence: read and confirmed.
- Measurement: grep run output for "best residual" values above the solve's own atol/rtol target.

## G13. Active-set projection min(solved_wtd, lake_stage) after the solve
- src/transient_groundwater.cpp:2394-2396; exfiltration captured only where the pin wins and f < 0 (3153-3156).
- Who: developer; the projection is the constraint, not a tolerance.
- Fate: whatever the iterate held above the stage is discarded without booking; the comment measured it at 1 to 5 ULP of topo on converged solves. If an unconverged or stalled solve is accepted (G11, G12) the excess can be larger and is then a silent leak.
- Message: none.
- Dangers: (a) and (d) only in combination with G11/G12; otherwise ULP-level and safe.
- Confidence: read and confirmed.
- Cheapest measurement: BUDGETTRACE already prints d_stor_acc (the solver's accumulated storage, from the pre-projection x) against d_stor_state (from the projected starting_wtd); any gap well above 1e-14 relative on a step is this projection acting.

## G14. Adaptive-dt step counter cap: nsteps < 1000000 ends the report loop silently
- src/WTM.cpp:2687.
- Who: developer constant.
- Fate: if reached, the loop exits with t < report length and the report is written as if complete; model time is lost from the cycle.
- Message: only the ordinary "adaptive dt: %d steps (%d rejected) to cover %g s" line (2812), which states the full cycle length, not the time actually covered.
- Dangers: (c). Practically unreachable at present step sizes, and dt_min plus the t + dt == t guard (2703) bound the collapse, but a run with dt_min = 0 and a stiff patch could take it. UNVERIFIED reachability.
- Confidence: read and confirmed.
- Measurement: compare t to cycle_duration after the loop (one line; no existing trace reports it).

## G15. Adaptive-dt controller limits
- src/transient_groundwater.cpp:2249 factor clamped to [dtc_shrink, dtc_grow]; 2259 coupling error may withhold growth only; 2322 growth is all-or-nothing; 2324 dt_max cap; 2332-2335 dt_min clamp (accepted at reduced accuracy, counted in dt_floor_clamped and REPORTED at WTM.cpp:2818-2823); 2293 reject at floor throws; WTM.cpp:2731 max_retries throws; 2128 coupling cells classified at |fsm_delta| > 1e-9.
- Who: config keys (solver.time_step.*), except safety 0.9, kI 0.3, kP 0.2, reject_margin 1.0 and the 1e-9 classification bound, which are developer constants with measurements in the comments.
- Fate: no water involved; accuracy only. The dt_min clamp is the one place accuracy is knowingly given up, and it is reported.
- Dangers: (b) the 1e-9 classification bound decides which cells count as integrator vs coupling error; separation measured as 6 orders, so safe. dt_floor_clamped counts passes rather than steps (G7), so the reported count is inflated by the pass count. The BDF2-on-V branch (2187) still classifies with an exact `!= 0.0`, the test the TR-BDF2 branch replaced because ULP noise made it rank-dependent (2092-2099). That is a (b) risk on the cc/BDF2-on-V adaptive path; confirmed in code, effect UNVERIFIED.
- Confidence: read and confirmed.
- Measurement: DTTRACE nest/ncpl on 1 vs 4 ranks for a bdf2 adaptive fixture.

## G1 supporting evidence (from comments in the tree, not run here)
- tests/et_eff/run.sh CAP_TOL note (written 2026-12-10, before the 2026-12-18 per-cell stop): "The outer stop itself fires on few steps here (33 of 160 at cap 8), and the same fixture with taper 2 off and no ET_eff fires on 0 of 160, so this is asserted on the cap, not on the stop." So under the previous stop most steps were accepted at the cap. Whether the per-cell stop (now default cap 12, parameters.hpp:278) fires more often is UNVERIFIED.
- src/WTM.cpp:1115-1117: the first step's last pass changed one cell by 0.11 m (Corsica, 5-yr steps), 11x the 1 cm tolerance: a cap acceptance.
- tests/coupling_iteration/run.sh (RAN_MIN note): 3.50 passes/step at cap 4 and 5.38 at cap 8, ratio 1.536, "nearer the degenerate 2.000": the cap binds on many steps.

## T. Test thresholds (tests/*/run.sh)
- T1 tests/xrank_growth/run.sh:65 DRIFT_MAX = 1e-8 m, with COMPOUND_MIN and DISTINCT_MIN retired 2026-12-19. LOOSE ENOUGH TO PASS WITH THE DEFECT IT WAS WRITTEN FOR. The file's own header records the old compounding regime under `continuous` at 8.212e-10 -> 1.284e-09 -> 7.137e-09 m (n=1 vs n=6, same fixture); every one of those is below 1e-8, so the suite as it now stands would pass the compounding it exists to detect. The surviving FLAT_MAX check applies to impulse only. The header and the assertions now disagree about what the suite is for. (Inferred from the recorded numbers; not rerun.)
- T2 tests/skim_return/run.sh SETTLED: asserts the last-pass `short` < surface_water.coupling.tolerance (0.01 m). Measured 8.931e-03 (2 yr) and 9.802e-03 (4 yr): 2 % headroom at 4-yr steps. It does bite (4.288e-02 and 3.435e-01 m with the give-back switched off), but the quantity is set by where the pass loop stops (G1, G2), so a change in pass count, cap, step or rank count can flip it; it reads as a pass-parity-sensitive check. The CONSERVES half (1e-7 against 8.98e-12 / 1.11e-09) is a no-leak check and would also pass without the mechanism; that is correct for its purpose.
- T3 tests/restart_continues/run.sh:117 BITES_MIN = 1e-9 m against measured 1.230e-07 (lake_fill) and 7.202e-06 (bowl). It bites, but only shows the lake_fill fixture is sensitive at the 1e-7 m level; the strong checks are CONTINUES and MARGINAL (exact 0). ALONE_MAX = 1e-4 m (14x the larger measured) would fail without the first-step iteration (old value 6.694e-03 m per the comment), so it bites. Not parity dependent at fixed dt.
- T4 tests/fsm_exit_path/run.sh:131 SMALL_MAX = 0.01 m against measured 5.76e-03 / 6.65e-03 (1.5x). Bites against the pre-2026-12-19 binary (3.59e-02). It is a time-stepping error against a 1/1000-yr reference, so it moves with the coarse step's pass count; modest headroom. OK.
- T5 tests/fsm_cascade/run.sh:59 CONS_TOL = 1e-4 relative against measured 3.047e-13: 3.3e8 headroom, already self-flagged in the file as "the BLUNTEST bound in the tree". Would pass a leak of 1e-5 of recharge.
- T6 tests/skim_return, tests/coupling_iteration, tests/et_eff CONS_TOL = 1e-7 against measured 1e-9 to 4e-9: 25-40x headroom; each has a recorded broken value orders above. OK.
- T7 tests/et_eff/run.sh CAP_TOL = 1e-4 m is asserted on the cap, not on the stop (comment), i.e. it checks that cap 8 and cap 4 agree; it says nothing about whether the stop fired. OK for what it states.
- T8 tests/coupling_iteration RAN_MIN 1.35 / the cap-doubling ratio: the file records a measured 1.536 against a 1.5 bar it calls a FAIL "and the bar is not moving"; current state UNVERIFIED (not run).

## S. Guards judged safe (one line each)
- add_recharge (src/add_recharge.hpp): no longer clips; signed and passed through.
- build_cell taper-off `max(0, P - E)` (WTM.cpp:325): ET capped at P below the surface; a stated physics rule, booked consistently by the same build. (Its booking twin is G3.)
- update_et_eff `ie_new = max(rule, ie_old)` (WTM.cpp:782): routed share cannot be recalled; conserved, Andy's decision 2026-12-18.
- solve_lake_rates gates (WTM.cpp:615-631): membership tolerances 1e-9 relative / 1e-14 absolute, fraction capped at 1 for the carry only; no water involved.
- lake_evaporation.hpp solve_lake_level: elevation tie 1e-9 m; exact budget closure per lake; no cut-off water.
- extended_fsm.hpp min/cap: test-only header, not compiled into wtm.x.
- FillSpillMerge FP_ERROR = 1e-4 (m^3) asserts and the `water_vol < 0 -> 0` clips (fill_spill_merge.hpp:1145, 1550): asserts are live in Release (CMakeLists.txt:16-17 set flags without -DNDEBUG), so a real violation aborts; the clips act only within 1e-4 m^3. The min at 1177 is in the branch where extra < capacity, so it never binds.
- Infiltration pore-space cap and slope floor 1e-6 (fill_spill_merge.hpp:665, 690): infiltration-during-flow is impulse-only. ASIDE, not a guard: line 670 multiplies by `(5 / 3)`, integer division = 1, where the exponents beside it use 5.0/3.0; confirmed in code, effect on that path unmeasured.
- Transmissivity floors max(0, T) and T-bar `|dwtd| > 1e-9` secant/tangent switch (transient_groundwater.cpp:115-122, 215, 477, 3269; update_effective_storativity.cpp:43): no water; the two forms meet as dwtd -> 0.
- Evaporation tangent SPD clamps (transient_groundwater.cpp:354, 392): linearization only, fixed point unchanged.
- directToRunoff max(0, wtd)/dt and post-solve exfiltration collector (transient_groundwater.cpp:324, 2497-2519): removed water is booked in total_surface_removed and handed to FSM; storage term corrected.
- Active-set exfiltration capture gated to the active set (3153-3156): fixes a measured phantom source; safe when converged (see G13).
- Ocean-cell Dirichlet projection to 0 without booking (2422-2432): solver noise, real outflow booked as interface flux.
- nflick 1e-3 count (2404): diagnostic only.
- Lake ceiling raised by max(0, rise) (WTM.cpp:2301) and stage = max(post, pre ponding) (1665-1667, labeled EXPERIMENT in code): set where the skim acts, no water cut; the EXPERIMENT label on a live default is worth a look.
- Adaptive dt: t + dt == t throws (WTM.cpp:2703), max_retries throws (2731), reject at dt_min throws (transient_groundwater.cpp:2293), dt_min clamp reported (WTM.cpp:2818). Loud.
- SNES non-convergence (reason not 2/3/4): rejects or throws (transient_groundwater.cpp:2003-2015). Loud.
- Equilibrium stop (WTM.cpp:3031-3059): config eq_tol/eq_frac, printed when it fires. A run that reaches total_reports without equilibrium prints no "not reached" line (minor).
- Infiltration-excess interval scale `dt_scale = 0` when interval or dt is 0 (WTM.cpp:1387): measured unreachable.
- warn_if_padded_inputs PADDING_HIGH_M = 200 (WTM.cpp:539): warning only, changes nothing.
- irf.cpp fdepth temperature factors (35-41): published Fan et al. input formulas, no water.

## RANKING (most dangerous first)
1. G1 coupling pass cap: unconverged step accepted with no message and no counter; the tree's own comments show it binding routinely (et_eff 127 of 160 steps at cap 8 under the old stop; Corsica first step 0.11 m at the last pass).
2. G11 per-solve gate: running-MAX floor reference x 1e4 can only loosen over a run and is carried across restarts; #104 (stalled active-set solves accepted) is recorded OPEN in the code.
3. T1 xrank_growth DRIFT_MAX = 1e-8 would pass the compounding drift it was written to catch (recorded 7.137e-09 m < 1e-8); bite guards retired.
4. G5 secant trust ladder: at the cap the accepted placement depends on pass parity (cap sweep 4/8/16/32 -> 0.43/0.008/0.51/0.63 m).
5. G3 column-19 booking clip at wtd = 0 left behind after add_recharge stopped clipping: booking and solve disagree on taper-off ponded cells with owe > P.
6. G4 leveling of the table of record discards its ocean spill unbooked: reported table vs state gap, occurrence unknown.
7. G12 adaptive-restart Anderson marks a stagnated/exhausted solve CONVERGED (opt-in path).
8. G13 active-set projection drops the iterate's excess unbooked; ULP-level unless G11/G12 accept a stalled solve. BUDGETTRACE d_stor_acc vs d_stor_state already measures it.
9. G8 one-pass gate: the onset step of surface water runs lagged and without give-back.
10. G2 skim give-back above 1 cm only: conserved; threshold jump; T2's SETTLED check has 2 % headroom at 4-yr steps.
11. G9 et_eff_depth hard switch at wtd > 0: conserved; jump where the lake equation does not override.
12. G14 nsteps < 1e6 silently ends a report early (practically unreachable).
13. G15 BDF2-on-V adaptive estimator still classifies coupling cells with exact `!= 0.0` (rank-dependence risk the TR-BDF2 branch removed); dt_floor_clamped counts passes.
14. G6, G7 loose passes: never accepted, bounded rank effect. G10 level_supplied_table: safe.

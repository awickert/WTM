STATUS: COMPLETE

# Duplicate-definition audit, WTM src/ (read only)

Audited at HEAD f21da9e (branch bdf2-adaptive-dt), read only.

## Checked and shared / identical
- etAccessRamp: one definition, src/et_access_ramp.hpp:28; transient_groundwater.cpp:360 (accessTaper) and WTM.cpp:293, 629 all call it. SHARED.
- build_cell (WTM.cpp:312) is the one cell rule for the distributed build (WTM.cpp:427); serial twin to be checked.
- et_eff_depth (WTM.cpp:290) is called by build_cell (329) and the per-pass update (WTM.cpp:770). SHARED.

## Findings (appended as found)

### F1. External-recharge BOOKING clips; the solve's recharge does NOT clip
- Booked: src/WTM.cpp:1316-1320 (build_step_recharge): rech_count = rech_step, except if starting_wtd >= 0 and starting_wtd + rech_step < 0 then rech_count = -starting_wtd. Comment says "The per-cell clip mirrors add_recharge".
- Applied: src/add_recharge.hpp:42-48 returns my_rech unchanged (the clip was removed, "SIGNED, AND UNCLIPPED", 2026-10-03); called at src/transient_groundwater.cpp:1318.
- Agree: whenever the built depth is >= 0 (taper 2: bare P; et_iterated: gross P*dt - IE >= 0), or the cell starts below the surface, or its standing water exceeds the net loss.
- Differ: taper OFF (build_cell WTM.cpp:319-322, rech = (P - owe)*dt) at a ponded cell (starting_wtd >= 0) with P < owe and standing water < (owe - P)*dt. The solve removes the full (owe - P)*dt; col 19 books only -starting_wtd. Budget open by the difference times area. Also when starting_wtd == 0 exactly and rech < 0: booking 0, solve applies rech.
- Confidence: read and confirmed in code (both sites). Reachability depends on a taper-off config with owe > P on ponded cells.
- Cheapest measurement: taper-off fixture with owe > P on a cell holding a few mm of standing water; print sum over cells of (rech_step - rech_count)*area per step and compare with the exact-budget residual.

### F2. Newton Jacobian differentiates the secant-BE residual; the default Newton residual is the volume-BE (and optionally BDF2-on-V) residual
- Residual: src/transient_groundwater.cpp:3072-3095 (bdf2v and vol_storage branches: storage = [a V(w) - b V(w^n) + c V(w^{n-1})]/Sy(w), every term divided by Sy = specificYield(w)). g_volume_storage defaults TRUE (transient_groundwater.cpp:270, parameters.cpp:306-324). bdf2v = use_bdf2 && have_history && !use_picard, so Newton gets it (line 2935).
- Jacobian: src/transient_groundwater.cpp:3328-3395 (FormJacobianLocal) differentiates only f = x - rech/S + dt N/(A S) + dt R/S with S = secant updateEffectiveStorativity; no vol_storage, bdf2v or tr_stage branch. Registered for Newton at 1858.
- Agree: dev.storage_form: secant and backward-euler (the only branch the Jacobian models). At a root the volume residual equals (S/Sy) x secant residual, so the root is the same; the Newton DIRECTION is not (row scale S/Sy differs between cells near the surface; equal to 1 only where both w and w^n are deep, S = Sy = porosity).
- Differ: default Newton (backward-euler, storage_form volume) near the land surface; Newton + time_integration bdf2 (CreateSNES.cpp:433-440 prints "analytic Jacobian on the BDF2-on-V residual", which the code does not have: a_c and c_c never enter the Jacobian).
- Confidence: read and confirmed in code. Effect is inexact-Newton convergence (not a wrong answer) unless the line search fails.
- Measurement: a Newton run on a surface-crossing fixture with -snes_test_jacobian and positive ksat/storativity smoothing widths; compare ||J - J_fd|| for storage_form volume vs secant, and for bdf2.

### F3. dEffectiveStorativityDnew writes its own V(w) instead of calling storedVolume, and omits the extended-soil branch
- Shared definition: src/update_effective_storativity.cpp:13-17 storedVolume (extended_soil: p*w; else smooth blend); updateEffectiveStorativity (40-47) returns porosity under extended_soil.
- Copy: src/transient_groundwater.cpp:465-485, lambda V and Vprime re-typed; no g_extended_soil test.
- Agree: extended_soil off (formula identical, same eps global).
- Differ: collection.method: extended_soil (g_extended_soil true, transient_groundwater.cpp:1508): S is the constant porosity so dS/dw = 0, but the Jacobian adds Sp != 0 from the smooth V. Only reachable on Newton + extended_soil.
- Confidence: read and confirmed in code; reachability of Newton + extended_soil not checked (UNVERIFIED whether refused).
- Measurement: -snes_test_jacobian on Newton + extended_soil with smoothing widths > 0.

### F4. Active-set membership: residual tests pin >= f, Jacobian tests pin > 0
- Residual: src/transient_groundwater.cpp:3141-3156, f = max(pin, f_free), capture where pin >= f_free.
- Jacobian: src/transient_groundwater.cpp:3300-3310, pin row where w_c - lake_stage > 0.
- Agree: at the converged root where free cells have pin < 0 = f_free and pinned cells have f_free < 0 = pin (except the pin == 0 tie). Differ during iteration: a cell with 0 < pin < f_free uses the free residual but gets the pin Jacobian row; a cell with f_free < pin <= 0 uses the pin residual but the free Jacobian row. At the converged pinned cell pin == 0 exactly, Jacobian takes the free row.
- Confidence: read and confirmed in code; effect is on Newton convergence only (semismooth generalized-Jacobian choice), not on the answer. LOW.
- Measurement: count per Newton iteration the cells where (pin >= f_free) != (pin > 0).

### F5. Picard backward-Euler omits taper-2 evaporation and implicit direct_to_runoff that the Anderson/Newton residual applies at every step
- Anderson: src/transient_groundwater.cpp:3047-3049, removal in every storage branch.
- Picard: FormPicardRHS 3509-3549 and FormPicardOperator 3731-3739 put evap and dtr only in the bdf2 branch; the BE branch (3539-3549) and the BE bootstrap step of a bdf2 run have none.
- The BOOKING follows the solve: transient_groundwater.cpp:1803-1806 (evap_active_this_step false on Picard BE). So booked == applied; the two SOLVERS differ in physics. Picard default is backward-euler (parameters.cpp:354), so Picard + taper 2 (default on) runs with no in-solve evaporation at all.
- Agree: taper 2 off and collector != implicit, or Picard bdf2 after its first step.
- Confidence: read and confirmed in code. Whether a separate refusal prevents Picard + taper 2: UNVERIFIED (none seen in the selector block 1495-1760).
- Measurement: same fixture, solver.method picard vs anderson, both backward-euler, taper 2 on: compare total_evap_removed column.

### F6. The two adaptive error estimators define "a cell the coupling touched" differently
- TR-BDF2 estimator: src/transient_groundwater.cpp:2128, coupling cell iff |fsm_delta_dist| > 1e-9; such cells are KEPT as a separate population (est_cpl).
- Generic BE / BDF2-on-V estimator: src/transient_groundwater.cpp:2187, `if (fsm_delta_dist != 0.0) continue;` -- exact float test, and such cells are DISCARDED.
- The TR comment (2092-2099) records that the `!= 0.0` test was decomposition-dependent (n=1 vs n=2 differed by 4 and 11 cells of 196) and that discarding left the estimate blind (2120-2125); the generic branch still has both. Agree: when every fsm_delta is exactly 0 or > 1e-9 in magnitude. Differ: ULP-noise deltas (n-rank dependent), and every step where FSM touched cells (the generic estimate ignores them, so est_cpl is always 0 there, 2215-2217).
- Confidence: read and confirmed in code. Reachable only with adaptive dt on a non-TR integrator (backward-euler or bdf2), which is the Picard/Newton default when adaptive is chosen.
- Measurement: tests/xrank_adaptive with time_integration backward-euler, n=1 vs n=2, print the excluded count per step.

### F7. The adaptive predictor's "feasible set" is h <= topo (direct_to_runoff only); the solve's feasible set under active_set is w <= lake_stage
- Estimator clamp: src/transient_groundwater.cpp:2069 and 2183, h_pred = min(h_pred, topo) only if g_direct_to_runoff.
- Solve: active-set obstacle w <= lake_stage at 3140-3156 and the post-solve projection at 2394-2396.
- Agree: implicit collector (dtr). Differ: active_set (the default collector): no clamp at all, so a cell rising through its ceiling gives a linear predictor above the pinned value and a projection-artifact deviation the comment (2064-2068) says does NOT shrink with dt.
- Confidence: read in code; effect on rejection rates INFERRED, not measured.
- Measurement: DTTRACE on an active_set run with rising lakes, with and without clamping h_pred to topo + lake_stage; compare reject counts.

### F8. Active-set exfiltration (the skim) is read from the LAST residual evaluation; only the TR-BDF2 path re-evaluates at the accepted state
- TR path: src/transient_groundwater.cpp:1910-1915 and 1934-1939, explicit SNESComputeFunction at the accepted Y_gamma and w^{n+1} ("the solver's last evaluation may have been at a rejected trial iterate").
- Non-TR paths: src/transient_groundwater.cpp:2367-2368 and 2437-2442 read exfiltration_vec as left by the solver, with no re-evaluation. The Anderson restart path copies ar_best_x into x AFTER the last evaluation (1966, 1978), so the vector then belongs to a different iterate than the committed x.
- Agree: when the solver's last F evaluation is at the returned x (plain Anderson and Newton-with-line-search usually; PETSc-internal, UNVERIFIED). Differ: solver.anderson.restart fallback to the best iterate; any solver whose last evaluation is a trial point.
- Confidence: confirmed for the restart fallback; INFERRED for the plain paths.
- Measurement: on a backward-euler active_set run, evaluate SNESComputeFunction at the final x before reading exfiltration_vec and report max |difference| per step, with and without solver.anderson.restart.

### F9. Lake equation: a dry candidate cell is BUDGETED at the unramped land rate but CHARGED the ramped land rate
- Budget side: src/lake_evaporation.hpp:90-112, land_all = sum(cells.land * area) over every candidate, free_water = budget - land_all; a dry cell (state 0) is assumed to lose `land` (line 144). `land` is evap * dt with NO access ramp (src/WTM.cpp:614, 621).
- Applied side: src/WTM.cpp:627-629, any candidate whose answer <= land is re-assigned land * etAccessRamp(min(w, 0), d_ext); that value becomes et_eff_dist (WTM.cpp:768-784).
- Agree: dry candidates with w >= 0 (A = 1), or d_ext large. Differ: a candidate (FSM stage > 0 or charged > land) whose solved table is below the surface and ends dry: the lake equation removes land*(1 - A) of that cell from the free water, so the wet cells' level and partial fraction come out lower than the evaporation actually charged allows.
- Confidence: read and confirmed in code. Size UNVERIFIED (needs candidate cells with w < 0 and A < 1).
- Measurement: tests/marginal_lake with budget trace; per lake, sum over dry candidates of (land - land*A)*area vs the lake's free water.

### F10. Lake equation mixes the solver's smooth stored-volume count (budget, deficit) with a sharp slope-1 level geometry (FillSpillMerge's count)
- Budget/deficit: src/WTM.cpp:620-622, above = storedVolume(w) - storedVolume(0) (smooth, update_effective_storativity.cpp:13-17).
- Geometry: src/lake_evaporation.hpp:109-111, standing water at level h = h*A - ZA (slope 1, sharp corner), as FillSpillMerge counts it (fill_spill_merge.hpp:575-577 porosity*wtd below; WTM.cpp:1510 and 1607 fsm_volume).
- Agree: storativity_surface smoothing width 0. Differ: default width 0.01 m: deficit of a deep dry cell is -p*w + 0.5*eps*(1-p) (3.75 mm larger at p = 0.25), standing water of a ponded cell is up to that much smaller than the depth.
- Confidence: read and confirmed in code. LOW magnitude (mm per cell), but it is the same class the coupling already corrected at WTM.cpp:1500-1509 and 1587-1602 by converting through fsm_volume.
- Measurement: run tests/marginal_lake with solver.smoothing.storativity_surface 0 vs default and compare lake levels.

### F11. FillSpillMerge's volume count vs storedVolume under extended_soil
- FSM: fill_spill_merge.hpp:340-343 and 377-379 sweep `runoff += wtd` for wtd > 0 (slope 1); WTM.cpp:1510-1512 and 1607-1609 fsm_volume = wtd > 0 ? wtd : p*wtd (two identical inline copies).
- Solve: storedVolume returns p*wtd everywhere under extended_soil (update_effective_storativity.cpp:14).
- Agree: extended_soil off. Differ: collection.method extended_soil with FSM on: a cell at w > 0 holds p*w water to the solve, FSM takes w; the impulse write-through (WTM.cpp:1616-1617) and the continuous delta (1514) then credit (1 - p)*w per swept cell.
- Confidence: read and confirmed in code; whether extended_soil + FSM on is refused anywhere: UNVERIFIED (comment at transient_groundwater.cpp:2493-2494 says extended_soil + collector is "not currently refused").
- Measurement: extended_soil + fsm_on fixture with ponding; FSMLEDGER open column and the exact-budget residual.

### F12. remove_after_step BOOKS from the rank-0 table arp.wtd but ZEROES the solve's starting_wtd: different arrays, different counts
- Site: src/WTM.cpp:2657-2670. Booked: sum over arp.wtd(i) > 0 of arp.wtd(i)*area (sharp depth, rank-0 table). Applied: starting_wtd[j][i] > 0 set to 0 on every rank (water removed = storedVolume(w) - storedVolume(0), the solve's count).
- Mode 1 (routing: off + remove_after_step: true, parameters.cpp:672): with FSM off arp.wtd is gathered only at the per-report coupling (WTM.cpp:2876 -> 1351), so for a report of several steps the booking reads a STALE table; after the first step zeroes arp.wtd, later steps of that report book 0 while starting_wtd is zeroed again each step. Under-booked removal, exact budget opens.
- Mode 3 (routing: continuous + remove_after_step: true): arp.wtd is g_flow.report (WTM.cpp:1849, 1554-1557), i.e. the solve table PLUS the owed FSM placement and the returned skim. Those are still delivered next step through coupling_handoff (WTM.cpp:1833-1839, 1330-1335), so the owed water is booked as removed AND delivered.
- Count: sharp w vs smooth V(w) - V(0) differ by up to 0.5*eps*(1-p) per cell (3.75 mm at defaults).
- Agree: one step per report, impulse routing (starting_wtd rescattered from arp.wtd), smoothing width 0.
- Confidence: read and confirmed in code (both arrays and both gather sites). Magnitude UNVERIFIED.
- Measurement: mode 1 fixture with report_steps >= 4 and ponding; per step, sum of (storedVolume(w)-storedVolume(0))*area over zeroed starting_wtd cells vs the increment of total_surface_removed. Mode 3: same, plus sum of coupling_handoff over zeroed cells.

### F13. Under-relaxation (dev.under_relaxation < 1): the budget books the solved state, the model carries the relaxed state
- Carried: src/transient_groundwater.cpp:2399-2406, starting_wtd = a*w_solve + (1-a)*w_prev.
- Booked: storage from dmdapack.x (unrelaxed) in accumulate_budget_terms (862, called at 2343); evaporation at the RELAXED state (2464); direct-to-runoff skim max(0, relaxed) (2451); the solve itself removed R(w_solve) and max(0, w_solve).
- Agree: a = 1 (default, byte-identical). Differ: any a < 1: storage booked V(x) - V(w^n) while the state moves V(relaxed) - V(w^n); the relaxation is not mass-conserving and nothing books the difference.
- Confidence: read and confirmed in code. Reachable only through the dev key.
- Measurement: a = 0.5 on any fixture; BUDGETTRACE d_stor_acc vs d_stor_state per step.

### F14. Smooth transmissivity ignores extended_soil; piecewise does not
- Piecewise: src/transient_groundwater.cpp:116-122, under g_extended_soil T continues to rise above the surface (no clamp); dDepthIntegratedTransmissivityDwtd 234 matches it.
- Smooth: 411-427 (residual when a ksat smoothing width > 0) and its derivative 435-459: wtd_eff = (w - sqrt(w^2+eps0^2))/2 clamps above the surface regardless of g_extended_soil.
- Agree: extended_soil off, or both widths 0. Differ: extended_soil with a positive ksat smoothing width: T above the surface is clamped in one path, linear in the other.
- Confidence: read and confirmed in code; whether extended_soil + ksat smoothing is refused: UNVERIFIED. LOW.
- Measurement: extended_soil fixture with mounding, ksat_surface 0 vs 1e-6; compare mound heights.

### F15. Ocean cells: initial water booked with the sharp count, baseline taken with storedVolume over ALL cells
- Booked loss: src/transient_groundwater.cpp:512-517, w > 0 ? w*A : p*w*A (sharp).
- Baseline and stored volume: src/irf.cpp:440-445 ComputeStoredVolume sums storedVolume over every cell, ocean included (no mask), captured at WTM.cpp:221 before the first zeroing; an ocean cell then contributes storedVolume(0) = 0.5*eps*(1-p) for ever.
- Differ: supplied tables with nonzero ocean wtd: physical budget (irf.cpp:511, 565-569) gets d_stored = V(0) - V(w0) at those cells against a booked loss of sharp(w0); off by 0.5*eps*(1-p)*A per such cell (and the land-only budget trace, WTM.cpp:1905 and 2000, never sees ocean cells at all). One-time, physical budget only. LOW.
- Confidence: read and confirmed in code.
- Measurement: initial table with -10 m at all ocean cells; physical budget residual at cycle 0 vs smoothing width 0.

### F16 (diagnostic only). Two "stored water" columns with two definitions
- irf.cpp:538-543 wtd_sum (sharp: w or p*w) and irf.cpp:547 stored_volume (smooth storedVolume), both written to the run log (603). They differ by the smoothing offset per cell near and above the surface. Not a defect in the physics; a reader comparing them will see a difference that is the definition. LOW.

### F0 (the known example, for completeness). TR-BDF2 skim applied as an even-rate recharge debit
- Book: transient_groundwater.cpp:1910-1939 E = C1*E1 + E2 (tr_bdf2_coefficients.hpp:85-90). Applied: WTM.cpp:1817 rech_dist -= saturation_excess_dist, and rech enters stage 1 as gamma*R and stage 2 as C3*R (transient_groundwater.cpp:3059, 3071). The same holds for the implicit collector under TR-BDF2: its skim is the 3-point quadrature (transient_groundwater.cpp:777-783, W_OLD at w^n), handed back through the same even-rate debit.

## Checked and found shared or identical (full list)
- Access ramp A(w): one definition, et_access_ramp.hpp:28-42; callers transient_groundwater.cpp:360-365, WTM.cpp:293, 629.
- ET_eff level: et_eff_depth WTM.cpp:290-294, called by build_cell (329) and the per-pass update (770).
- Recharge cell rule: build_cell WTM.cpp:312-338, called by the distributed (427) and serial (1237) builds. The serial path reads arp.wtd, the distributed one starting_wtd; that input difference is documented at WTM.cpp:1227-1232 (2.409 m at four steps per report) and is not a rule duplicate.
- A third copy of the rule at irf.cpp:350-372 (no et_iterated branch) is overwritten before use: build_step_recharge assigns rech and zeroes arp.runoff (WTM.cpp:1188) before the first solve; level_supplied_table zeroes and restores runoff around its FSM call (WTM.cpp:991-1005). Inert, confirmed in code.
- Infiltration-excess split r*(P*dt - L) written out three times: build_cell 333-336, apply_carried_lake_rates 672-673, update_et_eff_for_next_pass 772/782. Identical arithmetic under et_iterated (the only case where all three run); the per-pass one holds ie >= ie_old on purpose (782).
- storedVolume: every residual storage branch (3057, 3067-3068, 3080-3081, 3093), Picard RHS (3518-3520), budget (868, 870 via updateEffectiveStorativity), estimators (2126, 2188), skim give-back deficit (WTM.cpp:2511), lake budget (WTM.cpp:620), FSM write-through (WTM.cpp:1001, 1556, 1579, 1616-1618) all call it. Exception: F3.
- evapRemoval / tangents: residual 3049, tr_expl 964, TR budget quadrature 774, non-TR booking 2464, Picard RHS 3536-3537, Picard operator 3732, Jacobian 3384-3385. One function; Picard uses the clamped tangent and the Jacobian the raw one by design (fixed point unchanged).
- directToRunoffRemoval: residual 3048, tr_expl 962, TR quadrature 780, Picard RHS 3529; non-TR booking 2451 uses max(0, w) inline, identical to dt*removal.
- TR-BDF2 weights: one header (tr_bdf2_coefficients.hpp); residual stages 3051-3071 match the header's stage equations; budget quadrature 763-766 uses W_OLD = W_YGAMMA = C1*gamma/2, W_NEW = C3, which is what the residual's 0.5*gamma (stage 1, x C1) and C3 (stage 2) give. Identical.
- BDF2 weights a,b,c: residual 2938-2941, Picard RHS 3474-3477, operator 3688-3689, budget 848-851. Same formula each; the budget excludes TR (837).
- Ocean / boundary flux booking (accumulate_ocean_outflow 613-701) rebuilds the residual's face flux with the same interblockTransmissivity, geometry and ghost rules (3020-3036); tr_expl (938-957) uses Dirichlet head 0 at ocean neighbors, matching given ocean topo = 0 (WTM.cpp:535-536).
- Cell area: solve A_j = cellsize_NS^2 / geom_ew (3040, 3327, 3517, 3710) vs arp.cell_area = ns*ew (grid_geometry.cpp:128, 140): algebraically identical, round-off only.
- FSM count fsm_volume = w > 0 ? w : p*w: three identical inline lambdas, WTM.cpp:994, 1510, 1607, matching FillSpillMerge's own count (fill_spill_merge.hpp:340-343, 575-577) and its infiltration cap at the pore deficit (fill_spill_merge.hpp:689-696).
- Removal gating: the budget's evap_active_this_step / sink_active_this_step (transient_groundwater.cpp:1803-1806) follow exactly where the solve applies the removals (Anderson every branch; Picard only bdf2). Booked == applied (the solver difference is F5).
- ET_eff gross-up: exact budget add-back (883) and col-19 gross booking (WTM.cpp:1316) read the same et_eff_dist, land only on both, and the builds write it land only (328).
- Lake ceiling: obstacle 3140, projection 2395, Jacobian 3302, skim give-back deficit WTM.cpp:2511 all read lake_stage.
- Infiltration-excess handoff: distributed gather (transient_groundwater.cpp:2605-2657) and serial twin (WTM.cpp:1391-1403) route ie*dt_scale with the same booking; the distributed one subtracts what was already routed this step, which the serial path cannot need (impulse refuses more than one pass). Elapsed time and runoff_booked_upto_s are both in the per-pass snapshot (coupling_snapshot.hpp:100-117), so dt_scale = 1 on every pass.

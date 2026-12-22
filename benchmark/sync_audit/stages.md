STATUS: COMPLETE

# Stage-weighting audit: the two-stage solve

Scope: src/transient_groundwater.cpp (FormFunctionLocal, compute_tr_explicit, update(), accumulate_*),
src/tr_bdf2_coefficients.hpp, src/CreateSNES.{hpp,cpp}. Read only; nothing built or run.
Line numbers are at HEAD f21da9e with README.md modified (src untouched).

## How each stage takes in sources (from FormFunctionLocal, transient_groundwater.cpp:3051-3103)

- stage 1 (tr_stage==1, :3051-3059): f = [V(Y) - V(w^n)]/Sy(Y) + 0.5*gamma*(dt*N(Y)/A + dt*removal(Y) + tr_expl)/Sy(Y) - gamma*rech/Sy(Y)
  tr_expl = dt*N(w^n)/A + dt*removal(w^n) (compute_tr_explicit :897-982).
- stage 2 (:3060-3071): f = [V(w1) - C1 V(Y) + C2 V(w^n)]/Sy(w1) + C3*(dt*N(w1)/A + dt*removal(w1))/Sy(w1) - C3*rech/Sy(w1)
- bdf2v (:3072-3083): [a V1 - b V0 + c Vm1]/Sy - rech/Sy + dt*N/(A Sy) + dt*removal/Sy
- BE volume (:3084-3095): [V1 - V0]/Sy - rech/Sy + dt N/(A Sy) + dt removal/Sy
- BE secant (:3096-3103): x - rech/S + dt N/(A S) + dt removal/S  (b = h^n from FormRHS)
- active set (:3139-3157): f <- max(w - lake_stage, f); multiplier exfil = max(0, -f*Sy(w)) captured ONLY where pin >= f.

## Checked and CONSISTENT (production weighting == consumption weighting)

C1. Recharge rech_vec, TR-BDF2. Stage 1 carries gamma*R (:3059), stage 2 C3*R (:3071); C1*gamma + C3 == 1
    (tr_bdf2_coefficients.hpp:35, pinned test_tr_bdf2_balance.cpp:69). Budget books rech once (:874, :885). Step total exact.
    NOTE: the step total is exact, but the WITHIN-step distribution is fixed at gamma : C3 of the step, i.e. an even rate.
    That is what makes it the wrong consumer for a per-stage skim (finding F1).
C2. Evaporation taper 2/3 removal, TR-BDF2. Residual: 0.5*gamma at w^n (via tr_expl :963-964) + 0.5*gamma at Y (:3058-3059) in stage 1, C3 at w1 in stage 2.
    Booking: quad() with W_OLD=W_YGAMMA=C1*gamma/2, W_NEW=C3 (:763-775) -- these are exactly C1 times the stage-1 weights and 1 times the stage-2 weight,
    i.e. the C1*(stage1)+(stage2) combination. Same evapRemoval() function, same precip/evap/owe vectors at all three sites. Consistent.
    Non-TR schemes skip it in the commit loop guard `!use_tr_bdf2` (:2458) and book dt*R(w^{n+1}) there (:2463-2466) = residual weight 1 at w1. Consistent
    (except under relax<1, see F6).
C3. Direct-to-runoff removal (implicit collector), TR-BDF2. Same structure as C2: residual :3048 and :962; booking quad() :779-783, the SAME depth both to
    total_surface_removed and to saturation_excess_dist (FSM). Non-TR: :2448-2454 uses max(0,w1) = dt*removal(w1). Consistent in production vs booking.
    (Its consumption by the next coupling pass as an even-rate debit is the same class as F1 -- see F1b.)
C4. Land->ocean outflow, TR-BDF2: accumulate_ocean_outflow at (w^n, Y, w1) with (W_OLD, W_YGAMMA, W_NEW) (:737-739); non-TR at x with weight 1 (:2543),
    guarded so TR does not double-book. Same conductance construction as the residual for the Y and w1 states. (Old state: see F5.)
C5. Neumann-toposlope boundary inflow: booked inside accumulate_ocean_outflow with the same `weight` (:675-678), so it inherits C4's quadrature. Consistent.
C6. Storage term in the budget, TR-BDF2: telescopes to V(w1) - V(w^n) via C1 - C2 == 1; accumulate_budget_terms uses the BE branch for TR (:837 guard
    `!use_tr_bdf2`), secant S_c*(h1-h0) == V(w1)-V(w0) identically (:839-845). Consistent.
C7. Stage-1 skim E1 is captured at the ACCEPTED Y_gamma by an explicit residual evaluation (:1910-1915), and E2 at the accepted w1 (:1934-1939), so neither
    is read from a rejected trial iterate. E1 is in gamma*dt-scaled depth; WE_STAGE1 = C1 (tr_bdf2_coefficients.hpp:88) is the right weight for the step
    total (C1*(stage1)+(stage2)). Multiplier = -f*Sy with f head-scaled by the same Sy(w) at the same iterate (:3155 vs :3056/:3065), so it is a depth. Consistent
    as a STEP TOTAL.
C8. Active-set ceiling lake_stage: one array read identically by both stages (:3140), not modified between stage 1 and stage 2 (only written post-solve at
    :2421 and in WTM.cpp). Held constant through the step in both stages. Consistent.
C9. ET_eff added back to the budget source (:883) uses et_eff_dist, the same level that was folded into rech_dist for this solve (per comment :875-882;
    consumer side in WTM.cpp not traced -- UNVERIFIED beyond the comment).

## FINDINGS (ranked, most likely real first)

### F1. TR-BDF2 skim: produced per stage, consumed as an even rate (the known defect; production-side trace)
- Produce: transient_groundwater.cpp:1910-1915 (E1 at accepted Y_gamma, parked in tr_exfil_stage1), :1934-1939 (E2 at w1; exfiltration_vec <- E2 + C1*E1),
  transferred :2437-2442 to saturation_excess_dist + total_surface_removed.
- Consume: WTM.cpp:1817 `rech_dist -= saturation_excess_dist`; transient_groundwater.cpp:1318 rech_vec = rech_dist; stage 1 takes gamma*rech (:3059), stage 2 C3*rech (:3071).
- Def A: step skim E = C1*E1 + E2, where E1 = gamma*dt-scaled multiplier of stage 1 and E2 = C3*dt-scaled multiplier of stage 2.
- Def B: next pass removes E as gamma*E from stage 1 and C3*E from stage 2.
- Exact iff E1/gamma == E2/C3 (then both equal E): the per-stage skim RATES agree. True at steady seepage; false whenever the
  cell's net supply changes within the step (arrival at the ceiling mid-step, changing neighbor heads, FSM delta landing).
- Consequence: stage 1 under-debited when E1/gamma > E, stage 2 over-debited, cell ends below ceiling (measured 4.690 vs 4.575 by caller).
- Note for a fix: the split is recoverable only inside update(): after update() returns, tr_exfil_stage1 still holds E1 and
  exfiltration_vec holds C1*E1 + E2, so E2 = exfil - C1*E1. No other array carries per-stage information.
- Confidence: read and confirmed in code.
- Cheapest measurement: at one seep cell, print E1/gamma and (exfil - C1*E1)/C3 after update(); their ratio is the defect.

### F1b. Same class, direct-to-runoff (implicit) collector under TR-BDF2
- Produce: :763-783 quad() depth with (W_OLD, W_YGAMMA, W_NEW) = C1*(stage-1 weights), C3 -- added to saturation_excess_dist.
- Consume: WTM.cpp:1817 debit of rech_dist, then even gamma : C3 split (:3059, :3071).
- Agree when max(0,w) is the same at w^n, Y_gamma, w1 (steady ponding); differ when ponding grows or shrinks within the step.
- Confidence: production and consumption read and confirmed; whether the coupling passes run under `implicit` (and so whether the
  debit is consumed by a re-solve of the same step) is UNVERIFIED -- depends on WTM.cpp pass gating (fsm_continuous && distribute_recharge).
- Measurement: tests/fsm_consistency with collector implicit + tr-bdf2 + passes > 1; check end-of-step w at a ponded cell vs pass 1.

### F2. Adaptive error estimate: predictor clamped to the WRONG constraint under the default collector (active_set)
- Site A (the solve's constraint): FormFunctionLocal :3139-3157, head ceiling = topo + lake_stage, collector active_set (default, :178).
- Site B (the estimator): TR branch :2069 and generic branch :2183, `if (g_direct_to_runoff) h_pred = min(h_pred, topo)`.
- Def A: feasible set w <= lake_stage. Def B: clamp only when direct_to_runoff, and to w <= 0.
- Agree: under the implicit (direct_to_runoff) collector with no lakes. Differ: under active_set (no clamp at all), and on any lake
  cell (ceiling above topo). A cell that rises to its ceiling inside the step gets h_pred = c + (1-gamma)/gamma * d = c + 1.414 d above
  the ceiling (d = its rise), dev ~ 1.414 d, which is O(dt), not O(dt^2) -- exactly the "projection artifact that does NOT shrink
  with dt" the comment at :2064-2068 describes, left in place for the default collector.
- Confidence: absence of the clamp under active_set read and confirmed; size of its effect on est_int UNVERIFIED.
- Measurement: DTTRACE (output.trace dt) on an active_set + tr-bdf2 + adaptive run, once as is and once with the clamp
  min(h_pred, topo + lake_stage) under g_active_set; compare est_int and the steps taken. Or: estimator_order test with active_set.

### F3. Adaptive estimate: the FSM-touched classification is written twice with different rules
- TR branch :2128 `fabs(fsm_delta_dist) > 1e-9` (and PARTITIONS into a coupling population).
- Generic branch (BE / BDF2-on-V) :2187 `fsm_delta_dist != 0.0` (and EXCLUDES), with the comment "Same exclusion as the TR-BDF2 branch above".
- The TR comment (:2092-2099) records the exact-float test as a DEFECT: decomposition-dependent, n=1 vs n=2 differed by 4 and 11 of 196 cells on
  tests/xrank_adaptive. The fix landed in one site only.
- Agree when FSM deltas are exactly zero or >> 1e-9 everywhere. Differ at cells carrying ULP noise (~1e-14) -> rank-count dependent dt under BE/BDF2 adaptive.
- Also the generic branch still has the "FSM touched every cell -> blind" behavior the TR branch was changed to avoid (:2120-2125); only est_valid guards it.
- Confidence: read and confirmed (not a time-weighting mismatch, but the "two sites, one rule, written separately" form).
- Measurement: tests/xrank_adaptive with time_integration bdf2 (or BE) adaptive at n=1 vs n=2; count excluded cells per step (DTTRACE nest).

### F4. Single-stage active-set skim read from whatever residual evaluation came LAST, not from the accepted state
- TR site (:1907-1915, :1934-1938) re-evaluates the residual at the accepted state explicitly, because "the solver's last evaluation may have
  been at a rejected trial iterate".
- Single-stage site (:2367-2368, :2437-2442) reads exfiltration_vec as left by the solver, with no re-evaluation.
- Confirmed mismatch: the adaptive-restart path copies ar_best_x into x after the phases (:1966, :1978), so exfiltration_vec belongs to the
  last phase's last iterate, not to the x that is committed.
- Plain SNESSolve (Anderson / Newton): whether the last evaluation is at the returned x depends on PETSc internals and line search -- UNVERIFIED.
- Agree when the last evaluated iterate is the returned x. Differ under solver.anderson.restart fallback, and possibly under a line search.
- Measurement: after a single-stage active_set solve, call SNESComputeFunction at x and diff exfiltration_vec against the stored copy
  (max abs, and sum*area against total_surface_removed).

### F5. TR-BDF2 old-state ocean conductance: stage-1 explicit half vs the booked W_OLD outflow vs the implicit stages
- compute_tr_explicit :920-922 builds 1/T for ocean cells from starting_wtd_local, which is 0 at ocean cells (a MARKER), so T_ocean = T(wtd=0).
- accumulate_ocean_outflow at W_OLD (:737, :638-643) builds it from tr_head_old (ocean head 0) minus topo: T_ocean = T(-topo_ocean).
  The implicit stages (FormFunctionLocal :2977-2981) also use T(-topo_ocean).
- The head was made consistent on purpose (:928-932: "so the explicit trapezoidal flux sees the SAME boundary as the implicit stages"); the
  ocean-side T was not.
- Agree when T(0) == T(-topo_ocean): piecewise Fan T with no extended soil and topo_ocean <= 0 (T clamped above the surface, :116-120).
  Differ when an ocean cell has topo > 0 (irf.cpp:205-209, InitialiseTest only, makes every EDGE cell ocean and keeps its land topography; real-data masks UNVERIFIED), under
  extended_soil, or under a ksat surface smoothing width > 0 (:417 makes T vary above 0). Then the stage-1 trapezoid uses two different
  conductances for the same face, and the budget books W_OLD at the other one, so the exact budget cannot close.
- Confidence: read and confirmed for the T construction; whether any production input has ocean cells with topo > 0 is UNVERIFIED.
- Measurement: exact budget residual of a tr-bdf2 run on a domain whose edge ring has positive topo (InitialiseTest synthetic path), vs the same
  with BE volume; or print T_ocean from both functions at one coastal face.

### F6. BDF2-on-V (Anderson and Picard): skim and budget produced in 3-level units, consumed as one step's water
- Residual :3080-3083 (Picard :3518-3521): a V1 - b V0 + c Vm1 = R - dt*N - dt*removal - E. The active-set multiplier E (:3155) is therefore
  R - dt*N - dt*removal - [a V1 - b V0 + c Vm1], and goes to FSM and to the rech_dist debit as real water (:2437-2442, WTM.cpp:1817).
- Actual water the cell lost this step is R - dt*N - dt*removal - (V1 - V0). With a - b + c == 0:
  a V1 - b V0 + c Vm1 = (V1 - V0) + (omega/(1+omega)) * [(V1 - V0) - omega*(V0 - Vm1)].
- Agree when the storage rate is the same over both steps ((V1-V0)/dt_n == (V0-Vm1)/dt_{n-1}), including steady. Differ in every transient
  step; at constant dt the extra telescopes to a start/end term over a run, under adaptive dt (omega varying) it does not
  (coefficient of V_k summed over steps is a_{k-1} - b_k + c_{k+1} != 0).
- accumulate_budget_terms (:867-868) books storage with the same 3-level combination, so the exact budget closes by construction, but
  total_storage_change is then not V_end - V_start. Likely the already-known "BDF2-startup" gap for the budget; for the SKIM handed to FSM it is
  the same produce/consume class as F1.
- Within a step the next coupling pass consumes E through the same BDF2 equation, so pass convergence is not affected -- only the water ledger.
- Confidence: algebra and code read and confirmed; size UNVERIFIED.
- Measurement: per step at one pinned cell under bdf2 + active_set, compare E with R - dt*N - (V1 - V0); or compare sum(total_storage_change)
  with V_end - V_start under bdf2 adaptive.

### F7. dev.under_relaxation < 1: removals and skim booked at the solved state, state committed relaxed (non-default; same produce/consume form)
- accumulate_budget_terms (:862) and the TR quadrature (:766) use the solved x; the commit loop writes relaxed (:2399-2406) and the non-TR
  dtr/evap bookings then read starting_wtd = relaxed (:2451, :2464), while the solve removed at x. The skim (:2438) is from x.
- Agree at a = 1 (default, parameters.hpp:164). Differ for a < 1 in every moving cell.
- Confidence: read and confirmed; off by default.
- Measurement: exact budget residual with dev.under_relaxation 0.5 vs 1.0.

### F8. ET_eff (et_iterated): an end-of-pass level applied as an even rate across both TR stages (inferred; outside the solve files)
- Produce: WTM.cpp:765-786, l_new = et_eff_depth(..., starting_wtd after the pass, ...) or the lake solve -- one level from the END state.
- Consume: folded into rech_dist (WTM.cpp:784) -> rech_vec -> gamma : C3 even split (:3059, :3071). Contrast taper 2, which the solve
  itself evaluates at three states with the TR quadrature (C2 above).
- Agree when the ET switch state (wet/dry, accessibility) is the same at w^n, Y_gamma, w1. Differ for a cell crossing the switch inside the step.
- This is a first-order (end-state) time weighting inside a second-order scheme rather than a bookkeeping error; the budget adds the same
  et_eff_dist back (:883), so the ledger is consistent. UNVERIFIED whether it matters at production steps.
- Measurement: the issue-6 bowl / tests/et_eff at two dt, order of convergence with et_iterated vs taper 2.


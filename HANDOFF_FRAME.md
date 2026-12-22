# RESUME FRAME — read this first, then VERIFY it against git before acting

> This file has been WRONG twice. Every structural claim below is checkable in seconds; check it.

## ★ CURRENT FRAME (2026-12-10) — ARC 5: ET_eff REPLACES TAPER 2

**Read HEAD and the unpushed count from git; do not trust one written here.** Remote is `fork`.

**Why this work exists.** Andy's goal: taper 2 (`evaporation.tapers.surface_transition`) off and
`evaporation.et_iterated` on as the defaults, once ready. Taper 2 charges the full ET to the water
table after runoff has taken its share of gross rain, which put Corsica at a net source of
0.010 m/yr, inside the band where the model's limit cycle lives (onset 0.030–0.040). Taper-off plus
the active set cut that cycle from 24.520 m to 0.982 m (site 1) and 9.901 m to 0.000 (site 2);
`examples/island_equilibrium/OSCILLATION.md`. ET_eff takes ET before the runoff split, like
taper-off. **The design is `benchmark/ET_EFF_DESIGN.md`; its section 8 is the build state.**

**ARC 4 below is FINISHED**, including the items its text still calls open: #136 steps 4/5/6 done
(`c808718`, `565bd42`, `21a42c3`), #135 regolded with Andy's approval (`2239817`, golden 35/35),
the `fabs` guard applied (`5876a1a`), `coupling_iteration` rebuilt as five tests (`51aba0d`..`1df9a11`).

**The plan Andy approved 2026-12-10, four steps, in order:**
1. Save the ET_eff design to the repo. DONE (`fc5ba96`).
2. Run Corsica: taper on / taper off / ET_eff, all at one coupling pass. DONE: ET_eff holds both
   oscillating sites at 0.000 m span (taper on 24.520 / 9.901 m, taper off 0.977 / 0.000 m), at one
   pass and at four. Table in `examples/island_equilibrium/OSCILLATION.md`; output in
   `examples/island_equilibrium/_work_137/` (gitignored; `REPORT.md` there).
3. Add the ramp to the reduced model. DONE (`2b09002`): `benchmark/chain_numerics/ramp_source.py`,
   report in `RAMP_SOURCE_REPORT.md` beside it; no oscillating band with the ramp.
4. Finish the build: ET_eff per coupling pass (lift the refusal in `aabd2de`), the serial path, an
   arid fixture with tests, then the default flip and regold.

**Step 4 is DONE (2026-12-10):** ET_eff per pass, on the serial path too, and the DEFAULT is now
`et_iterated: true`, `surface_transition: false` (`d0ce3d2`), pinned by four `default_*` golden
references (`11dfe09`) and `tests/et_eff`'s `df` arm. No existing reference moved.

**Decided by Andy 2026-12-10 (was the open point here):** under `et_iterated` a ponded cell (`wtd > 0`
on the table the build or pass reads) loses `open_water_evaporation`, not the LAND `evaporation` rate it
lost with `A = 1` before. One function, `et_eff_depth` in `src/WTM.cpp`, for the build and the per-pass
update; a hard switch at the surface, no blend width. Pinned by `tests/et_eff`'s OPEN_WATER; the four
`default_*` golden references were regolded for it. Measured in `benchmark/ET_EFF_DESIGN.md` sec 10.

**Also waiting for Andy:** (1) FIXED 2026-12-10 (`a8c0f52`, renamed `082aeeb`): cell areas were given
to raster rows mirrored north-south; every answer off the equator moved and `tests/golden` was regolded
(`benchmark/GRID_ROW_ORIENTATION.md`, "The fix"). (2) The serial recharge path parts from the distributed one at more than one step per report
(pre-existing; noted in `tests/et_eff/run.sh`).

**Decided by Andy 2026-12-10:** an omitted `surface_water.remove_after_step` defaults to `false` (keep
standing water). It is refused only where the config WRITES `surface_transition: false`
(`src/parameters.cpp`, `taper_surface_transition_set`); `tests/et_eff`'s `df` arm pins the default and
`tests/taper_off`'s REFUSES arm the refusal.

**#139 (adaptive dt aborts) is FIXED for the default four-pass coupling (2026-12-10).** Three defects,
each found from the `output.trace.dt` line of a failing arm: the PI term fell back to the combined
estimate when it had no previous error (`1f012ab`); the per-pass snapshot did not restore
`bdf2_prev_dt`, `bdf2_have_history` and `dt_prev_est` (`6a76967`); and the estimator read FSM's delta
after the per-pass rollback had put back the pre-step one, so cells the coupling had just filled were
classed as integrator cells (`4059560`). `xrank_adaptive` and `budget_closure` pass. `default_runoff`
was regolded (`94824ee`, up to 19.6 m: a 6 yr spin-up whose answer follows the step pattern).

**2026-12-15: THE LOST LAKE WATER IS FIXED IN `src/`. FIVE CHANGES, ONE COMMIT EACH. THE GOLDEN
REFERENCES ARE REGOLDED WITH ANDY'S APPROVAL (`253272e`); THE REQUIRED SET PASSES 23 OF 23.** Andy said "Yes on all three. Go." to
(1) implement the four changes, (2) audit the rest of the per-pass rollback, (3) chase the 0.031 %.
Record with tables: `benchmark/adaptive_dt_lake_fill/README.md`, top section. Checks:
`tests/lake_fill` (new, in the required set), every check read while the lake is rising.
- `419c76e` FillSpillMerge's change measured in its own volume. `17ef07e` handoff = FillSpillMerge's
  placement alone (this was the loss). `3c71a0d` `total_loss_to_ocean` keeps every pass's spill.
  `993e30a` lake ceiling kept between passes. `4968bf2` the `runoff_ratio` share routed once per
  step, not once per pass (the audit found it; it made water at more than one pass).
- Filling lake, four passes: budget residual 52 % of recharge before, 3e-10 after; lake 1.60 m
  before, 3.21 m after (impulse 3.19 m). Adaptive dt against a fine reference: 1.5 to 1.8 m off
  before, 1 to 3 cm after. The one-pass adaptive arm of `coupling_iteration` (#139) no longer aborts.
- The 0.031 % is explained: a reporting offset of the smoothed stored volume on cells
  FillSpillMerge empties to the surface, one pass only. No water lost. Not changed.
- Suites updated: `coupling_iteration` (`f59bd85`), `et_eff` (`b6210ab`), `xrank_adaptive`
  (`d5f90b2`). Each carries a bound I chose; Andy has not confirmed them.
- WAITING FOR ANDY: (a) DONE, `golden` regolded; (b) DECIDED 2026-12-18, keep it: the routed
  share can rise but not fall within a step under `et_iterated`, and that is correct and intended
  (`benchmark/ET_EFF_DESIGN.md`, amendment dated 2026-12-15; comment at the `ie_new` line in
  `src/WTM.cpp`). Do not reopen it. (c) the three bounds (LAG_MIN 0.4, et_eff error_tol 0.001,
  XRANK_TOL 1e-07) and HOLDS_MAX 0.2.
- 2026-12-18, FIXED (`0718464`): transient runs put the ocean cells back at their raster elevation
  on every report (`UpdateTransientArrays` undid `InitialiseBoth`'s `topo = 0`). It was the 17 %
  budget residual of `default_transient`, and it is in v2.0.1. New suite
  `tests/transient_fixed_inputs` (required set, now 24 suites); `transient` and `default_transient`
  regolded with Andy's approval (`aa4bb36`). Record: `benchmark/transient_ocean_elevation/README.md`.
- 2026-12-18, DONE on Andy's order (`4ae2f0b`): adaptive dt carries the controller's step size
  across the end of a report. `xrank_adaptive` 30 steps -> 18, cross-rank 4.4e-06 m -> 1.8e-08 m,
  its bounds back at 1e-07 m and 1e-04. New suite `tests/report_boundary_dt`. Ten golden references
  regolded (`33a2f15`, up to 0.56 m, median under 1.1e-05 m).
- 2026-12-18, TESTS: `tests/check.sh <area>` runs the unit level, one area's suites and golden
  (30 s to 2 min); `tests/check.sh required -j 8` takes 40 s and `all -j 8` 117 s (56 suites, all
  pass). Table `tests/AREAS.tsv`, guide `tests/README.md`. USE THESE, not `required.sh` one at a
  time (about 5 min). Found on the way and fixed: five suites missing from `run_all.sh`;
  `xrank_adaptive` compared nothing under `run_all.sh`; `combination_sweep` broken since 2026-10-01
  (`904e397`); `fsm_exit_path` failing because its 1.3 m error is GONE since the routing fixes, now
  asserted (`0d5c0dd`).
- 2026-12-18, REPAIRED on Andy's order (`ff4cf75`): `routing: impulse` made water (-8.1e-03 of
  recharge at 20 solves with `runoff_ratio` 0.3) because FillSpillMerge writes the table counting
  stored water with the original sharp corner while the solve has read it with the corner rounded
  over `storativity_surface` since `31e802c` (2026-07-26). The table is now written through the
  solve's count (`wtdFromStoredVolume`); budget -2.0e-09. `fsm_impulse` regolded (`6b5bb39`, 5.6 cm).
  The old "BDF2-startup gap" in `dt_invariance` was this. Record:
  `benchmark/impulse_storage_measure/README.md`. All 56 suites pass.
- 2026-12-18, CORSICA VALIDATION RUN, TOP OPEN ITEM: under the shipped defaults the budget closes
  (1e-09 at 2000 yr) and lakes agree across adaptive, fixed and 4 ranks, BUT THE SETTLED WATER TABLE
  DEPENDS ON THE TIME STEP: from the settled 1-yr table, a fixed 2.5-yr step moves it up to 8.2 m
  and a 5-yr step up to 15.7 m; adaptive and fixed differ by up to 0.90 m. It persists with runoff
  ratio 0, one pass and legacy ET, and nearly vanishes with routing off, so it is in the solve /
  FillSpillMerge coupling. Record: `benchmark/corsica_validation/README.md`.
  LATER THE SAME DAY: one settled state per step size; first order in the step (2.0, 4.7, 9.8,
  17.3 m against a 0.25-yr step at 0.5, 1, 2.5, 5 yr); real water, not storativity; steady, not
  flicker; at lakes. Worst cell (108,132) is a one-cell pit lake leaking about 2.5 m of water per
  year. Sixteen passes change nothing. HYPOTHESIS, untested: FillSpillMerge fills a depression in
  an instant once per step while the lake leaks through the step. NEXT ACTION: print routed-in,
  left and passed-on water for that depression per step at two step sizes; then design the fix
  with Andy.
- 2026-12-18, BUILT (`1f2fcc7`, `57f187c`, golden `861c5fa`): THE STEP DEPENDENCE ABOVE IS FIXED.
  `routing: continuous` asks FillSpillMerge each pass for the whole step's placement (all the
  step's surface water, on the table without this step's placements); the solve gets the change.
  Corsica: 5-yr vs 1-yr step 15.67 m -> 1.3 mm; adaptive vs fixed 0.90 m -> 1.4 mm; adaptive
  steps 1863 -> 624. All 56 suites pass. Design and what was built:
  `benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md`. Andy's terms: the INTENTION to move (the graph's
  plan) and the MOVE over time. Do not raise the lake ceiling by the placement (tried: 1.06 m).
  Open: a small-fixture suite for a leaky perched lake; one pass has a lag error up to 3.5 cm.
- 2026-12-18, BUILT (`f7d8c82`, `5652603`, golden `9ddb13b`): EVAPORATION IS SOLVED ONE LAKE AT A
  TIME (`src/lake_evaporation.hpp`). A lake's level is found from its water budget for the step;
  the cells the level sits on take a partial rate. GitHub issue 6's bowl no longer saw-tooths and
  gives the same lake at steps of 5, 1 and 0.25 yr (`tests/marginal_lake`, 8 s). 57 suites pass.
  Corsica unchanged (no marginal lakes there). Record, with the literature search:
  `benchmark/marginal_lake_evaporation/README.md`. Clean timing of the routing change on Corsica:
  3.65x faster on 1 rank, 2.27x on 4 (`benchmark/corsica_validation/results_clean_timing.txt`).
  NEXT IDEA (Andy): an expanded FillSpillMerge that moves rates, written beside the old one.
  GitHub: issues 4, 10, 11, 14 closed with Andy's approval; 6 commented, still open.
- Do not test a coupling change on a lake at its sill. Do not read `exact_budget_residual` for lost
  routing water; `budget_residual` is the external budget.

**2026-12-12: THE LOST WATER BELOW IS EXPLAINED AND A TRIAL FIX IS MEASURED. NOTHING IN `src/` IS
CHANGED YET; THE FIX WAITS FOR ANDY'S GO-AHEAD.** Four defects, each confirmed by switching it in a
scratch build (`benchmark/adaptive_dt_lake_fill/probe/trial.patch`, record in the README above it,
commit `7935026`): (1) the handoff's skim debit removes skimmed water twice, which is the loss;
(2) `lake_stage` is rolled back every pass, so passes after the first store nothing on a rising lake;
(3) `total_loss_to_ocean` keeps only the last pass's spill; (4) the FSM delta is a `storedVolume`
difference while FillSpillMerge works in depth, 3.7 mm per cell per surface crossing. With all four
changed the budget closes to 0.0002 % and adaptive dt lands within 1.1 cm of the fine `impulse`
reference (HEAD: 1.5 to 1.8 m). Cost measured on the required set: 17 of 22 unchanged; `golden` 9 of
11 cases regold; `coupling_iteration` (three checks), `et_eff` (one), `budget_closure` (one arm),
`xrank_adaptive` (tolerance) need attention. NEXT ACTION once Andy agrees: implement the four as four
commits, each with a test shown to fail without it, then regold. Do NOT set the ceiling to the
post-FSM stage alone (double removal, measured). The scratch tree is
`/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/i139/probe`
and may be gone; the patch in the repo rebuilds it.

**2026-12-11, LATER: `routing: continuous` LOSES THE WATER OF EVERY OTHER STEP WHILE A LAKE FILLS.
THIS IS THE TOP OPEN ITEM AND IT SUPERSEDES THE PARAGRAPH BELOW.** On the `coupling_iteration`
fixture, filling, fixed dt: `impulse` accounts for the water to 0.1 % and the lake reaches its 4 m
sill; `continuous` leaves 44 % of the recharge unaccounted at one pass and 51 % at four, and the lake
stands at 3.11 m. `exact_budget_residual` cannot see it (it counts the skim as an outflow). The
fixed-dt "reference" in the paragraph below is therefore wrong too; adaptive dt only makes the loss
irregular. Mechanism READ FROM TRACES, not yet confirmed by a code change: the lake's ceiling in the
solve (`lake_stage`) lags the lake by one step and is rolled back on every pass, so a step's water is
skimmed and never stored on alternate steps. Predates the #139 fixes; how far back is unchecked.
NEXT ACTION: confirm the mechanism with a probe, then bring Andy a fix proposal. Do NOT touch the
handed-over correction's scaling. Record: `benchmark/adaptive_dt_lake_fill/README.md`.

**2026-12-11: THE SCALING IN (b) BELOW IS REFUTED, AND A LARGER DEFECT IS OPEN.** Tested in the
FILLING regime, where the answer depends on the path (the `k1` match was at the sill, an attractor):
scaling makes one pass worse (0.31 to 0.69 m against 0.01 to 0.36 m unscaled). Furthermore, EVERY
adaptive arm is wrong there, the default four passes included: the lake is 0.53 m low after 1 yr at
HEAD, where fixed dt at 8 steps per year is within 4 mm. With `grow: 1.0` adaptive reproduces fixed
dt (1.7e-04 m), so the error appears only when the step size changes between steps. Mechanism NOT
found. NEXT ACTION: find what is carried across a step-size change at the wrong size; start with the
handed-over correction's two legs separately. Record, tables and scripts:
`benchmark/adaptive_dt_lake_fill/README.md`.

**OPEN, for Andy: one coupling pass with adaptive dt.** `coupling_iteration` arm `k1` still aborts.
With one pass, a step's correction (`- skim + FSM`) is delivered to the NEXT step, sized for the step
that made it. When dt changes between the two the correction is the wrong size, and the estimate
does not answer to dt (1.249 at every dt tried). Measured in scratch builds, neither committed:
(a) marking those cells as coupling lets the run finish with a wrong answer (no lake, water table
down to -17.07 m, against 168 ponded cells in the two-pass arm); (b) scaling the handed-over
correction by dt_new / dt_old gives 0 rejects, 131 steps, and a final table IDENTICAL to the two-pass
arm, but it reverses the 2026-10-02 decision that the skim and FSM legs are volumes, moves
`golden` `fsm_runoff`, and leaves `tests/et_eff` arm `ad` with no rejects to test. Scratch files:
session scratchpad `i139/`. The required set (`tests/required.sh`, 22 suites) is 21 ok at `94824ee`;
the one red is this arm, which also hides the suite's deliberate SATURATES red (1.536 against 1.5).
(The taper warnings are true again since `a77a682`.) Parked by
Andy: #124, #127, #128, #111's sub-mechanism. The session task list no longer exists; this file and
the design doc carry it.

---

## SUPERSEDED FRAME (2026-10-02) — ARC 4: ONE ITERATED RECHARGE GRID. FINISHED; see ARC 5 above

**Branch `bdf2-adaptive-dt`; DO NOT TRUST A HEAD WRITTEN HERE — read it from git.** At the time of
writing it was `545fadc` with 50 unpushed vs `fork`, but this file has twice been stale precisely
because a commit landed after the frame was written (it happened again while writing THIS section). Tree clean except `README.md`,
already dirty before this session and untouched by it. Verify:
`git rev-parse --short HEAD && git status --porcelain && git rev-list --count fork/bdf2-adaptive-dt..HEAD`

### Why this work exists, and the next action

**Origin.** The FillSpillMerge coupling never converged. At constant dt the outer stop fired on ZERO
of 118 eligible steps, the per-pass increment alternated 1.208e+07 / 6.240e+06 damped at only
0.99916 per two-pass cycle, cost scaled with the pass cap and the answer depended on it. Cause: each
pass rebuilt the recharge grid from the forcing and discarded the previous pass's correction, pinning
the coupling map's multiplier near −1.

**Andy's fix, now implemented:** ONE recharge grid, updated in place each pass as
`recharge = recharge − skim + FSM`.

**NEXT ACTION: task #136 steps 4, 5, 6** — state the one-debit invariant; replace `runoff_split`'s
SPLIT assertion with the deposit==debit identity; explain the negative `recharge_direct`. All three
are fixed-dt work.

**#136 step 2 is DONE** (`69e0118`, `8196321`, `0258589`) — the earlier block on #133 is LIFTED. The
recharge grid is now built at the step's ACTUAL dt and there is no nominal→actual rescale anywhere:
`rech_dt_scale` and the booking scale are deleted, the handoff divides by `user_context.step.dt`, and
the serial grid is published per step instead of per cycle. Four sites had to move together; moving
one was what failed at `f008fcd`. Fixed dt byte-identical; `serial_recharge` and `postfsm_metric`
byte-identical too. Two golden fixtures moved toward their references: `fsm_runoff_hi`
`2.919e+01 → 5.383e-02` m (542×) and `transient` `1.235e-01 → 1.198e-01` m — which bears on #135.

### The objects and their roles — verify before relying on these

| object | role NOW |
|---|---|
| `rech_dist` (Vec `rech_source`) | **THE ITERATE.** Built once per step by `build_step_recharge`, updated in place by each pass. NOT in `WTM_COUPLING_ROLLBACK_LIST`, so a plain `restore()` leaves it alone — the exclusion mechanism is GONE and its absence is pinned by a unit test. |
| `coupling_handoff` | The increment **no solve has consumed yet** (pass k's). ASSIGNED each pass, consumed at the next step's build. This is what makes `iterations: 1` the lagged coupling. In BOTH snapshot lists; rollback membership is for the REJECT path. |
| `fsm_delta_dist` | **Per-pass diagnostic only**, never a source. Two readers: the adaptive estimator's COUPLING population, and the trace. |
| `saturation_excess_dist` | the skim = **saturation excess**. Zeroed by `zero_sink()` at each pass top. |
| `infiltration_excess_dist` / `arp.infiltration_excess_nominal` | the runoff_ratio share = **infiltration excess**. Split at build: `rech_dist -= runoff`. |
| `arp.runoff` | rank-0 deposit where BOTH pathways converge; every writer is additive (`WTM.cpp:638`). |

`build_step_recharge` sits **above** `scal.capture` deliberately: it books `total_recharge_direct`,
and capturing afterwards is what lets that booking survive the per-pass restore.

### Results, each with its method

`tests/fsm_consistency`, `mode: fixed`, dt 2628000 s, 10 yr; per-step budget summed over 120 steps:

| k | solves | rel. budget residual | stored_volume |
|---|---|---|---|
| 1 | 120 | 5.39e-08 | −9.085945e+09 |
| 2 | 238 | 2.85e-08 | −9.083615e+09 |
| 4 | 474 | 3.52e-08 | −9.083614e+09 |
| 8 | 478 | 3.52e-08 | −9.083614e+09 |

Converged by k=2, continuous in k, and k=1 reproduces the pre-`3374ad7` lagged value −9.085944e+09
to seven significant figures.

**★ THE CONSERVATION INSTRUMENT IS `output.trace.budget`.** BUDGETTRACE per step; closes at
**2.5e-08 relative** (`d_resid` −1.59e+03 vs `d_rech` −6.36e+10), with
`d_stor_acc − d_stor_state = 0.000000e+00` exactly. **DO NOT hand-roll a budget in Python.** I did,
five times, and every "mass loss" I reported came from it rather than the model — three figures
withdrawn in one day (+11.79%, 0.03%, 43.6%). Memory: `feedback_my_metrics_not_the_code`.

### Negative results — do not re-walk

- **FSM going inert is the GOAL.** Falling table + surface water ceasing + FSM moving nothing = the
  iteration working. I read all three as failure. Memory: `finding_fsm_inert_is_the_success_criterion`.
- **The exact budget is NOT "structurally blind"** — claimed repeatedly, withdrawn. `d_rech` IS the
  source the solve integrated. Narrow real limit: it cannot check whether the skim and FSM terms were
  correctly *derived*.
- **runoff_ratio is NOT the `− skim` leg.** Separate pathways meeting only at `arp.runoff`.
  Infiltration excess predates the skimmer — verified: `runoff_ratio` is in
  `~/models/kcallaghan-wtm/src/{parameters.hpp,parameters.cpp,ArrayPack.cpp}`, while `sink_removed`
  and `exfiltration` return nothing there.
- **`dt_scale` is on the wrong axis** (Andy). `r` is dimensionless and `rech_dist` is already a depth
  for the step, so the split inherits the dt. `dt_scale` exists only because the recharge is built at
  a NOMINAL step and reconciled later — fix the build, not the bridge.
- **`tests/golden` runs `mode: adaptive`** — it CANNOT test a fixed-dt claim. The fixed-dt instruments
  are `runoff_split`, `runoff_collector`, `direct_to_runoff`, `taper_off`. I used golden as the check
  for a fixed-dt property and it answered a different question.
- **The handoff's zero-interval `: 1.0` fallback is UNREACHABLE** — instrumented at 0 of 142 handoffs,
  `dt_scale` exactly 1.0 every one. The clock advances INSIDE the solve and the handoff runs AFTER it,
  so `interval` is already one dt on the first step. I had written it up as a t=0 mass injection.
- **Two `runoff_split` fixture guesses failed** (taper off, then taper on); both recorded in that
  suite's header.

### Red tests, committed deliberately

| suite | assertion | measured | means |
|---|---|---|---|
| `coupling_iteration` | SATURATES | **1.536** (3.50 → 5.38 passes/step, cap 4 → 8); degenerate 2.000 | stop fires but LATE. Saturation holds on `fsm_consistency`, not here. Bar NOT moved to pass. |
| `coupling_iteration` | NO LAG NO COST | 778 extra solves | measured on ADAPTIVE arms where the cap changes the STEP count — contaminated, not a coupling result |
| `coupling_iteration` | CONSERVES | 2.95e-08 vs a 1e-10 bar | same order as everything else closes at; the BAR may be stale |
| `runoff_split` | SPLIT | 4.91e-01 | **my expectation is the suspect.** `recharge_direct` is NEGATIVE (−6.165e+10), unexplained — #136 step 6 |
| `runoff_split` | ZERO | exactly 0.000000e+00 | PASSES; the only result there needing no derived expectation |

### Working constraints

- **FIXED dt only** until the iterations are sorted: constant-dt build, then adaptive build, then any
  test OF adaptive. Running pre-existing adaptive suites is fine; building new ones on them is not.
- On adaptive arms **the pass cap changes the step count** — 214 steps / 24 rejects at cap 1 against
  464 / 90 at cap 2 — so any cross-cap comparison there compares two discretisations.
- `git checkout --` on uncommitted work is hook-blocked (`CLAUDE_ALLOW=checkout`). `git push` needs
  `CLAUDE_ALLOW=push` AND explicit current-message authorisation.

### Open, with owners

- **#135 — ANDY'S CALL:** five golden references move and need regolding. `below_ground` and
  `fsm_impulse` pass 5/5 untouched; `fsm_evap0/1` 0.148 m, `fsm_runoff`/`_hi` 0.621 m, `transient`
  0.124 m. Regolding re-pins the model's answer.
- **#136** the infiltration-excess plan: step 1 DONE (the overland-flow rename), step 2 BLOCKED on
  #133, steps 4/5/6 LIVE, step 3 is Andy's. **#133** adaptive × iterations — two items now: which
  result the error estimator judges (if it judges the FIRST pass, the interaction disappears rather
  than needing management), and the nominal/actual dt split above. **#134** nonlocal mass — resolved for the new form; metric lessons recorded.
  **#132** convergence metric — residual now on the iterate (`recharge_grid_residual`).
- Full suite has **not** completed end to end; `golden` is as far as it reached.
- The `fabs` guard on the outer stop is **NOT WRITTEN ANYWHERE** — not in the tree, not in the
  scratchpad. It was applied during a diagnostic and lost when the tree was restored. The FINDING
  survives and is the point: `if (pass > 1 && gscale > 0.0 && ...)` makes the stop unreachable
  whenever the carrier's signed sum is negative, measured at `gscale = -7.913159925e+10` with the
  ratio at 1.083e-10 against a 1e-8 tolerance and the stop still not firing. Re-apply as
  `std::fabs(gscale) > 0.0` (the guard exists only to avoid dividing by zero) and give it a bite
  test. Not "uncommitted" — undone.

### Reproduce

Scratchpad configs are session-local and may be gone. To rebuild one: take `tests/fsm_consistency`'s
config, set `solver.time_step.mode: fixed` with `dt: 2628000`, `surface_water.routing: continuous`,
`coupling.iterations: <k>`, `output.trace.budget: true`, and point `outfile_prefix`/`run_log` at a
scratch dir. **Count solves from stderr** (`grep -c 'Number of nonlinear iterations'`) — the run
log's `solves_done` counts **steps**, not solves, despite the name.

---


## SUPERSEDED FRAME (2026-09-30) — ARC 3. Kept for its measurements; its "next action" is DEAD (see ARC 4 above)

**State.** Branch `bdf2-adaptive-dt`. **RECOMPUTE, never quote:** `git rev-parse --short HEAD`,
`git rev-list --count fork/bdf2-adaptive-dt..HEAD` (30 when written), `git status --porcelain`
(README.md and tests/COVERAGE.md dirty — the suite regenerates them; review before committing).
Remote `fork` (awickert); `origin` push-DISABLED. Pushing needs explicit authorisation AND
`CLAUDE_ALLOW=push`.

### NEXT ACTIONS, set by Andy 2026-09-30 — do these in order

1. **Run the iterations with CONSTANT dt** and resolve the convergence metric in isolation. Every
   cost comparison so far used `mode: adaptive`, where a different stopping point changes the dt
   trajectory and therefore the step count — so solve totals were never a cost metric. Fixed dt
   removes that confound. This is the FIRST thing to do; nothing below is trustworthy without it.
2. **Then choose and test how adaptive dt should interact with convergence.** A reject on pass k
   discards all k passes and restarts the step at a smaller dt (`take_step` keeps the shrunk dt on
   purpose; restoring it caused "failed after max retries" on fsm_cascade with `iterations: 2`).
   A stricter criterion makes late-pass rejects more likely, so the two interact. `rejects_done` was
   0 in every run measured so far, so this interaction is UNTESTED, not benign.

### THE THREE SURFACE-WATER MODES — implemented, committed, NOT yet suite-covered

Two switches. `collection.method` stays at its default (`active_set`) in all three; the user sets
`coupling.iterations` in NONE of them (absent resolves to 1 under `off`, 4 under `continuous`, and an
explicit `>1` with FSM off is refused by name).

| mode | `routing` | `remove_after_step` |
|---|---|---|
| 1 FRMM (groundwater-alone) | `off` | `true` |
| 2 full FSM, lakes persist | `continuous` | `false` |
| 3 iterate, then remove | `continuous` | `true` |

Commits: `93a63eb` (key), `984a867` (one removal after the pass loop), `52f8452` (two refusals),
`c121399` (convergence on the FSM delta). `discard` as a `collection.method` value is REMOVED again.

**Refusals, both proven to fire and not to over-fire:** taper-off must state `remove_after_step`
(#109 rule); taper-ON + `remove_after_step` is refused as NOT IMPLEMENTED / value UNASSESSED (Andy's
instruction — it is not vacuous, it moves 127 cells, which is why it must not sit quietly available).

**Three modes give three distinct water tables** (fsm_consistency, 120 yr, taper off): mean
sub-surface wtd −15.6101 / −12.3297 / −15.4469 m. Mode 3 sits close to FRMM (0.163 m apart) but is
NOT it — 149 cells differ, up to 6.34 m, which is FSM's lateral redistribution before removal.

### ★ CORRECTIONS — claims of mine that measurement later refuted. Do not re-inherit them.

- **"Mode 3 costs ~2× mode 2 in solves" is WRONG.** 122-vs-59 came from
  tests/coupling_iteration's transient fixture, which is DEGENERATE for this question: the water
  table sits at or above the surface everywhere, so modes 1 and 3 produce IDENTICALLY ZERO fields.
  On fsm_consistency it is **738 vs 726 — 1.7%**. The bad figure is in commit `984a867`'s message
  and in tasks #131/#132.
- **"The recharge distribution does not converge" was measured on HALF the forcing.** Recharge is
  split across two carriers: `rech_dist` and `fsm_delta_dist`, deliberately separate. All the
  between-pass change is in `fsm_delta_dist`.
- **"The serial/distributed array inconsistency causes non-convergence" — REFUTED** by direct
  experiment (122 → 122). So was "the deletion inside the loop causes it" (122 → 122).
- I read `solves_done` from the run log when the suite counts `'Number of nonlinear iterations'` in
  **stderr**. They are not the same quantity.

### THE CONVERGENCE METRIC — what is settled and what is not

**SETTLED, and definitional rather than empirical.** Writing V = post-FSM stored volume, P = pre-FSM
(post-solve) table, D = V − P the FSM delta, the construction of `fsm_delta_r0` gives

        dV = dD + dP        verified per cell at max|dV − (dD + dP)| = 0.000e+00

so the STATE change is the sum of two OPPOSING terms. Measured: sum|dD| = 1.110, sum|dP| = 1.114,
sum|dV| = 0.035 — two orders smaller BY CANCELLATION. A state test reads "converged" whenever the
solve and FSM merely trade water. Hence `c121399`: the inner loop converges on the FSM delta;
`run.equilibrium_stop` keeps the state question for steady state.

**SETTLED: max, not mean.** Only 8–16% of cells are active (256-cell fixture); Corsica ~0.7%. The
mean is `active × typical / N`, so it FALLS as the grid grows for identical physics — a criterion
that loosens as you scale to North America. Measured: at the 10 mm bar where `mean` starts firing,
`max` is still ~70 mm — a cell gaining 7 cm per pass called converged. Print `mean` beside `max` as
a diagnostic; the pair separates "one stubborn lake" from "the whole domain".

**NOT SETTLED — the tolerance, and why no number has been chosen.** There is no measured noise
floor because **the coupling barely contracts**: ratio ~0.98–0.996 per pass, monotone (NOT the
alternating ~−1 of #112). 70 mm → 1 mm would need ~960 passes. At a 1 mm bar nothing fires under any
norm; at 100 mm it fires arbitrarily. So `iterations` is a BUDGET, not a convergence guarantee, and
**the run cannot currently tell you which it got** — it stops at k silently. That reporting gap is
the thing to fix before any tolerance value.

### OWED ON THIS ARC

- **`tests/taper_off` IS BROKEN** — it still uses the retired `collection.method: discard`, so the
  suite will fail. Rewrite to the two switches + three modes; assert ZERO cells above the surface in
  the final snapshot (the present `DISC_MAX < 1.0` was derived from the broken behaviour and passes
  on it); prove it bites.
- Assert the `total_surface_removed` booking added in `984a867` rather than trusting it.
- Correct the stale 2× figure in tasks #131/#132.
- FULL SUITE re-run — `c121399` changes where runs stop, so goldens may move. Bring the golden diff
  BEFORE touching any reference.
- Pre-existing and NOT mine: `coupling_convergence` fails on the cascade fixture (`surface_removed`
  shrinks ×0.65 then ×2.00 against RATE_MIN=1.5). Proved not-mine: that suite runs taper ON, where
  none of #130's lines execute.
- `run_all.sh` reports `failed=1` while TWO suites print FAILED — a tally that undercounts.

### REPRODUCING THE ARC-3 MEASUREMENTS — the configs were SCRATCHPAD-ONLY and are gone

Both fixtures are in-repo; only the configs need rebuilding, and they are simple derivations:

- **The non-degenerate one, used for every trustworthy number:** `tests/active_set/config.yaml` with
  `evaporation.tapers.surface_transition: false`, `time.total: "120yr"`, `io.source` pointed at
  `tests/fsm_consistency/inputs`, `region: fsm_test`, and the three modes set by `routing` +
  `remove_after_step`. Gives mean sub-surface wtd −15.6101 / −12.3297 / −15.4469 m and 175/726/738
  solves. **NOTE it uses `mode: adaptive`** — which is exactly the confound next action 1 removes.
- **The DEGENERATE one, and know it before trusting it:** `tests/coupling_iteration/config_transient.yaml`.
  Its water table sits at or above the surface everywhere, so modes 1 and 3 give IDENTICALLY ZERO
  fields and every cost number taken on it is meaningless. It is still the right fixture for
  *whether the stop fires*, because it is the only one where the loop does not simply run to k.
- **Solve counts come from `grep -c 'Number of nonlinear iterations'` on STDERR**, which is what
  tests/coupling_iteration/run.sh uses — NOT the run log's `solves_done` column.

### STILL PARKED (older): #124 dt_min shape; #127 ramp records a dt_min it never reads; #128 ~/.claude
backup policy; #129 total_evap_removed reads 0 while 0.10 m/yr evaporates. #111 Corsica: control
parameter = NET SOURCE (onset 0.030–0.040 m/yr; Corsica 0.010); taper-off + active_set removes the
cycle (24.520 → 0.982 m). Queued by Andy: the 3.9e-08 discard residual, the ~1 m / ~40 yr flicker.

## SUPERSEDED FRAME (2026-09-24) — its "supersedes everything" claim is DEAD; ARC 4 at the top is current

**State.** Branch `bdf2-adaptive-dt`, HEAD was `7dc5000` when this was written. **RECOMPUTE, never
quote:** `git rev-parse --short HEAD`, `git rev-list --count fork/bdf2-adaptive-dt..HEAD` (2 then),
`git status --porcelain` (clean then). Remote is `fork` (awickert); `origin` (KCallaghan) has push
DISABLED. Pushing needs explicit current-message authorization AND `CLAUDE_ALLOW=push`.

**Why this work exists.** Finish the WTM model and hand it off. At-scale validation (Esquibel, North
America) is OUT OF SCOPE.

### ARC 1 — #112, the FSM coupling iteration: **DONE**

`surface_water.coupling.iterations` defaults to **4**. Two rules govern it, both structural:

1. **`iterations` FOLLOWS `routing`, per arm** — the key is inert under `impulse`/`off` and an explicit
   `>1` is refused there by name. `coupling_iters_for` in `tests/lib.sh`. Eleven suite arms aborted
   before this was understood.
2. **Iterate only once a LAG EXISTS** (`64b5e59`) — the carrier is zeroed at startup, so step 0
   disposes of the initial condition's surface water and step 1 consumes that disposal. Neither is a
   lag. Guard: iterate once the PREVIOUS step consumed a delta. No threshold, no step count.

Why rule 2 matters: the coupling map's multiplier is ~-1, so it ALTERNATES rather than converging,
with amplitude equal to whatever FillSpillMerge must move — **828 on a ponded cold start against
0.09-0.38 in the lagged regime**. Iterating there commits an arbitrary point on an 828-wide
oscillation and `solver.method: newton` aborts on the following step.

Suites **47/47 green** (54 -> 47 when the duplicate converged pass was removed; no coverage lost —
zero-cell count 40 before and after). Record: `benchmark/FSM_COUPLING_ITERATION.md` AMENDMENT 17,
and **17b, which WITHDRAWS** the claim that the iteration repaired FSM's L-R asymmetry (it was the
far side of the cold-start orbit; post-fix the schemes agree to 2.5%).

**Nothing remains on #112.** Phase 4 (taper's converged arm) is moot — taper runs the default directly.

### ARC 2 — #111, the corsica oscillator: **CONTROL PARAMETER FOUND; sub-mechanism OPEN**

**The cycle is a genuine limit cycle of the model's continuous equations** — reproduced at BOTH sites
by a 22-cell reduction, verified by refinement convergence (dt 2 → 0.125 walks toward the model) and
by phase-independence (five phases → identical span and period). **Not a defect.**

**The control parameter is the NET SOURCE relative to the drainage**, and nothing else is needed:
a FLAT source with no head-dependence anywhere gives **24.581 m / 217 yr** and **9.908 m / 188 yr**
against the model's 24.520 / 221 and 9.901 / 186. Onset is between 0.040 and 0.030 m/yr; amplitude
grows as the source falls (0.021 m at 0.040 → 24.6 m at 0.010 → 26.9 m at 0.005) while the period
lengthens. Corsica sits at **0.010 m/yr** = `P(1−rr) − ET` = 0.110 − 0.100.

**A CORRECTION IS RECORDED IN THE ARTIFACTS — read it before reusing them.** This was first reported
as "the near-surface ET sigmoid drives it". **Withdrawn.** `et_sigmoid.py` changed the source
MAGNITUDE and added head-dependence in one step and A/B'd against the old constant, never separating
them; `constant_source.py` separates them. `et_sigmoid.py` carries a banner; its evapRemoval
transcription and both verifications still stand.

**Why four earlier reductions settled:** the forcing formula, specifically its magnitude. All used
`R = (P−E)(1−rr) = 0.060 m/yr` — the taper-OFF balance, six times the true value. `chain.py` and
`sweep_free_min.py` carry SUPERSEDED banners.

**EVERY ET-SHAPE REMEDY IS MEASURED INEFFECTIVE** (Andy asked 2026-09-24): widening to 1 m leaves
22.335 m; a binary switch at `wtd = 0` leaves 24.576 m; removing the blend leaves 24.581 m. The
`logistic_width = 5 m` case works only because σ(−8 m) = 0.166 drives the deep source negative.
NOTE also: WTM has **no lake evaporation** — the sigmoid IS it (`tests/lake_evap_equals_et`), so
deleting it silently removes open-water evaporation.

**OPEN — the next question:** why does weak forcing destabilise this system? Three candidates are in
every run so far and NONE is isolated — the exponential transmissivity (drainage collapses below
−1.5 m), the storativity jump at the surface, and the surface cap. `constant_source.py` is the
instrument; each can be frozen independently in it.

### OPEN, PARKED ON ANDY — pending, NOT declined

- **#124** — `dt_min` is the wrong SHAPE (an error target, not a step size, sets how small dt goes).
  `boundary_consistency` is running on a TEMPORARY `dt_min: "0s"`, and a green suite must not make
  that permanent. Options A/B/C (not four): B applied temporarily; C done, and it refuted deriving
  the floor from `error_tol`.
- **#127** — the ramp path RECORDS a `dt_min` it never reads: a provenance value that looks consulted
  and is not.
- **#128** — a BACKUP POLICY for `~/.claude`, which Andy asked for AFTER this compaction. The
  directory is not version-controlled, so the global `debugging` skill and every project memory are
  unbacked; `~/misc/claude-config-backup-2026-09-24/` is a snapshot, not a policy. Scope, mechanism
  and whether anything leaves the machine are Andy's calls — transcripts and credentials must be
  decided separately before any `git init`. See the task for the full framing.

### ARTIFACT ROLES

| artifact | role |
|---|---|
| `examples/island_equilibrium/OSCILLATION.md` | THE #111 record: behaviour, the excluded-by-measurement table (rows 1-7), refuted explanations R1-R5, the 2026-09-24 resampling results, and the plan |
| `benchmark/chain_numerics/chain.py` | the REBUILT reduction — measured 13-cell free set, every cell free, 4 outlets each. **SETTLES** (0.005 m vs 24.52 m) |
| `benchmark/twocell_numerics/twocell.py` | SUPERSEDED as a reduction (3 defects), but KEPT: its lagged-T sweep is still the oracle for "can the discretisation do this?" |
| `examples/island_equilibrium/_work_corsica/` | **GITIGNORED but PERSISTS on disk.** Holds the 20 000 yr run and the restart raster `anderson_fixed_dt31536000_eq_n1_000002000_20000yr.tif`, plus `cfg_REPRO_*.yaml` |

### RAW DATA — kept, untracked, at `examples/island_equilibrium/_work_111/`

The run output the #111 numbers came from was MOVED out of the dead /tmp path and now lives in
`examples/island_equilibrium/_work_111/` (895 MB; gitignored by `_work_*/`, so it persists on disk but
never enters git): `annual_restart_630yr/` (631 rasters, the cycle) and `weekly_zoom_yr131_166/`
(1821 rasters, the fall resolved), plus both repro configs and **`READINESS.md`**, the handoff
readiness test worked through item by item. So the measurements can be RE-DERIVED rather than trusted.

### REPRODUCE (if the raw data is ever lost)

- **Annual restart, 6 min, 630 yr, shows the cycle:** `build/wtm.x` on
  `_work_corsica/cfg_REPRO_annual_restart.yaml`. Restarts from the 20 000 yr raster,
  `report_interval: 1`, `equilibrium_stop.tol: 0`. **Edit `initial_water_table`, `outfile_prefix` and
  `run_log` first — they point into a dead /tmp path.**
- **Weekly zoom, 10 min, yr 131-166:** `cfg_REPRO_weekly_zoom.yaml`, `dt: 604800`, restarts from the
  annual run's yr-131 snapshot.

### TRAPS HIT ON 2026-09-24 — each cost real time

- **`report_interval` changes the EQUILIBRIUM VERDICT.** The `frac` stop counts cells moving >1 mm
  PER REPORT; at annual reporting that is a tenth of a decade's movement, so the run declares
  equilibrium at cycle 26 of 630. **Always set `equilibrium_stop.tol: 0` for these diagnostics.**
  Corsica's "never settles" headline is partly a statement about DECADAL reporting.
- **`pgrep -f "wtm.x <cfg>"` matches the waiting shell's OWN command line** -> false "RUNNING", and a
  launcher that waits on that pattern deadlocks against itself. Use a pidfile + `kill -0`.
- **`cp -p` restores an OLD mtime** -> make skips the rebuild -> you run a stale binary. `touch` after
  restoring, and check with `strings build/wtm.x | grep <new-symbol>`.
- **DMDA arrays are checked out for the whole run.** `VecNorm` returns a stale cached value and
  `VecScale` silently corrupts. Read/write `dmdapack.<field>_dist`. See
  [[finding_dmda_array_vs_vec_trap]].
- **A knob whose readings agree to six figures across every setting is NOT CONNECTED.**

### #111 NEGATIVE RESULTS — do not re-walk

- Time discretisation: 4x refinement (<=0.5%) and 52x (weekly vs annual, 0.3%).
- Solve convergence: 10 000x tighter leaves the amplitude at ratio 1.0000. Not a lagged coefficient.
- Collector choice: all three agree to 0.09 m. FSM outlet switching: lake volume bit-identical.
- The reduction's SIZE: three sizes (2 cells, 7-cell chain, 13-cell measured set) all settle.
- **R1 (open-water evaporation) and R3 (ponding allowance) are INCONCLUSIVE, not refuted** — they
  ablate surface water the oscillating cells never have (they turn at -0.062 m). Their nulls were
  guaranteed.
- The pinned-sink hypothesis (mine, 2026-09-24) is **WITHDRAWN**: the reduction's baseline already
  contains a pinned neighbour and it is STABLE. Pinning goes with stability here, not oscillation.

---

# SUPERSEDED (2026-09-22 and earlier) — kept for history, not for action

**HEAD:** `git log --oneline -1`. Branch `bdf2-adaptive-dt`, LOCAL, **commits unpushed vs `fork/bdf2-adaptive-dt`:
recompute, do not trust a written number** — `git rev-list --count fork/bdf2-adaptive-dt..HEAD` (568 as of 42c205e; the act of writing this figure changes it, which is how the previous version of this line went stale)** (the branch's own tracking ref, and the only comparison that means anything
here; the remote is named `fork`, and a stale `origin/master` also exists). `git log --since='2026-09-22 00:00' --oneline | wc -l` for the day's count (53 as of 42c205e).
**Tree:** clean. `README.md`'s coverage table is COMMITTED and current as of the 46/46 run (2026-09-22); the older stashed version is SUPERSEDED but deliberately not dropped (see below).

Treat every structural claim here as a HYPOTHESIS and check it (branch, HEAD, file, stash) before
acting on it. That rule exists because a remembered role once justified an hour of rework.

## WHAT THIS WORK IS FOR

Finish the WTM model code and hand it off. **At-scale validation (Esquibel, North America) is OUT OF
SCOPE** — do not reintroduce it as an open item.

## THE NUMBERED LIST — nothing is open that Andy has not parked

| # | state |
|---|---|
| 77 | **CLOSED 2026-09-23.** It was a record that said MEASURED and carried no measurement. `tests/CONFIG_BASELINE.md` now has it: iterations flat 14735 -> 14728, answer identical to machine precision under `active_set`, while `explicit` moves both — **and the SCOPE caveat that had been lost**: one 18x18 equilibrium fixture, NOT the cold-start-at-scale regime the smoothing was introduced for. The width is inert WHERE MEASURED; that is not the same as the smoothing being removable. |
| **84** | **SUPERSEDED 2026-09-20 by #113-#116.** It was question 4 of six. The framework is now `tests/ASSERTION_HEALTH.md`. |
| **113** | **DONE 2026-09-22.** Spread measured and it is ZERO everywhere. **Counts move as suites are onboarded — recompute, do not quote: `cd tests && python3 -c "from assertion_health import source_evidence; b,_=source_evidence('.'); print(sum(len(a) for a in b.values()))"`** (86 across 37 suites as of d4a7bcc). The 2 that do not are outside the framework by nature (see 5e). |
| **114** | **DONE 2026-09-22.** 0 bounds underived (86 as of d4a7bcc; see #113's row for the recompute). Five MORE bounds were found and promoted en route – they were Python locals inside heredocs, so #121's sweep could not see them. |
| **115** | **DONE 2026-09-22.** 32 suites probed at the time; all 14 bite guards then existing proven live. **#126 later onboarded 5 more suites, so 25 floors now exist and three of them postdate the bite sweep** (`coupling_convergence/GAP_MIN`, `RATE_MIN`, `multilake/SPREAD_MIN`) — each was individually proven to bite when added, but no single sweep covers all 25. Every CANNOT PROBE turned out to be a missing marker, not a defect, and all were fixed. |
| **116** | **RE-OPENED then CLOSED 2026-09-22.** Its own note said "confirm at the finale run" — the finale run said **21 of 149 unlinked, not 1 of 22**, so the dissolution had been measured on a subset. The note that scheduled the check is what caught it. Resolved by #126. |
| **109** | **DONE 2026-09-21.** No default: an explicit `mode: adaptive` must STATE `dt_min`, following MODFLOW 6 and ParFlow, which require it the same way. 27 configs migrated at `1e-5 × dt`, behaviour-preserving by construction and proven by `golden` 35/35 unmoved. |
| **124** | **PARKED BY ANDY** ("when I have time to take the decisions"). `dt_min` is the wrong SHAPE: the ERROR TARGET, not the step size, sets how small `dt` must go. **`tests/boundary_consistency/config.yaml` is on a TEMPORARY `dt_min: "0s"` and a green suite must not launder that into permanence.** Options were A (per-suite small floor), B (`"0s"` here – APPLIED, temporarily) and C (revisit the ratio generally – DONE, and it REFUTED the tidy fix: `boundary_analytic` carries the same `error_tol: 1e-08` and the same `24.192 s` floor and never engages it, so stiffness decides, not the setting). There is no option D; an earlier note saying "four options" was wrong. |
| **111** | The corsica oscillation: fully characterised, mechanism NOT known. See `examples/island_equilibrium/OSCILLATION.md`. Not a work item unless the last candidate is to be tested. |
| **112** | **IN PROGRESS 2026-09-23** — steps 1, 2 and **2b** committed and INERT. Andy: **iteration is the DEFAULT, 1 pass the opt-out**; **plain Picard**; config key unnamed (his). Design + FIVE amendments at `benchmark/FSM_COUPLING_ITERATION.md`. **The full step is MEASURED: 18 Vecs, not 3, and the set MOVES WITH THE CONFIG (17/16/11/10/8 by arm); n=1 and n=4 give the identical set.** The previous version of this row said the in-loop probe PERTURBED the run and that step 2b needed an out-of-process instrument. **BOTH WRONG — it was a SEGV** (`changed()` matched by position; a step CREATES Vecs), fixed at 3c61334, and the in-loop and deferred instruments then agree step-for-step. **NEXT NEEDS ANDY: which capture shape** — measured set / every non-null Vec / measured set + a runtime check. The guards have now caught the design's own lists wrong three times: a TENTH accumulator, a Vec list that was 1-of-3, and a full-step list that was 3-of-18. |
| **125** | **DONE 2026-09-23.** The MODFLOW mis-citation survived in the two places a user reads — the refusal message and the shipped `config.yaml`. Value unchanged; the false attribution dropped. |
| **126** | **DONE 2026-09-22.** FIVE suites were never onboarded into the assertion framework. 21 unlinked rows: 2 never a defect, 3 COMPUTED-from-config and must stay so, 16 real. |
| **127** | **OPEN, needs Andy.** The ramp RECORDS a `dt_min` it never reads, so `full_config.yaml` asserts a floor that did not act (#27/#35 class). Needs per-arm rendering across 4 suites + a run, and a refuse-vs-stop-emitting decision that is his. |

Closed 2026-09-17/18: **#60** (its missing case FOUND), **#85**, **#90**, **#98**, **#108**, **#110**.
Closed 2026-09-21/22: **#109**, **#113**, **#114**, **#115**, **#117**–**#123** (the framework's own
tooling). **#116 was dissolved here and that dissolution was REFUTED — see its row above.**
Closed 2026-09-22/23: **#77**, **#116** (properly, via #126), **#125**, **#126**.

**TWO NUMBERING SYSTEMS COLLIDE — check which one a `#N` means.** The numbered list above is the
TASK list. The source tree also cites FORK ISSUE numbers in the same `#N` form, and they are
unrelated: `#127` here is the ramp-path `dt_min` item, while `src/CreateSNES.hpp:109`,
`src/CreateSNES.cpp:93` and `src/transient_groundwater.cpp:983` use `#127` for volume-weighted
per-solve convergence. Grepping a task number out of this file can land you in unrelated solver
code. When in doubt, the task list is authoritative for task numbers and `git log` for the rest.

## THE RULES THAT GOVERN HOW TO WORK HERE

- **Do not run the full suite at will.** Run the affected suites. **The precondition Andy set for
  the one full run is now MET** – "I think that we should make the new suites before testing
  anything", and #113/#114/#115 are closed – so the full `run_all.sh` was sanctioned and RAN on 2026-09-22 (46/46). A further run is sanctioned whenever a
  fresh baseline is wanted. His concern was never the time: it was that a big failure list would pull focus off the
  items still open. That is the reason to run it only when the list is otherwise clear.
- **Do not flatter Andy.** Now in `~/.claude/CLAUDE.md` (GLOBAL, not project memory — Andy moved it
  there 2026-09-18 because it governs all work, not WTM). Attribute the METHOD, never credit the
  PERSON. Test: would I write the line if the result had gone the other way?
- **Commit each logical change as it completes.** Pushing, tagging, releasing, version bumps and
  closing issues ALWAYS need explicit current-message authorisation; committing never does.
- **Report the DELTA on the list**, not the process. Open with the score.
- **Lead with the concrete artifact** — the equation, the code line, the measured number.
- **Don't generate work off the goal path.** Andy caught me doing this twice today and was right both
  times.

## THE MEASUREMENT RULES

- **Error = `|V(a) − V(b)|`** from `tests/wtm_volume.py`, in metres of WATER. Ground truth is the
  `dt` = 1/1000 yr run, never the previous refinement. **LAND cells only, MEDIAN AND MAX together.**
- **The tell for a bad comparison is a number that repeats where it has no business repeating.**
- **Sweep the tolerance to tell noise from a defect: noise scales, a defect plateaus.** Used twice
  today, decisively both times.
- **A conclusion pre-written into a script's `print` is not a measurement.** I did this once
  (`"THE 4x BUFFER NEVER ENGAGES — REFUTED"` printed as literal text before the number existed; the
  number said the opposite).
- **The logs APPEND.** Re-running a configuration adds a second block; a naive line count double-counts.
  `examples/island_equilibrium/summarize.py` reads the last block for this reason.
- **`elapsed_time_s` is SIMULATED seconds, not wall clock** (`transient_groundwater.cpp:2475`). The run
  log carries no wall time at all.

## THE PHYSICS RULE ANDY STATED

**"The only valid states are immediately after FSM is run; within-cycle motion is computational but not
physical."** Written into `src/WTM.cpp`, and now ENFORCED — see the defect below.

## WHAT CHANGED 2026-09-17/18 — the post-FSM metric defect arc

### The real model defect: the equilibrium metric read PRE-FSM state on the PRODUCTION path (`92051e4`)

`#106` fixed this for the SERIAL path and left a comment asserting the distributed path was fine. The
comment was false, and the distributed path is the production one (`distribute_recharge = !fsm_on ||
!infiltration_on`). Measured: the logged metric matched the pre-FSM raster pair **digit for digit**,
differing from the physical state by **67× at cycle 0**. Every equilibrium stop on the shipped default
was being decided on a state that does not physically exist.

**Fixed by DELETING the branch**, not correcting it: the pre-FSM loop and `prev_cycle_wtd` are gone, the
post-FSM recomputation runs unconditionally. Net −44 lines. **Pinned by the new suite
`tests/postfsm_metric`**, which was shown to fail on exactly the path `#106` missed and pass on the one
it fixed.

**The transferable lesson:** the WTM-error / post-groundwater-error naming was enforced in
`tests/wtm_volume.py` — Python, the analysis layer. The defect was in C++, the model's control flow,
which had no such guard. **The enforcement went where we were looking, not where the state lives.**

### `#110`: snapshot filenames carried the wrong year under `mode: ramp` (`8df81df`)

Derived as `cycles_done × report_seconds`, which `ramp` does not honour. Said 1140 yr where the clock
said 37670.6. Now named from `params.elapsed_time_s`. Verified: `fixed` names are byte-identical
(the real risk — `tests/golden`'s globs), `ramp` now correct, `adaptive` was already correct.

### `examples/island_equilibrium` — was broken, now the richest fixture we have

Filed as one retired flag; it had **three** breakages, the flag being the last it would hit: a dead
legacy config format, and a placeholder **1-degree-per-cell** geotransform (111 km cells) left from
`#124`, which converted 10 of 15 generators. Now runs `--solver picard|anderson|newton`,
`--mode fixed|adaptive|ramp`, `--dt-weeks N`, `--equilibrium`, and reports a non-converging solver as
an OUTCOME rather than a traceback.

### `#60`'s missing case EXISTS — measured, on real terrain

Corsica, Anderson, serial, step walked up in powers of two: **at 512 wk and 1024 wk `fixed` DIES and
`adaptive` completes.** The task stays closed (Andy does not want the robustness proof), but the case
is no longer hypothetical. Documented at `solver.time_step.mode` in `config.yaml`, alongside the COST:
**adaptive is not cross-rank reproducible on a long run** (108 vs 104 steps at n=1 vs n=4; NOT the
`#56` defect, which is fixed — `nest` and `ncpl` are identical).

### The corsica oscillation — `examples/island_equilibrium/OSCILLATION.md`

Real, `dt`-invariant, a true 210 yr limit cycle in 32 of 14064 cells. **SEVEN mechanisms excluded by
measurement; FIVE explanations of mine refuted.** The mechanism is NOT known, and the document says so.
Untested candidate: FSM's overland TRANSPORT of half the water budget — absent from every reduction
that settled. **An 11×11 patch of the real terrain, with the model's own piecewise `T`, converges
monotonically.**

## WHAT CHANGED 2026-09-21/22 — #109 and the assertion framework

### `#109`: `dt_min` has NO default, and an adaptive run must state it

MODFLOW 6's `dtmin` was mis-cited here as recommending `1e-5 × dt`. It does not: it is an ABSOLUTE
length in model time units, recommended for REPORTING ALIGNMENT, and the quote is now in
`benchmark/BDF2_ADAPTIVE_DESIGN.md` verbatim with its sha256. Andy chose to follow MODFLOW and
ParFlow – **require it, do not guess it** – so `src/parameters.cpp` refuses an explicit
`mode: adaptive` that omits `dt_min`, and names the value that would preserve today's behaviour.

**It broke one suite, and that is the useful part.** `boundary_consistency` runs at
`error_tol: 1e-08` and needs steps BELOW the `24.192 s` floor; measured `24.192s → rc=2`,
`0.001s → rc=0`. It was one of ~20 configs edited and never run. **Base rate: 1 break in 20 unrun
edits** – the reason the next full run matters.

### `tests/ASSERTION_HEALTH.md`: every bound now answers three questions

**THE INVERSION RULE, and it is the thing to carry:** because spread is zero everywhere, headroom
cannot express flake risk. It measures SENSITIVITY alone, so **a LOW headroom is a SHARP test, not a
fragile one.** Reading it the other way is what started this arc.

Every bound declares its measured spread and says where its number came from (74 when this was written; 86 as of d4a7bcc). Two derivation
shapes, defined in sec 5d-bis – a SEPARATING bound cites both edges of a measured gap (many suites
here run a healthy arm AND a broken-by-construction one, so no convention is needed); a ONE-SIDED
bound must say plainly that its multiplier is a CONVENTION.

**Five bugs, every one found by disbelieving a NUMBER rather than by reading code:**

1. The spread note says "measured …", and `MEASURED` is a derivation keyword – writing the notes
   marked all 49 underived bounds as derived. **The tool would have reported no work left because of
   its own annotation.** Caught because 49 bounds do not acquire derivations from a pasted comment.
2. A substring arm-label overwrote the EXACT bound name: 26 rows, 5 verdicts flipped, 3 of them in
   the dangerous direction. Caught because one row printed a verdict that requires `derived=True`
   while the source said otherwise.
3. Five bounds were Python locals inside heredocs, invisible to `#121`'s promotion sweep, printing
   bare literals no override could reach.
4. Seven assertions ran, passed, and printed no bound at all – one printed only on FAILURE.
5. `recharge_consistency` was already derived; the note sat BELOW the definition, where the tool
   does not look. **My own scan for this missed it**, because the evidence regex needs e-notation or
   a keyword and that note is plain decimals and prose.

**The transferable lesson is the same one as 2026-09-17/18, one level up:** the enforcement went
where we were looking. Every one of these was caught by a count that could not be true, never by
inspection.

### Two bounds worth knowing about before a run

- **`local_ledger`'s `MOVED_MIN` is the sharpest in the tree**: 0.511 m measured against a 0.5 floor,
  2% of headroom. It passes, and spread is zero so it is sharp rather than fragile – but it is the
  one most likely to fire on an unrelated fixture change. **If it fails, re-measure the mound before
  hunting a regression.**
- **`0.0125` is INHERITED by three suites** (`adaptive_water`, `snapshot_restart`,
  `recharge_consistency`). `variable_porosity` measured the same-shaped bound on ITS fixture, set
  `0.0065` at 3× the worst case, and recorded that `0.0125` there was "a label with no derivation
  behind it". **That refutation does not transfer across fixtures** – which is why each is flagged
  in its derivation rather than silently re-based. Re-basing is Andy's call, not a doc fix.

### Four bounds are BLUNT without a structural excuse

`fsm_cascade` `CONS_TOL` (3.3e8), `fsm_conservation` `TOL` (7500), and the two `MB_TOL`s (~4000).
Each says so in its own derivation. Tightening them changes what the suites accept, so they were
recorded, not changed. Several OTHER blunt bounds are blunt CORRECTLY – the collapse guards
(`XS_DIFF_MIN`, `LF_DISTINCT_MIN`, `DISTINCT_MIN`) ask a yes/no question, not a size question, and
their derivations say so to stop someone "fixing" them.

## WHAT CHANGED 2026-09-22/23 — the full run, the framework's completion, and #112 starting

*(53 commits since 2026-09-22 00:00 as of 42c205e. The section above overlaps on 09-22: it covers the #109 +
dt_min arc, this one covers everything after.)*

### The assertion framework is COMPLETE: 86 bounds, 0 underived, 0 unlinked

**THE INVERSION RULE is the idea to carry.** Spread was measured at ZERO on every assertion across
32 suites — nothing in this tree flakes. So headroom CANNOT express flake risk; it measures
SENSITIVITY alone, and **a LOW headroom is a SHARP test, not a fragile one.** Misreading that is
what started the whole arc.

Every bound now declares its measured spread and says where its number came from. `#113`, `#114`,
`#115`, `#116`, `#117`-`#123`, `#125`, `#126` all closed.

**Five tooling bugs, every one found by disbelieving a NUMBER rather than by reading code:**
the spread note marked all 49 underived bounds *derived* (it says "measured", and `MEASURED` is a
derivation keyword — the tool would have reported no work left because of its own annotation); a
substring arm-label overwrote the exact bound name (26 rows, 5 verdicts flipped); five bounds were
Python locals inside heredocs, invisible to `#121`'s sweep; seven assertions ran, passed and printed
no bound; and `recharge_consistency` was already derived with the note sitting BELOW the definition.

**`#126` found the framework's coverage was a SUBSET of the tree and nothing said so.** Of 21
unlinked rows: 2 were never a defect (a correct bound the TOOL could not see, because its name
lacked TOL/MIN/MAX/FLOOR/BAR — now documented in sec 5d-ter), 3 are COMPUTED from the run's own
config and must STAY that way (sec 5c-bis says so explicitly), 16 were real.

### The full suite ran GREEN — and is now ONE RUN BEHIND

`tests/run_all.sh`: **46/46, exit 0**, 2026-09-22 (~547 s wall, from the run's own timing and recorded nowhere else). It regenerated `README.md` and
`tests/COVERAGE.md` (375 runs, 192 tests, 36 combinations, 18 uncovered crossings), which is what
the stashed table had been waiting for since 2026-09-16. **`#126` then touched 7 suites and `#125`
touched `src/` and `config.yaml`, so that green result and the table are ONE RUN BEHIND.** Andy
declined a re-run. Do not describe the tree as currently green without saying this.

The ONE failure was `benchmark/mass_balance_config.yaml` still using `trace: []`, retired
2026-09-16 — **`#101`'s class, third occurrence**: a vocabulary migration that sweeps `tests/` and
leaves `benchmark/` behind. The harness had also sent the model's explanation to `/dev/null`.

**The assertion tool was BLIND under `run_all.sh`** — it keys bounds by suite DIRECTORY and looked
them up by the `.out` FILENAME, which `run_all` built from the display label. All 149 rows read
`unlinked`. Correct standalone, useless in the mode that gates a release.

### Two claims I propagated between documents, both refuted by files already in `benchmark/`

- **FSM is NOT the serial ceiling.** `benchmark/esquibel/FSM_COST.md` measured it: GW solve ~99.7%,
  FSM **0.142%** mean and 0.00007% at cold start. Parallelizing FSM has no speed case; the driver
  is memory. I asserted the opposite twice and committed it.
- **MODFLOW's `1e-5` is an ABSOLUTE length**, not a ratio to the step. The ~35-file correction had
  reached every derived surface and missed the two a user actually reads: the refusal message and
  the shipped `config.yaml`.

**CHECK THE REPO BEFORE REPEATING THE REPO.**

### `#112` STARTED — steps 1 and 2 committed, and both found the design wrong

Andy took `#112` off the parked list on 2026-09-23. The design lives at
**`benchmark/FSM_COUPLING_ITERATION.md`** — verbatim from the task store, plus FOUR amendments. It
was never lost: it had been in the task's DESCRIPTION all along and I read only the SUBJECT.

**HIS DECISIONS, which changed the design:**
1. **ITERATION IS THE DEFAULT; 1 pass is the opt-out.** Not an option bolted on. The transient is
   where spin-up — WTM's actual job — spends all its time.
2. **Plain Picard.** Backed by the ~3x-per-step transient decay, implying contraction ~0.3.
3. **The config key is unnamed. That is his.**

**HIS TWO CORRECTIONS, both sharper than my analysis:**
- **The settled-regime number is NOT the coupling error.** At a fixed point `w_{n+1} = w_n`, so
  `FSM(w_n)` and `FSM(w_{n+1})` are the SAME ARRAY — the lag is IDENTICALLY ZERO by construction.
  The design's headline `1.58e-06 settled` measures DISTANCE FROM EQUILIBRIUM. **The lag is
  DEFINITIONALLY transient-only.** It also means both schemes share a fixed point, so equilibrium
  goldens should NOT move physically — only by ~the stop tolerance.
- **"Arbitrary but consistent?"** Yes — deterministic tie-break, reproducing bit-identically at
  n=1 vs n=4. That buys **EXACT bitwise cycle detection**: `w^{k+2} == w^k` proves a period-2 orbit.
  He has asked this more than once, which means the DOCS were wrong; `CHANGELOG.md` said "if you
  need a deterministic outlet, add a gradient", implying non-determinism. Corrected.

**THE GUARDS EARNED THEMSELVES TWICE — the design's "enumerated from source, not assumed" lists
were wrong BOTH times:**
- It said NINE accumulators. There are **TEN**: `total_storage_change` reads as derived but is
  accumulated independently (`transient_groundwater.cpp:883` `+=`, `:2442` `-=`). Caught by
  `tests/lint_norms.sh` on its FIRST run, before anything depended on the list.
- It named `starting_wtd, lake_stage, rech_vec` for the Vecs. Measured across the coupling call,
  the three that change are **`fsm_delta_vec  lake_stage  wtd_global`** — one right, two missed.

**THE NEGATIVE RESULT THAT SETS THE NEXT ACTION: the in-loop probe PERTURBS the run.**
Instrumenting solve+couple took `tests/fsm_cascade` from rc=0 to rc=2; reverting restored it.
Almost certainly `VecEqual` being a COLLECTIVE, 39 of them inside the step loop. **A measurement
instrument that changes what it measures is useless — do not just move the brackets.**

**NEXT ACTION: measure the full step OUT-OF-PROCESS** — capture during, compare after the loop
exits, or dump Vecs and diff externally. Precedent: the 2026-09-18 lag numbers came from two raster
series with NO code change.

**Committed and INERT** (nothing in the model calls it): `src/coupling_snapshot.hpp`,
`src/test_coupling_snapshot.cpp` (in `test_dmda.x`), the `lint_norms.sh` set-equality guard.
Verified: `strings build/wtm.x | grep -c "FULLSTEP\|PROBE step"` is **0**.

**STILL UNMEASURED, and both gate the design:** the COLD-START lag (needs NO code — two raster
series — and sizes both the cap and the convergence tolerance), and what a warm-started pass 2 costs
in inner iterations (decides whether iterating is ~2x the cycle or a few percent, since **each outer
pass is a full GW RE-SOLVE**, not a cheap FSM call).

## THE README COVERAGE TABLE — DONE 2026-09-22, and the stash is SUPERSEDED

`run_all.sh` regenerates `README.md` and `tests/COVERAGE.md` itself, so the 46/46 green run wrote
them: **375 runs across 192 tests, 36 combinations, 18 uncovered crossings** (was 364/199).
Verified there was NO coverage regression — same 36 combinations, none removed, and not one cell
went from tested to zero, checked cell by cell against HEAD rather than by reading the diff.

The delta is fully accounted for: three test labels vanished and they are exactly `#98`'s deleted
redundant arms (`budget_closure/a_as`, `c_im`, `tr_as`); two appeared — `budget_closure/c_rof`
(`#98`'s gap closure) and **`mass-balance_MPI`, which shows up only now because it was FAILING and
therefore recorded no runs.** Worth knowing about this document: a suite that cannot run is
invisible to it — it reads as absent, not as broken.

**The stash is SUPERSEDED, NOT APPLIED, and NOT DROPPED.** `git stash list | grep 'README coverage
table'` — find by MESSAGE, never by index. It is labelled WRONG in its own message (built from
PARTIAL runs) but it is the only copy of that state, so discarding it is Andy's call, not mine.

## NEXT-SESSION GOALS, in order

**Everything below is parked by Andy or waiting on his decision. Nothing is blocked on me.**

1. **`#112` — step 2b is DONE (8ef9c52); the next move is ANDY'S DECISION on the capture shape.**
   AMENDMENT 5 states the three options with their costs: capture the measured set (smaller, breaks
   SILENTLY when a new integrator appears and there is no syntactic signature to lint it), capture
   every non-null Vec (correct by construction, ~120 MB at 384,703 cells and linear in the grid), or
   the measured set plus a runtime check that nothing outside it moved.
   Then: restore for the chosen set -> step 0's refactor (factor `solve + couple` into ONE
   function; 4 call sites, 3 loops; prove answer-neutral with `golden`) -> config key -> the Picard
   loop with a cap and the EXACT bitwise cycle detector -> the end-to-end byte-identical guard
   (k>1 with unchanged source must equal k=1) -> `config.yaml` + CHANGELOG.

2. **The two measurements that gate `#112`'s design, and the first needs NO code:**
   the COLD-START lag (two raster series, as on 2026-09-18) and the warm-started pass-2 cost.

3. **`#124`** — `dt_min`'s SHAPE. Andy's decision. `tests/boundary_consistency/config.yaml` sits on
   a TEMPORARY `dt_min: "0s"`; a green suite must not launder that into permanence.

4. **`#127`** — the ramp RECORDS a `dt_min` it never reads. Per-arm config rendering across 4
   suites plus a run, and a refuse-vs-stop-emitting decision that is his.

5. **`#111`'s last candidate** if wanted — FSM's overland TRANSPORT of half the water budget. Its
   metric-artifact hypothesis is ALREADY EXCLUDED by measurement (row 1 of `OSCILLATION.md`: pre-
   and post-FSM metrics agree to 1e-12). Do not re-raise it.

6. **A confirming `run_all.sh`** whenever a green baseline is wanted again — the 46/46 of
   2026-09-22 predates `#125` and `#126`.

**What is NOT a goal:** at-scale validation; re-running corsica/newton to the cap; proposing a sixth
mechanism for the oscillation without testing a named candidate; retightening the four
blunt-without-excuse bounds (`fsm_cascade` CONS_TOL 3.3e8, `fsm_conservation` TOL 7500, the two
MB_TOLs ~4000) without Andy deciding what the suites should accept.

## READINESS — checked 2026-09-23, not assumed

**The test: if the conversation were deleted right now, could the next session reconstruct AND
VERIFY the whole state from git + this file + the task list alone?** Yes, and here is the check
rather than the assertion.

| what a resumption needs | where it lives | how to verify it |
|---|---|---|
| **The next action** | `#112` row above, and goal 1 | `benchmark/FSM_COUPLING_ITERATION.md` |
| **Why this work exists** | "WHAT THIS WORK IS FOR" | — |
| **Andy's live decisions** | `#112` row (iteration is the default, plain Picard, key unnamed) | quoted verbatim in the amendments |
| **Branch / HEAD / cleanliness** | header | `git status`, `git log -1` |
| **What is committed vs inert** | `#112` row | `strings build/wtm.x \| grep -c "FULLSTEP\|PROBE step"` must be **0** |
| **Suite state, with its caveat** | this section, below | `tests/run_all.sh` |
| **Results WITH their method** | the "WHAT CHANGED" sections | each cites the file or command |
| **NEGATIVE results** | `#112` row (the probe perturbs), `#124` (C refuted the tidy fix), `#111` (7 mechanisms excluded) | — |
| **Reproduction** | commands inline throughout | — |

**THE SUITE IS NOT CURRENTLY KNOWN-GREEN, and this is the thing most likely to be mis-stated.**
`run_all.sh` was **46/46, exit 0, 547 s on 2026-09-22**. `#125` then changed `src/` and
`config.yaml`, and `#126` changed 7 suites. Andy declined a re-run. So: *last known green, one run
behind.* What IS verified at HEAD: build clean, 30 unit tests at n=1..8, `lint_norms.sh`,
`test_assertion_tools.py`, 86 bounds with 0 underived, `fsm_cascade` green after the probe revert.

**Binary freshness**: no source file is newer than `build/wtm.x` (`find src/ CMakeLists.txt -newer build/wtm.x`). It may PREDATE HEAD when the latest commits are docs-only — that is fine; what matters is that no SOURCE is newer. That check
matters here — a one-commit-stale binary nearly invalidated a whole run on 2026-09-22, caught only
because the commit timestamp was 27 seconds after the build.

**Memory** carries the same frame in `~/.claude/projects/-home-awickert-models-WTM/memory/`:
`project-frame-handoff-readiness` (READ FIRST), `project-112-coupling-iteration-state`,
`finding-fsm-not-the-bottleneck`, `finding-tied-outlets-arbitrary-but-consistent`.

**WHAT THIS FILE HAS BEEN WRONG ABOUT BEFORE** — three times, so distrust it on exactly these:
a commit count measured against the wrong remote; a claim that `#112`'s design was written here when
it was in the task store; and the header count going stale the moment the frame was committed. Every
volatile number now ships with the command that recomputes it.

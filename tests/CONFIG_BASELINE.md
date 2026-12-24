# The test baseline: settings every suite takes at the model's default, on purpose

**What this file is for.** Materialized suite configs (#83) state every setting a run resolves to.
Most of those values are not choices any individual suite made -- they are the model's own defaults,
and every suite takes them. Marking all of them "nobody chose this" in 39 files would be true but
useless: ~1,100 markers nobody will ever clear, which is how "marked but unowned" becomes the new
normal and the marker stops meaning anything.

So they are owned ONCE, here, and the suite configs point at this file instead of carrying a marker.

**What that ownership claims, exactly.** For each key below: *the model's default is the right value
for a test unless that test's subject says otherwise.* It does NOT claim the value is optimal, or
validated, or that the default should not change -- only that a suite which does not mention the key
is content with whatever the model ships, and that this was decided rather than overlooked.

**A suite that cares states the key itself**, which then appears in its config with no marker and no
reference here, because it is that suite's decision.

## The baseline

| key | value | why it is baseline, not a per-suite choice |
|---|---|---|
| `solver.tolerance` | `1e-8` | per-solve step tolerance; suites that probe convergence state their own |
| `solver.max_iterations` | `10000` | a cap, not a target -- a run that reaches it has already failed |
| `solver.convergence.residual_gate` | `1e-5` | #104: the water-step verdict is refused while the residual is above this x its initial value. Relative on purpose -- an absolute bound would not carry from a 96-cell fixture to 384k cells. MEASURED: over a 20-point dt sweep the arms that reached the converged answer exited at worst 5.59e-08, the ones that did not at best 2.12e-02 -- a window of 3.8e+05, so 1e-5 is log-centered rather than tuned. No suite varies it; the suites that vary a per-solve tolerance vary `water_volume_tol` |
| `solver.anderson.restart.*` | off | the rho-driven restart loop; `tests/adaptive_restart` is the suite that turns it on. The loop runs under backward-euler and bdf2 only, and `enabled: true` with TR-BDF2, the default integrator, is refused (2026-12-26; until then it ran no restart and dropped the per-solve water test, `docs/DEFAULTS_AUDIT_2026-12.md`), so that suite runs backward-euler |
| `solver.smoothing.ksat_surface` | `0` | sharp; the smooth form exists for Jacobian FD checks, which state it |
| `solver.smoothing.ksat_soilbottom` | `0` | as above |
| `solver.smoothing.storativity_surface` | `0.01` | sub-grid roughness, always on. **#77, MEASURED INERT under `active_set`** -- the answer is identical to machine precision and the iteration count is flat (14735 -> 14728) as the width varies, while `explicit` moves both. **SCOPE: one 18x18 equilibrium fixture, which is NOT the cold-start-at-scale regime this smoothing was introduced for.** The measurement says the width is inert where it was measured; it does not say the smoothing can be removed. **Under `routing: in_solve` it is not inert**: the width is that of the stored-water curve the lake walk and each cell's path use, and 0.05 moved the final table of two small fixtures by 4.8e-02 and 4.3e-02 m over 6 yr (2026-12-24, `docs/DEFAULTS_AUDIT_2026-12.md`). |
| `solver.time_step.grow/shrink/grow_if_niter_leq/max_retries` | `1.5 / 0.25 / 8 / 15` | controller dials; suites that freeze or drive the controller state them |
| `solver.time_step.norm` | `rms` | robust on cold spin-up; `max` is opt-in and hostage to a few kink cells |
| `transmissivity.additive_background_transmissivity` | `0` | v2.0.1 behavior -- no bedrock floor |
| `dev.under_relaxation` | `1` | off. It VOIDS a transient trajectory, so a suite wanting it must say so |
| `parallel.threads_per_rank` | `1` | tests pin threads for determinism |
| `parallel.rank_cut` | `work` for the suites of the lakes in the solve; `equal` for every other suite | see the rule below |
| `output.verbosity` | `normal` | printing only |

### `parallel.rank_cut`: which suites take the default, and which pin the old cut

The default became `work` on 2026-12-24 (it was `equal`, PETSc's own cut). The cut changes which rank computes
a cell and not what is computed, so answers move by rounding; with adaptive steps on a small grid a cut can
send the step controller down another path (`benchmark/minneopa/results.txt`, 47g). So the rule is by the
suite's model (the model column of `tests/AREAS.tsv`):

- **`in-solve`: the default, `work`.** These suites are about the model as it runs, and the model runs under
  its default cut: `lake_in_solve`, `_budget`, `_evaporation` state it, and the suites built on their
  configs (`_settings`, `_sills`) take it from there; `_adaptive`, `_restart` and `_transient` write it into
  the configs they make.
- **`old-coupling` and `subsurface`: `equal`, pinned.** Their references and bounds were made under the equal
  cut, and they pin the old behavior; the cut is not their subject. Their configs keep `rank_cut: equal` with
  the marker pointing here.
- **Where the cut IS the subject, the suite states its own cut, whatever its model.** `tests/lake_in_solve_ranks`
  runs `equal`, `land` and `work` arm by arm; the CUT arms of `tests/restart_continues` and
  `tests/lake_in_solve_restart` write under `equal` and continue under `land`; `tests/pass_rows` (in-solve)
  states `equal`, because its four-rows arms need PETSc's equal rows so that one rank holds no land.

`tests/wtm_rank_cut.sh` still runs any suite with its `rank_cut: equal` lines turned into `land` or `work`.

### `surface_water.coupling.tolerance` and `tolerance_share`: which suites take the default share

Since 2026-12-25 the coupling tolerance under `routing: in_solve` is by default a share, 0.01, of the accuracy the
run asks for (`tolerance_share`; the one rule is in `src/resolve_defaults.cpp`): a stated `tolerance` overrides it,
both stated is refused, and under the FillSpillMerge coupling `tolerance` (0.01 m) is the only form. A config
states the key its run used, and `full_config.yaml` records that one. On most fixtures the accuracy asked for is
0.1 m, so the default share makes their tolerance 1e-3 m, tighter than the 0.01 m before; on four (the transient
arms at `error_tol: 0.5`) 5e-3 m. The rule is by the suite's model and subject:

- **`in-solve` suites whose subject is not the tolerance: the default share.** `tests/golden_in_solve` (the default
  model, stated key by key; DEFAULTS checks it is what a user gets) and `tests/lake_in_solve_transient` (its arms
  are written from `tests/transient_fixed_inputs`' config, whose `tolerance: 0.01` it turns into the share).
- **`in-solve` suites that state `tolerance: 1e-6` keep it.** `tests/lake_in_solve`, `_evaporation`, `_ranks`,
  `_budget` and `tests/pass_rows` (config.yaml) state a coupling tolerance far below either default so that the
  coupling's own stop does not enter what they measure; their header lines say "NOT the default". The suites built
  on their configs (`_restart`, `_settings`, `_sills`, `_adaptive`) take it from there.
- **`old-coupling` and `subsurface` suites: untouched.** They state `tolerance` in meters, as they were measured
  (`tests/pass_rows/config_edge.yaml` runs routing off and continuous only).

## NOT baseline -- these stay marked until a suite owns them

They are answer-changing, and which value is right depends on what the suite measures:
`run.equilibrium_stop.metric` / `.frac`, `solver.convergence.metric` / `.water_volume_tol` / `.residual_water_share`,
`solver.t_bar`, `dev.storage_form`, `solver.time_integration`, `solver.time_step.mode`,
`solver.time_step.error_tol`, `surface_water.collection.method`, `surface_water.routing` (which replaced
`surface_water.fsm_coupling` on 2026-09-10),
`boundaries.land`, and all of `evaporation.*`.

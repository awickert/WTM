# A configuration in compartments: a proposal (2026-12-26)

**STATUS: a design for Andy to read and change. Nothing is converted.** The whole configuration written out in
this layout is `docs/config_compartments_example.yaml`. The audit it starts from is
`docs/DEFAULTS_AUDIT_2026-12.md` (one row per key).

Andy, 2026-12-26: "Overall I think we are seeing the result of having multiple solvers that are quite different,
and maybe we should compartmentalize the yaml options." And on the `et_iterated` default: "should we reorganize to
have settings chosen depend on solver?"

## 1. What the audit says the problem is

Of the 84 keys, 26 were not fine under the default model, and nearly all of them for one reason: a key that
belongs to one surface-water model or one solver sits in a section every run reads, so it can be stated where it
does nothing, and its default has to be decided by looking at other sections.
- 5 keys did nothing under the default model and did not say so (`grow_if_niter_leq`, the four restart dials).
- `et_iterated` defaults to true and is switched off, with a NOTE, in every default run.
- An absent `routing` beside any of six settings quietly became the other model.
- `remove_after_step: true` beside a stated `in_solve` ran and deleted the lakes every step.
- The solver-dependent defaults table had to be a cross-reference table, kept in step by hand, and fell behind.

The principle this proposal is built to: **each real choice is made once, by name, at one place; the settings that
belong only to one choice live inside that choice's block; a block for a choice not made is refused if written.**
So the wrong use cannot be written down, and no key can do nothing in silence.

## 2. The structure (names in section 6 are separate and easy to change)

The STRUCTURE is the part to settle first. Below, each compartment is named by what it is; the proposed key
names are in brackets and are only proposals.

```
the run                         [run, time, inputs, output]      every model
the landscape and its physics   [aquifer, evaporation,           every model
                                 surface_water.runoff_ratio]
SURFACE-WATER MODEL (a choice)  [surface_water.model]
  lakes in the solve            [surface_water.lakes_in_solve]   passes, residual scaling, lake units to ranks
  FillSpillMerge                [surface_water.fillspillmerge]   handoff, passes, above_ground, standing_water,
                                                                 infiltrate_while_flowing, evaporation{...}
  none                          [surface_water.none]             above_ground, standing_water, evaporation{...}
SOLVER (a choice)               [solver.method]
  Anderson                      [solver.anderson]                integrator, restart{...}
  Newton                        [solver.newton]                  integrator, continuation{...}
  Picard                        [solver.picard]                  integrator
  when a solve is done          [solver.stop]                    every solver
TIME STEP                       [time_step]                      length, control, adaptive{...}
PARALLEL LAYOUT                 [parallel]                       every model
TRACING                         [output.trace]                   answer-neutral
DEVELOPMENT                     [development]                    test and diagnosis switches only
```

Two choices, not three. The integrator is part of the solver's block (it is a property of the solver path: TR-BDF2
runs only on Anderson), and the step controller is shared by every solver except while Newton's continuation is
on, which is Newton's own and lives in its block.

**What "refused" means here.** The parser reads the two choices first, then reads each block. A key under a block
whose choice is not made (`surface_water.fillspillmerge.*` when `model: lakes_in_solve`) stops the run with one
message: "surface_water.fillspillmerge is the block of model: fillspillmerge, and this run's model is
lakes_in_solve: remove the block, or choose that model." A key a block does not hold is an unknown key, as today.

## 3. Where every key goes

Every key of the audit, by compartment. "Wrong place" is what stating it outside its block does under this layout.

### The keys the brief named

| today | goes to | wrong place (for example under the default model) |
|---|---|---|
| `solver.time_step.grow_if_niter_leq` (inert under adaptive) | `solver.newton.continuation.grow_if_iterations_at_most` | under `time_step.adaptive`: unknown key, refused. Under Anderson: the `newton` block is refused |
| `solver.anderson.restart.rho`, `.patience`, `.max_it`, `.max_restarts` (inert under TR-BDF2) | `solver.anderson.restart.{rho, patience, phase_limit, restart_limit}`; writing the `restart` block turns it on (no `enabled`) | with `integrator: tr-bdf2`: refused by the combinations table (the loop does not run there). Today it runs nothing and drops the water test |
| `solver.anderson.restart.enabled` | the presence of the `restart` block | as above |
| `solver.newton.dt0` (old-coupling only) | `solver.newton.continuation.first_step` | the `newton` block is refused unless `method: newton` |
| `evaporation.tapers.surface_transition` (old-coupling only) | `surface_water.<fillspillmerge or none>.evaporation.method: surface_taper` | under `lakes_in_solve`: its block is refused |
| `surface_water.infiltration_during_flow` (old-coupling only) | `surface_water.fillspillmerge.infiltrate_while_flowing` | under `lakes_in_solve` or `none`: block refused; with `handoff: as_source`: refused by the combinations table |
| `evaporation.et_iterated` | `surface_water.<fillspillmerge or none>.evaporation.method: iterated` (the default there) | under `lakes_in_solve`: block refused. **The NOTE in every default run disappears**: the default model has no such key |
| `evaporation.tapers.depth_extinction` | `surface_water.<fillspillmerge or none>.evaporation.surface_taper.stop_at_extinction` | outside `method: surface_taper`: the `surface_taper` block is refused |
| `evaporation.et_sigmoid.*` | `...evaporation.surface_taper.{center, width}` | as above |
| `evaporation.depth_ramp` | `...evaporation.depth_shape` (fillspillmerge, none); lakes_in_solve always follows the line and has no key | under `lakes_in_solve`: block refused (today: a WARNING and overridden) |
| `surface_water.coupling.tolerance` (and `tolerance_share`, branch pass-by-tolerance) | `surface_water.<lakes_in_solve or fillspillmerge>.passes.tolerance` (`.tolerance_share`) | under `none`, or `handoff: replace_table`: refused (no passes there) |
| `surface_water.coupling.loose_passes` | `...passes.loose` | as above |
| `surface_water.coupling.iterations` | `...passes.limit` | as above (today `impulse`/`off` resolve it to 1 with a NOTE) |
| `surface_water.remove_after_step` | `surface_water.<fillspillmerge or none>.standing_water: keep \| remove` | under `lakes_in_solve`: block refused (today it runs and deletes the lakes; removal-no-lag refuses it) |
| `surface_water.collection.method` | `surface_water.<fillspillmerge or none>.above_ground`; lakes_in_solve is always pinned and has no key | under `lakes_in_solve`: block refused |

### Every key, by compartment

The run and its files (every model): `run.type`, `run.initial_water_table`, `run.equilibrium_stop.{tol, metric,
frac}`, `time.{total, report_interval, save_every_n_reports}`, `io.{source, region, time_start, time_end}`,
`output.{directory, outfile_prefix, run_log, if_exists, verbosity}`, `output.extra_rasters.post_groundwater`,
`derived.*` (six, output only). 18 settings + 6 derived.

Tracing (every model, answer-neutral): `output.trace.{dt, water_step, budget, fsm, timing, pass_check}`. 6.

The landscape and its physics (every model): `transmissivity.fdepth.{a, b, fmin}`,
`transmissivity.additive_background_transmissivity`, `boundaries.land`, `solver.smoothing.storativity_surface`
(physics, not numerics: the audit measured it acting under in_solve), `evaporation.extinction_depth`,
`surface_water.runoff_ratio`. 8.

Surface-water model: `surface_water.routing` (the choice). Lakes in the solve: `coupling.{iterations, tolerance,
loose_passes}` (as its `passes`), `dev.scaled_residual`, `dev.lake_owners`. FillSpillMerge: the handoff
(continuous or impulse), `coupling.*` (as its `passes`), `collection.method`, `remove_after_step`,
`infiltration_during_flow`, `et_iterated` and `tapers.surface_transition` (as one `evaporation.method`),
`depth_ramp`, `et_sigmoid.{wtd_center, logistic_width}`, `tapers.depth_extinction`. None: `collection.method`,
`remove_after_step`, the same evaporation block. 15 keys today, several written in two blocks.

Solver: `solver.method` (the choice); `solver.time_integration` (into each solver's block);
`solver.anderson.restart.*` (5); `solver.newton.dt0`; `solver.{tolerance, max_iterations}`,
`solver.convergence.{metric, water_volume_tol, residual_gate, residual_water_share}` (as `solver.stop`, every
solver); `solver.t_bar` (every solver). 15.

Time step: `solver.time_step.{dt, mode, dt_min, dt_max, error_tol, grow, shrink, max_retries, norm}`;
`grow_if_niter_leq` to Newton's continuation. 10. (`grow`, `shrink`, `max_retries` and `dt_max` are read by both
the adaptive controller and Newton's continuation today; in this layout each controller has its own, so a dial
cannot be stated for a controller that is not running.)

Parallel layout: `parallel.{threads_per_rank, rank_cut}`. 2.

Development: `dev.{storage_form, under_relaxation}`, `solver.smoothing.{ksat_surface, ksat_soilbottom}`. 4.

(18 + 6 + 6 + 8 + 15 + 15 + 10 + 2 + 4 = 84 keys. The audit said 83: its count missed `solver.newton.dt0`,
whose name holds a digit, though its row is there; its "57 fine" is 58 of 84. `routing` splits into `model` and `handoff`, `time_step.mode:
ramp` moves into Newton's block, and the passes, the collector, the disposal and the evaporation block are each
written in two model blocks.)

## 4. Defaults

Each block carries its own defaults, written in the block. Nothing's default depends on a key in another
compartment except through the two choices, and the dependence is then that a different block is read.

**Andy's statement stands, and the layout is its literal form.** "DEFAULTS ARE SOLVER-DEPENDENT, AND THAT IS
DELIBERATE (Andy, 2026-09-10). An omitted key always means 'the default' -- it never means a third thing -- but
WHICH default applies depends on the solver you chose, because the solvers do not support the same machinery.
Choosing `method` therefore selects a whole default SET." Today that set is a table cross-referencing keys in
three sections (integrator, step mode, collector, and since 2026-12-21 the routing), kept true by
tests/config_defaults. In this layout **the set is the solver's block**: `solver.anderson.integrator: tr-bdf2`,
`solver.newton.integrator: backward-euler` with `continuation.on: true`, `solver.picard.integrator:
backward-euler`. The table becomes the definition, and has nothing left to fall out of step with.

Two of today's cross-compartment defaults are not carried over, and each becomes either a block default or a
refusal:
- **The collector on Picard** (today `active_set`, resolved to `explicit` on Picard with a NOTE). The collector is
  a property of the surface-water model's block (`above_ground`, default `pinned`). Picard cannot pin. Options in
  section 9, decision 1.
- **The step mode under the implicit collector** (today `adaptive`, resolved to `fixed` under `implicit`). In this
  layout `siphoned` with `control: adaptive` is refused by the combinations table, naming `control: fixed`.

One link is kept on purpose, because Andy wrote it as a derivation: the adaptive step's error target, left out,
follows the run's settled-state tolerance ("This is the one threshold here that is a MODELING judgment ... The two
below derive from it"). It is a link inside the run's own accuracy, not between models, and the example file
states it beside both keys. The step length's two derived defaults (Newton's first step, dt/200; its longest,
1000 x dt) stay where they are read, inside Newton's block.

## 5. The combinations that are valid: stated once, enforced once

One table, in one function the parser calls after reading the two choices and before reading any block
(`valid_combination()`, replacing the refusals now spread over `src/parameters.cpp` and
`src/resolve_defaults.cpp`). The table in the documentation is generated from it, as tests/config_defaults now
checks today's table against the resolver.

| if | then it needs | why |
|---|---|---|
| `surface_water.model: lakes_in_solve` | `solver.method: anderson`, `integrator: tr-bdf2` | on any other path the run would take no evaporation (`RD:88-93`) |
| `solver.anderson.restart` written | `integrator` not `tr-bdf2` | the restart loop is the `else` of the TR-BDF2 branch (`TG:2120`/`2278`) |
| `integrator: tr-bdf2` | `method: anderson` | it runs on the matrix-free path only |
| `method: picard` | `above_ground` not `pinned` | the pin is absent from the Picard operator |
| `fillspillmerge.handoff: as_source` | `above_ground: pinned` (refused with `clamped`; `siphoned` runs and its budget does not close: a WARNING) | the clamp fights the source (#109 history) |
| `above_ground: siphoned` | `time_step.control: fixed` | its per-step error grows as dt shrinks |
| `above_ground: clamped` with `control: adaptive` | runs, with today's WARNING | the clamped set can limit-cycle |
| `newton.continuation.on: true` | no `time_step.control` written | the continuation sizes every step |
| `infiltrate_while_flowing: true` | `handoff: replace_table` | it takes the serial recharge path, which has no carrier |
| `evaporation.method: surface_taper` | `depth_shape: curve`, `standing_water: keep` | the taper is built on the curve; taper + removal is unassessed |
| `passes` written | `lakes_in_solve`, or `fillspillmerge` with `handoff: as_source` | no lag to iterate against elsewhere |
| `development.storage_form: secant` | `above_ground` not `pinned`, and not `lakes_in_solve` | the pin needs the volume form |

## 6. The fallback

**There is none to have.** The surface-water model is chosen by one key with a default; its block is the only
place its settings can be written. A setting of another model cannot be stated without choosing that model, so
nothing can send an unstated choice somewhere else.

A file that states only what a run must state (run type, total time, inputs, output prefix and log, the
e-folding depth, the step length) gets: the lakes in the solve with its passes unlimited at 0.01 m and its
residual scaled; Anderson with TR-BDF2; adaptive steps at the error the run's settled-state tolerance sets; the
work cut; and every block default written in the example file. It prints no NOTE.

The six fallback cases of the audit become:

| today (routing absent) | under this layout |
|---|---|
| another solver or integrator | the combinations table refuses `lakes_in_solve` with it, naming the two ways out: `model: fillspillmerge`, or Anderson with TR-BDF2 |
| a collector other than active_set | cannot be written under `lakes_in_solve` (no such key in its block); written in the fillspillmerge block, refused unless that model is chosen |
| the surface-transition taper | in the fillspillmerge (or none) evaporation block: refused unless that model is chosen |
| infiltration_during_flow | in the fillspillmerge block: as above |
| remove_after_step | in the fillspillmerge or none block: as above |
| et_iterated stated | in the fillspillmerge or none evaporation block: as above |

All six give one message form, the one in section 2. This is option (b) of the audit, made structural: under (b)
the refusal is a check that has to list the six; here there is no place to write the six where they would be
read wrongly.

## 7. Names (every rename, old -> new, one per line)

Plain words for what each thing is. All of them are Andy's to change; the structure above does not depend on any.
Values that change are given after the key.

```
run.initial_water_table -> run.start
run.equilibrium_stop.tol -> run.stop_when_settled.water_change
run.equilibrium_stop.metric -> run.stop_when_settled.measure   (frac -> share_of_cells, max -> largest, rms -> rms)
run.equilibrium_stop.frac -> run.stop_when_settled.share_of_cells
time.report_interval -> time.report_every
time.save_every_n_reports -> time.save_every
io.source -> inputs.folder
io.region -> inputs.prefix
io.time_start -> inputs.time
io.time_end -> inputs.end_time
output.outfile_prefix -> output.prefix
output.extra_rasters.post_groundwater -> output.rasters.before_surface_water
output.trace.dt -> output.trace.step
output.trace.water_step -> output.trace.iteration
output.trace.fsm -> output.trace.lakes
transmissivity.fdepth.a -> aquifer.efolding_depth.a
transmissivity.fdepth.b -> aquifer.efolding_depth.b
transmissivity.fdepth.fmin -> aquifer.efolding_depth.minimum
transmissivity.additive_background_transmissivity -> aquifer.background_transmissivity
boundaries.land -> aquifer.land_edge   (neumann_toposlope -> no_flow, dirichlet_sea_level -> sea_level)
solver.smoothing.storativity_surface -> aquifer.surface_storage_width
surface_water.routing -> surface_water.model   (in_solve -> lakes_in_solve, continuous -> fillspillmerge, impulse -> fillspillmerge, off -> none)
surface_water.routing: continuous | impulse -> surface_water.fillspillmerge.handoff   (continuous -> as_source, impulse -> replace_table)
surface_water.coupling.iterations -> surface_water.<model>.passes.limit
surface_water.coupling.tolerance -> surface_water.<model>.passes.tolerance
surface_water.coupling.tolerance_share -> surface_water.<model>.passes.tolerance_share   (branch pass-by-tolerance)
surface_water.coupling.loose_passes -> surface_water.<model>.passes.loose
surface_water.collection.method -> surface_water.<model>.above_ground   (active_set -> pinned, explicit -> clamped, implicit -> siphoned, off -> unlimited, extended_soil -> aquifer_continues)
surface_water.remove_after_step -> surface_water.<model>.standing_water   (false -> keep, true -> remove)
surface_water.infiltration_during_flow -> surface_water.fillspillmerge.infiltrate_while_flowing
evaporation.et_iterated -> surface_water.<model>.evaporation.method   (true -> iterated; both false -> netted)
evaporation.tapers.surface_transition -> surface_water.<model>.evaporation.method   (true -> surface_taper)
evaporation.depth_ramp -> surface_water.<model>.evaporation.depth_shape
evaporation.et_sigmoid.wtd_center -> surface_water.<model>.evaporation.surface_taper.center
evaporation.et_sigmoid.logistic_width -> surface_water.<model>.evaporation.surface_taper.width
evaporation.tapers.depth_extinction -> surface_water.<model>.evaporation.surface_taper.stop_at_extinction
dev.scaled_residual -> surface_water.lakes_in_solve.scale_residual
dev.lake_owners -> surface_water.lakes_in_solve.lake_units_go_to
solver.time_integration -> solver.<method>.integrator
solver.anderson.restart.enabled -> (the presence of solver.anderson.restart)
solver.anderson.restart.max_it -> solver.anderson.restart.phase_limit
solver.anderson.restart.max_restarts -> solver.anderson.restart.restart_limit
solver.newton.dt0 -> solver.newton.continuation.first_step
solver.time_step.mode -> time_step.control   (adaptive, fixed; ramp -> solver.newton.continuation.on: true)
solver.time_step.dt -> time_step.length
solver.time_step.dt_min -> time_step.adaptive.shortest
solver.time_step.dt_max -> time_step.adaptive.longest, and solver.newton.continuation.longest
solver.time_step.error_tol -> time_step.adaptive.error
solver.time_step.grow -> time_step.adaptive.grow, and solver.newton.continuation.grow
solver.time_step.shrink -> time_step.adaptive.shrink, and solver.newton.continuation.shrink
solver.time_step.max_retries -> time_step.adaptive.retries, and solver.newton.continuation.retries
solver.time_step.norm -> time_step.adaptive.norm
solver.time_step.grow_if_niter_leq -> solver.newton.continuation.grow_if_iterations_at_most
solver.tolerance -> solver.stop.head_step
solver.max_iterations -> solver.stop.max_iterations
solver.convergence.metric -> solver.stop.measure   (volume -> water, head -> head)
solver.convergence.water_volume_tol -> solver.stop.water_step
solver.convergence.residual_gate -> solver.stop.residual_gate
solver.convergence.residual_water_share -> solver.stop.residual_share
solver.t_bar -> solver.time_averaged_transmissivity
solver.smoothing.ksat_surface -> development.conductivity_smoothing.surface
solver.smoothing.ksat_soilbottom -> development.conductivity_smoothing.soil_bottom
dev.storage_form -> development.storage_form
dev.under_relaxation -> development.under_relaxation
```

Unchanged: `run.type`, `time.total`, `output.{directory, run_log, if_exists, verbosity}`,
`output.trace.{budget, timing, pass_check}`, `evaporation.extinction_depth`, `surface_water.runoff_ratio`,
`solver.method`, `solver.anderson.restart.{rho, patience}`, `parallel.{threads_per_rank, rank_cut}`, `derived.*`.

The old names are refused by name, with the new name in the message, as `mode`/`fsm_coupling` and the `dev.*_path`
keys are today. Making names easy to change later: the parser reads every name from one table (the schema
dictionary in `src/parameters.cpp` already is one), and the translator (section 8) is that table run the other way.

## 8. The cost, counted, and how the conversion would be done

**What states configuration today** (counted 2026-12-26 on master e147b15d):

| what | count | how it changes |
|---|---|---|
| `config.yaml` | 1 | rewritten from the example file |
| suite configs, `tests/*/*.yaml` | 68 | the translator |
| suite scripts that build arms by editing key lines (`sed 's|^  routing: ...|'` and the like) | 69 files with such edits, tests and benchmark together; 70 test scripts name keys | **by hand**: a `sed` keyed on an old line cannot be translated mechanically. The largest single cost |
| test helpers that know the layout: `config_identity.py`, `materialize.py`, `own_defaults.py`, `draft_config.sh`, `lib.sh` (`coupling_iters_for`), `config_schema/run.sh` (419 lines), `config_defaults`, `log_schema` | 8 | rewritten (config_schema's arms against the new schema; config_defaults against blocks) |
| `tests/CONFIG_BASELINE.md` | 1 | rewritten (its keys become block keys) |
| benchmark: `*.yaml` 15, scripts naming keys 30 | 45 | translate those that are rerun (corsica_default, minneopa, the golden inputs); leave the records as records, with one dated line |
| examples: 17 yaml, 1 script | 18 | the translator; `demo.py` by hand |
| `.md` files naming dotted keys | 43 | current descriptions rewritten (README, tests/README, STATUS, CONFIG_BASELINE); history left as history |
| parser: `src/parameters.cpp` (schema table; 64 reads), `src/resolve_defaults.cpp` (most of it becomes the combinations table) | 2 | rewritten |
| the resolved-configuration record: `write_full_config` in `src/WTM.cpp` (114 output lines), `Parameters::print`, 5 `resolved_config::record` sites | 1 file | rewritten to write the chosen blocks only |
| restart files (`src/restart.hpp`) | 0 | they carry the model's state, not its configuration keys |

There is no `tests/full_config.yaml` in the tree; every run's `full_config.yaml` is written by the model.

**The declared-config rule** (tests/lib.sh: every key a run resolves must be stated in its config) becomes: every key
of the blocks the run's choices select must be stated, and no key of a block not selected may be. The comparison
in `config_identity.py` is unchanged in kind: `full_config.yaml` will hold the selected blocks only, so "declared
== resolved" keeps its meaning.

**How the conversion is done safely.**
1. A translator, old -> new, written once from the rename table in section 7 (and run the other way for the
   parser's refusal messages). Used once on every config file; never at run time.
2. The proof, for every suite and benchmark config: run the OLD binary on the old config and the NEW binary on the
   translated one, to the point where `full_config.yaml` is written (after `initialise`, before the first step);
   translate the old `full_config.yaml` with the same translator; compare key by key. They must be identical. A
   one-step run is enough; it needs a switch that stops after writing the record (a small source change of its
   own) or a one-report config.
3. For the arms built by `sed` in run.sh files: run each suite once on the old binary with `WTM_KEEP=1`, collect
   every arm's `full_config.yaml`; rewrite the script; run it on the new binary; compare arm by arm. This is the
   step that catches a hand edit that changed a model.
4. The golden references (`golden`, `golden_in_solve`) must pass unchanged: the answers do not move, bit for bit.
5. The whole suite, last.

**Order relative to the branches in flight.** First settle what adds or refuses keys, then freeze configuration
changes for the conversion:
1. Andy's decision on `default-coherence-refuse` (option b), and `removal-no-lag` (its refusal of in_solve +
   `remove_after_step` becomes structural here and can be dropped).
2. Merge `pass-by-tolerance` (`tolerance_share` becomes `passes.tolerance_share`), `restart-transit` (merged; no
   key), `step-growth` and `equilibrium-path` (no parsed keys on their branches today; if either adds one, a
   growth policy goes to `time_step.adaptive`, a settled-state path or harmonic start to `run.start`), and
   `cell-pass-profile` (a build option, `-DWTM_NEIGHBOR_LIST`: not a configuration key, no change).
3. Convert, on one branch, with nothing else changing the parser meanwhile.

**How long.** My judgment, not measured: the translator and its proof harness, one day; the parser, defaults and
combinations table, and the record, two to three days; the test helpers and config_schema, one day; the 69
hand-edited scripts, two to three days, which is where the risk is; docs, half a day; the proof runs and the whole
suite on Agate, one to two days of wall time. Six to nine working days in all.

## 9. What could go wrong, and what is lost

- **A hand-translated `sed` arm that runs a different model.** The arm-by-arm comparison in step 3 is the guard;
  without it this would go unseen, because each suite would still pass on what it now runs.
- **The translator's own error, applied to every file at once.** The key-by-key comparison against the old binary
  catches it, as long as the old `full_config.yaml` is translated by the SAME table; the bit-for-bit goldens are
  the independent check.
- **Sweeping one key across models in one template.** `tests/combination_sweep` writes one template with slots for
  the solver, integrator and collector, and lets one line vary across every cell. In this layout the collector
  lives in a model's block and the integrator in a solver's block, so the template becomes `solver: {method:
  @METHOD@, @METHOD@: {integrator: @INTEG@}}` and `surface_water: {model: @MODEL@, @MODEL@: {above_ground:
  @COLLECTOR@}}`: the slots name the block as well as the value. It still reads as one sweep. What is lost is the
  ability to write ONE config that every model accepts and that does something different under each; that was the
  ability that let a setting be silently inert, so it is the thing given up on purpose.
- **Old run records.** A `full_config.yaml` written before the conversion is no longer re-runnable as is. The
  translator makes it so; the benchmark records keep their old keys and a dated line saying how to translate.
- **Three keys written in two blocks** (`passes` in two models; `above_ground`, `standing_water` and `evaporation`
  in fillspillmerge and none). If the two copies are read by two pieces of code they will part. They must be one
  type, read by one function, as now.
- **Newton's continuation dials duplicate the adaptive controller's** (grow, shrink, retries, longest). That is the
  point (each is read by one controller), but a user who tuned one will not have tuned the other.

## 10. The decisions this needs from Andy

1. **The collector on Picard.** Picard cannot pin water above the ground. (a) Refuse Picard unless the model's
   block states `above_ground: clamped`, naming it; (b) keep a solver-dependent default, written in Picard's block
   (`solver.picard.above_ground_default: clamped`), which brings back one cross-compartment default. I recommend
   (a): Picard is a verification oracle, its users are us, and it keeps every default inside its own block.
2. **Where Newton's continuation lives.** (a) In Newton's block, with its own dials, so `time_step` is read only by
   the controllers every solver shares (the proposal); (b) `time_step.control: ramp`, refused off Newton, as today.
   I recommend (a): it removes the one key (`grow_if_niter_leq`) that adaptive steps never read, and the ramp's
   dials stop sharing names with the adaptive controller's.
3. **The passes, in two model blocks or one shared block.** (a) Written inside `lakes_in_solve` and
   `fillspillmerge` (the proposal), one type read by one function; (b) a top-level `surface_water.passes` valid
   only for those two. I recommend (a): the default model's passes then sit with the model, and `none` cannot
   carry them.
4. **The names.** Section 7 is a starting list. The choice names (`model: lakes_in_solve | fillspillmerge | none`,
   `handoff: as_source | replace_table`, `above_ground: pinned | clamped | siphoned`) matter most, since every
   message and every config uses them.
And before any of it: whether to convert at all now, or after the branches in flight land (section 8, order).

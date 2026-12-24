# Two models, two sets of settings: a proposal

**STATUS (2026-12-26): the structure is decided; the names are for Andy to mark up. Nothing is converted.** This
replaces the compartment design of the same date (in git, 8b5d8133), which kept one set of settings with blocks
inside it. The two files, whole:
- `docs/config_integrated_example.yaml`
- `docs/config_separate_example.yaml`

## 1. What is decided

1. One line at the top says which model runs: `model: integrated | separate`.
   - `integrated`: the lakes and the groundwater in one solve (today's `routing: in_solve`).
   - `separate`: groundwater first, then surface water (`routing: continuous | impulse | off`; v2.0.1 and its
     relatives).
2. The rest of the file is flat. No level names the model again.
3. Each model has its own list of settings. A setting outside the list of the model that runs is refused.
4. The same quantity has the same name in both files.
5. **The integrated model's names have priority**, because that model stays. A setting that only the separate model
   has keeps the name it has today, and goes with that model when it is retired.

Proposed, not yet decided: a file with no `model:` line is refused, with a message giving the two values. The
alternative is a default of `integrated`.

## 2. How the list works in the code

`config_schema()` in `src/parameters.cpp` is already a table of the allowed settings, and an unknown one is already
refused with "did you mean". It becomes three tables: shared, integrated only, separate only. A run reads against
shared plus its own. A setting found only in the other model's table gets its own message:

    solver.method is a setting of `model: separate`, and this run is `model: integrated`: remove it, or change the model.

Shared settings are read, defaulted and checked once, by one piece of code. Retiring the separate model deletes its
table and the code that reads it.

## 3. What each model has alone

**Integrated only:** `surface_water.passes.tolerance_share`, `development.scaled_residual`,
`development.lake_owners`.

**Separate only, today's names:** `surface_water.{routing, collection.method, remove_after_step,
infiltration_during_flow}`; `evaporation.{et_iterated, depth_ramp, et_sigmoid.*, tapers.*}`; `solver.{method,
time_integration, newton.dt0}`; `time_step.grow_if_niter_leq` and the value `time_step.control: ramp`;
`development.storage_form`.

Dropped from both: `solver.anderson.restart.*`, which is being removed from the model. `derived.*` stays as it is: the
model writes it, and accepts and ignores it on reading.

## 4. What stops being needed

These checks exist because one file could state a setting its model does not read. The lists replace them:
- the refusal when `routing` is left out beside a setting `in_solve` cannot take;
- the refusals of `in_solve` with another solver, integrator or collector, with `remove_after_step`, with
  `infiltration_during_flow` and with `tapers.surface_transition`;
- the warnings and notes about `et_iterated`, `depth_ramp` and `tapers.depth_extinction` under `in_solve`;
- the "in_solve only" refusals of `tolerance_share` and `scaled_residual`.

Rules between settings of the separate model stay as they are: Picard's default collector, `explicit` with
`continuous`, `implicit` with adaptive steps, `infiltration_during_flow` with `continuous`, passes only under
`continuous`, and TR-BDF2 only on Anderson.

## 5. Names: every shared setting that would change

One row per setting. Settings not listed keep both their name and their place. A name struck out here stays as it is
today, in both files.

| today | proposed, in both files |
|---|---|
| `run.initial_water_table` | `run.start` |
| `run.equilibrium_stop.tol` | `run.stop_when_settled.water_change` |
| `run.equilibrium_stop.metric` (`frac`, `max`, `rms`) | `run.stop_when_settled.measure` (`share_of_cells`, `largest`, `rms`) |
| `run.equilibrium_stop.frac` | `run.stop_when_settled.share_of_cells` |
| `time.report_interval` | `time.report_every` |
| `time.save_every_n_reports` | `time.save_every` |
| `io.source` | `inputs.folder` |
| `io.region` | `inputs.prefix` |
| `io.time_start` | `inputs.time` |
| `io.time_end` | `inputs.end_time` |
| `output.outfile_prefix` | `output.prefix` |
| `output.extra_rasters.post_groundwater` | `output.rasters.before_surface_water` |
| `output.trace.dt` | `output.trace.step` |
| `output.trace.water_step` | `output.trace.iteration` |
| `output.trace.fsm` | `output.trace.lakes` |
| `transmissivity.fdepth.a` | `aquifer.efolding_depth.a` |
| `transmissivity.fdepth.b` | `aquifer.efolding_depth.b` |
| `transmissivity.fdepth.fmin` | `aquifer.efolding_depth.minimum` |
| `transmissivity.additive_background_transmissivity` | `aquifer.background_transmissivity` |
| `boundaries.land` (`neumann_toposlope`, `dirichlet_sea_level`) | `aquifer.land_edge` (`no_flow`, `sea_level`) |
| `solver.smoothing.storativity_surface` | `aquifer.surface_storage_width` |
| `surface_water.coupling.iterations` | `surface_water.passes.limit` |
| `surface_water.coupling.tolerance` | `surface_water.passes.tolerance` |
| `surface_water.coupling.tolerance_share` (integrated only) | `surface_water.passes.tolerance_share` |
| `surface_water.coupling.loose_passes` | `surface_water.passes.loose` |
| `solver.convergence.metric` (`volume`, `head`) | `solver.stop.measure` (`water`, `head`) |
| `solver.convergence.water_volume_tol` | `solver.stop.water_step` |
| `solver.convergence.residual_gate` | `solver.stop.residual_gate` |
| `solver.convergence.residual_water_share` | `solver.stop.residual_share` |
| `solver.tolerance` | `solver.stop.head_step` |
| `solver.max_iterations` | `solver.stop.max_iterations` |
| `solver.t_bar` | `solver.time_averaged_transmissivity` |
| `solver.time_step.dt` | `time_step.length` |
| `solver.time_step.mode` | `time_step.control` |
| `solver.time_step.error_tol` | `time_step.error` |
| `solver.time_step.dt_min` | `time_step.shortest` |
| `solver.time_step.dt_max` | `time_step.longest` |
| `solver.time_step.grow` | `time_step.grow` |
| `solver.time_step.shrink` | `time_step.shrink` |
| `solver.time_step.max_retries` | `time_step.retries` |
| `solver.time_step.norm` | `time_step.norm` |
| `solver.time_step.grow_if_niter_leq` (separate only) | `time_step.grow_if_niter_leq` |
| `solver.smoothing.ksat_surface` | `development.conductivity_smoothing.surface` |
| `solver.smoothing.ksat_soilbottom` | `development.conductivity_smoothing.soil_bottom` |
| `dev.under_relaxation` | `development.under_relaxation` |
| `dev.scaled_residual` (integrated only) | `development.scaled_residual` |
| `dev.lake_owners` (integrated only) | `development.lake_owners` |
| `dev.storage_form` (separate only) | `development.storage_form` |

Two settings of the separate model appear here because their section moves; their own names do not change.

`surface_water.runoff_ratio` has one name and two meanings: in the integrated model it is a share of precipitation,
in the separate model of what evaporation leaves. Both files say so beside it.

## 6. The conversion

**What has to change**, counted 2026-12-26 on the tracked files that state a model:

| | integrated | separate | a slot filled by the script |
|---|---|---|---|
| suite configs (`tests/`) | 7 | 46, and 1 that leaves `routing` out | 15 |
| `examples/` | 0 | 17 | 0 |
| `benchmark/` | 2 | 12 | 1 |
| `config.yaml` | 1 | 0 | 0 |

Fourteen scripts name both models, and a template that serves both becomes one file per model. The earlier count
found 69 scripts that edit configuration lines with `sed`; those are changed by hand and are the largest cost.

**How it is checked.**
1. A translator, written from the table in section 5, converts every configuration file once. It is not part of the
   model.
2. For every file, the old program on the old file and the new program on the new file each write
   `full_config.yaml`. The old one, translated, must equal the new one key by key.
3. The same comparison for every arm a script builds with `sed`.
4. The golden references pass bit for bit.
5. The whole suite on Agate, last.

The old names are refused, with the new name in the message.

**Order.** After the removal of the Anderson restart is merged, and with nothing else changing the parser meanwhile.

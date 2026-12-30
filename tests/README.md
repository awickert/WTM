# Running the WTM tests

WTM is three models, and the suites are sorted by which one they test. Two of the models step through time and
share a groundwater solve; the third, the BVP, takes no step and solves the fully coupled model's cell equation once.
Run the tests for the model and the area you changed. Run everything before a push.

## The three models

- **Lakes in the solve.** `model: fully_coupled`. Every lake is followed inside the
  groundwater solve.
- **The FillSpillMerge coupling.** `model: sequentially_coupled`, with
  `surface_water.routing: continuous` or `impulse`. FillSpillMerge moves surface water between solves. It stays selectable, and its whole suite stays,
  so that we know it still works.
- **The BVP.** `model: bvp` (its own model since 2026-12-29; `run.type: bvp` of the fully coupled model before).
  Given known lake levels, the resting water table between them, solved once.

The two time-stepping models rest on the same groundwater solve, and all three on the same helpers, so the suites
that test only those belong to more than one model. Each suite has one of five values in the `model` column of
`tests/AREAS.tsv`, or two of them with a comma where it runs two models beside each other and holds one to the other:

| model | what its suites run | suites | one at a time |
|---|---|---|---|
| `fully_coupled` | assertions on runs with `model: fully_coupled` | 20 | 326 s |
| `sequentially_coupled` | at least one run with `routing: continuous` or `impulse`, stated or resolved | 38 | 464 s |
| `bvp` | assertions on runs with `model: bvp` | 3 | 66 s |
| `subsurface` | every model run states `routing: off`: groundwater only, stepped in time | 19 | 122 s |
| `tools` | no model run: the unit binary, the helpers, the lints, config parsing | 5 | 188 s |

Two suites are counted twice above, under `bvp` and under `fully_coupled`: `bvp_equals_equilibrium` and `bvp_start`
are `bvp,fully_coupled`, because each runs the BVP and the fully coupled model's time run and compares them.
`bvp_analytic` is `bvp` alone.

`tests/check.sh --model fully_coupled` runs `fully_coupled` + `subsurface` + `tools` (44 suites, 636 s one at a
time). `tests/check.sh --model sequentially_coupled` runs `sequentially_coupled` + `subsurface` + `tools` (62 suites,
774 s). `tests/check.sh --model bvp` runs `bvp` + `tools` (8 suites, 254 s): the `subsurface` suites are time runs, and
the BVP takes no step. `tests/check.sh all` runs every suite of every model (83, 1105 s), as it always has. (The counts
and times are what `tests/check.sh` lists on 2026-12-29, placeholders included. The first two values were `in-solve`
and `old-coupling`, and the selections `--model new` and `--model old`, until 2026-12-28; the old words are refused by
name.)

`tests/check.sh --model bvp required` runs the three BVP suites after the unit level (8 suites, 72 s). They are in the
required set by its own rule (`tests/required.sh`: a suite that compares two configurations): `bvp_analytic` holds the
BVP's three solvers to one closed form (`solver-invariance`), and the other two hold the BVP and the time run to each
other (`model-equivalence`). The same two therefore run under `--model fully_coupled required` as well. A change to
the cell equation, which the BVP shares with the fully coupled model, is checked with `--model fully_coupled`; a
change to the BVP's own solve, lakes or outputs with `--model bvp`.

The model is read from the `model:` and `routing:` lines a suite's runs state, not from what the suite is about. A suite
whose arms span two of `fully_coupled`, `sequentially_coupled` and `subsurface` is filed where its assertions bite:

- `lake_in_solve` is `fully_coupled`; its `continuous` runs are there to be compared against.
- `golden`, `budget_closure`, `estimator_order`, `fsm_exit_path`, `mpi_consistency` and `taper` are
  `sequentially_coupled`, and each also holds arms with `routing: off`. `--model fully_coupled` does not run those arms.
- `combination_sweep` and `mass_balance` state `routing: continuous` (impulse on the sweep's explicit
  cells); until 2026-12-24 they left it out and it resolved to `continuous`. They are `sequentially_coupled`.
- `direct_to_runoff`, `flicker_evap` and `runoff_collector` are `subsurface` because they run with
  `routing: off`, although the collectors and the taper they test do not exist in the fully coupled model.

A config of one time-stepping model runs under the other once `tests/to_model.py` has rewritten it: it sets the
`model:` line, drops the other model's settings, and states the values it is given. It reads which setting belongs to
which model from the model's own table (`model_keys()` in `src/parameters.cpp`). The BVP's configs are written as BVP
configs: its keys are a table of their own (`bvp_schema()`), which `tests/config_schema` holds to `config_bvp.yaml`
and whose refusals it checks key by key. `tests/lib.sh` holds the one list of what
a `fully_coupled` suite's FillSpillMerge arm states (`SEQUENTIALLY_COUPLED_FOR_LAKES`).

**The new-model suites.** `fully_coupled` holds these, and the lake cases of the unit binary:

- `lake_in_solve`: two basins that fill, merge and spill over a sill; the same lakes at every step size
  and on 1 and 2 ranks; the runoff split, the scaled residual.
- `lake_in_solve_evaporation`: lakes whose level evaporation sets, rising to merge and falling to split; each
  bowl on the exact event-by-event line worked out from the inputs, at rest where its budget says,
  the same at three step sizes, and every step's ledger closed; through a split as well (repaired 2026-12-24).
- `lake_in_solve_ranks`: a field of pits in chains on 1, 2, 3, 4 and 6 ranks, lake units given to ranks by
  cells and by catchment, the grid cut equally, by land and by work; guarded so that units and
  overflow links really cross the ranks; the same table and the same budget columns everywhere; and at
  every step the water received across the rank links is the water sent (LINKTRACE).
- `regions`: the small landscapes of `tests/landscapes` (single pits, merging and nested ones, chains, a coast, none,
  fields of hills, coarse Corsica and Minneopa), each cut among ranks as its `arms.tsv` says and judged against the
  uncut run: every lake, the water table, the run's own budget, and the water handed across rank links; each cut must
  be seen to cross what the table says. Rectangles, and regions of any shape from owner maps, among them hard ones made
  on purpose (`owner_maps.py`).
- `lake_in_solve_budget`: the budget at every step and every report, fixed and adaptive steps, with and
  without the runoff split, on 1 and 4 ranks; the water that leaves for the ocean over the surface
  against what the inputs say must leave; the input booked once (one fault carried: the split's books).
- `lake_in_solve_restart`: a run split in two at a snapshot continues the unbroken run, in its water (every
  band exactly, through a split, a spill and a merge, and with groundwater flowing) and in its books (where
  water is in transit at the split, the continued run's budget baseline is exactly the stored volume the
  first half ended with, and its residual continues the unbroken run's); under adaptive steps, from 1 rank
  to 4, and from the equal cut to the land cut. `restart_continues` holds the same for the FillSpillMerge
  coupling, with `remove_after_step`, and refuses a snapshot of an earlier version.
- `lake_in_solve_settings`: that every file must state its model, and what `model: fully_coupled` refuses by name (other solvers and integrators, other
  collectors, the surface-transition taper, infiltration_during_flow, remove_after_step, the scaled
  residual elsewhere, the retired dev keys), and that each setting of one model is refused by the other.
- `lake_in_solve_sills`: tests/fsm_cascade's chain of lakes and tests/fsm_fullness's nested basin fill to the
  sills the topography gives (97 and 95 m; 97 m), worked out by flooding from each pit, on 1 and 4 ranks.
- `lake_in_solve_adaptive`: the fully coupled model with its default adaptive steps: the same steps, the same error
  estimate at every full solve and the same split of its cells on 1, 2, 4 and 6 ranks, under the equal cut and
  with catchment owners; the step size carried across a report; few extra steps for more reports; and the
  placement of the water handed between coupling passes the same on 1 and 4 ranks where cells sit at the surface.
- `secant_not_in_solve`: the secant step between coupling passes is not taken under the fully coupled model and still is under
  the sequentially coupled one, and the placement each pass hands the next is the same on 1 and 4 ranks.
- `lake_in_solve_transient`: a transient run with fixed inputs is the equilibrium run; with the pit moving the
  network is rebuilt from another hierarchy, the budget closes and 4 ranks agree, at fixed and adaptive steps,
  and the adaptive step across each move is accepted (one fault carried: the adaptive arm's coupling passes
  differ between 1 and 4 ranks).
- `neighbor_crossing`: a step in which a cell goes from above or between its neighbors to below all of them is
  refused under adaptive steps and retried at a quarter of its length, the final table holds no such cell, and a
  fixed step that makes them reports as many as its raster holds; the same on 1 and 4 ranks (Corsica, one 4-yr step).
- `config_defaults`: `config_fully_coupled.yaml` and `config_sequentially_coupled.yaml` as shipped each resolve, key by key, to
  what a config of that model stating only the required keys resolves to, and each cell of its solver-dependent defaults table is what that solver
  resolves to (2026-12-24).
- `golden_in_solve`: the pinned fields of the default model. tests/golden's fixtures (a pit lake, two runoff
  basins, a moving pit, arid ground, many small basins) under `model: fully_coupled` with every method setting
  at its default but the per-solve gates; each final table against a committed reference at 1e-6 m, on 1 and
  4 ranks; and DEFAULTS, that its config is still what a config stating nothing resolves to.

- `bvp_equals_equilibrium`: the fully coupled model run to equilibrium against the BVP
  (`model: bvp`), with the same physics and the same lakes, held to each other with no stored reference: planes
  to a coast with seepage, evaporation and a runoff ratio, a step in ksat and fdepth, cells of unequal area, an outlet,
  4 ranks and the cell list; lakes below their sills, two lakes, a lake on unequal cells, a lake on a shelf at its own
  level, a spilling lake with one sill cell at its level, and a lake whose sill side is a row of cells at its level,
  which it feeds while their table stands below the ground: there the BVP is given the lake's give with its level.
  The gaps fall with the tolerances (`--ladder`). No case is carried as an expected failure (the two that were, the
  BVP holding that row at the lake's level, were retired on 2026-12-29: the suite's header says why).

**The new-model suite is not complete.** Still to come in `fully_coupled` form (the gaps listed on
2026-12-24): the order of the adaptive controller's estimate; evaporation along the path on land
below the surface (arid ground, every class of the depth ramp); the knife edge where open-water evaporation equals
precipitation; tests/multilake's four lakes, a lake against a land edge, tied outlets and mirror
symmetry; the plain moments and series windows at the level of the model, which needs a count in the
run report; a real basin on many ranks; the storage law of standing water in the test helper
(tests/wtm_volume.py); a pinned field with a lake that splits (no fixture of `golden_in_solve` has
one); and tests/ghost_cell's saturated strip, whose first adaptive step the default model cannot take
(`golden_in_solve`'s header). Four
faults these suites found were carried as expected failures (`xfail` in their output: a lake that
splits, the books of the runoff split, a moving pit under adaptive steps, the error estimate across
ranks), and each suite fails the day its fault is mended, so that the check is promoted; a fifth,
the budget open at one report, was recorded beside `REPORT_TOL` in `lake_in_solve_ranks`. The books
of the runoff split and the budget open at one report were repaired on 2026-12-24 and their checks
promoted (`lake_in_solve_budget` INPUT, OCEAN and SHARE; `lake_in_solve_ranks` REPORT_TOL and STORED).
Until all this is done, a change to shared code is not certified by `--model fully_coupled` alone.

## The commands

| command | what it runs |
|---|---|
| `tests/check.sh` | nothing: lists the areas and the models, with suite counts and times |
| `tests/check.sh unit` | the unit level: no model fixture, 173 s (171 s of it the unit binary's sweep of 1, 2, 3, 4, 6 and 8 MPI ranks) |
| `tests/check.sh <area>...` | the unit level, the suites filed under those areas, and the `golden` area (`golden`, `golden_in_solve`) |
| `tests/check.sh --model fully_coupled` | every suite for the fully coupled model |
| `tests/check.sh --model sequentially_coupled` | every suite for the sequentially coupled model |
| `tests/check.sh --model bvp` | every suite for the BVP: its three and the ones that run no model |
| `tests/check.sh --model fully_coupled <area>...` | those areas, only the suites for that model (likewise `sequentially_coupled` and `bvp`) |
| `tests/check.sh --changed` | areas chosen from the files changed against `HEAD` |
| `tests/check.sh required -j 8` | the cross-configuration suites (45 with the unit level and `golden`; with `--model bvp`, 8) |
| `tests/check.sh all -j 8` | every suite (62) |
| `tests/required.sh` | the cross-configuration suites, one at a time, with full MPI rank sweeps |
| `tests/run_all.sh` | its own list of 57 suites, one at a time, and regenerates `tests/COVERAGE.md`; it does not hold `coupling_tolerance`, `lake_in_solve`, `restart_continues`, `skim_return` or `skim_stage` |

`--list` shows what a request would run, with each suite's model and areas, and runs nothing.
`-j N` runs N suites at once (default 4). `--model` also takes one name from the table above. It
says by name which suites of the request it left out. The unit level always runs.

Times are the one-at-a-time sums of `tests/AREAS.tsv`, measured on a 16-core laptop, except the rows that the
table's header names as measured on Agate (the unit sweep among them, 171.1 s since 2026-12-30). With `-j 8`,
`all` took 117 s on 2026-12-18, when it held 56 suites.

## The areas

The areas are the second way to narrow a run: the parts of the model that change together.

| area | the part of the model | suites | one at a time |
|---|---|---|---|
| `unit` | array gather and scatter, storage math, cell geometry, the FillSpillMerge ledger, the TR-BDF2 step balance, the rollback snapshot, the per-report transient update, the lake network; the run-log and helper checks | 5 | 173 s |
| `solver` | the groundwater solve, its integrators and its stopping tests | 10 | 166 s |
| `timestep` | the adaptive controller, restarts, cross-rank step sequences | 11 | 87 s |
| `coupling` | the passes between the solve and FillSpillMerge; lakes in the solve | 14 | 188 s |
| `fsm` | FillSpillMerge and the depression hierarchy | 12 | 117 s |
| `collector` | how surface water is taken out of the solve | 6 | 43 s |
| `et` | evaporation and the runoff split | 8 | 79 s |
| `boundary` | ocean and land boundaries, ghost cells | 4 | 42 s |
| `inputs` | reading rasters, cell geometry, the run types | 3 | 6 s |
| `mpi` | agreement across rank counts | 10 | 85 s |
| `budget` | the water budget and the run log's accounting | 8 | 94 s |
| `config` | the config schema, the two reference files against the resolved defaults, and which combinations run | 8 | 175 s |
| `golden` | the pinned reference fields; joins every run beyond `unit` | 2 | 72 s |

A suite can sit in more than one area, and has exactly one model. The table is `tests/AREAS.tsv`,
with each suite's measured time and its number of model runs. `tests/check.sh` stops if a suite
directory is missing from it, or if a suite's row names no model.

The `golden` area holds two suites, one for each model, and both join every area run. `golden` is
`sequentially_coupled`: ten of its eleven cases run the FillSpillMerge coupling and one runs with
`routing: off`. The four cases that pin `routing: continuous` with the iterated ET model are named
`continuous_eti_*`; they were `default_*` until 2026-12-24, from the ten days when that was the
default. `golden_in_solve` (2026-12-24) is `fully_coupled`: five of the same fixtures under the default
model. `--model fully_coupled` keeps `golden_in_solve` and leaves `golden` out; `--model sequentially_coupled` the
reverse.

Three suites take a third of the one-at-a-time total: `combination_sweep` (114 s, 106 model
runs), `budget_step_ledger` (45 s, 63 runs) and `fsm_exit_path` (31 s, 12 runs, two of them at 8000
steps).

## Which one to use

| what you changed | while working | when the change is done |
|---|---|---|
| the lakes in the solve (the lake network, the lake path, evaporation along the path) | `tests/check.sh --model fully_coupled coupling` | `tests/check.sh --model fully_coupled` |
| the FillSpillMerge coupling, a collector, the sequentially coupled model's evaporation (`evaporation.method`) | `tests/check.sh --model sequentially_coupled <area>` | `tests/check.sh --model sequentially_coupled` |
| the BVP (its solve, its lakes, its outputs, its settings) | `tests/check.sh --model bvp required` | `tests/check.sh --model bvp` |
| the groundwater solve, the integrators, the step controller, the boundaries, input reading | `tests/check.sh <area>` | `tests/check.sh required -j 8` |
| a test helper or the unit binary | `tests/check.sh unit` | `tests/check.sh required -j 8` |

Before a push: `tests/check.sh all -j 8`. The models share the solve and the cell equation, so a change aimed at
one can move another.

`src/WTM.cpp` and `src/transient_groundwater.cpp` each hold several areas and all three models, so
`--changed` cannot narrow a change to them by file name; it falls back to `required` and says so.
Name the area and the model by hand in that case.

A narrowed run says that a change did not break what it was aimed at. It does not say that nothing
else moved; that is what `all` is for.

## The pinned fields: when to make them again, and how

`golden` and `golden_in_solve` compare each case's final water table with a committed reference, at
1e-6 m. A failure there means the answer moved. Find out why first; most of the time the change that
moved it is the thing to look at, not the reference.

Make the references again only when the change of answer is intended and understood, and Andy has
agreed to it: a reference is the assertion, so a new one changes what the suite asserts. A proposal to
regenerate carries the reason, the size of the move per case, and, for `golden_in_solve`, a fresh
`--spread` showing that the cases are still small across rank counts (a case that is not is a finding
about the model, and comes out of the pinned set rather than loosening the tolerance). Then, on Agate,
from a clean build of the commit the references are for:

    GOLDEN_REASON='<one line: what changed, and by how much>' tests/golden_in_solve/run.sh --generate <wtm.x>
    tests/golden_in_solve/run.sh <wtm.x> 1 4
    tests/golden_in_solve/run.sh --spread <wtm.x>      # the tolerance's measurement, 20 min on one node

and likewise `tests/golden/run.sh --generate`. Each reference records its commit, date, config hash,
reason and command; review the diff, and commit the references on their own.

`golden_in_solve` pins the model as a user gets it, so it is regenerated also when a default changes on
purpose: its DEFAULTS check fails first and names the keys, `config_fully_coupled.yaml` follows the new default, and
the references are made again with that as the reason.

### Remakes, recorded

- **2026-12-26, `golden_in_solve`, all cases (commit 1a8ff51e; the build of 5d10668b, laptop while Agate was
  unreachable).** Agreed by Andy in advance (2026-12-25: the integration's remake, done once). Reason: three
  intended changes of the default model, each understood: the `in_solve` pass rule (a step's first coupling pass is
  measured), the default coupling tolerance as `tolerance_share` 0.01 of the accuracy asked for, and the step's
  error estimate drawn in stored water (fewer, longer steps). Size of the move per case, largest over the grid:
  lakes 1.368e-04 m, transient 8.163e-05 m, arid 7.832e-05 m (the estimate; inside these cases' error_tol of
  1e-3 m), runoff 5.134e-07 m and runoff_hi 9.912e-09 m (the pass rule; under the 1e-6 bound, so those two did not
  fail and were remade with the rest). Two cases added: `split` (the first with a lake that splits) and
  `below_ground` (which the default model could not run before the estimate's change). Spread at the remade build,
  1, 2, 4 and 6 ranks, both cuts, both owner rules: 3.268e-09 m at most for the pinned runs (the suite's header). The
  references now pin each case's distance from truth (lakes 3.655e-04, runoff 4.083e-04, transient 3.600e-04, arid
  2.914e-04, runoff_hi 1.030e-03, split 3.678e-10, below_ground 3.445e-04 m). Details:
  `benchmark/minneopa/results.txt`, section 68.

## Adding a suite

Give it a row in `tests/AREAS.tsv`: its areas, its measured time, its number of model runs, and
its model. `tests/check.sh` refuses to run until the row is there and the model is one of the four.

## Related files

- `tests/ASSUMES_VOCABULARY.md`: what each suite assumes, and `tests/assumes.sh <tag>` to look it up.
- `tests/COUPLING_COVERAGE.md`: which suites can tell the coupling schemes apart.
- `tests/COVERAGE.md`: which combinations of settings the suites exercise (written by `run_all.sh`).

# Running the WTM tests

WTM is two models that share a groundwater solve, and the suites are sorted by which one they test.
Run the tests for the model and the area you changed. Run everything before a push.

## The two models

- **The new model: lakes in the solve.** `surface_water.routing: in_solve`, the default since
  2026-12-21. Every lake is followed inside the groundwater solve.
- **The old behavior: the FillSpillMerge coupling.** `surface_water.routing: continuous` or `impulse`.
  FillSpillMerge moves surface water between solves. It stays selectable, and its whole suite stays,
  so that we know it still works.

Both rest on the same groundwater solve and the same helpers, so the suites that test only those
belong to both models. Each suite has exactly one of four values in the `model` column of
`tests/AREAS.tsv`:

| model | what its suites run | suites | one at a time |
|---|---|---|---|
| `in-solve` | assertions on runs with `routing: in_solve` | 9 | 118 s |
| `old-coupling` | at least one run with `routing: continuous` or `impulse`, stated or resolved | 37 | 445 s |
| `subsurface` | every model run states `routing: off`: groundwater only | 19 | 121 s |
| `tools` | no model run: the unit binary, the helpers, the lints, config parsing | 5 | 21 s |

`tests/check.sh --model new` runs `in-solve` + `subsurface` + `tools` (33 suites, 260 s one at a
time). `tests/check.sh --model old` runs `old-coupling` + `subsurface` + `tools` (61 suites, 587 s).
`tests/check.sh all` runs every suite of both (70, 705 s), as it always has.

The model is read from the routing a suite's runs state, not from what the suite is about. A suite
whose arms span two models is filed where its assertions bite:

- `lake_in_solve` is `in-solve`; its `continuous` runs are there to be compared against.
- `golden`, `budget_closure`, `estimator_order`, `fsm_exit_path`, `mpi_consistency` and `taper` are
  `old-coupling`, and each also holds arms with `routing: off`. `--model new` does not run those arms.
- `combination_sweep` and `mass_balance` leave `routing` out of their configs; with the settings they
  state it resolves to `continuous`, so they are `old-coupling`.
- `direct_to_runoff`, `flicker_evap` and `runoff_collector` are `subsurface` because they run with
  `routing: off`, although the collectors and the taper they test cannot be combined with `in_solve`.

**The new-model suites.** `in-solve` holds these, and the lake cases of the unit binary:

- `lake_in_solve`: two basins that fill, merge and spill over a sill; the same lakes at every step size
  and on 1 and 2 ranks; the runoff split, the absent-routing default, the scaled residual.
- `lake_in_solve_evaporation`: lakes whose level evaporation sets, rising to merge and falling to split; each
  bowl on the exact event-by-event line worked out from the inputs, at rest where its budget says,
  the same at three step sizes, and every step's ledger closed; through a split as well (repaired 2026-12-24).
- `lake_in_solve_ranks`: a field of pits in chains on 1, 2, 3, 4 and 6 ranks, lake units given to ranks by
  cells and by catchment, the grid cut equally, by land and by work; guarded so that units and
  overflow links really cross the ranks; the same table and the same budget columns everywhere; and at
  every step the water received across the rank links is the water sent (LINKTRACE).
- `lake_in_solve_budget`: the budget at every step and every report, fixed and adaptive steps, with and
  without the runoff split, on 1 and 4 ranks; the water that leaves for the ocean over the surface
  against what the inputs say must leave; the input booked once (one fault carried: the split's books).
- `lake_in_solve_restart`: a run split in two at a snapshot continues the unbroken run, in its water (every
  band exactly, through a split, a spill and a merge, and with groundwater flowing) and in its books (where
  water is in transit at the split, the continued run's budget baseline is exactly the stored volume the
  first half ended with, and its residual continues the unbroken run's); under adaptive steps, from 1 rank
  to 4, and from the equal cut to the land cut. `restart_continues` holds the same for the FillSpillMerge
  coupling, with `remove_after_step`, and refuses a snapshot of an earlier version.
- `lake_in_solve_settings`: what `routing: in_solve` refuses by name (other solvers and integrators, other
  collectors, the surface-transition taper, the scaled residual elsewhere, the retired dev keys), where
  an absent routing falls back to the coupling and says why, and the keys it overrides changing nothing.
- `lake_in_solve_sills`: tests/fsm_cascade's chain of lakes and tests/fsm_fullness's nested basin fill to the
  sills the topography gives (97 and 95 m; 97 m), worked out by flooding from each pit, on 1 and 4 ranks.
- `lake_in_solve_adaptive`: the default pair, in_solve with adaptive steps: the same steps, the same error
  estimate at every full solve and the same split of its cells on 1, 2, 4 and 6 ranks, under the equal cut and
  with catchment owners; the step size carried across a report; few extra steps for more reports.
- `lake_in_solve_transient`: a transient run with fixed inputs is the equilibrium run; with the pit moving the
  network is rebuilt from another hierarchy, the budget closes and 4 ranks agree, at fixed and adaptive steps,
  and the adaptive step across each move is accepted (one fault carried: the adaptive arm's coupling passes
  differ between 1 and 4 ranks).

**The new-model suite is not complete.** Still to come in `in_solve` form (the gaps listed on
2026-12-24): the order of the adaptive controller's estimate; evaporation along the path on land
below the surface (arid ground, every class of the depth ramp); the warning for cells below every
neighbor, which needs a fixture that makes them; the knife edge where open-water evaporation equals
precipitation; tests/multilake's four lakes, a lake against a land edge, tied outlets and mirror
symmetry; the plain moments and series windows at the level of the model, which needs a count in the
run report; a real basin on many ranks; the storage law of standing water in the test helper
(tests/wtm_volume.py); and reference fields of its own (no `golden` case runs `in_solve` yet). Four
faults these suites found were carried as expected failures (`xfail` in their output: a lake that
splits, the books of the runoff split, a moving pit under adaptive steps, the error estimate across
ranks), and each suite fails the day its fault is mended, so that the check is promoted; a fifth,
the budget open at one report, was recorded beside `REPORT_TOL` in `lake_in_solve_ranks`. The books
of the runoff split and the budget open at one report were repaired on 2026-12-24 and their checks
promoted (`lake_in_solve_budget` INPUT, OCEAN and SHARE; `lake_in_solve_ranks` REPORT_TOL and STORED).
Until all this is done, a change to shared code is not certified by `--model new` alone.

## The commands

| command | what it runs |
|---|---|
| `tests/check.sh` | nothing: lists the areas and the models, with suite counts and times |
| `tests/check.sh unit` | the unit level: no model fixture, 6 s |
| `tests/check.sh <area>...` | the unit level, the suites filed under those areas, and `golden` |
| `tests/check.sh --model new` | every suite for the new model |
| `tests/check.sh --model old` | every suite for the old behavior |
| `tests/check.sh --model new <area>...` | those areas, only the suites for the new model (likewise `old`) |
| `tests/check.sh --changed` | areas chosen from the files changed against `HEAD` |
| `tests/check.sh required -j 8` | the cross-configuration suites (33 with the unit level and `golden`) |
| `tests/check.sh all -j 8` | every suite (62) |
| `tests/required.sh` | the cross-configuration suites, one at a time, with full MPI rank sweeps |
| `tests/run_all.sh` | its own list of 57 suites, one at a time, and regenerates `tests/COVERAGE.md`; it does not hold `coupling_tolerance`, `lake_in_solve`, `restart_continues`, `skim_return` or `skim_stage` |

`--list` shows what a request would run, with each suite's model and areas, and runs nothing.
`-j N` runs N suites at once (default 4). `--model` also takes one name from the table above. It
says by name which suites of the request it left out. The unit level always runs.

Times are the one-at-a-time sums of `tests/AREAS.tsv`, measured on a 16-core laptop. With `-j 8`,
`all` took 117 s on 2026-12-18, when it held 56 suites.

## The areas

The areas are the second way to narrow a run: the parts of the model that change together.

| area | the part of the model | suites | one at a time |
|---|---|---|---|
| `unit` | array gather and scatter, storage math, cell geometry, the FillSpillMerge ledger, the TR-BDF2 step balance, the rollback snapshot, the per-report transient update, the lake network; the run-log and helper checks | 5 | 6 s |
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
| `config` | the config schema and which combinations run | 6 | 165 s |
| `golden` | the pinned reference fields; joins every run beyond `unit` | 1 | 22 s |

A suite can sit in more than one area, and has exactly one model. The table is `tests/AREAS.tsv`,
with each suite's measured time and its number of model runs. `tests/check.sh` stops if a suite
directory is missing from it, or if a suite's row names no model.

`golden` is `old-coupling`: ten of its eleven cases run the FillSpillMerge coupling and one runs
with `routing: off`. It joins an area run as before, and `--model new` leaves it out. The four
cases that pin `routing: continuous` with the iterated ET model are named `continuous_eti_*`; they
were `default_*` until 2026-12-24, from the ten days when that was the default.

Three suites take a third of the one-at-a-time total: `combination_sweep` (114 s, 106 model
runs), `budget_step_ledger` (45 s, 63 runs) and `fsm_exit_path` (31 s, 12 runs, two of them at 8000
steps).

## Which one to use

| what you changed | while working | when the change is done |
|---|---|---|
| the lakes in the solve (the lake network, the lake path, evaporation along the path) | `tests/check.sh --model new coupling` | `tests/check.sh --model new` |
| the FillSpillMerge coupling, a collector, the tapers, `et_iterated` | `tests/check.sh --model old <area>` | `tests/check.sh --model old` |
| the groundwater solve, the integrators, the step controller, the boundaries, input reading | `tests/check.sh <area>` | `tests/check.sh required -j 8` |
| a test helper or the unit binary | `tests/check.sh unit` | `tests/check.sh required -j 8` |

Before a push: `tests/check.sh all -j 8`. Both models share the solve, so a change aimed at one can
move the other.

`src/WTM.cpp` and `src/transient_groundwater.cpp` each hold several areas and both models, so
`--changed` cannot narrow a change to them by file name; it falls back to `required` and says so.
Name the area and the model by hand in that case.

A narrowed run says that a change did not break what it was aimed at. It does not say that nothing
else moved; that is what `all` is for.

## Adding a suite

Give it a row in `tests/AREAS.tsv`: its areas, its measured time, its number of model runs, and
its model. `tests/check.sh` refuses to run until the row is there and the model is one of the four.

## Related files

- `tests/ASSUMES_VOCABULARY.md`: what each suite assumes, and `tests/assumes.sh <tag>` to look it up.
- `tests/COUPLING_COVERAGE.md`: which suites can tell the coupling schemes apart.
- `tests/COVERAGE.md`: which combinations of settings the suites exercise (written by `run_all.sh`).

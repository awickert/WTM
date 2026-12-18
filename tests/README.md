# Running the WTM tests

Run the tests for what you changed. Run everything before a push.

| command | what it runs | measured wall time |
|---|---|---|
| `tests/check.sh unit` | the unit level: no model fixture | 5 s |
| `tests/check.sh <area>` | the unit level, the suites filed under that area, and `golden` | 30 s to 2 min |
| `tests/check.sh --changed` | areas chosen from the files changed against `HEAD` | as above |
| `tests/check.sh required -j 8` | the cross-configuration suites (30) | 40 s |
| `tests/check.sh all -j 8` | every suite (56) | 117 s |
| `tests/required.sh` | the same 30 suites, one at a time, with full MPI rank sweeps | about 5 min |
| `tests/run_all.sh` | every suite, one at a time, and regenerates `tests/COVERAGE.md` | about 9 min |

Times were measured on 2026-12-18 on a 16-core laptop. `tests/check.sh` with no argument lists the
areas and what each costs; `--list` shows what a request would run without running it; `-j N` runs N
suites at once (default 4).

## The areas

| area | the part of the model | suites | one at a time |
|---|---|---|---|
| `unit` | array gather and scatter, storage math, cell geometry, the FillSpillMerge ledger, the TR-BDF2 step balance, the rollback snapshot, the per-report transient update; the run-log and helper checks | 5 | 6 s |
| `solver` | the groundwater solve, its integrators and its stopping tests | 10 | 166 s |
| `timestep` | the adaptive controller, restarts, cross-rank step sequences | 8 | 44 s |
| `coupling` | the passes between the solve and FillSpillMerge | 8 | 125 s |
| `fsm` | FillSpillMerge and the depression hierarchy | 7 | 62 s |
| `collector` | how surface water is taken out of the solve | 6 | 43 s |
| `et` | evaporation and the runoff split | 6 | 46 s |
| `boundary` | ocean and land boundaries, ghost cells | 4 | 42 s |
| `inputs` | reading rasters, cell geometry, the run types | 3 | 6 s |
| `mpi` | agreement across rank counts | 8 | 38 s |
| `budget` | the water budget and the run log's accounting | 8 | 94 s |
| `config` | the config schema and which combinations run | 4 | 137 s |
| `golden` | the pinned reference fields; joins every run beyond `unit` | 1 | 22 s |

A suite can sit in more than one area. The table is `tests/AREAS.tsv`, with each suite's measured
time and its number of model runs. `tests/check.sh` stops if a suite directory is missing from it.

Three suites take a third of the one-at-a-time total: `combination_sweep` (114 s, 106 model
runs), `budget_step_ledger` (45 s, 63 runs) and `fsm_exit_path` (31 s, 12 runs, two of them at 8000
steps). No other suite takes more than 24 s, and the median is 4 s.

## Which one to use

- While working on a change: `tests/check.sh <area>`, as often as you like.
- When a change is done: `tests/check.sh required -j 8`.
- Before a push: `tests/check.sh all -j 8`.

`src/WTM.cpp` and `src/transient_groundwater.cpp` each hold several areas, so `--changed` cannot
narrow a change to them by file name; it falls back to `required` and says so. Name the area by
hand in that case.

An area run says that a change did not break what it was aimed at. It does not say that nothing
else moved; that is what `all` is for.

## Related files

- `tests/ASSUMES_VOCABULARY.md`: what each suite assumes, and `tests/assumes.sh <tag>` to look it up.
- `tests/COUPLING_COVERAGE.md`: which suites can tell the coupling schemes apart.
- `tests/COVERAGE.md`: which combinations of settings the suites exercise (written by `run_all.sh`).

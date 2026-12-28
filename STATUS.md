# Status

23 December 2026. This note says where the work stands. It replaces the hand-off notes, roadmap, and porting plan of August to December, which are kept in [`docs/history/`](docs/history/) as they were.

## Branches (awickert/WTM)

| Branch | What it is |
|---|---|
| `master` | The development line. Merged from `bdf2-adaptive-dt`. |
| `bdf2-adaptive-dt` | The working main line. Finished work comes back here. |
| `lake-walk-margin-cells` | The extended FSM: less work per call. |
| `solve-evaluations` | The solver: fewer evaluations of the residual, and over fewer cells. |
| `lake-ranks-by-catchment` | Folded in. Lake units given to ranks by subcatchment (`dev.lake_owners`, a trial). |

The released model is v2.0.1, at KCallaghan/WTM. Nothing here has been sent there.

## What the model now does

1. Lakes are followed inside the groundwater solve, in one simultaneous solve (`model: fully_coupled`). FillSpillMerge between solves, as in v2.0.1, is `model: sequentially_coupled`. Every configuration file states which, on its first line, and each model has its own reference file (24 December; the two named by how each solves on 27 December).
2. On the Minneopa Creek watershed at 30 m, a saturated start and a start 2 m below ground settle on the same water table to 1.2e-09 m (`benchmark/minneopa/README.md`).
3. A run continues exactly from a water table that it saved.
4. `output.trace.timing` reports where the time goes: by step, by rank, by part of the extended FSM, and by lake unit.

## What is open

1. Results differ from v2.0.1, and the difference is not explained. On Minneopa the settled water tables differ by 0.17 m at the median cell, and v2.0.1 settles in half a simulated year where this model takes seven (`benchmark/minneopa/results.txt`, section 21).
2. On many ranks, a rank mostly waits for others inside the extended FSM. A whole Agate node gives 5.4 times on 64 ranks (section 20).
3. One run to equilibrium takes 7,750 evaluations of the residual, most of them at multi-year steps and after the state has all but settled (section 22).
4. The whole test suite has not been run since 20 December. The golden tests of the fully coupled model are `tests/golden_in_solve`.
5. The Minneopa surface is not corrected for culverts and bridges, and its ground properties are uniform.
6. Issues #15 and #16 are held.

## Where the records are

`CHANGELOG.md` holds every change. `benchmark/README.md` says what each benchmark folder measured.

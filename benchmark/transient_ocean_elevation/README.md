# Transient runs put the ocean cells back at their raster elevation

Found 2026-12-18 while asking why `tests/golden`'s `default_transient` leaves 17 % of its recharge
out of the budget. FIXED the same day in `0718464`, with Andy's go-ahead; the sections below are
the record of the finding as it stood before the fix.

## After the fix

- `UpdateTransientArrays` re-applies the ocean and undefined-cell reset each report.
- `tests/transient_fixed_inputs` (new, in the required set): a transient run with fixed inputs
  against the equilibrium run from the same starting table, max difference of the final table
  2.024e+01 m before and 0.000e+00 after; budget residual over recharge 1.738e-01 (fixed inputs)
  and 1.727e-01 (moving pit) before, -2.605e-05 and -4.751e-08 after. The equilibrium run itself
  gives -2.605e-05.
- Golden: `transient` moves 3.912e+00 m and `default_transient` 1.956e+01 m; regolded in `aa4bb36`.
  The other nine cases are identical in value.
- `tests/xrank_adaptive` runs this fixture and its bounds moved (`cbf8616`). Fixed dt agrees across
  ranks to 8.1e-11 m. Under adaptive dt the last step of a report was clamped to the time remaining
  and the next report restarted from 1.5 times that remainder, which amplified the cross-rank
  difference in step size at each report boundary (7e-10, 4.6e-08, 2.7e-06, 7.4e-04 relative over
  four reports).
- Required set after the ocean fix: 24 of 24 suites pass (271 s wall).

## The step size is carried across a report end (2026-12-18, `4ae2f0b`)

Andy ordered it. After an accepted step that was cut to the end of a report, the controller's size
from before the cut is restored unless the controller asked to shrink. Measured, before and after:

| quantity | before | after |
|---|---|---|
| `xrank_adaptive`, steps over four 8 yr reports | 30 | 18 |
| the same, final table, n=1 against n=6 | 4.408e-06 m | 1.776e-08 m |
| the same, step size, n=1 against n=6 (relative) | 2.537e-03 | 8.058e-07 |
| `report_boundary_dt`, steps: one 32 yr report | 13 | 13 |
| the same, four 8 yr reports | 26 | 18 |

`xrank_adaptive`'s bounds are back at 1e-07 m and 1e-04 (`a3a05b8`). Ten golden references moved,
by 4.5e-03 to 5.6e-01 m at the worst cell and under 1.1e-05 m at the median, and were regolded
(`33a2f15`); `default_arid` is identical.

## Two things the test timing pass found (2026-12-18)

**The exit-path error is gone.** `tests/fsm_exit_path` located a coarse-step error of about 1.3 m
between a depression and the nearest ocean. On the binary from before the routing fixes of
2026-12-15: max 1.3112e+00 m, 10 cells above 0.1 m. Now: max 3.5895e-02 m, none above 0.1 m, and no
side bias at 0.01 m (26 / 27 and 28 / 27 cells). The suite had been failing unseen; it now asserts
the absence (`0d5c0dd`).

**OPEN: a budget gap under `routing: impulse` with a runoff ratio.** On `tests/dt_invariance`'s
fixture (20 yr, legacy ET, one pass), `budget_residual` over recharge:

| run | 20 solves | 40 solves |
|---|---|---|
| impulse, `runoff_ratio` 0.3 | -8.115e-03 | -1.181e-02 |
| impulse, `runoff_ratio` 0 | -2.467e-03 (flat after the first report) | not run |
| continuous, `runoff_ratio` 0.3 | -1.371e-04 | -1.183e-04 |

The exact residual closes to 4e-09 in every run. The gap grows with the number of solves, so it is
not a truncation error. It is older than the step-size carry (the pre-carry binary gives -8.115e-03
on the fixed arm too). Not explained. `dt_invariance` carries its FATES CANCEL check on the
runoff block as a known failure with a guard (`1667dd3`). `impulse` is not the default routing.

## What happens

`InitialiseBoth` (`src/irf.cpp`) sets `arp.topo = 0` on every ocean cell. In a transient run,
`UpdateTransientArrays` then rewrites `arp.topo` on every report from `topo_start` and `topo_end`,
which still hold the raster values, and `scatter_static_fields` hands that to the solve. From the
first report on, the ocean cells sit at their raster elevation instead of sea level. The same
ordering is in v2.0.1.

The golden transient fixture has a 100 m plateau that runs through its ocean ring, so its ocean sits
at 100 m.

## Measurements (`results.txt`; config `default_transient.yaml`; each run about 1 s)

| run | budget residual after 8 yr (m^3) |
|---|---|
| golden case | 2.4001e+09 |
| the same with the topography held fixed (`time_end: ta`) | 2.4162e+09 |
| legacy ET model, one pass | 2.3964e+09 |
| input topography set to 0 on the ocean ring | -6.6025e+02 |
| equilibrium run type from the same starting table | -3.6213e+05 |

Recharge over the run is 1.3899e+10 m^3. With the ring at 0 in the inputs and the topography held
fixed, the transient run's step-by-step budget trace is identical to the equilibrium run's. With the
ring at 100 m, the first step sends 2.966e+09 m^3 to the ocean where the equilibrium run sends
3.925e+09, and 3.416e+08 goes unbooked.

Ruled out by measurement: the moving topography, FillSpillMerge (same first step with
`routing: off`), the pass count, adaptive stepping, and the ET model.

## Not yet known

- Which term of the solve reads the ocean cell's elevation. Not read.
- The size on a real domain. It depends on what the input rasters hold in ocean cells.
- `InitialiseBoth` also sets undefined cells to 0 and that is undone the same way. Not measured.

## Candidate fix

Re-apply the ocean (and undefined-cell) reset at the end of `UpdateTransientArrays`. It moves the
`transient` and `default_transient` golden references. A check for it: a transient run with fixed
inputs must match the equilibrium run from the same starting table.

Also seen: a transient run prints `initial_water_table = saturated (wtd = 0)` in its banner while it
loads the `wtd` raster.

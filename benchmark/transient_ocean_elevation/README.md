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
  ranks to 8.1e-11 m. Under adaptive dt the last step of a report is clamped to the time remaining
  and the next report restarts from 1.5 times that remainder, which amplifies the cross-rank
  difference in step size at each report boundary (7e-10, 4.6e-08, 2.7e-06, 7.4e-04 relative over
  four reports). OPEN, Andy's call: have the controller keep its unclamped proposal across a report
  boundary. That would remove the amplification and the regrowth steps, and would move every
  adaptive answer.
- Required set after all of it: 24 of 24 suites pass (271 s wall).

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

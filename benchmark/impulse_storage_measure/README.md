# `routing: impulse` makes water because the solve and FillSpillMerge count stored water differently

Found 2026-12-18. NOT FIXED; the choice is Andy's. `impulse` is the original coupling, kept for
comparison; the default `continuous` routing does not have this (see the last section).

## The two counts

| who | stored water per unit area at water-table depth `w` | since |
|---|---|---|
| FillSpillMerge | `w` above the surface, `porosity * w` below: a sharp corner at `w = 0` | the original model |
| the solve, and the run log's `stored_volume` | `0.5 * (w * (1 + porosity) + sqrt(w^2 + eps^2) * (1 - porosity))`, the same corner rounded over `eps = solver.smoothing.storativity_surface`, 0.01 m by default | `31e802c`, 2026-07-26 (BDF2-on-V) |

In v2.0.1 the solve used the sharp corner too (`updateEffectiveStorativity`: porosity below the
surface, 1 above, the secant across it), so the two agreed. The rounded count is larger than the
sharp one by `0.5 * (1 - porosity) * (sqrt(w^2 + eps^2) - |w|)`: 3.75 mm at `w = 0` for a porosity
of 0.25, and nothing far from the surface. FillSpillMerge's own code is unchanged since v2.0.1 in
how it counts water (the diff adds only a read-only fullness walk).

## What that does under `impulse`

Under `impulse`, FillSpillMerge writes the water table directly. It conserves the sharp count. The
solve then reads that table with the rounded count. Every cell FillSpillMerge leaves within a few
centimeters of the surface is worth up to 3.75 mm more to the solve than FillSpillMerge put there,
and the solve drains and evaporates that water as real. The difference does not cancel from step to
step, because the solve moves the cell away and FillSpillMerge brings it back.

## Measurements (`results.txt`, produced by `measure_gap.py`)

Fixture: `tests/dt_invariance`'s fixed arm (`tests/fsm_consistency/inputs`, 20 yr, 20 steps, legacy
ET, one pass), rerun with the table written before and after FillSpillMerge at every step.

**Prediction against the run log, step by step.** Predicted change of `budget_residual` in a step =
minus the area-weighted sum over land cells of (rounded minus sharp) after FillSpillMerge less the
same before it.

| `runoff_ratio` | predicted over 20 steps (m^3) | measured (m^3) | share of recharge |
|---|---|---|---|
| 0.3 | -3.0785e+08 | -3.0785e+08 | -8.115e-03 |
| 0 | -8.5721e+07 | -8.5721e+07 | -2.467e-03 |

The largest difference between prediction and run log in any of the 40 steps is 25 m^3, against
steps of 5e+06 to 6e+07 m^3. With a runoff ratio, 118 to 128 of the cells FillSpillMerge moves end
within 5 cm of the surface in each of steps 2 to 6 (20 by step 20); without one, 24 or fewer after
the first step. That is why the gap keeps growing with a runoff ratio.

**The smoothing width.** Same run, `runoff_ratio` 0.3:

| `storativity_surface` (m) | `budget_residual` / recharge |
|---|---|
| 0.01 (default) | -8.115e-03 |
| 0.001 | -5.791e-04 |
| 0.0001 | +4.142e-04 |
| 0 | +5.274e-04 |

With the width at 0 the two counts are the same function. The whole +5.274e-04 then arrives in the
first step, and steps 2 to 20 each add less than 4e-10 of recharge. The first-step amount is a
separate, one-time term and was not examined.

## Why `continuous` does not have it

Since `419c76e` (2026-12-15), FillSpillMerge's change is measured in its own sharp count and handed
to the solve as a source; the solve stores it in its rounded count. The water is the same in both.
Same fixture under `continuous`: -1.371e-04 of recharge at 20 solves, -1.183e-04 at 40.

## Options

1. Leave `impulse` as it is, as the comparison method, and say in the docs that it makes up to
   3.75 mm of water per near-surface cell per step under the default smoothing.
2. Make `impulse` write the table through the solve's count: for each cell, the new depth is the one
   whose rounded stored water equals the old rounded stored water plus FillSpillMerge's sharp change.
   Lake surfaces then sit within a few millimeters of flat, as they do under `continuous`. It moves
   the `fsm_impulse` golden reference and every suite arm that runs `impulse`.

# `routing: continuous` loses the water of every other step while a lake fills

Measured 2026-12-11 at HEAD `672fdc1`. This file began as a test of adaptive dt (kept below); the
finding that matters is larger and comes first.

## The finding

On the `tests/coupling_iteration` fixture in its filling regime (1 yr, fixed dt), the lake under
`routing: continuous` receives a step's worth of water only every SECOND step. Under
`routing: impulse` it receives it every step. `k` is `surface_water.coupling.iterations`.

```
fixture fill, fixed dt, 1 yr; last run-log row (m^3) and the final raster. max wtd = deepest water (m)
arm                    total_recharge_ total_loss_to_o total_ocean_out total_evap_remo total_surface_r   stored_volume exact_budget_re  max wtd
impulse 32/yr k1          1.295695e+11    5.333084e+10    5.884968e+07    1.621116e+10    1.132995e+11    6.010522e+10   -4.346848e-03   4.0000
impulse 8/yr k1           1.295695e+11    5.356292e+10    5.884968e+07    1.597908e+10    1.135316e+11    6.010522e+10    2.391815e-03   4.0000
continuous 32/yr k1       1.295695e+11    1.003963e+10    5.884968e+07    1.613869e+10    5.670944e+10    4.675948e+10   -4.668919e+02   3.1098
continuous 32/yr k4       1.295695e+11    6.274768e+08    5.884968e+07    1.613869e+10    4.729389e+10    4.675885e+10   -2.424317e+01   3.1098
continuous 1024/yr k1     1.295695e+11    1.003963e+10    5.884968e+07    1.618928e+10    5.666139e+10    4.675693e+10    1.038259e+02   3.1096
```

Unaccounted = total_recharge_added - total_loss_to_ocean - total_ocean_outflow - total_evap_removed
- stored_volume, computed from the rows above:

```
impulse 32/yr k1        -1.3657e+08 m^3   -0.11 % of recharge
continuous 32/yr k1      5.6573e+10 m^3   43.66 % of recharge
continuous 32/yr k4      6.5986e+10 m^3   50.93 % of recharge
continuous 1024/yr k1    5.6525e+10 m^3   43.63 % of recharge
```

`impulse` accounts for the water to 0.1 % and its lake reaches the 4 m sill and spills. `continuous`
leaves 44 % of the recharge unaccounted at one pass (at 32 and at 1024 steps per year) and 51 % at
four passes (32 steps per year), and its lake stands at 3.11 m. At one pass the missing volume is close to
`total_surface_removed` (5.67e+10): water the solve skimmed and that never came back.
`exact_budget_residual` does not see it, because that identity counts the skim as an outflow.

Per step, fixed dt, four passes, `continuous` (`steptrace.py`):

```
fill_fx4_bt: step, dt (s), lake_volume (m^3, FSMTRACE, last pass), gain (m^3), gain/dt (m^3/s), d_surf = skim booked this step (m^3), d_stor_state (m^3)
   1   9.8550e+05   2.996926e+09   2.9969e+09    3041.0   3.6244e+09   0.0000e+00
   2   9.8550e+05   2.964740e+09  -3.2187e+07     -32.7   1.0569e+03   2.9099e+09
   3   9.8550e+05   5.898173e+09   2.9334e+09    2976.6   2.9334e+09   1.0564e+03
   4   9.8550e+05   5.887774e+09  -1.0399e+07     -10.6   3.2103e+00   2.9223e+09
   5   9.8550e+05   8.800923e+09   2.9131e+09    2956.0   2.9131e+09   2.4076e+00
   6   9.8550e+05   8.799360e+09  -1.5625e+06      -1.6   3.2165e+00   2.9113e+09
   7   9.8550e+05   1.170909e+10   2.9097e+09    2952.5   2.9097e+09   2.4118e+00
   8   9.8550e+05   1.170907e+10  -2.5257e+04      -0.0   3.3474e+00   2.9096e+09
```

Per step, fixed dt, `impulse`:

```
fill_imp_m1: step, dt (s), lake_volume (m^3, FSMTRACE, last pass), gain (m^3), gain/dt (m^3/s), d_surf = skim booked this step (m^3), d_stor_state (m^3)
   1   9.8550e+05   2.996926e+09   2.9969e+09    3041.0   3.6244e+09   0.0000e+00
   2   9.8550e+05   5.932026e+09   2.9351e+09    2978.3   3.5626e+09   0.0000e+00
   3   9.8550e+05   8.845761e+09   2.9137e+09    2956.6   3.5412e+09   0.0000e+00
   4   9.8550e+05   1.175583e+10   2.9101e+09    2952.9   3.5375e+09   0.0000e+00
   5   9.8550e+05   1.466536e+10   2.9095e+09    2952.3   3.5370e+09   0.0000e+00
   6   9.8550e+05   1.757481e+10   2.9095e+09    2952.3   3.5369e+09   0.0000e+00
   7   9.8550e+05   2.048425e+10   2.9094e+09    2952.2   3.5369e+09   0.0000e+00
   8   9.8550e+05   2.339369e+10   2.9094e+09    2952.2   3.5369e+09   0.0000e+00
```

The binary from before the three #139 fixes gives the same stored volume (4.675948e+10 at one pass,
4.675885e+10 at four), so this predates them. How far back it goes was not checked.

## Mechanism (read from the traces; NOT yet confirmed by changing the code)

A step alternates between two kinds.

1. A SKIM step. The lake's ceiling in the solve (`lake_stage`) sits at the current lake level, so
   the step's water is skimmed. FillSpillMerge places it in the lake in its own view and raises the
   ceiling. With one pass the step ends there. With four passes each later pass puts the ceiling back
   (`lake_stage` is in the per-pass rollback list), so the water is skimmed again every pass and the
   step never stores it.
2. A DELIVERY step. The ceiling is now one dose higher, so the lake accepts one dose. With one pass
   that dose is the previous step's, handed over, while this step's own rain is canceled by the
   handed-over skim debit. With four passes it is this step's own dose and the previous one is gone.
   Either way two steps of rain store one dose.

At fixed dt the pattern is regular, so every fixed-dt run agrees with every other to millimeters,
which is why the fixed-dt "reference" below looked converged. Under adaptive dt the doses have
unequal sizes, which is the scatter the first test measured.

## Original test: adaptive dt and the handoff scaling

## What was asked

One coupling pass with adaptive dt still aborts on `tests/coupling_iteration` arm `k1`. The proposed
fix multiplied the correction handed from one step to the next (`- skim + FillSpillMerge`) by
new dt / old dt (`handoff_scaling.patch`, not committed). It had matched the two-pass answer exactly
on that arm. That arm sits at the lake's sill, where the lake refills to the sill whatever happens on
the way, so the match did not test the change.

## What was measured

The `tests/coupling_iteration` fixture in its FILLING regime (1 yr, lake rising), where the answer
depends on the path. Two fixtures: `fill` is the suite's own inputs; `slug` adds 2 m of standing
water on 60 rim cells at the start, a one-time transfer. The reference is fixed dt at 1/1024 yr.
The error is the final water table against that reference, over the 484 land cells.

Fixed dt is accurate even at 8 steps per year:

```
fixed-dt arms, unscaled build (HEAD 672fdc1); |final water table - <fixture>_ref_s| over 484 land cells (m)
fixture  passes steps/yr     median        max
fill          1        8  0.000e+00  3.855e-03
fill          1       16  0.000e+00  8.291e-04
fill          1       32  0.000e+00  1.702e-04
fill          4        8  1.324e-11  3.847e-03
fill          4       16  2.252e-12  8.096e-04
fill          4       32  3.411e-13  1.282e-04
slug          1        8  0.000e+00  8.004e-03
slug          1       16  0.000e+00  5.115e-03
slug          1       32  0.000e+00  2.916e-03
slug          4        8  1.414e-11  1.879e-02
slug          4       16  2.245e-12  2.010e-02
slug          4       32  3.979e-13  2.084e-02
```

Adaptive dt is not, in any variant, including the committed default of four passes (`a4_u`):

```
INPUTS: out/<stem>_*_1yr.tif = final water table depth (m, + above surface) at 1 yr; out/<stem>.txt = run log, last row
REFERENCE: <fixture>_ref_s = fixed dt 1/1024 yr (30796.875 s), one coupling pass. ref4 = same dt, four passes.
ARMS: f1 = fixed 1/32 yr one pass; a1 = adaptive one pass; a4 = adaptive four passes. _s = scaled build, _u = unscaled build (HEAD 672fdc1)
COLUMNS: median, max = |final water table - reference| over land cells (m); n>1mm = land cells differing by more than 1e-3 m;
         steps/rej = adaptive steps taken / rejected, summed over the 8 reports; ocean = total_loss_to_ocean (m^3); stored = stored_volume (m^3);
         resid = |exact_budget_residual| / total_recharge_added, last row

fixture fill: land cells kept by mask = 484 of 576; reference min/max wtd = -0.0000 / 3.1096 m
arm              median        max  n>1mm  steps  rej          ocean         stored      resid
ref_s         0.000e+00  0.000e+00      0      0    0   1.003963e+10   4.675693e+10  8.013e-10
ref4_s        2.842e-14  2.297e-03    168      0    0   1.960865e+07   4.672249e+10  2.000e-09
f1_s          0.000e+00  1.702e-04      0      0    0   1.003963e+10   4.675948e+10  3.603e-09
f1_u          0.000e+00  1.702e-04      0      0    0   1.003963e+10   4.675948e+10  3.603e-09
a1_s          1.421e-14  5.346e-01    168     19    0   8.301199e+09   3.874222e+10  9.795e-10
a1_u          1.421e-14  9.392e-03    168     41    0   1.028359e+10   4.661612e+10  3.523e-09
a4_s          1.990e-13  5.348e-01    168     19    0   6.274768e+08   3.873887e+10  1.197e-09
a4_u          1.705e-13  5.348e-01    168     19    0   9.412151e+08   3.873854e+10  4.903e-10

fixture slug: land cells kept by mask = 484 of 576; reference min/max wtd = 0.0000 / 3.8511 m
arm              median        max  n>1mm  steps  rej          ocean         stored      resid
ref_s         0.000e+00  0.000e+00      0      0    0   1.003963e+10   5.787331e+10  7.439e-10
ref4_s        0.000e+00  2.170e-02    168      0    0   1.960893e+07   5.754802e+10  3.249e-10
f1_s          0.000e+00  2.916e-03    168      0    0   1.003964e+10   5.782960e+10  6.091e-09
f1_u          0.000e+00  2.916e-03    168      0    0   1.003964e+10   5.782960e+10  6.091e-09
a1_s          1.421e-14  5.234e-01    168     21    0   8.860393e+09   5.002684e+10  1.275e-09
a1_u          3.582e-01  3.597e-01    484     35    0   1.041493e+10   5.468735e+10  6.523e-10
a4_s          1.279e-13  6.963e-01    168     19    0   6.274858e+08   4.743408e+10  8.758e-11
a4_u          2.181e-12  2.389e-01    168     27    0   9.412221e+08   5.429211e+10  7.497e-10
```

Tightening the error tolerance does not bring the adaptive arms to the reference:

```
REFERENCE: <fixture>_ref_s, fixed dt 1/1024 yr, one coupling pass (its four-pass twin differs from it by 2.297e-03 m on fill, 2.170e-02 m on slug: compare.out)
ARMS: a1 = adaptive, one pass; a4 = adaptive, four passes; s = scaled build, u = unscaled build (HEAD 672fdc1); tol = solver.time_step.error_tol
COLUMNS: median, max = |final water table - reference| over the 484 land cells (m); steps/rej summed over the 8 reports; wall in s

fixture fill
arm       tol     median        max  steps  rej   wall
a1_u      0.5  1.421e-14  9.392e-03     41    0   0.75
a1_u      0.1  9.886e-03  7.570e-02     36    0   0.72
a1_u     0.02  0.000e+00  9.865e-02     69    1   0.94
a1_u    0.004  0.000e+00  6.060e-02    123    3   0.75
a1_s      0.5  1.421e-14  5.346e-01     19    0   0.78
a1_s      0.1  1.421e-14  5.346e-01     19    0   0.69
a1_s     0.02  0.000e+00  3.066e-01     30    0   0.78
a1_s    0.004  0.000e+00  3.537e-01     32    0   0.70
a4_u      0.5  1.705e-13  5.348e-01     19    0   0.82
a4_u      0.1  1.705e-13  5.348e-01     19    0   0.80
a4_u     0.02  1.421e-13  3.527e-02     37    0   0.86
a4_u    0.004  7.105e-14  1.080e-01     49    0   0.76
a4_s      0.5  1.990e-13  5.348e-01     19    0   0.90
a4_s      0.1  1.990e-13  5.348e-01     19    0   0.72
a4_s     0.02  1.563e-13  3.739e-02     37    0   0.79
a4_s    0.004  4.263e-14  1.102e-01     49    0   0.78

fixture slug
arm       tol     median        max  steps  rej   wall
a1_u      0.5  3.582e-01  3.597e-01     35    0   0.83
a1_u      0.1  1.121e-01  1.170e-01     35    1   0.74
a1_u     0.02  0.000e+00  2.650e-02     60    1   0.76
a1_u    0.004  6.460e-02  6.477e-02     61    2   0.71
a1_s      0.5  1.421e-14  5.234e-01     21    0   0.87
a1_s      0.1  0.000e+00  6.867e-01     31    0   0.71
a1_s     0.02  1.421e-14  4.534e-01     35    3   0.87
a1_s    0.004  0.000e+00  6.252e-01     70    3   0.87
a4_u      0.5  2.181e-12  2.389e-01     27    0   0.81
a4_u      0.1  2.181e-12  2.389e-01     27    0   0.74
a4_u     0.02  1.705e-13  5.620e-02     37    0   0.90
a4_u    0.004  5.684e-14  1.290e-01     49    0   0.79
a4_s      0.5  1.279e-13  6.963e-01     19    0   0.94
a4_s      0.1  1.279e-13  6.963e-01     19    0   0.73
a4_s     0.02  1.421e-14  3.244e-01     45    2   0.92
a4_s    0.004  1.421e-14  2.915e-01     95    3   0.85
```

With step growth turned off the adaptive arms reproduce fixed dt, so the adaptive machinery itself is
not at fault. The error appears only when the step size changes from one step to the next:

```
fixture fill, unscaled build, adaptive with grow: 1.0 (the step cannot grow); max |final table - fill_ref_s| over land (m), steps, rejects
passes 1: max 1.702e-04  steps 32  rejects 0
passes 4: max 1.282e-04  steps 32  rejects 0
```

## What followed from the first test (superseded by the finding above)

1. The scaling is NOT a fix. It makes one pass worse on both fixtures (`a1_s` against `a1_u`) and four
   passes worse on `slug`. It stays uncommitted.
2. Something carried from one step to the next is sized for the old step. This is true at HEAD with
   the default four passes: the lake is 0.53 m low after one year at the default tolerance, where
   fixed dt with fewer steps is within 4 mm. The mechanism is NOT yet identified. The handed-over
   correction is the first suspect, but neither delivering it whole nor scaling all of it is right.
3. The adaptive controller cannot see this error. The lake cells are coupling cells, which may only
   withhold growth, and their estimate here (0.04 to 0.08) is far below the tolerance.

## Reproduce

`setup.py` builds the fixtures and configs beside itself; `run.sh` and `tolsweep.sh` run the arms
(they expect `wtm_scaled.x` and `wtm_unscaled.x` beside them: HEAD with and without
`handoff_scaling.patch`); `compare.py` and `tolcompare.py` print the tables above. The fixed-dt and
no-growth tables came from one-off loops over `<fixture>_f1.yaml` (dt x 4, x 2, x 1) and
`fill_a1.yaml` / `fill_a4.yaml` with `grow: 1.0`. Each run takes about 1 s; the reference arms
1.3 to 2.7 s.

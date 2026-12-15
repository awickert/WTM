# `routing: continuous` lost half a filling lake's water; five defects found and fixed

The state as of 2026-12-15 comes first. Below it, in reverse order of time, are the trial that
confirmed the cause (2026-12-12), the finding (2026-12-11, HEAD `672fdc1`), and the adaptive-dt test
this file began as. Those older sections are kept as written.

## Implemented (2026-12-15)

Five changes are in `src/`, one commit each, each with a check in the new suite `tests/lake_fill`
that was shown to fail on the commit before it. The suite reads everything while the lake is still
rising.

| commit | change | check in `tests/lake_fill` | before | after |
|---|---|---|---|---|
| `419c76e` | FillSpillMerge's change is measured in its own volume, not the solver's stored volume | LEDGER: max \|open\| / runoff in, per FillSpillMerge call | 1.5e-02 | 4.2e-13 |
| `17ef07e` | the handoff to the next step is FillSpillMerge's placement alone | STORES: budget residual / recharge, one pass | 4.5e-01 | 8.9e-08 |
| `3c71a0d` | `total_loss_to_ocean` keeps every pass's spill | CLOSES: the same, four passes | 1.4e-01 | 1.1e-07 |
| `993e30a` | the lake ceiling is kept between passes | HOLDS: accepted pass's skim / recharge, four passes | 0.762 | 0.117 |
| `4968bf2` | the `runoff_ratio` share is routed once per step, not once per pass | ROUTES ONCE: budget residual / recharge, four passes, `runoff_ratio: 0.3` | -7.9e-01 | 2.2e-10 |

The fifth was not among the four below. It was found by asking of every member of the per-pass
rollback whether the incremental passes still want it rolled back (the table further down). It
predates this work: the unchanged model gives lake depths of 2.08, 2.50, 3.33 and 4.00 m at one,
two, four and eight passes with `runoff_ratio: 0.3`.

The depth measure in `419c76e` is FillSpillMerge's own (standing water at slope 1, pore space at
slope porosity), not the trial's "depth above the surface, stored volume below". With it, the sum
of the delta equals runoff in less ocean spill to round-off for every call.

**A correction to the section below.** Its "unaccounted" column added an initial stored volume I
had measured from a separate unforced run, and that figure was off by 1.36e+05 m^3. The run log's
own `budget_residual` column already is the external budget, with the right initial volume. The
figures here use it. The "-0.0001 %" below is that offset; the true residual with the changes is of
order 1e-09 to 1e-07 of the recharge.

### The filling lake before and after

Half a year, shipped ET model (`et_iterated: true`), `runoff_ratio: 0`. Columns: budget residual as
a share of recharge (run log `budget_residual / total_recharge_added`), and the deepest lake water
(m, from `FSMTRACE`). Full tables, both ET models, 128 and 1024 steps per year, and
`runoff_ratio: 0.3`: `impl/matrix_*.txt`. Script: `impl/meas.sh`. Each run takes about 1 s.

| fixture, routing, passes, steps per year | residual before | depth before | residual after | depth after |
|---|---|---|---|---|
| fill, `impulse`, 1, 32 | 8.664e-04 | 3.1926 | 8.664e-04 | 3.1926 |
| fill, `continuous`, 1, 32 | 4.521e-01 | 1.6010 | 8.902e-08 | 3.2057 |
| fill, `continuous`, 2, 32 | 5.228e-01 | 1.6009 | -4.917e-09 | 3.2057 |
| fill, `continuous`, 4, 32 | 5.228e-01 | 1.6009 | 2.993e-10 | 3.2057 |
| fill, `continuous`, 8, 32 | 5.228e-01 | 1.6009 | 2.993e-10 | 3.2057 |
| fill, `continuous`, 1, 1024 | 4.500e-01 | 1.5919 | 3.659e-09 | 3.1876 |
| slug, `impulse`, 1, 32 | 5.532e-04 | 3.9136 | 5.532e-04 | 3.9136 |
| slug, `continuous`, 1, 32 | 4.455e-01 | 2.2982 | -2.942e-04 | 3.8757 |
| slug, `continuous`, 4, 32 | 5.211e-01 | 2.3209 | -5.048e-08 | 3.9220 |
| slug, `continuous`, 1, 1024 | 4.453e-01 | 2.2972 | 4.428e-10 | 3.9104 |

### The check the changes were not fitted to: adaptive dt

Half a year, against `routing: impulse` at 1/1024 yr on the same fixture and ET model. Largest
|water table - reference| over the 484 land cells (m). `impl/adaptive_before.txt`,
`impl/adaptive_after.txt`, script `impl/adapt.sh`; 20 runs, 21 s.

| arm | shipped ET, before | shipped ET, after | taper 2, before | taper 2, after |
|---|---|---|---|---|
| fill, fixed 32 per year, 1 pass | 1.583e+00 | 2.220e-02 | 1.552e+00 | 9.174e-03 |
| fill, fixed 32 per year, 4 passes | 1.583e+00 | 2.220e-02 | 1.552e+00 | 8.914e-03 |
| fill, adaptive, 1 pass | 1.579e+00 | 2.689e-02 | 1.534e+00 | 1.081e-02 |
| fill, adaptive, 4 passes | 1.670e+00 | 2.689e-02 | 1.635e+00 | 1.062e-02 |
| slug, fixed 32 per year, 1 pass | 1.610e+00 | 3.211e-02 | 1.543e+00 | 1.599e-03 |
| slug, fixed 32 per year, 4 passes | 1.587e+00 | 1.416e-02 | 1.552e+00 | 6.934e-03 |
| slug, adaptive, 1 pass | 1.566e+00 | 2.739e-02 | 1.511e+00 | 5.196e-03 |
| slug, adaptive, 4 passes | 1.794e+00 | 1.715e-02 | 1.758e+00 | 7.877e-03 |

The adaptive runs take 9 or 14 steps and reject none.

### The one-pass residual on the standing-water fixture is a reporting offset

`slug`, one pass: -2.942e-04 of recharge at 32 steps per year, -2.352e-04 at 128, 4.4e-10 at 1024;
absent at two or more passes. It appears in the second step and does not grow. It is the run log's
`stored_volume`, which applies the solver's smoothed volume to the reported (post-FillSpillMerge)
table. A cell FillSpillMerge has just emptied to the surface is reported at a water table of 0, and
the smoothed volume there is 3.75 mm, while the solve, once it applies the handoff, holds less.
Predicted from the two volume measures, the 60 rim cells and their areas: -1.9061e+07 m^3 at 32
steps per year and -1.5235e+07 at 128; measured -1.901e+07 and -1.521e+07. `routing: impulse`
carries the same kind of offset permanently (5.6e+07 m^3 here: 168 flooded cells). No water is
gained or lost in the model state. Not changed.

### Audit of the per-pass rollback

The question for each member: under incremental passes, is it redone in full by every pass (then
rolling it back is right) or does it accumulate over the passes (then it must be kept)?

| member | written by | verdict |
|---|---|---|
| `total_loss_to_ocean` | FillSpillMerge's spill, each pass | accumulates; now kept (`3c71a0d`) |
| `total_runoff_to_surface`, `runoff_booked_upto_s` | the routed share handed to FillSpillMerge | the share was re-routed every pass; now once per step, column kept (`4968bf2`) |
| `lake_stage` | FillSpillMerge's lake surface, each pass | the re-solve needs this step's; now kept (`993e30a`) |
| `total_surface_removed`, `total_evap_removed`, `total_solver_recharge`, `total_storage_change`, `total_ocean_outflow_gw`, `total_loss_to_ocean_gw`, `total_boundary_inflow_gw` | the solve | redone by each pass's solve from the rolled-back state; the accepted pass's value is the step's. Rollback right |
| `total_recharge_direct`, `total_infiltration_excess_debited` | the build, once per step; re-booked cumulatively under `et_iterated` | rollback to the build's value is right (designed in `6bd96db`) |
| `coupling_handoff`, `fsm_delta_vec`, `saturation_excess_dist_vec`, `exfiltration_vec` | assigned each pass | rollback harmless; overwritten |
| `starting_wtd*`, `x`, `wtd_global`, `T_local`, `picard_r`, `tr_*`, `vol_prev_x`, `rech_vec` | the solve's state and work arrays | redone; rollback right |
| rank-0 `wtd`, `wtd_mid`, `runoff`, `rech`, `infiltration_excess_nominal` | rederived each pass | rollback right |

Read from the code, member by member; the three kept members are the ones a measurement backs.

### Suites that moved

- `coupling_iteration`: the one-pass adaptive arm (#139) runs. SOURCE and LAG re-pointed, RESIDUAL
  FALLS retired (`f59bd85`).
- `et_eff`: the adaptive arm needs `error_tol: 0.001` to reject (`b6210ab`); IE_GAP is one-sided
  (`4968bf2`).
- `xrank_adaptive`: bound 1e-09 -> 1e-07 m, difference classified first (`d5f90b2`).
- `budget_closure`: passes unchanged.
- `golden`: 9 of 11 cases moved (`below_ground` and `fsm_impulse` hold). Regolded with Andy's
  approval on 2026-12-15 (`253272e`); the required set then passes 23 of 23 suites (312 s wall).
  Per-case movement: `impl/golden_moves.txt`.

## Cause confirmed, and a candidate fix measured (2026-12-12)

Confirmed by changing the code in a scratch build (`probe/trial.patch` on HEAD `467ccd9`; nothing in
`src/` is changed). Four separate things are wrong. Each was switched on its own and together.
Scripts and full tables: `probe/`.

1. THE LOSS. The correction handed from one step to the next is `FSM - skim`. The skim was already
   taken out of the water table by the solve that produced it, so debiting it again from the next
   step's recharge removes it twice. Handing over the FSM leg alone (`fonly`) stores every step's
   water, at one pass and at four.
2. PASSES AFTER THE FIRST DO NO WORK ON A RISING LAKE. The lake's ceiling in the solve
   (`lake_stage`) is put back to the previous step's level at the top of every pass, so the lake
   cannot accept what FillSpillMerge just gave it and the same water is skimmed again each pass.
   Keeping the ceiling across passes (`keep`) lets pass 2 store it: 85 passes instead of 112 over 32
   steps. On its own it does not cure the loss.
3. THE OCEAN COLUMN FREEZES AT MORE THAN ONE PASS. `total_loss_to_ocean` is rolled back with the
   other accumulators at the top of each pass, so only the last pass's spill is booked, and a
   converged last pass spills nothing. The water does leave (through the recharge grid); the column
   does not record it. Keeping each pass's spill booked (`ocean`) closes the budget.
4. FILLSPILLMERGE AND THE SOLVER MEASURE WATER NEAR THE SURFACE DIFFERENTLY. FillSpillMerge treats
   water above the surface as depth. The FSM delta is taken as a difference of `storedVolume`, which
   is smoothed near the surface (`storativity_surface`), so about 3.7 mm of water per cell goes
   missing or appears each time FillSpillMerge fills or empties a cell from the surface. One call,
   slug fixture (`probe/fsm_ledger_slug_fonly_n32.txt`): change in depth x area over land
   2.468608e+09 m^3 = runoff in - spill exactly, against 2.487718e+09 by `storedVolume`. `impulse`
   has the same mismatch once per newly flooded cell (5.6e+07 m^3 on this fixture, 0.09 % of the
   half-year recharge). Taking the delta as depth above the surface and `storedVolume` below it
   (`fd`) closes the budget to 0.0002 %.

Fixture fill, fixed dt 32 steps per year, 1 yr (`probe/probe_summary_result.txt`; unacc now includes
the initial stored volume, 1.926100e+08 m^3):

```
arm            steps passes      recharge     ocean_fsm          evap        stored        unacc        %  maxwtd
imp_k1            32     32  1.295695e+11  5.333084e+10  1.621116e+10  6.010522e+10   5.6015e+07   0.0432  4.0000
con_k1_base       32     32  1.295695e+11  1.003963e+10  1.613869e+10  4.675948e+10   5.6765e+10  43.8108  3.1098
con_k1_fonly      32     32  1.295695e+11  5.336513e+10  1.617688e+10  6.010522e+10   5.6014e+07   0.0432  4.0000
con_k4_base       32    112  1.295695e+11  6.274768e+08  1.613869e+10  4.675885e+10   6.6178e+10  51.0755  3.1098
con_k4_keep       32     86  1.295695e+11  6.274768e+08  1.616999e+10  6.010522e+10   5.2801e+10  40.7508  4.0000
con_k4_fonly      32    101  1.295695e+11  1.254954e+09  1.617759e+10  6.010522e+10   5.2165e+10  40.2606  4.0000
con_k4_all        32     85  1.295695e+11  5.336110e+10  1.618090e+10  6.010522e+10   5.6015e+07   0.0432  4.0000
con_k1_fd         32     32  1.295695e+11  5.342092e+10  1.617723e+10  6.010522e+10  -1.3594e+05  -0.0001  4.0000
con_k4_four       32     83  1.295695e+11  5.341702e+10  1.618113e+10  6.010522e+10  -1.3576e+05  -0.0001  4.0000
```

The check it was not fitted to: adaptive dt, the question this file started with. Half a year (lake
still filling), against `impulse` at 1/1024 yr (`probe/adapt_compare_result.txt`). `_all` = all four
changes:

```
fixture fill
arm            median        max  maxwtd steps  rej        stored       unacc       %
f1_head     2.842e-14  1.552e+00  1.5573    16    0  2.348406e+10   2.847e+10  43.946
a1_head     0.000e+00  1.534e+00  1.5761    14    0  2.376578e+10   2.815e+10  43.447
a4_head     5.400e-13  1.635e+00  1.4751     9    0  2.225098e+10   3.379e+10  52.164
ref_all     0.000e+00  3.721e-03  3.1135   512    0  4.681411e+10  -1.353e+05  -0.000
f1_all      0.000e+00  9.174e-03  3.1189    16    0  4.689586e+10  -1.295e+05  -0.000
a1_all      0.000e+00  1.081e-02  3.1206     9    0  4.692046e+10  -1.232e+05  -0.000
a4_all      2.856e-12  1.062e-02  3.1204     9    0  4.691758e+10  -1.356e+05  -0.000
fixture slug
a1_head     1.421e-14  1.511e+00  2.3187    10    0  3.489825e+10   2.769e+10  42.742
a4_head     7.105e-14  1.758e+00  2.0719    14    0  3.119825e+10   3.557e+10  54.899
ref_all     0.000e+00  2.410e-03  3.8319   512    0  5.758561e+10   2.018e+07   0.031
a1_all      0.000e+00  5.196e-03  3.8243     9    0  5.747158e+10   7.302e+05   0.001
a4_all      2.871e-12  7.877e-03  3.8374     9    0  5.766756e+10   2.018e+07   0.031
```

Adaptive dt, one pass or four, lands within 1.1 cm of the fine reference in 9 steps; at HEAD it is
1.5 to 1.8 m off. Each run takes about 1 s.

What did NOT work, so it is not tried again:

- `fonly` alone on the slug fixture creates water in proportion to the step count (-0.36 % at 32
  steps per year, -4.7 % at 1024, lake 0.17 m high). A cell that once held surface water keeps a
  one-step puddle forever (HEAD does too: 228 ponded cells before every FillSpillMerge call, 168 of
  them the lake), and item 4 leaks 3.7 mm from each puddle every step. `fd` removes the leak; the
  puddle remains.
- Setting the ceiling to the post-FSM stage alone, to remove the puddle, makes the solve skim
  standing water that the FSM delta is also removing: the rim fell to -3.9 m. The existing
  `max(post-FSM stage, pre-FSM ponding)` is needed.
- The first form of `fd` switched measure on `wtd >= 0` and so was discontinuous at the surface:
  `tests/et_eff` then differed by 3.7 mm between 1 and 4 ranks. The form in `trial.patch` is
  continuous and that difference is gone.

Open remainder: on the slug fixture 2.018e+07 m^3 (0.031 %) is lost once at four passes or at fine
steps, the size of 60 rim cells x 3.7 mm. Not chased.

Cost, measured by running the 22 required suites on the trial build with all four changes (293 s;
`probe/required_first_run_result.txt`, `probe/required_moved_suites_result.txt`). 17 pass
unchanged. Five move:

- `golden`: 9 of 11 cases need new references (`below_ground` and `fsm_impulse` hold).
- `coupling_iteration`: the one-pass adaptive arm no longer aborts. Three checks written around the
  old behavior fail (SOURCE, LAG, RESIDUAL FALLS); one pass and two passes now agree to 7.3e-12 m at
  the sill, where the suite expected a visible lag.
- `et_eff`: one check requires the adaptive arm to reject at least once; it now rejects never.
- `budget_closure`: one arm at 1.35e-05 per cycle against a tolerance of 1e-05.
- `xrank_adaptive`: 6.5e-09 m between rank counts against a tolerance of 1e-09.

### Where the defects came from (read from git, 2026-12-14)

The coupling was converted in two days from "every pass redoes the whole step" to "one running
recharge grid", and the parts around it were not converted with it.

| date | commit | what it did | defect it left |
|---|---|---|---|
| 2026-08-25 | `552b56c` | FillSpillMerge's change first used as a recharge source, measured with `storedVolume` | 4 |
| 2026-09-23 | `bc8db93`, `dec5266`, `3474ab5` | per-pass rollback (#112). Each pass rebuilt the source from the forcing and redid the whole routing, so rolling back `lake_stage` and `total_loss_to_ocean` was consistent | none then |
| 2026-10-01 | `3374ad7` | one grid, updated in place: `recharge -= skim; recharge += FSM`. Correct inside a step, because the state is rolled back between passes. Later passes now route only the remainder | 2 and 3 (the rollback list was not revisited) |
| 2026-10-02 | `a039257` | the same expression, `FSM - skim`, carried across the step boundary, where the state is kept and the solve has already removed the skim | 1 |

`a039257` was checked on `tests/fsm_consistency`, a fixture at equilibrium, where it matched the
older lagged value to seven figures. The attribution of defects 2 and 3 to `3374ad7` is read from
the commit messages and the code; it was not confirmed by building the older commits.

Not yet done: the same question has not been asked of the other members of the per-pass rollback
(ten more `total_*` sums and eighteen more arrays).

## The finding (2026-12-11, before the cause was confirmed)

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

## Mechanism as first read from the traces (superseded by the confirmed account at the top)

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

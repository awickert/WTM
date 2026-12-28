# ET_eff: evapotranspiration as an iterated term in the recharge grid (#137)

**Provenance.** Sections 1–7 are the design agreed between Andy Wickert and Claude on 2026-10-03.
They lived only in a session task list (task #137); the transcript holding that list has since been
deleted. This text was recovered from it on 2026-11-25 and written here on 2026-12-10, with spelling
normalized and nothing else changed in substance. Andy's words are in quotation marks. Section 8 is
the state of the build and section 9 is a reading added on 2026-12-10.

(2026-12-27: the sequentially coupled model's evaporation keys were regrouped: evaporation.et_iterated and
tapers.surface_transition -> evaporation.method (iterated | implicit_sink | netted); depth_ramp -> extinction.shape;
taper and tapers.depth_extinction -> extinction.acts_on; et_sigmoid.* -> surface_transition.*. The text below
names the keys as they were.) `et_iterated` is `evaporation.method: iterated`.

## 1. The form

`ET_eff` was named by Andy to avoid conflation: there is NO open-water term in it.

    ET_eff(w) = ET_input * A(w)        A = the extinction ramp (src/et_access_ramp.hpp): 1 at and
                                       just below the surface, C2 quintic, 0 at w = -d_ext
                                       (default 8 m)

    recharge  = P - ET_eff - infiltration_excess - saturation_excess + FSM

LAND ET ONLY. "ramp from the input ET value at the surface (or just below the surface: not
surface-water evaporation)". `open_water_evaporation` is not involved.

**Changed 2026-12-10 for standing water (Andy's decision; sec 10).** Where the table is above the
surface (`wtd > 0`) the level is `open_water_evaporation * dt` instead of `ET_input * A(w) * dt`. The
ramped land term above still holds everywhere else.

## 2. How it differs from the existing taper 3

Today `evapRemoval` computes `R = min(E_eff, P) + (E_eff - P)_+ * A(w)`: the ramp applies ONLY to the
demand above precipitation. Andy's form ramps ALL of ET. That is what makes it self-limiting: as a
cell deepens, A -> 0, so the net source -> +P, pure recharge, and a falling table recovers on its
own. The bound comes from the ramp, not from lateral inflow having to outrun the exponentially
decaying transmissivity.

Andy's own statement of the trade: "the advantage of stopping infinitely falling water tables and the
disadvantage of making our P-ET recharge input become a function of water table in a few cells."
Everywhere A ~= 1 it is the forcing as before.

## 3. ET_eff is a fourth iterated term

Andy: "ET_eff(w) is just like skim and FSM: it cannot be known until a prior pass is complete and is
iterated over. And like these: it can be listed explicitly in the iteration. And should."

Claude had argued that it must live in the solve's residual because it depends on the unknown. That
confused "depends on the unknown" with "must be in the inner loop". The coupling iteration (the
repeat of groundwater solve plus FillSpillMerge within one step) exists precisely to resolve terms
that depend on the solved state; the skim and FSM prove it.

What that buys: ET_eff becomes a NUMBER, so it can be booked exactly (this dissolves #129 rather
than deciding it); the residual loses a nonlinear term, so there is no ET Jacobian; and it composes
with the single-recharge-grid machinery already built and tested.

## 4. The order, confirmed by Andy ("Yes: correct order")

    P  ->  - ET_eff  ->  x r (infiltration excess)  ->  solve  ->  - skim  ->  + FSM

ET_eff is prescribed BEFORE the skim, because evaporation claims its water before anything can
saturate and be shed. The runoff ratio applies to `P - ET_eff`, not to `P` (Andy).

## 5. Pace: per pass

Decided by Andy 2026-10-03 ("I'm with you for ii"): ET_eff is updated on every coupling pass, at the
same pace as the skim and FSM.

Consequence, accepted: the infiltration-excess split becomes an iterated term too, because r acts on
`P - ET_eff` and ET_eff changes each pass. So run-log column 20 (`runoff_to_surface`), column 27
(`infiltration_excess_debited`) and `tests/runoff_split`'s ONE_DEBIT identity all move from their
current once-per-step form (`565bd42`) to per-pass handling.

Amended 2026-12-15, and DECIDED by Andy on 2026-12-18 ("keep it"; this is both correct and
intentional): the split still moves each pass, but within a step it can only RISE. This follows
from how the model works: each pass adds water and then computes on it, and FillSpillMerge has
already placed what was routed. Water is conserved, because whatever is held as runoff comes out of
the same cell's infiltration; only the split is affected, only in cells that wet up within the
step, and the held level starts from zero every step. The per-pass handling handed the whole routed share to FillSpillMerge on every
pass, and because the recharge grid keeps each pass's placement, the same water was placed once per
pass (`tests/lake_fill`, `runoff_ratio: 0.3`: the lake at its 4.00 m sill at two or more passes
against 3.21 m at one). Each pass now routes only the share not yet routed this step. Routed water
cannot be recalled, so where ET_eff rises between passes the share is held at the routed level:
at most 2.1e-04 m per step above the rule on the arid fixture (`ETTRACE ie_held`). The alternative
that keeps the rule exact is to route the share once, after the passes converge, which delays it by
one step. That alternative was considered and declined: the one-step delay is the lag the extra
passes exist to remove.

Will ET_eff actually change per pass? Andy: "Yes it will.... I think." A(w) is pinned at 1 for
w >= 0 and at 0 below -d_ext, so ET_eff is constant across passes EXCEPT in cells whose table sits
inside the ramp (0 > w > -8 m) and which move between passes. Sensitivity there is bounded: A' peaks
at 30/(16 d_ext) ~= 0.23 per meter, so a meter of inter-pass motion moves ET_eff by ~23% of ET_input.

Therefore a check is REQUIRED once built: measure the per-pass CHANGE in ET_eff. If it is identically
zero, the fourth term is being iterated for nothing and the per-step form would have been equivalent
at lower cost.

## 6. Two implementation facts

1. **The skim is a per-pass increment; ET_eff is a LEVEL.** `zero_sink()` is called inside the pass
   loop, so `rech_dist -= skim` is correct as written. ET_eff is the step's total ET depth.
   Subtracting it once per pass would multiply it by the pass count. It needs a delta
   (`ET_eff^k - ET_eff^{k-1}`, full value on pass 1) held in one array with a single meaning and
   lifetime. Get this right: one array doing two jobs is what produced the whole single-grid arc.
2. **The build's ET gate was taper 2.** With taper 2 OFF the build nets ET into the forcing, so
   enabling a depth-limited ET without fixing the gate would apply ET twice. (Done in `35ee99f`:
   one predicate, `et_applied_elsewhere`.)

## 7. Context, risk and coverage

- Andy: taper 2 created an oscillator and cannot be used. Taper 1 is replaced by the active set. So
  the target configuration is taper 2 off, the extinction ramp in use, collector `active_set`. With
  taper 2 gone there is no ET -> open-water blend, which is why ET_eff is land ET only.
- Oscillator risk on the ramp itself: LOW. The ramp is a C2 quintic whose transition spans the WHOLE
  extinction depth, so there is no threshold to relay across; over-drawing yields LESS ET rather than
  none. Criterion to watch: |dwtd| per step << d_ext.
- Coverage gap, measured 2026-10-03: no fixture could exercise any of this. Across all 39 suites and
  50 evaporation rasters, ZERO cells had evaporation > precipitation. One arid fixture with
  evaporation above precipitation over land would serve this design, #129, and the `fabs` guard on
  the outer stop (`5876a1a`).

## 8. State of the build (verify against git)

| increment | commit | state |
|---|---|---|
| `add_recharge` signed and unclipped | `49b8118` | done |
| ramp extracted to `src/et_access_ramp.hpp` | `cd12eed` | done |
| `evaporation.et_iterated` switch + one predicate for where ET is applied | `35ee99f` | done, default off |
| ET_eff subtracted before the runoff split, booked in `total_evap_removed` | `be864d6` | done; per pass since `6bd96db` |
| refusal of `et_iterated` with more than one coupling pass | `aabd2de` | lifted in `ed071d9` |
| exact budget counts the source gross of ET_eff; ET_eff on land cells only | `e87c951` | done |
| ET_eff updated per pass (the level array `AppCtx::et_eff_vec`; the grid takes the change) | `6bd96db` | done |
| serial (rank-0) recharge path: ET_eff once per step (the path runs only under `impulse`), via the build's shared per-cell function | `ce561e0` + the commit after it | done; refusal lifted |
| arid fixture and its tests (`tests/et_eff`) | `2fb06c3`, `525fab2` | done |
| defaults flipped to taper 2 off + `et_iterated` (Andy's decision, 2026-12-10); existing references NOT regolded -- every test config states the legacy keys -- and new golden references added for the default | this commit, and the golden commit after it | done |
| ponded cells (`wtd > 0` on the table the build or pass reads) take `open_water_evaporation` (Andy's decision, 2026-12-10; sec 10), in `et_eff_depth`, shared by the build and the per-pass update; `tests/et_eff` OPEN_WATER; the four `default_*` golden references regolded | the commit that adds this row, and the golden commit after it | done |

**The required check of sec 5, measured** (`tests/et_eff`, 160 fixed steps, cap 4): ET_eff does
change between passes. The largest per-cell change on any pass is `2.1936e-02` m against a step's
ET depth of at most `0.1` m (0.4 m/yr x 0.25 yr), and the change contracts about 13x per pass within
a step. `CHANGES` asserts it, and a build with the update frozen reads exactly `0.000e+00`.

**How the per-pass update books.** The grid and the two level arrays (`et_eff_vec`,
`infiltration_excess_dist_vec`) are not rolled back between passes; the scalar accumulators are. So
`take_step` holds the CUMULATIVE change since the build and re-books columns 18, 27 and 19 after each
restore. Nothing books the change computed after the last pass, which no solve integrated, and the
next step's build reassigns every array the update touched, so none of it reaches `coupling_handoff`.

**The outer stop on the arid fixture** fires on 33 of 160 steps at cap 8 with ET_eff, 0 of 160 with
taper 2 off and no ET_eff, and 123 of 160 with taper 2 on: on this fixture it is the skim and
FillSpillMerge legs, not ET_eff, that keep the relative change above `water_volume_tol`. The answer
still converges with the cap (`max |dV|` per land cell `4.444e-04` m from cap 2 to 4, `2.741e-06` m
from 4 to 8).

## 9. Reading added 2026-12-10: ET_eff and the Corsica cycle

`examples/island_equilibrium/OSCILLATION.md` records that the Corsica limit cycle is controlled by the
net source reaching the aquifer, and that taper-off plus the active set reduced it from 24.520 m to
0.982 m at site 1 and from 9.901 m to 0.000 m at site 2. The reason given there is that taper-off
takes ET out of precipitation before the runoff split, `(P-ET)(1-rr)` = 0.060 m/yr, where taper 2
charges the full ET to the water table after the split, `P(1-rr) - ET` = 0.010 m/yr.

ET_eff is also subtracted before the runoff split (`src/WTM.cpp`, the `if (et_iter)` block ahead of
the infiltration-excess debit). So it has the taper-off accounting, and the prediction is that it
keeps Corsica out of the oscillating band. That prediction, and whether the ramp narrows the band
for drier sites, are measured in the files this section will point to once the runs are done.

**ET_eff at four coupling passes on Corsica, 2026-12-10** (`examples/island_equilibrium/_work_137`,
gitignored; configs `cfg_C1.yaml` and `cfg_C4.yaml`, analysis `analyze_C4.py` -> `analyze_C4_output.txt`,
the same measurements `analyze.py` makes). Both are arm C (taper 2 off, `et_iterated`, active set,
fixed 1 yr step, 630 yr restart from the settled cycle) run with the binary of `525fab2`: C1 at one
pass, C4 at four.

| | site 1 span, yr 315-630 | site 2 span | ponded land cells | passes/step | `|col 17|/col 9` | wall |
|---|---|---|---|---|---|---|
| C1 | 0.000 m (wtd -3.579) | 0.000 m | 254 | 1.000 | 1.255e-09 | 0:21.66 |
| C4 | 0.000 m (wtd -3.576) | 0.000 m | 254 | 3.990 | 4.721e-09 | 2:25.96 |
| B4 (taper off, no ET_eff, 4 passes) | 0.988 m, ~44 yr | 0.000 m | 254 | 3.990 | 6.611e-09 | 2:14.66 |

So iterating ET_eff keeps both sites flat; taper off at the same four passes keeps site 1's ~1 m
cycle. ET booked over the run, C4 / C1 = 1.00804. Going from one pass to four moves 618 land cells by
more than 0.1 m (at most 8.841 m; 516 of them below the extinction depth in both runs); the same step on the
taper-off arm moves 1044, and 617 of the 618 are among them, so that movement is the coupling
iteration retiring FillSpillMerge's lag, not ET_eff. Wall times were taken with other jobs on the
machine.

**The original arm C overstates ET by 15x, and that is a booking defect, not physics.** It was run
before `e87c951`, which stopped ET_eff being booked on ocean cells: its `total_evap_removed`,
`1.004388e+12`, is 93.3% ocean. C1, the same configuration after the fix, books `6.716097e+10`, and its
final table matches C's to `1.007e-08` m of water at worst over land.

**Corsica with the ET keys left to the new default, 2026-12-10.** `cfg_C4.yaml` with `et_iterated` and
`tapers.surface_transition` deleted, run with the binary of `11dfe09` (the flip is `d0ce3d2`): its
`full_config.yaml` records `et_iterated: true`, `surface_transition: false`; all 631 water-table
rasters and all 630 run-log rows are identical to C4's, and it prints no evaporation warning. So the
C4 row above is what Corsica does with nothing stated.

## 10. Lakes at the open-water rate: measured, then decided (2026-12-10)

**DECIDED by Andy, 2026-12-10: standing water takes `open_water_evaporation`.** The measurement below
was taken first, with no code changed. Until the decision, under `et_iterated` a ponded cell had
`A = 1`, so it lost the `evaporation` raster's rate and `open_water_evaporation` was never read.
Now `et_eff_depth` (`src/WTM.cpp`) returns `open_water_evaporation * dt` where the table it reads is
above the surface (`wtd > 0`, the test the taper-off build uses for `P - open_water_evaporation`),
and `ET_input * A(w) * dt` elsewhere. The build and the per-pass update both call it. It is a hard
switch; no blend width was chosen, and whether the rate jump makes cells alternate is measured below.

Measured before the change, the size of the question, from each run's final table (cell areas as
`src/grid_geometry.cpp` assigns them), as `sum over ponded land cells of (open_water_evaporation -
evaporation) * area`:

| | ponded / land cells | evaporation | open_water_evaporation | difference | vs `recharge_direct` per yr | vs ET booked per yr |
|---|---|---|---|---|---|---|
| Corsica C4, yr 630 | 254 / 14064 | 0.1 m/yr | 0.3 m/yr | 3.230173e+07 m3/yr | 3.1155e-02 | 3.0059e-01 |
| `tests/et_eff` k4, yr 40 | 30 / 484 | 0.3 m/yr (on the ponds) | 0.5 m/yr | 5.255794e+06 m3/yr | 2.8263e-02 | 5.4692e-02 |

Against precipitation over land the ratios are 1.6429e-02 (Corsica, P 0.22 m/yr) and 2.2739e-02. These
are first-order sizes at fixed lake extent: a higher lake rate would shrink the lakes, which these
numbers do not include.

**After the change, on `tests/et_eff`** (160 fixed steps of 0.25 yr; the fixture's ponds are 30 cells in
the humid half, 0.3 m/yr land against 0.5 m/yr open water): column 18 matches the recomputation with
the switch to `3.889e-12` over 160 reports, and the ponded share of each step's ET matches
`open_water_evaporation * dt * area` to `2.698e-09` (OPEN_WATER); the build of `44f9d00`, before the
switch, misses that by `4.000e-01`. No flicker: on the post-groundwater tables of e1, k4 and sr, 30
land cells change ponded state over the run, each once, none in the last 40 steps, the same as
before the change; and the largest per-pass change in any cell's level is `2.1936e-02` m on k4, as
before, below the `0.05` m that one humid pond cell switching between the two rates would show.

**After the change, on Corsica** (`examples/island_equilibrium/_work_137`, gitignored: `cfg_C4ow.yaml`
is `cfg_C4.yaml` with only the output directory changed, run with the binary of `339ff99`; analysis
`analyze_C4ow.py` -> `analyze_C4ow_output.txt`, the C4 method with arm C4ow added):

| | site 1 span, yr 315-630 | site 2 span | ponded land cells | sum of positive wtd | passes/step | `|col 17|/col 9` | largest land span in window | wall |
|---|---|---|---|---|---|---|---|---|
| C4 (land rate on ponds) | 0.000 m (wtd -3.576) | 0.000 m | 254 | 4777.000 m | 3.9905 | 4.721e-09 | 1.001 m at (129, 74) | 2:25.96 |
| C4ow (open-water rate) | 0.000 m (wtd -3.576) | 0.000 m | 254 | 4777.000 m | 3.9905 | 4.267e-09 | 1.001 m at (129, 74) | 1:33.33 |
| C4fix (open-water rate, row geometry fixed, `082aeeb`) | 0.000 m (wtd -3.594) | 0.000 m | 254 | 4777.000 m | 3.9905 | 4.139e-09 | 0.986 m at (129, 74) | 1:34.14 |

C4 and C4ow above were run with the mirrored row geometry (`benchmark/GRID_ROW_ORIENTATION.md`, fixed
2026-12-10). C4fix is C4ow rerun with the fix (`cfg_C4fix.yaml`, output directory only;
`analyze_C4fix.py`): the oscillation stays suppressed at both sites, and the ponded set and its depth
do not change. It restarts from the 20000-yr table the mirrored model settled to; its difference from
C4ow holds at 1.1828 m (max over land) from yr 525 on. Its wall time was taken alongside
`tests/required.sh`.

The ponded set is the same 254 cells and their summed depth does not change. A reading, not measured
directly: the lakes stand at their spill levels, so the higher rate comes out of what they spill;
`runoff_to_surface` falls from `1.616431e+12` to `1.610330e+12` m3. ET booked over the 630 yr rises from
`6.770121e+10` to `8.803975e+10` m3, `3.228339e+07` m3/yr, against the `3.230173e+07` m3/yr this
section predicted at fixed lake extent. The final tables differ by at most `6.626416e-02` m over land
(at row 184, col 62; 1689 land cells move by more than 1e-6 m), and by at most `1.220160e+00` m in any
annual table (yr 7). No flicker: one land cell changes ponded state between annual tables, twice, in
both runs, and none in the window. The C4 wall time was taken with other jobs on the machine; C4ow's is
single-threaded (`OMP_NUM_THREADS=1`) on a quiet machine. A first C4ow run with threads unrestricted
(1324% CPU, under load) took 7:30.41 and matches the single-threaded one to `1.060e-07` m.

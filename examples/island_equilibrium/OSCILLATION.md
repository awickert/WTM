# Why corsica never reaches equilibrium

**Note, 2026-12-10: every run in this document used the MIRRORED row geometry**
(`benchmark/GRID_ROW_ORIENTATION.md`): each raster row had its mirror row's cell area and face lengths,
about 3% off at Corsica's north and south edges. None of the oscillation study was rerun after the fix,
so its spans, periods and onsets are those of the reflected domain. The one Corsica configuration rerun
with the fix, C4ow (`benchmark/ET_EFF_DESIGN.md` sec 10), still holds both sites at a 0.000 m span.

**Status: the CONTROL PARAMETER is identified — the NET SOURCE relative to the drainage. The cycle
is a genuine limit cycle of the model's continuous equations, reproduced at both sites. The
mechanism BELOW that — why weak forcing destabilises the system — is not yet isolated.**

**CORRECTION, same day.** This document first reported the mechanism as the near-surface ET sigmoid.
**That attribution is WITHDRAWN.** `benchmark/chain_numerics/et_sigmoid.py` changed two things at
once and they were reported as one: switching from `chain.py`'s forcing to the model's corrected the
source MAGNITUDE (chain.py's net +0.060 m/yr against the true `P(1−rr) − ET` = +0.010) *and* added
head-dependence, and the A/B compared the whole new forcing against the old constant.
`constant_source.py` separates them — **a flat source with no head-dependence anywhere reproduces the
cycle**:

| constant net source | site 1 span | period | site 2 span | period |
|---|---|---|---|---|
| **MODEL** | **24.520 m** | **221 yr** | **9.901 m** | **186 yr** |
| 0.060 m/yr (`chain.py`'s) | 0.000 | — | 0.000 | — |
| 0.040 | 0.021 | — | 0.000 | — |
| 0.030 | 0.841 | 115 | 2.903 | 99 |
| 0.020 | 13.787 | 145 | 6.111 | 131 |
| **0.010 (the true value)** | **24.581** | **217** | **9.908** | **188** |
| 0.005 | 26.930 | 306 | 12.377 | 239 |

Onset lies between 0.040 and 0.030 m/yr; amplitude grows continuously as the source falls while the
period lengthens. Corsica sits at 0.010, well inside the oscillating regime.

**Every ET-shape remedy is therefore measured ineffective**, because none of them moves the deep
source: widening the sigmoid to 1 m leaves 22.335 m, a binary switch at `wtd = 0` leaves 24.576 m,
and removing the blend outright leaves 24.581 m. The apparent success of `logistic_width = 5 m`
(2.434 m) was not smoothing — at that width σ(−8 m) = 0.166 lifts `E_eff` to 0.133 m/yr and drives
the deep net source NEGATIVE. It worked by moving the control parameter.

**WHAT IS STILL UNKNOWN:** why weak forcing destabilises this system. Three candidates are present in
every run so far and none is isolated — the exponential transmissivity (drainage efficiency collapses
as the table falls below −1.5 m), the storativity jump at the surface, and the surface cap.

**Verified two ways, because a confirming number is the one most likely to be an artifact.**
REFINEMENT CONVERGES on the model -- dt 2 -> 0.125 yr walks site 1 from 23.285 m / 205 yr to
24.500 m / 218 yr and site 2's period from 166 to 186 yr, the model's value exactly -- so this is a
limit cycle of the continuous equations, not a step-size instability (the opposite signature to
`lagged_coefficient.py`, whose period is PROPORTIONAL to dt). And it is PHASE-INDEPENDENT: started
from five phases of the model's cycle it returns span 24.416 m and period 217 yr to every digit,
ending at heads from -0.157 to -23.798 m. Same orbit, different phase.

**WHY EVERY EARLIER REDUCTION SETTLED -- and it was none of the things that were tested.** Not the
boundary (swept, step A), not the size (three sizes), not the phase (ten), not the coefficient
treatment (refuted with a dt signature). The FORCING FORMULA was wrong -- specifically its
MAGNITUDE, which is the control parameter. Every reduction used

    R = (P - E)(1 - runoff_ratio) = 0.060 m/yr,  constant

which is the taper-OFF balance. The shipped model is taper-ON, and there (`src/irf.cpp:335`)
`arp.rech = precip` -- **evaporation is not subtracted from the source at all** -- with
`evapRemoval(h)` applied instead as a HEAD-DEPENDENT SINK inside the residual
(`transient_groundwater.cpp:3258`). So the reduction had a deep net source six times too large and
no sign change anywhere, hence no drain phase to have. It could not have oscillated.

**The lesson worth keeping.** The provenance discipline catches a number that came from nowhere. It
does not catch a number correctly computed from a WRONGLY SPECIFIED computation, and `chain.py`'s
header asserted its parameters had been "verified against the fixture" -- they had, as arithmetic.
The formula behind them was never checked against the code path the run actually takes. Four
increasingly careful nulls were all measuring a mis-forced system.

**This is not a defect.** The model is behaving as specified; whether a ~10 cm ET switching band is
the right specification is a modelling question, not a code question.

---

The original record follows. SEVEN candidate mechanisms were excluded by measurement and five
explanations of mine refuted; the exclusions cost a measurement each and remain the part worth not
repeating.

Measured 2026-09-17/18 on `examples/island_equilibrium`, corsica at 30" with DEM-derived slope.
Reproduce with `demo.py corsica --solver anderson --equilibrium`.

## The behaviour

Running to equilibrium, corsica reports **did not settle**, however long it is given. Over a full
20 000 yr run the stop metric (fraction of land cells moving more than 1 mm of water per cycle) bottoms
out at **frac = 0.001351** against its 0.001 threshold and never goes below.

**32 of 14 064 land cells** never quiet — 0.23% of the domain. They are the high, steep ones:

| | offenders | all land |
|---|---|---|
| median topography | 1172 m | 428 m |
| median slope | 0.264 | 0.134 |
| implied `fdepth` | ~5 m | 9.5 m |

Two clusters: rows 119–123 × cols 61–65, and rows 98–99 × cols 75–77. Within each, 2–3 cells actually
drive and the rest are neighbours responding.

**It is a true limit cycle.** The orbit in (`wtd_A`, `wtd_B`) returns to within a mean 3.0 m after 21
reports, against amplitudes of 24.5 m and 13.1 m. **Period 210 yr.** The driver fills for ~100 yr,
turns smoothly at about −0.06 m, plunges up to 24.5 m over ~60 yr, and refills. The two cells run
antiphase (corr −0.410 at a −6 report lag, about half a period).

**Read it with the median, not the max.** The rms is ~100× smaller than the max and that ratio is
stable over 2000 cycles. Almost the whole domain is quiet. `dvol_max` alone reads as "corsica never
equilibrates", which is wrong and alarming; the max/rms contrast is what shows it is 32 cells.

## What controls the coupling (measured, and correct as far as it goes)

Flux between the driver (1084 m) and its downhill neighbour (874 m) is `T_harmonic × head-drop`, and
only one factor moves:

```
head DROP  : 202 .. 233 m        varies 1.16x     corr(flux, drop)   = -0.444
T_harmonic : 7.5e-6 .. 6.1e-5    varies 8.1x      corr(flux, T_harm) = +0.998
```

The gradient is pinned by the **210 m topographic drop**, so a 24 m water-table swing perturbs it by
16% — and in the wrong direction. The harmonic mean is dominated by the low side, which is the
**downhill** cell on 37 of 41 reports; its `T` varies 17× over the cycle.

**This is a statement about the coupling, not an explanation of the oscillation.** It was promoted to a
mechanism and refuted — see R5.

**Above-surface water does not conduct.** `transient_groundwater.cpp:115` clamps `T` to its `wtd = 0`
value above ground, because surface water moves in FillSpillMerge rather than by Darcy flow. And the
clamp never engages here: 0 of 41 reports have the driver above ground.

## Excluded by measurement

| # | candidate | how it died |
|---|---|---|
| 1 | the metric read pre-FSM state | a real defect, found here and fixed separately (`92051e4`) — but pre- and post-FSM metrics agree to **1e-12** on this run |
| 2 | FSM outlet switching (`#64`'s mechanism) | lake cell count 254 and lake volume 4751.7081 m **bit-identical** for 60 consecutive cycles |
| 3 | time discretisation | 4× `dt` refinement from an identical restart moves the amplitude by **≤0.5%** (ratios 0.995 / 0.997 / 1.000) |
| 4 | operator splitting | ruled out by the same sweep once measured: `FSMTRACE` shows FSM runs once per **step** (40 calls in 40 steps), so refining `dt` refined the coupling 4× too |
| 5 | which removal mechanism | `active_set` / `explicit` / `implicit` give spans 24.4966 / 24.4085 / 24.4877 m, same phase, same 8 of 41 reports at the surface |
| 6 | a lagged nonlinear coefficient | `benchmark/twocell_numerics` shows a lagged `T` **does** manufacture a limit cycle — but on the real model a 10 000× tighter solve (`water_volume_tol` 1e-8→1e-12, `residual_gate` 1e-5→1e-9, both confirmed resolved) leaves it at **24.4915 → 24.4914 m, ratio 1.0000** |
| 7 | the lagged FSM→recharge source (`continuous` feeds step *n*'s delta to step *n+1*) | measured directly from the two raster series: the step-to-step relative change in that source is **1.58e-06** (median, settled), against a 24 m groundwater swing. It decays ~3× per step from a 17.6% transient peak. FSM's output is constant because the lakes are — volume 4751.58 → 4751.71 over 54 steps |

## Refuted explanations of mine

- **R1 — open-water evaporation exceeding precipitation.** The forcing does change sign at the surface
  (+0.060 m/yr below, −0.080 m/yr at it), and that is real. It is not the driver: **halving** `E_ow` to
  0.15, below `P`, leaves the span at 24.4915 → 24.5777 m. I published this on the strength of a
  fill-limb timing prediction that matched (102 yr against 110 measured) without testing the mechanism
  itself — and that prediction depends on the *below-surface* balance, the half the ablation did not
  touch.
- **R2 — `active_set` failing on steep terrain.** Not flicker (a smooth 210 yr cycle, not per-cycle
  alternation), and `active_set` is not implicated: `explicit` and `implicit` give the same cycle.
- **R3 — the head cap forbidding an equilibrium.** A 10 cm ponding allowance patched into the live
  obstacle writer changes the span by 0.003%, **and the cell never uses it** — still turning at
  −0.06 m. The obstacle was never binding.
- **R4 — the extinction-depth taper.** 1 m / 8 m / 30 m give **bit-identical** results. `A(wtd)`
  multiplies only `(E_eff − P)₊`, which is identically zero here (`P` 0.22 > `E_soil` 0.10). Correct
  behaviour, not an inert key — it would bite on an arid fixture.
- **R5 — the two-cell valve.** A faithful ODE reduction does not oscillate. Built with the model's own
  forms — piecewise `T`, harmonic-mean interfaces, 5-point stencil, `specificYield` storage, real
  topography, real `fdepth`, real cell sizes, surface cap as the collector, outer ring Dirichlet at
  measured time-means:

  ```
  5x5  block:  driver -> -19.860, neighbour -> -14.383   span 0.001 m
  11x11 block: driver ->  -6.342, neighbour -> -13.227   span 0.031 m
  ```

  Both converge **monotonically** to a stable fixed point, with the whole oscillating cluster strictly
  interior in the 11×11.

  **CAVEAT ADDED 2026-09-24, and it is an OPEN inconsistency in this document.** The two-cell study
  was later found to carry three defects that made its null inevitable (cell pinning -> a scalar
  system; two cells of a thirteen-cell mode; a fixed point held up by discarding 86% of the inflow).
  **The 5×5 and 11×11 patches above have NOT been re-examined for the same three defects.** In
  particular it is unknown whether their cells pin at the cap, and the 11×11's ring sits at Chebyshev
  distance 5 where the real field still moves 0.217 m. Treat R5 as UNAUDITED rather than as
  established, and audit it before citing it. The rebuilt reduction that IS audited, and which
  reaches the same verdict, is `benchmark/chain_numerics/chain.py`.

## The one thing that changes it

**Surface removal is necessary.** With `routing: off` *and* `collection.method: off`, the driver rests
at +0.042 m, the downhill cell stays dry (`T` 1.4e-6 … 3.9e-6, varying only 2.9×), and nothing cycles.
**Either remover alone restores the full cycle** — FSM off with the collector on gives 24.66 m, FSM on
with the collector off gives 24.38 m.

Nothing else varied has ever moved the amplitude by more than 1%.

## What is still untested

Two of the three candidates below are now dead, and a fourth has taken their place. Struck through
with the evidence, so neither is re-walked:

1. ~~**FSM's surface routing of the `runoff_ratio` share downhill.**~~ **REFUTED by the table above,
   without a new run.** "Either remover alone restores the full cycle — FSM off with the collector on
   gives 24.66 m". With FSM off there is no overland transport at all, and the full cycle persists.
   Transport cannot be necessary. What is necessary is a **local sink at the surface**.
2. The ET tapers and the open-water switch — and see the vacuity note below, which changes what an
   ablation here can mean.
3. ~~**Full-domain boundaries rather than a fixed ring.**~~ **REFUTED by measurement 2026-09-24.**
   Peak-to-peak amplitude over 3 full periods (63 reports, 19 380–20 000 yr), by Chebyshev distance
   from the nearer cluster centre:

   | distance | land cells | max amplitude |
   |---|---|---|
   | 0–2 | 45 | 24.4833 m |
   | 3–5 | 176 | 0.2170 m |
   | 6–10 | 608 | 0.0004 m |
   | 11–20 | 1914 | 0.0000 m |

   The 11×11 block puts its ring at distance 5, where the real field moves by at most 0.217 m against
   24.5 m in the middle. The ring genuinely does not move; fixing it at time-means cannot be what
   suppressed the cycle.

## THE OSCILLATING CELLS NEVER REACH THE SURFACE, and that makes several ablations vacuous

Measured on the same 63 reports. Of the 22 cells with amplitude > 0.1 m, **one** ever attains
`wtd >= 0`. Both drivers turn just short of it and stay there:

    driver A (120,63)   amplitude 24.483 m   wtd range -24.545 .. -0.0621
    driver B (98,75)    amplitude  9.900 m   wtd range  -9.970 .. -0.0701

**So any ablation acting only on surface water could not have moved this cycle, and its null result is
not evidence about the mechanism.** That covers R1 (halving open-water evaporation — `E_ow` applies to
water these cells never have) and R3 (the ponding allowance, where the document already noticed "the
cell never uses it" without drawing the conclusion). Both should be read as *inconclusive*, not as
refutations. R4 and rows 2–6 are unaffected; they ablate things that act below the surface.

## What IS at the surface: a PINNED neighbour, downhill

The count above was nearly a fourth vacuous test of my own. A cell **pinned** at `wtd = 0` has zero
amplitude by construction, so filtering on "amplitude > 0.1 m" excludes exactly the cells the removers
are acting on. Asked without that filter — how many cells near each driver ever reach `wtd >= 0`,
whatever their amplitude:

    driver A: 1 such cell within 2 cells, 4 within 3, 13 within 8 -- every one at amplitude 0.0000 m
    driver B: 1 within 2, 4 within 3, 17 within 8

and every one of them sits **below** the driver, by 314 to 597 m of topography.

So the picture is a violently oscillating cell one or two cells away from a neighbour that the remover
holds at the surface and which never moves at all.

**HYPOTHESIS, stated as one and not yet tested.** This is a relaxation oscillator whose sink is the
pinned neighbour and whose valve is `T`. A cell held at `wtd = 0` by a remover is not a cell with a
cap on it — it is a **Dirichlet boundary at fixed head with unlimited capacity**, because whatever
arrives is taken away. Conductance from the driver to it goes as `exp(wtd / fdepth)` with
`fdepth ≈ 5 m` here. The driver rises, the valve opens, it drains into a sink that cannot fill, it
falls until the exponential shuts the valve — 24.5 m is ≈ 5 `fdepth` — and then refills over ~100 yr
on the +0.060 m/yr it gets below the surface.

If that is right it accounts for every measured fact already in this document: why **either** remover
suffices and neither is special (all three collectors pin identically); why removal is *necessary*
(with none, nothing is pinned, and the driver rests ponded at +0.042 m); why the offenders are the
high, steep, thin-`fdepth` cells (small `fdepth` is a sharper valve); and why the ODE reduction did
not oscillate (R5 gave the **driver** a surface cap, which is a limit on one cell, rather than giving
it a **neighbour pinned at zero with unlimited removal**, which is a boundary condition).

**The prediction that would falsify it:** rebuild the R5 reduction with the downhill neighbour held at
`wtd = 0` as a Dirichlet sink instead of capping the driver. Everything else unchanged. If it still
converges monotonically, this is wrong.

### TESTED THE SAME DAY, AND THE SIGN IS BACKWARDS — the hypothesis above is WITHDRAWN

`benchmark/twocell_numerics/twocell.py` already carries the test, and it already contained the
configuration the hypothesis proposed. Its baseline settles at

    hC = -30 (shipped):   A = -32.822   B =  0.0000   <- B IS PINNED AT THE SURFACE, and it is STABLE
    hC =   0 (pinned far
         boundary, swept
         -30/-10/-3/-1/-0.1/0):          every scheme, every hC: amplitude 0.0000

So a neighbour pinned at `wtd = 0` next to the driver is not what starts a cycle — in this reduction it
is what **ends** one. Pinning goes with stability, and sweeping the far boundary from 30 m below its
surface up to pinned at it produced zeros in explicit, lagged AND implicit at the shipped 1 yr step.

**The discriminator is the other way round, and it is sharper for it.** Compare the same two cells:

    reduction: B pins at 0.0000 and the system settles
    real:      B (121,63) cycles -23.767 .. -11.064 and NEVER comes within 11 m of the surface

The reduction does not fail by missing a sink. It fails by **over-filling B** — B has exactly one
outlet (to C), backs up, and pins, while the real (121,63) drains in four directions into cells 300 to
600 m lower and so never gets near the surface. The reduction settles in a regime the real cells never
visit, which is exactly the caveat twocell.py states about itself; what is new is knowing WHICH way the
mismatch runs and WHY.

### AND THE REDUCTION'S FIXED POINT IS NOT PHYSICAL — it is the discard absorbing a shut boundary

Andy, on the uncapped run piling to +283 m: *"Is this because you grabbed just two cells without
opening their other boundaries?"* Yes, and it is measurable.

B's only outlet is to C, and C is held at `hC = -30` — 30 m below its OWN surface — which throttles
the interface transmissivity:

    hC = -30 (shipped)   T_C = 9.824e-07    624x smaller than T at the surface
    hC =   0 (opened)    T_C = 6.130e-04

To pass `2R` (its own recharge plus A's) through the shipped outlet, B would need `h_B ≈ +1435 m`. No
physical head balances it, so uncapped B simply fills — monotone rising in all 1999 steps of the
second half, ending +283 m above ground. Open the outlet (`hC = 0`) and it settles at -19.7 m instead.

**With the cap on, that shut boundary is invisible, because the discard is doing the draining.** At
the settled state, in m/yr:

    recharge in (2R)          0.1200
    out via the outlet QBC    0.0167    14%
    out via the CAP           0.1033    86%
    balance                   0.0000

So the reduction's "stable fixed point at A = -32.8, B = 0" is not the local physics reaching
equilibrium. It is 86% of the water being thrown away at B's surface because the only way out is
closed. A fixed point held up by a discard is not evidence that the physics has one.

**That is the THIRD independent reason this reduction cannot speak to corsica**, and they stack:

1. B pins at the cap, so the system is scalar in `h_A` — and a scalar autonomous ODE cannot oscillate.
   The null was guaranteed before any physics was evaluated.
2. Two cells cannot carry a five-cell mode. The real oscillation is a stripe down column 63 —
   amplitudes 5.97 / **24.48** / 12.70 / 5.13 / 1.17 at rows 119–123 — peaking at A and decaying both
   ways. A and B are a two-cell slice through it.
3. Its equilibrium is maintained by discarding 86% of the inflow through a boundary that is shut.

None of these is about the physics being wrong. All three are about the REDUCTION being the wrong
shape, and each one alone is enough to void its result.

**So the open question is now specific:** what sustains a 24.5 m cycle in cells that are well drained,
never reach the surface, and sit next to pinned cells that do not move? An adequate reduction has to
reproduce a FREE, well-drained B — four outlets, not one — before its null means anything.

The implicit-solve candidate is closed by row 6 above.

## THE WHOLE SYSTEM, RESAMPLED (2026-09-24) — the cycle is a SMOOTH CASCADE down the drainage line

Andy: *"I think you need to simulate the whole system from the unit test, but pay special attention to
cells A and B"*, then *"Run Corsica until you see the cycle. Then see if you should at least for a time
store daily or weekly outputs."* Both done, on the real model rather than a reduction.

**ANNUAL RESTART**, from the settled 20 000 yr state, 630 yr, `equilibrium_stop.tol: 0`:

    A (120,63)   -24.581 .. -0.0617    swing 24.520 m
    B (121,63)   -23.768 .. -10.6056   swing 13.162 m
    period 220 yr (autocorrelation)    rise 122, 123 yr    fall 99, 99, 99 yr

The **period is 220 yr, not 210** — the earlier figure came from decadal sampling. The fall limb
repeats at 99 yr three times while the rise varies, so draining is the regular half. Rise/fall is
1.23; the "fills ~100 yr, plunges ~60 yr" in this document overstated the asymmetry.

**WHERE A'S WATER GOES.** From storage alone — no transmissivity model needed, since every cell here
is below the surface so `dV = phi*dh`. At the steepest year (146 -> 147), A drops 1.488 m = 0.3720 m
of water:

    B (121,63)  +0.1685  45%      (122,63)  +0.0433  12%      (119,63)  +0.0044
    (121,64)    +0.0750  20%      (123,63)  +0.0064            window net -0.0762

It **cascades down the chain**: ~80% is taken up by the three cells immediately downslope, 20% leaves
the 8x8 window. The pinned flanking cells register ±0.0000 — which is what a pinned cell must do, as
whatever reaches it is removed and its storage never changes. They are **sinks that are invisible in
storage**, which is why an amplitude-filtered search cannot find them.

**WEEKLY ZOOM**, `dt = 604800 s`, yr 131–166, 1820 steps, restarted from the annual run's yr-131 state.
Refining `dt` changes the numerics and not only the sampling, so the trajectory was checked first:
sampled at each anniversary, weekly vs annual differ by **max 0.0679 m on a 22 m fall (0.3%)**,
consistent with row 3's ≤0.5% under 4x refinement. The zoom resolves the fall; it does not change it.

    weekly step   mean -0.0123   median -0.0101   max drop -0.0287 m
    max/mean drop during the fall        2.34
    top 1% of weeks carry                2.3% of the total movement
    A's loss vs B's gain: strongest anticorrelation -0.654 at lag 0 weeks

**The fall is SMOOTH.** The largest week is 2.3x the mean and the top 1% of weeks carry 2.3% of the
movement — movement is spread almost exactly uniformly. There is no discrete event, no spill moment,
no cascade of jumps. And the A -> B transfer has **no lag resolvable at one week**.

**So DAILY sampling is not warranted**, and that is a measured answer rather than a preference: at
weekly resolution nothing approaches the sampling limit, so 7x finer has nothing to resolve. Spend the
steps on a second window or a second cluster instead.

**A SAMPLING CAVEAT ON THIS DOCUMENT'S HEADLINE.** The first annual attempt stopped itself at cycle 26
of 630, reporting equilibrium. The `frac` stop counts cells moving more than 1 mm PER REPORT; at
`report_interval: 1` that is a year's movement instead of a decade's, so ten times fewer cells clear
the threshold. **Corsica's "never settles, frac bottoms out at 0.001351 against 0.001" is a statement
about decadal reporting as much as about the terrain** -- the same physical state declares equilibrium
at annual reporting. The limit cycle is unchanged; the metric simply cannot see it. Same family as the
per-sub-step vs per-cycle artefact in the lakeshore flicker. Runs here now set `tol: 0`.

## Caveats on my own numbers

- **The hand-rolled flux budget does not close.** Adding the downhill cell's recharge to its measured
  lateral net predicts it wets *without* removal, the opposite of the measured trajectory. The estimate
  is adequate for the 1.16×-versus-8.1× contrast and **not** for a budget. Re-derive from the model's
  own fluxes before building on it.
- **The two-cell reduction settles at `A = −32.8, B = 0`**, which is not where the real cells sit (they
  cycle 0 to −24.5). A null in the reduction does not prove a null in the model.

## A SECOND, INDEPENDENT OSCILLATOR — and every earlier measurement was BLIND to it (2026-09-24)

Every #111 number before this section was read through a 20 x 20 window, `Window(55, 112, 20, 20)`
in `benchmark/chain_numerics/chain.py`. Sweeping `FREE_MIN` over the FULL domain, as step A of the
plan below requires, turned up 22 cells above 0.1 m rather than the recorded 13. The nine extra cells
are not a fringe of the known site. They are a SECOND OSCILLATOR, twenty rows away, that no
measurement in this file had ever looked at.

| | site 1 (known) | site 2 (new) |
|---|---|---|
| cells | rows 118-123, col 60-65 | rows 97-99, cols 73-77 |
| chain | 5 cells N-S down col 63 | 3 cells E-W along row 98 |
| topographic drop along it | 1190 -> 588 m | 1211 -> 1082 m |
| lead-cell amplitude | 24.52 m at (120,63) | 9.90 m at (98,75) |
| lead cell reaches the surface | yes | yes |
| **period** | **221, 222 yr** | **186, 186, 186 yr** |

Both periods are metronomic over the 630 yr record, and they DIFFER. Cross-correlation of the two
lead cells peaks at only 0.66, at a 164 yr lag, which is what incommensurate periods drifting through
each other produce; at zero lag it is 0.12. So these are two clocks, not one mode sampled twice.

**What this excludes.** Any explanation that is global to the domain or to the run - one solver-wide
artefact, one time-step interaction, one basin-scale mode - now has to explain why two sites on the
same grid, in the same run, under the same forcing, keep DIFFERENT and individually stable periods.
A single global mechanism does not do that. The period is set locally.

**What it offers.** A REPLICATE. Site 2 is a second instance of the same signature: a short chain
descending steeply, whose head cell pins at the surface while the cells below it swing freely. Any
mechanism proposed for #111 must now reproduce both, and the ratio 221/186 = 1.19 is a quantitative
target a correct mechanism should predict from local properties (chain length, drop, `fdepth`).

**What it costs.** The recorded 13-cell free set was clipped by the read window, not chosen by the
stated measurement rule. The rule said "every cell whose water table moves more than `FREE_MIN`";
the code applied "...and lies inside this window". `chain.py`'s null still stands for site 1 - the 13
cells it freed are a genuine connected component and the nine it missed are 20 rows away, not
adjacent - but the SELECTION was narrower than its own description, and that is the third time in
this investigation an instrument has been narrower than its description.

## STEP A ANSWERED: the fixed boundary is NOT what suppresses the cycle (2026-09-24)

`benchmark/chain_numerics/sweep_free_min.py`, results block in that file. The free set grows from
13 cells to 139, the fixed boundary recedes from two cells away to the far field, and the driver's
span never leaves the millimetre range:

| `FREE_MIN` | free cells | boundary cells | driver span | model |
|---|---|---|---|---|
| 0.1 | 22 | 32 | 0.0046 m | 24.52 m |
| 0.01 | 37 | 39 | 0.0014 m | |
| 0.001 | 68 | 48 | 0.0070 m | |
| 0.0001 | 139 | 125 | 0.0119 m | |

No trend toward 24.5 m; 2000x short throughout. **"The reduction was clamped by its boundary" is
refuted**, and with it the last version of "the reduction was simply too small".

**This null is not the vacuous kind, and that was checked rather than asserted** - the check
twocell.py never ran on itself:

1. **it moves.** The driver travels 12.741 m (22 cells) and 15.241 m (139 cells) through its
   transient; the largest excursion anywhere is 17.7 m and 98.6 m. It is relaxing, not resting.
2. **it settles in the right place.** The driver's fixed point is **-8.212 m**, against the model's
   own time-mean of **-7.810 m** over the cycle. So the model is ORBITING, by +/- 12 m, a point that
   the continuous physics puts within half a metre and calls STABLE.
3. **the fixed point does not depend on the reduction's own time step** - -8.212 m at dt = 4, 1 and
   0.25 yr.

**One arm is vacuous and is not counted.** Site 2's cell (98,75) PINS at wtd = 0 in the reduction and
stays there, so its 0.0000 span is fixed by construction - twocell.py's defect 1, recurring. Site 2
is UNTESTED here, not exonerated.

### The null holds from EVERY PHASE, and the remover IS engaged

The sweep above starts the reduction from ONE phase - the model's last frame, driver at -20.95 m -
and from there the driver never rises above -3.23 m, so it never touches the surface and never
engages the remover at all. That would have made the null narrow: "stable in the regime that stays
below the surface", which is not the regime the cycle lives in. In the model, three of the 22 free
cells touch the surface during the cycle, the driver among them.

So the reduction was restarted from ten phases spanning the model's cycle, 800 yr each:

| model frame | driver starts at | reduction max | reduction min | settles at | 2nd-half span |
|---|---|---|---|---|---|
| 0 | -19.958 | -2.962 | -19.339 | **-8.212** | 0.0048 m |
| 44 | -6.682 | **0.000** | -16.105 | **-8.212** | 0.0063 m |
| 88 | -0.069 | **0.000** | -17.286 | **-8.212** | 0.0058 m |
| 110 | -0.067 | **0.000** | -17.890 | **-8.212** | 0.0044 m |
| 132 | -0.128 | **0.000** | -18.622 | **-8.212** | 0.0036 m |
| 198 | -24.571 | -4.591 | -24.374 | **-8.212** | 0.0031 m |

(ten phases were run; six are shown, and the other four behave identically.)

Three things follow, and they make this the strongest statement #111 has:

1. **the remover is engaged** - the driver reaches exactly 0.000 from five of the ten phases, so the
   surface cap is active and the null is no longer confined to the sub-surface regime;
2. **the continuous physics CAN make a model-scale swing** - excursions reach -16 to -24.4 m against
   the model's 24.52 m amplitude. What it cannot do is make a SECOND one. The cycle is not beyond
   the reduction's reach in magnitude; it is beyond it in REPETITION;
3. **one fixed point, from everywhere** - -8.212 m from all ten phases, to four figures. The basin of
   attraction covers the entire model cycle, so the model is not orbiting between two attractors or
   riding a marginal one. It is orbiting a single, globally attracting, stable point.

**So the question sharpens.** It is no longer "why does the continuous physics oscillate?" - it does
not, from anywhere. It is: **what re-injects the swing each period?** A damped system that keeps
swinging is being driven. The candidates that remain are exactly the things the reduction does not
have: the model's DISCRETISATION of the nonlinearity (the reduction solves it implicitly to 1e-11
every step), and the removal treated as a ROUTED FLUX rather than a cap (step C) - which is now the
highest-value test, not the third one.

**Where this leaves #111.** The continuous local physics is now exonerated at every domain size
tried, with a trustworthy null, and it supplies the fixed point the model orbits. What remains is the
difference between the reduction and the model: the DISCRETISATION (the reduction solves the
nonlinearity fully implicitly to 1e-11 each step; the model does not), the REMOVAL as a routed flux
rather than a cap (step C), and the SPATIAL resolution (step D). Step B - one-at-a-time subsystem
ablation in the model itself, ~6 min per arm - is next, and is the cheapest way to cut that list.

## THE LAGGED COEFFICIENT IS REFUTED, with a signature (2026-09-24)

`benchmark/chain_numerics/lagged_coefficient.py`. The rebuilt 22-cell reduction, real DEM, shipped
parameters, run two ways that differ in one thing: the transmissivity evaluated at the new head
(solved to 1e-11, what `chain.py` does) against frozen at the step's start.

| T coefficient | dt | span, 1st half | span, 2nd half | verdict | period |
|---|---|---|---|---|---|
| implicit | any | small | ~0 | decays to -8.212 m | - |
| lagged | 1.0 yr | 17.75 m | 0.0000 m | decaying | - |
| lagged | 2.0 yr | 17.48 m | 0.0027 m | decaying | - |
| lagged | 4.0 yr | 18.78 m | 17.04 m | **SUSTAINED** | ~69 yr |
| lagged | 8.0 yr | 28.18 m | 29.15 m | **SUSTAINED** | ~112 yr |

A lagged transmissivity DOES manufacture a sustained, model-scale cycle here, so twocell.py's
finding survives the rebuild and now holds at shipped values on real terrain. It is still not what
the model is doing, for three independent reasons:

1. **it needs a bigger step** - sustained only at dt >= 4 yr, while the model cycles at dt = 1 yr,
   where this mechanism decays to 0.0000 m;
2. **its period tracks dt** - ~69 yr at dt = 4 and ~112 yr at dt = 8, about 17 steps per cycle
   either way. That is a step-size instability, not a physical time scale. The model's 221 yr does
   not move with dt at all (rows 3 and 7 of the excluded table: 4x refinement unchanged, weekly
   against annual agreeing to 0.3%);
3. **the periods do not match** - ~69 yr against 221 yr.

Reason 2 is the one that settles it: the two cycles respond to dt in OPPOSITE directions, so they
cannot be the same phenomenon. This also retires the broader worry that the model's incomplete
nonlinear solve drives the cycle, which tightening the solve 10 000x had already argued against.

## STEP B: SUBSYSTEM ABLATION -- two subsystems exonerated, one implicated, two arms confounded (2026-09-24)

`benchmark/oscillator_ablation/`. Seven arms off the annual-restart config, each changing exactly one
key, 630 yr apiece. Spans are measured over the **second half** of the record, never the whole of it:
an arm that kills the cycle still shows a large whole-record span from the restart transient alone,
and measuring the whole record made `norunoff` -- which flatlines at -3.10 m for its last 480 years
-- score 10.291 m and read as "survives".

**The baseline reproduces the kept run BIT-IDENTICALLY**, max|diff| 0.000e+00 over 631 reports. That
restores the provenance lost when the weekly-zoom run overwrote the original record, and confirms the
run is deterministic.

| arm | site 1 (120,63) | site 2 (98,75) | domain max diff | clean? |
|---|---|---|---|---|
| base | 24.520 m, 222 yr | 9.901 m, 186 yr | - | - |
| `smooth0` storativity smoothing off | 24.520 m, 222 yr | 9.900 m, 186 yr | 1.6e-02 m | **clean** |
| `nodepthtaper` depth taper off | 24.520 m, 222 yr | 9.901 m, 186 yr | **0.000000e+00** | **clean** |
| `etwide` ET sigmoid width 0.1 -> 2.0 | 19.464 m (reduced) | **0.375 m DEAD** | 1.6e+01 m | **clean** |
| `norunoff` runoff_ratio -> 0 | **0.000 m DEAD** | **0.000 m DEAD** | 6.3e+01 m | CONFOUNDED |
| `nosurftaper` surface taper off | **0.961 m DEAD** | **0.000 m DEAD** | 7.9e+01 m | CONFOUNDED |
| `secant` storage form | not run | not run | - | REFUSED |

**Exonerated, cleanly.** Storativity-surface smoothing moves the domain by 1.6 cm and the cycle not at
all, which matters because it sits exactly where the driver turns and had never been tested. The
depth-extinction taper has **exactly zero** effect, to every bit: the ET sigmoid (centre 0.05 m, width
0.1 m) has already driven the evaporative deficit to zero far above the 8 m extinction depth, so the
clamp never binds here. The model's own warning for that arm -- unbounded drawdown in arid cells --
does not apply on this fixture, where P - ET > 0 everywhere.

**Implicated, cleanly: the near-surface ET shape, and DIFFERENTLY at the two sites.** Widening the ET
sigmoid twentyfold changes neither the recharge nor the routed volume (`recharge_direct` and
`runoff_to_surface` are identical to baseline to five figures) and only slightly raises total
evaporation, 9.40e9 -> 9.65e9. It **kills site 2 outright** (9.901 -> 0.375 m) while site 1 survives
at 19.464 m. A single clean key separates the two oscillators. Whatever the mechanism is, site 2
depends on the sharpness of the ET switch at the surface and site 1 largely does not -- which is a
concrete asymmetry to aim the next test at, and the first handle on why the periods differ.

**Two arms killed the cycle but cannot be credited, and the reason is measured, not suspected.**

- `norunoff` does not isolate the routing channel. Zeroing `runoff_ratio` doubles the direct recharge
  (9.83e9 -> 1.97e10) and zeroes the routed volume (2.62e10 -> 0), so the forcing partition changes
  substantially at the same time. Its kill is real but unattributable.
- `nosurftaper` does not isolate the taper -- **but my first reading of it was wrong, and it turns
  out to be the most important arm in the set. CORRECTED BELOW, see "THE DIGITAL SWITCH".**
  `total_evap_removed` is exactly 0.00e+00 for that arm against 9.40e9 for base, and I read that as
  "it removes evaporation entirely". It does not. With the taper off, evaporation is NETTED INTO
  RECHARGE (`src/irf.cpp:340`) instead of being booked as a separate sink, so the ledger column goes
  to zero while the evaporation is still happening.

Both need redesigning to hold the forcing fixed before their kills mean anything.

**`secant` could not be run at all**, and this is a designed refusal rather than a failure:
`dev.storage_form: secant` is refused with `collection.method: active_set`, because the semismooth
exfiltration constraint is enforced inside the residual and needs a b=0 residual path. Testing the
storage form here would require moving the collector too, which is a two-key change and forfeits
comparability.

**What step B adds up to.** The cycle is indifferent to two subsystems that were plausible and are now
excluded, and it is sensitive to the shape of evaporation at the surface. Together with step A -- where
the continuous physics engages the remover, swings 24 m, and still damps -- everything now points at
the surface zone, and at what happens to water there rather than to how the groundwater is stepped.

## THE DIGITAL SWITCH -- the remedy, and WTM ALREADY HAS IT (2026-09-24)

Andy's proposal: drop the taper and switch digitally at the land surface -- one recharge rate below
ground, another above. **That is exactly WTM's taper-off branch** (`src/irf.cpp:336-342`):

    above ground   rech = P - open_water_evap
    below ground   rech = max(0, P - ET)
    then           rech -= runoff_ratio * rech

**It removes the oscillation, and this is confirmed in the MODEL, not only in the reduction.**

| | site 1 | site 2 |
|---|---|---|
| model, shipped taper-on | 24.520 m | 9.901 m |
| **model, `nosurftaper` arm (= the digital switch)** | **0.961 m** | **0.000 m** |
| reduction at the same below-ground rate, 0.060 m/yr | 0.000 m | 0.000 m |
| reduction with a lake reservoir, same rate | 0.000 m | 0.000 m |

**WHY IT WORKS -- and it is not the switch, it is WHO PAYS FOR ET.** Total evaporation is the same
0.10 m/yr under both paths. What differs is which reservoir is charged:

| | reaches the aquifer | runoff keeps |
|---|---|---|
| taper-OFF (digital switch) | `(P-ET)(1-rr)` = **0.060 m/yr** | 0.060 |
| taper-ON (shipped) | `P(1-rr) - ET` = **0.010 m/yr** | 0.110 |

Taper-off meets ET from precipitation BEFORE the runoff split, so both shares shrink. Taper-on lets
runoff skim gross precipitation and then charges the FULL evaporative demand to the water table.
**Six times the difference in net source**, which moves Corsica from 0.060 -- clear of the
0.030-0.040 onset -- to 0.010, deep inside it.

VERIFIED IN THE RUN LEDGER rather than inferred: the `nosurftaper` arm's `recharge_direct` is 0.539
of baseline against the predicted `(P-ET)(1-rr) / P(1-rr)` = 0.545, agreement to 1.2%, and its
`runoff_to_surface` falls by the same factor (0.543) -- which is the signature of ET being taken
before the split rather than after.

**THREE THINGS TO WEIGH.**

1. **The margin is not large.** 0.060 against an onset between 0.030 and 0.040 is a factor of 1.5-2.
   A wetter ET or a higher runoff_ratio would put the digital switch back in the oscillating band.
   This moves Corsica out of the band; it does not remove the band.
2. **Taper-off carries other behaviour** that is not about smoothing: it wipes all surface water
   every step, and the model warns it makes FSM lake formation rank-dependent across MPI counts.
   Those are separate reasons the taper exists and they would need their own answers.
3. **Site 1 is reduced, not eliminated, in the model** -- 0.961 m of residual against 24.520 m. The
   reduction gives 0.000 m at the same rate, so the model retains something the reduction does not.

## IT WORKS ON CORSICA: taper-off + active-set removes the cycle AND KEEPS THE LAKES (2026-09-27)

The combination was impossible before #130 -- the taper-off branch deleted whatever the active set had
collected. Now that the disposal is the collector's decision, it runs. 630 yr annual restart, spans
measured over the SECOND HALF (yr 315-630):

| configuration | site 1 (120,63) | site 2 (98,75) | standing water, final snapshot |
|---|---|---|---|
| taper ON (shipped) | **24.520 m, 222 yr** | **9.901 m, 186 yr** | - |
| **taper OFF + `active_set`** | **0.982 m, ~40 yr** | **0.000 m** | 252 cells, max +79.0 m |
| taper OFF + `discard` | 1.348 m, ~41 yr | 0.000 m | 190 cells, max +35.2 m |

**Site 1 falls by 96% and site 2 dies outright.** The mechanism is the one `constant_source.py`
identified: taper-off meets ET from precipitation before the runoff split, so the aquifer receives
`(P-ET)(1-rr)` = 0.060 m/yr instead of `P(1-rr) - ET` = 0.010, which is clear of the 0.030-0.040
onset. It is the net source that moved, not the switch.

**THE BUDGET CLOSES on the active-set arm**: exact residual 3.7605e+03 against 1.2182e+12 of recharge
-- relative **3.1e-09** -- with 2.1383e+11 of surface removal properly booked. `discard` books
**zero** surface removal by design, because its water is dropped rather than routed.

**WHAT REMAINS, and it is not the same phenomenon.** Both disposals leave ~1 m of motion at site 1
with a ~40 yr period: 4% of the original amplitude and a fifth of the period, present whether the
water is KEPT or DELETED, so it is not about the disposal. It resembles the lakeshore-flicker family
rather than the relaxation cycle. NOT characterised; see [[finding_lakeshore_flicker]].

**AND ONE THING THAT IS WRONG (diagnosed, task #131):** under `discard` the final snapshot still
holds 190 cells of standing water, up to 35.2 m, in a mode defined as "above-surface water is
deleted". **The deletion works; the reported answer does not.** Measured on tests/fsm_consistency with
the pre-FSM table written alongside:

| cycle | POST-FSM (what is saved) | PRE-FSM (after wipe + solve) |
|---|---|---|
| 0 | **0.0000 m, 0 cells** | 5.0000 m, 256 (the IC; no prior step) |
| 1 | 0.6780 m, 16 cells | 0.1488 m, 130 |
| 2 | 0.3299 m, 16 cells | 0.0772 m, 110 |
| 3 | 0.0928 m, 16 cells | 0.0597 m, 109 |

Cycle 0's snapshot is exactly zero and the pre-FSM column never grows, so the wipe fires and nothing
accumulates. The order inside `update()` is **recharge assembly (wipe) -> solve -> FSM -> snapshot**,
so FSM RE-CREATES standing water after the wipe within the same cycle and the snapshot captures it.
The next cycle's wipe removes it; `finalise()` writes the last one, which is never wiped.

**It cannot simply be moved.** The wipe sits inside `else if (arp.wtd(i) > 0)`, and that same test
selects the open-water rate `P - owe` for the cells FSM ponded last cycle -- the trace shows the
coupling is live (cycle 1 saw no ponded cells so `owe` never fired; cycle 2 saw FSM's 16, applied
`P - owe`, then wiped them). Wiping straight after FSM would make open-water evaporation disappear
silently. #130 separated the taper from the collector in the CONFIG; one `wtd > 0` test still does two
jobs in the CODE.

## ET_eff REMOVES THE CYCLE AT BOTH SITES, and it is now the default (2026-12-10)

`evaporation.et_iterated` takes ET out of precipitation BEFORE the runoff split, as taper-off does,
and scales it by the extinction ramp `A(w)` (`benchmark/ET_EFF_DESIGN.md`). Same 630 yr annual
restart, same sites, same window (yr 315-630), measured by `_work_137/analyze.py` and
`analyze_C4.py` (outputs beside them; the directory is gitignored). All arms use `active_set`.

| arm | coupling passes | site 1 (120,63) | site 2 (98,75) | ponded land cells, yr 630 | exact residual / recharge |
|---|---|---|---|---|---|
| A: taper 2 on | 1 | 24.520 m, 221.6 yr | 9.901 m, 186.2 yr | 254 | -5.993e-11 |
| B: taper 2 off | 1 | 0.977 m, 44.3 yr | 0.000 m | 252 | 2.661e-09 |
| C1: ET_eff | 1 | **0.000 m** (wtd -3.579) | **0.000 m** | 254 | 1.255e-09 |
| B4: taper 2 off | 4 | 0.988 m, 44.3 yr | 0.000 m | 254 | 6.611e-09 |
| C4: ET_eff | 4 | **0.000 m** (wtd -3.576) | **0.000 m** | 254 | 4.721e-09 |

Arms A and B reproduce the September rows above (24.520 / 9.901 and 0.982 / 0.000), which is the
known-answer check on the setup. The ~1 m, ~44 yr residual at site 1 that taper-off leaves is gone
under ET_eff, at one pass and at four. C4 is also what Corsica does with the ET keys left out of the
config: since `d0ce3d2` the default is `et_iterated: true`, `surface_transition: false`, and that run
is identical to C4 in all 631 rasters and 630 run-log rows.

The first ET_eff arm (`_work_137/C`) was run before `e87c951` and booked ET on ocean cells; its ET
total and budget residual are wrong, its water table is not (C1 matches it to 1.007e-08 m of water).

**The reduced model agrees.** `benchmark/chain_numerics/ramp_source.py` adds the ramp to
`constant_source.py`'s reduction (report beside it). With the ramp the span is 0.000 m at both sites
for every near-surface source from 0.060 down to -0.040 m/yr and for `d_ext` of 2, 4, 8 and 16 m. A
flat source without the ramp oscillates from 0.040 m/yr down (0.021 m there, 24.581 m at 0.010) and
drains without bound at -0.040.

**Not explained:** why site 1 settles completely under ET_eff when taper-off, with the same order of
operations, leaves ~1 m. The ramp raising the local source at the settled depth is a hypothesis; it
has not been tested.

## THE PLAN FROM HERE (2026-09-24)

The candidate list is now short, and every step below states what result would KILL it. Ordered by
cost x decisiveness, not by how interesting it is.

**Already excluded -- do not re-walk.** Time discretisation (4x refinement, row 3; and 52x, weekly vs
annual, 0.3%); solve convergence (10 000x tighter, row 6); a lagged nonlinear coefficient (same);
collector choice (all three agree to 0.09 m); FSM outlet switching (row 2); the pre-FSM metric (row
1); open-water evaporation magnitude and the ponding allowance (R1/R3 -- but note these are
INCONCLUSIVE rather than refuted, since the cells never reach the surface); the extinction taper (R4);
the reduction's SIZE (three sizes tried, all settle).

### A. Is it the reduction's FIXED BOUNDARY?  (hours, no model runs)

`benchmark/chain_numerics` freezes 19 cells at their measured time-means because they move < 0.1 m.
**Small amplitude is not small influence** -- a boundary moving 0.1 m in phase with the driver can
pump the system, and I verified amplitude, never influence. Sweep `FREE_MIN` 0.1 -> 0.03 -> 0.01 ->
0.003, growing the free set from 13 cells toward the whole island, and watch the driver's span.

  - KILLS IT: the span stays < 0.1 m at every size. Then the continuous physics is exonerated at all
    scales and the answer is in the discretisation or the implementation.
  - CONFIRMS IT: the span climbs toward 24.5 m as the boundary recedes. Then there is a domain size
    at which the local physics does carry the cycle, and the reductions were all simply clamped.

### B. Which SUBSYSTEM?  (~6 min per arm -- the cheapest decisive test available)

The annual restart from the settled state reproduces the cycle in 630 steps / 6 minutes. That makes a
one-at-a-time ablation affordable for the first time. Disable, separately: the storativity surface
smoothing (`solver.smoothing.storativity_surface`, untested and centred exactly where the driver
turns), the ET sigmoid, `runoff_ratio` (half the forcing), the surface-transition taper, and
`dev.storage_form`. Each arm: does the 24.5 m cycle survive?

  - Any arm that kills the cycle localises the mechanism to one code path in one run.
  - All arms survive: the mechanism is in the core groundwater discretisation, not an add-on.

### C. Is the REMOVAL a feedback, or just a sink?  (one code probe + 2 runs)

Removal is NECESSARY (both removers off -> the driver rests ponded at +0.042 m and nothing cycles),
but the reductions model it as a fixed-head cap and they settle. The untested distinction: in the
model, is the removal RATE at the pinned cells constant, or does it oscillate in phase with the
driver? Instrument per-cell removal over one period, then replace the state-dependent clamp with a
FIXED extraction at its own time-mean.

  - KILLS the feedback story: the cycle survives fixed-rate extraction -> removal is a passive sink
    and the cap treatment in the reductions was fair.
  - CONFIRMS it: the cycle dies -> the loop runs THROUGH the remover, which no reduction here has.

### D. Is it the SPATIAL discretisation?  (a day; the one axis never tested)

Every refinement so far has been in TIME. The cycle lives on 687 x 928 m cells with `fdepth` ~5 m and
200-600 m topographic drops between neighbours -- a hillslope resolved by about one cell. Refine the
DEM 2x and 4x and re-run. Note this is not a pure refinement: resampling changes slope, hence
`fdepth`, hence `T`. So the control is to coarsen the refined result back and check it reproduces the
coarse run before comparing cycles.

  - KILLS the physics story: the cycle weakens or vanishes with resolution -> it is a
    spatial-discretisation artefact of an under-resolved hillslope, which would also explain why no
    continuous reduction reproduces it.
  - CONFIRMS it: amplitude and period converge -> it is real physics the reductions keep missing.

**Order: A, then B, then C, then D.** A is nearly free and could dissolve the puzzle; B is cheap and
localises; C tests the one mechanism the reductions structurally cannot express; D is the most
expensive and the most likely to be definitive if A-C all come back null.

## No model change is implied

The behaviour is `dt`-invariant, coupling-invariant, collector-invariant, ponding-invariant, and
solver-tolerance-invariant. Nothing here says the model is computing incorrectly. `--equilibrium` on
corsica reporting "did not settle" is a true statement about this domain at this tolerance.

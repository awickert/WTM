# A thin lake edge is charged a whole step of open-water evaporation

Found 2026-12-18 on GitHub issue 6's fixture, and FIXED the same day (`f7d8c82`, `5652603`): each
lake is solved as one unknown. It was what was left of issue 6 after the flow-directed routing
(`1f2fcc7`). The sections below are in the order things happened; the last ones describe what is
in `src/`.

## In src (2026-12-18)

- `src/lake_evaporation.hpp`: the lake equation and the splitting of lakes, as pure functions.
  Unit tests `src/test_lake_evaporation.cpp` (ten cases).
- Called from the per-pass evaporation update in `src/WTM.cpp`, on rank 0, and scattered.
- `tests/marginal_lake` (8 s) on this fixture. Before and after, steps of 5, 1 and 0.25 yr:
  lake volume 54.57 / 58.83 / 55.49 -> 54.66 / 54.67 / 54.67; spread of per-step evaporation over
  the last 12 steps 0.15 to 0.20 -> at most 1.2e-06. The shallowest ring sits 0.79 of the way from
  the land rate to the open-water rate.
- 1 rank against 4 ranks on the bowl: 7.5e-11 m. All 57 suites pass.
- Corsica is unchanged to 1.1e-11 m (`benchmark/corsica_validation/results_lake_equation.txt`):
  with that example's forcing no lake is marginal, so Corsica shows no harm and tests nothing.
- LIMITS: every step still starts from the either-or rule and is corrected after its first pass,
  so a run capped at one coupling pass does not get the lake equation. A split uses each side's
  own cells. Not yet tried on a real domain that HAS marginal lakes.
- NEXT, Andy's idea (2026-12-18): an EXPANDED FillSpillMerge. The same hierarchy and rules, moving
  rates of change instead of quantities, with the original as the special case of no losses during
  the step. Today's code is that algorithm in pieces around the old one (three FillSpillMerge calls
  per pass plus the lake equation). To be written beside the old one, with two checks: zero losses
  must reproduce the old FillSpillMerge exactly, and with losses it must reproduce the bowl and
  Corsica.

## The fixture

A 16 x 16 bowl with an ocean ring, precipitation 0.5 m/yr, land ET 0.1 m/yr, open-water
evaporation 2.0 m/yr. The lake that forms has 32 cells in five rings, at 92.43, 93.94, 95.15, 96.11
and 96.89 m. A ponded cell loses 1.5 m/yr net and is kept wet by the water routed to the lake.
Config: `bowl_base.yaml`. Numbers: `results.txt`. Each run takes 4 s at a 1-yr step.

## What happens at a 1-yr step

The lake level never settles. It falls by 0.100 m per step for three to six steps and then jumps
by 0.3 to 0.5 m, between about 96.89 and 97.35 m. The bottom of that range is the elevation of the
lake's shallowest ring (eight cells at 96.89 m).

- The budget term that pulses is EVAPORATION and nothing else: 7.1267e+09 m^3 on a falling step,
  5.7793e+09 m^3 on a jump step. The difference is eight cells times 1.9 m, which is the gap
  between the open-water rate and the land rate. Routed inflow, groundwater outflow and ocean
  spill are the same on both kinds of step.
- Inside the jump step (step 297), pass by pass: the step starts with every lake cell at the
  open-water rate. After the second pass eight cells are found not ponded and are moved to the land
  rate (evaporation down by 1.354e+09 m^3, up to 1.98 m at a cell). The step is accepted like
  that. After the last pass the same cells are ponded again (up by 1.347e+09 m^3), and the next
  step starts them at the open-water rate.
- More coupling passes do not help: the swing is 0.31 to 0.60 m at caps of 1, 2, 4, 8, 16 and 40.

## Reading

The evaporation rate of a cell is chosen from whether it is ponded, and that rate is then charged
for the whole step (`et_eff_depth`, `src/WTM.cpp`: open-water rate if `wtd > 0`, else the land rate
times the extinction ramp). The shallowest ring holds a few centimeters to a few decimeters of
water and is charged 1.5 m net. Within a step it therefore dries far below the surface, the next
pass calls it land, it stays wet at the land rate, and the pass after calls it open water again.
The step is accepted on whichever of the two the last pass used. The lake's mean level then depends
on the step: the 300-yr lake volume is 58.8, 55.6 and 54.7 at steps of 1, 0.1 and 0.01 yr.

In the terms of `benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md`: the intention (evaporate this cell as
open water) is taken at one instant and the move runs for the whole step, after the water is gone.

Note on the search: the first cells traced were the 96.11 m ring and the shore outside the lake.
Both behave (always open water; almost always land), which looked like a refutation. The cells
that flip are the 96.89 m ring.

## Andy's proposal, tried as a scratch prototype (2026-12-18)

Andy: make evaporation "another source sink term" with "an internal feedback that it probably will
need to iterate over, so that it changes value where it's high when water is present, lower when it
isn't present, and if it flips in the middle of the time step, it weights itself based on which one
is present. This, I think, is a little bit different than the taper."

Evaporation is already recomputed every coupling pass. The prototype replaces the either-or choice
with: charge as much open-water evaporation as leaves the cell at the surface, never less than the
land rate and never more than the open-water rate. Between the two that is the time-weighted mix.

- **The lake's mean no longer depends on the step:** lake volume 54.8, 54.9, 54.6 at steps of 1,
  0.1 and 0.01 yr (as pushed 58.8, 55.6, 54.7; old routing 90.3, 59.3, 55.2).
- **The lake can now settle, which it could not before.** At a 1-yr step the swing of the lake
  level is 0.28, 0.16, 0.036, 0.024 and 0.0015 m at pass caps of 4, 8, 16, 40 and 100, and at 100
  every step evaporates the same 77.2 cell-m (the shallow ring at 80 % of the open-water rate).
  As pushed, the swing stays at 0.3 to 0.6 m whatever the cap.
- **It converges slowly.** The correction is worked out cell by cell, but FillSpillMerge shares a
  change at one lake cell across the whole lake, so each pass corrects only part of what it aims
  at. Four passes, the default cap, are not enough. NOT SOLVED: a faster update.
- A 5-yr step on this lake (10 m of open-water evaporation per step on 4.5 m of water) is not
  converged at four passes.

Patch: `weighted_evaporation_prototype.patch`. Nothing is in `src/`.

## One equation per lake (scratch prototype 2, 2026-12-18)

A breadth-first literature search (`literature/`) put this first from four directions. After each
pass, each lake's budget for the step is added up: the water in its cells, the water still owed to
them, and the evaporation the pass charged. The lake's level is then the one value at which the
standing water plus the evaporation (open-water rate on cells below the level, land rate above)
equals that budget. Cells are walked in order of elevation. Either the level falls between two
elevations, or it sits on one, and the cells at that elevation take the partial rate that closes
the budget.

On the bowl, at four coupling passes:

| step (yr) | lake volume | swing of the lake level | evaporation per year (cell-m) |
|---|---|---|---|
| 5 | 54.572 | 0.00000 m | 77.20 |
| 1 | 54.581 | 0.00000 m | 77.20 |
| 0.1 | 54.581 | 0.00000 m | 77.20 |
| 0.01 | 54.581 | 0.00000 m | 77.20 |

- The same at pass caps of 2 and 8 (54.605 and 54.581). Budget residual at most 1e-09.
- The lake sits on its shallowest ring (96.889 m against the ring's 96.89 m), and that ring
  evaporates at 1.6 of 2.0 m/yr: the state the cell-by-cell rule needed 100 passes to reach.
- Within a step, the first pass starts from the either-or rule and the lake equation corrects it
  by 1.5 m at a cell; the later passes change it by 3e-03, 3e-03 and 2e-05 m.

LIMITS OF THE PROTOTYPE: one rank only; a lake is taken as a connected set of ponded or
open-water-charged cells; every step still starts from the either-or rule; tried on this one
fixture only. Patch: `lake_equation_prototype.patch`. Nothing is in `src/`.

## A lake that splits (Andy's question, 2026-12-18)

"What happens if a portion of the lake becomes an isolation basin? Or perhaps this is a question
that the depression hierarchy structure already provides a natural answer for."

It does, and the prototype does NOT handle it. The prototype takes a lake to be a connected patch
of ponded cells and gives the whole patch one level. Once the level falls below a sill inside the
patch, the two sides can no longer trade water and each needs its own level and its own budget.

The depression hierarchy is a tree: a merged lake is a parent whose two children are the basins on
either side of an internal sill, and the parent exists only while the water stands above that sill.
So the lake equation belongs on the tree, not on patches:
- Solve the parent as one lake. If its level comes out above the internal sill, it is one lake.
- If it comes out below, the lake has split within the step: solve each child with the budget of
  its own cells. The same test repeats down the tree.
- Going up, a child whose level comes out above its sill spills to its sibling or parent, and their
  budgets join.
That is FillSpillMerge's own bookkeeping with evaporation added to the balance. NOT DESIGNED IN
DETAIL: how the water that crossed the sill while the two sides were joined, earlier in the step,
is divided between them. Taking each side's own cells is the first approximation; the coupling
passes would correct the rest.

Andy also noted that this steps past the question of evaporation and smoothing: there is no taper
and no smoothing width. The partial rate at a lake's edge comes out of the lake's budget.

## Not decided

How evaporation from a cell that is ponded for only part of a step should be charged. Taper 2
(a smooth blend in the solve) was the earlier answer and was withdrawn because it oscillated
(`examples/island_equilibrium/OSCILLATION.md`).

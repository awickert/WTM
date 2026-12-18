# A thin lake edge is charged a whole step of open-water evaporation

Found 2026-12-18 on GitHub issue 6's fixture. NOT FIXED. It is what is left of issue 6 after the
flow-directed routing (`1f2fcc7`).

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

## Not decided

How evaporation from a cell that is ponded for only part of a step should be charged. Taper 2
(a smooth blend in the solve) was the earlier answer and was withdrawn because it oscillated
(`examples/island_equilibrium/OSCILLATION.md`).

# The graph directs flow, not a step: design note

2026-12-18. A proposal for Andy to mark up. Nothing here is built.

## The principle

Andy, 2026-12-18: "we can now think of the graph as directing flow instead of directing a step."

The depression hierarchy says where surface water goes. Today FillSpillMerge also decides, in one
instant per step, how much of that water each depression keeps. The proposal takes that second
decision away from the instant: each depression is offered its routed inflow as a rate through the
step, the groundwater solve decides how much the lake holds, and only what the lake sheds moves on
down the graph.

## Why (measured)

`benchmark/corsica_validation/README.md`. On Corsica the settled water table depends on the time
step: 2.0, 4.7, 9.8 and 17.3 m at the worst cell for steps of 0.5, 1, 2.5 and 5 yr against 0.25 yr,
while the water budget closes. The worst cell is a one-cell lake that leaks about 2.5 m of water
per year. At a 5-yr step FillSpillMerge hands it 11.73 m of water in one call, it keeps the 8.39 m
it has room for at that instant, at least 3.34 m is passed on, and it ends the step dry.

## What exists today (read from the code unless marked)

- **Gathering.** `MoveWaterIntoPits` (`src/fill_spill_merge.hpp`) adds each cell's surface water to
  the leaf depression that cell drains to (`deps[label].water_vol`). Standing water already on the
  table is swept in with it. So the routed inflow per leaf depression is known at that point.
- **Keep or spill.** `CalculateWtdVol` gives each depression its room at that instant (standing
  volume plus empty pore space), and `MoveWaterInDepHier` moves the excess to siblings, parents and
  the ocean. This is the instant decision.
- **Placement.** FillSpillMerge then writes the kept water into the table, level across the lake.
- **Hand-over.** Under `continuous` routing the change FillSpillMerge made is given to the solve as
  a source over the step (`fsm_delta`), not as a jump in the table.
- **Lake ceiling.** Under the active-set collector the solve is constrained by `w <= lake_stage`,
  where `lake_stage` is the lake depth FillSpillMerge last left. Water above it is skimmed and
  routed. NOT YET READ: whether the ceiling can be set to a depression's sill level per cell.

## Two ways to build it

**A. Re-offer within the step.** Keep FillSpillMerge's keep-or-spill and its level placement, but
do not let the excess leave the depression in the first coupling pass. Hold it for that depression.
After the pass's solve has let the lake leak, offer the held water again in the next pass. Spill
downstream only what is still held when the passes stop.

- Smallest change: one held volume per depression, carried across passes of one step.
- Lake surfaces stay level, because FillSpillMerge still places the water.
- The lake absorbs over the step as much as it can leak, if the passes converge. Whether they do,
  and in how many passes, has to be measured. Sixteen passes change nothing today because the spill
  is final after the first.
- A chain of lakes: the downstream lake sees the upstream spill only when the passes stop, so it is
  one step late per link, or the held volumes have to be released pass by pass down the chain.

**B. The sill as the ceiling.** Give the solve each depression's whole routed inflow as a source
and constrain every lake cell by its sill level. The solve holds the lake and sheds the excess as
skim; FillSpillMerge routes the skim onward and no longer decides how much a lake keeps.

- Closest to the principle: one implicit solve decides the lake's water over the step.
- Needs the inflow placed so that a lake of many cells stays level. The solve moves standing water
  sideways only as fast as groundwater, so a source at the pit cell alone would mound. The source
  has to be spread over the lake's cells the way FillSpillMerge spreads it now.
- Needs sill levels per cell from the hierarchy, and merged depressions (two lakes joining into a
  parent) handled in the ceiling.
- A chain of lakes: the skim of one lake is routed in the next pass, so a chain of n lakes needs n
  passes or accepts a lag.

My recommendation: prototype A first. It reuses what exists, it can be measured on the Corsica pit
within a day, and if its passes do not converge that is learned cheaply. B is the cleaner end
state and can follow once A has shown what the answer should be.

## Choices for Andy

1. A, B, or A as a step towards B.
2. A chain of lakes: accept a one-step lag per link, or iterate down the chain within the step.
3. Whether `impulse` routing gets the same treatment or stays as the old method.

## How it will be judged

- The Corsica pit (row 108, column 132) holds its water at a 5-yr step as it does at 0.25 yr.
- The settled Corsica table at 1, 2.5 and 5 yr agrees with the 0.25-yr table; today 4.7, 9.8 and
  17.3 m at the worst cell. A bound has to be chosen once the prototype shows what is reachable.
- Adaptive and fixed stepping agree at 2000 yr; today 0.90 m at the worst cell.
- The water budget and the FillSpillMerge ledger still close (1e-09 and 1e-10 today).
- A new required suite: a leaky perched lake on a small fixture, settled at two step sizes.
  It must fail on today's code.

## Cost

Every golden reference with lakes moves. `lake_fill`, `coupling_iteration`, `multilake`,
`fsm_cascade` and `fsm_fullness` assert things about FillSpillMerge's keep-or-spill and will need
re-reading. The Corsica runs take 1.5 to 10 min each on one core.

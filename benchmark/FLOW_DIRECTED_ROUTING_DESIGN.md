# The graph directs flow, not a step: design note

2026-12-18. Written as a proposal; BUILT the same day (see the next section).

## What was built (`1f2fcc7`, `57f187c`)

Andy asked to move ahead aggressively: assume the method is better, put it in, stop when something
breaks, then decide whether the test or the method is wrong. `routing: continuous` now works as
follows, with no switch.

- **Intention.** Each coupling pass, FillSpillMerge is offered ALL the surface water the step has
  produced so far, on the table as it would stand had none of this step's placements been
  delivered. Its answer is the whole step's placement. FillSpillMerge's code is untouched, so the
  hierarchy still says where water goes, and its leveling and merging still apply.
- **Move.** The solve receives the placement as a source through the step. Between passes it
  receives the CHANGE in the placement. A lake that leaked what it was given shows room for it
  again at the next pass, so it is never limited to one instant's room.
- **Carried to the next step.** The part of the placement that the offer caused, as a rate
  (rescaled to the new step length), plus the water not yet delivered, as before.
- **Reported.** The solve's table with the undelivered water on it, leveled by FillSpillMerge.

This is nearer to the "withdrawn" re-offering idea below than to the sill-as-ceiling design: the
keep-or-spill is still FillSpillMerge's, but it is made against the whole step, leak included, and
iterated to agreement, so no lake is held to an instant. It was the version that could be built
and measured in a day, and it reuses FillSpillMerge for the two hard parts (level surfaces,
merging). Whether to go further, to fluxes passed down the graph with the solve holding each lake
at its sill, is open and no longer urgent.

Measured on Corsica (`benchmark/corsica_validation/results_prototype.txt`): settled table at a
5-yr step against 1 yr, 15.67 m -> 1.3e-03 m; adaptive against fixed, 0.90 m -> 1.4e-03 m; 1 rank
against 4, 7.3e-02 m -> 2.8e-06 m; adaptive steps over 2000 yr, 1863 -> 624; budget 8e-09 at worst.
All 56 suites pass; `tests/multilake` was re-pointed and now fails on the old method.

Known limits: with ONE coupling pass the lagged error is up to 3.5 cm on `tests/multilake` and is
not monotone in the step (it falls again at short steps; two passes remove it). Water still
cannot stall between two lakes. `impulse` routing is unchanged.

The rest of this note is the proposal as written before the build.

## The principle, in Andy's two objects

Andy, 2026-12-18: "we can now think of the graph as directing flow instead of directing a step,"
and: "I like to think about the idea of the intention to move, and then the actual move happening
over time."

1. **The intention to move.** Where surface water is to go and at what rate: for each depression,
   the rate at which water is to arrive, and where its water is to go next if the lake fills. The
   depression hierarchy and FillSpillMerge's gathering produce this. It is a plan. It moves nothing.
2. **The move, happening over time.** Through the step, water arrives in each depression at the
   intended rate. The lake answers as it will: it leaks, it rises, it may reach its sill. Water
   that reaches the sill moves on along the intended link, also over time.

Today the two are one act. FillSpillMerge decides and moves in the same instant, once per step,
and a lake can take only what it has room for at that instant.

(The first version of this note used "routes" for both objects at once and offered, as its first
option, to keep the instant move and repeat it within the step. That is not this idea, and it is
withdrawn below.)

## Why (measured)

`benchmark/corsica_validation/README.md`. On Corsica the settled water table depends on the time
step: 2.0, 4.7, 9.8 and 17.3 m at the worst cell for steps of 0.5, 1, 2.5 and 5 yr against 0.25 yr,
while the water budget closes. The worst cell is a one-cell lake that leaks about 2.5 m of water
per year. At a 5-yr step FillSpillMerge hands it 11.73 m of water in one call, it keeps the 8.39 m
it has room for at that instant, at least 3.34 m is passed on, and it ends the step dry.

## What exists today, sorted into the two objects (read from the code unless marked)

**Intention.**
- `MoveWaterIntoPits` (`src/fill_spill_merge.hpp`) adds each cell's surface water to the leaf
  depression that cell drains to. The inflow per leaf depression is known at that point.
- The hierarchy holds, for each depression, where it overflows to and at what elevation.

**Move.**
- `CalculateWtdVol` and `MoveWaterInDepHier` settle, in one instant, how much each depression keeps
  and push the rest to siblings, parents and the ocean.
- FillSpillMerge writes the kept water into the table, level across the lake.
- Under `continuous` routing that kept water reaches the solve as a source over the step. So the
  last leg of the move already happens over time; the keep-or-spill before it does not.
- Under the active-set collector the solve is constrained by `w <= lake_stage`, the depth
  FillSpillMerge last left, and water above it is skimmed. NOT YET READ: whether that ceiling can
  be a depression's sill level per cell.

## The design, in those terms

- **Intention.** Once per step, FillSpillMerge gathers the surface water and reports, for each
  depression, its inflow as a rate over the step, the cells of the lake it would fill, its sill
  level, and the depression its overflow goes to. It moves no water.
- **Move.** The solve receives each depression's inflow as a source through the step, spread over
  the lake's cells so that the surface stays level, and is constrained by the sill level. The lake
  leaks, rises or falls as the solve finds. What the solve sheds at the sill is the overflow.
- **Overflow follows the intention.** The overflow of a depression becomes the inflow of the
  depression the plan names, as a rate, within the same time step.

## Which of three things it is

Andy asked on 2026-12-18 whether the method (1) uses FillSpillMerge and turns the result into a
source term, (2) effectively runs FillSpillMerge constantly, in a linearized form between two time
steps, or (3) is a pre-solved FillSpillMerge spaced out along a known path, whose water might not
get as far as the instant version thought.

- It is BUILT like (3), with one correction: the PATH is pre-solved, the AMOUNTS are not. The
  hierarchy fixes which depression drains to which and over what sill. How much each lake holds and
  passes on is found by the solve as the step goes by. Water can stop short.
- It APPROXIMATES (2). Run with ever shorter steps, today's instant FillSpillMerge tends to one
  answer; the Corsica tables converge towards it. The design aims at that answer with long steps.
  Within a step the inflows are constant rates, which is the linearization.
- It is NOT (1). (1) is today's `continuous` routing: FillSpillMerge settles the amounts in an
  instant and the result is handed over as a source.
- A limit, stated: the move is from lake to lake, not from cell to cell. Runoff still reaches its
  own lake from the hillslope within the step, with no loss on the way. Water can stall at a lake;
  it cannot stall along the stream between two lakes.

## What this does to FillSpillMerge

Andy, 2026-12-18: "This therefore is splitting fill spill merge. Instead of an instantaneous
change, it is turning into a set of fluxes which are dependent on what happens upstream."

- **Kept:** the gathering of surface water to depressions, and the graph.
- **Replaced by fluxes:** fill, spill and merge as one instantaneous act.
- **The fluxes are coupled down the graph.** A depression's inflow is its own gathered runoff plus
  the overflow of the depressions upstream of it, and an upstream depression overflows only once
  the solve has it at its sill. So the fluxes have to be worked out from upstream to downstream.
- **Merge is the hard part.** When two neighboring depressions both fill, they become one lake with
  a higher sill. As a flux this means the ceiling of both changes during the step. NOT DESIGNED.

## A physical consequence: water can stall on the way down

Andy, 2026-12-18: with the impulse "we might fill everything all the way to downstream. But with
the flux approach, we might stall out with evaporation taking over and or otherwise running out of
water before getting all the way downstream."

- Depressions fill from upstream to downstream, and each takes real time to reach its sill.
- A lake that leaks or evaporates as fast as water arrives never overflows, and everything below it
  gets nothing from it. Closed basins and losing chains come out of the fluxes by themselves.
- The instant version errs the other way: what a lake cannot hold at that instant goes on at once.
  Measured on Corsica, the share of recharge leaving by surface spill to the ocean rises with the
  step (0.8853, 0.8860, 0.8868 at 1, 2.5 and 5 yr), and the worst pit passes on at least 3.34 m of
  water per 5-yr step that it could have absorbed.
- It bears on choice 1 below. The time a chain takes to fill should come from the lakes' volumes
  and rates, so a lake's overflow must reach the next lake within the same time step and not one
  step later.

## Withdrawn: re-offering within the step

Keep FillSpillMerge's instant keep-or-spill, hold the excess, and offer it again after each
coupling pass. It is a smaller change, but it is the instant move repeated, not a move over time,
and I no longer recommend it. It stays here only as the fallback if the design above proves too
large.

## Choices for Andy

1. DECIDED 2026-12-18 (Andy: "I'm glad that you say no lag"): a lake's overflow reaches the next
   lake down within the same time step. The alternative would have been to compute the overflow in
   one step and deliver it to the next lake in the following step; that is not wanted. The cost is
   that the step is solved again for each lake in a chain, since a lake's overflow is known only
   after the solve.
2. How the inflow is spread over a lake of many cells: as FillSpillMerge would place it at that
   instant, or by another rule that keeps the surface level.
3. Whether `impulse` routing gets the same treatment or stays as the old method.

## How it will be judged

- The Corsica pit (row 108, column 132) holds its water at a 5-yr step as it does at 0.25 yr.
- The settled Corsica table at 1, 2.5 and 5 yr agrees with the 0.25-yr table; today 4.7, 9.8 and
  17.3 m at the worst cell. A bound has to be chosen once a prototype shows what is reachable.
- Adaptive and fixed stepping agree at 2000 yr; today 0.90 m at the worst cell.
- The water budget and the FillSpillMerge ledger still close (1e-09 and 1e-10 today).
- A new required suite: a leaky perched lake on a small fixture, settled at two step sizes.
  It must fail on today's code.

## Cost

Every golden reference with lakes moves. `lake_fill`, `coupling_iteration`, `multilake`,
`fsm_cascade` and `fsm_fullness` assert things about FillSpillMerge's keep-or-spill and will need
re-reading. The Corsica runs take 1.5 to 10 min each on one core.

## The next piece: an extended FillSpillMerge (Andy, 2026-12-18)

Not built. Andy's statement of it:

"I believe that a generalized fill-spill merge algorithm would separate the routing of water from
the moving of water. In so doing, it could also not just move water laterally, but move water in
and out, deciding to send it upwards to evaporation, or perhaps downwards into the ground. Of
course, it will not have internal rules to do that. Evaporation can be prescribed, and groundwater
interactions can be coupled, or I suppose prescribed. Then, the current fill-spill merge is a subset
of the extended fill-spill merge. If this extended fill-spill merge can be built, this could be one
of the pieces on which the water table model becomes based."

What that fixes about its shape:
- ROUTING (where water goes) is the depression hierarchy and is separate from MOVING (how much, and
  over what time).
- Each depression carries a water budget over the step, with LATERAL terms (inflow, overflow to the
  next depression) and VERTICAL terms (up to evaporation, down to the ground).
- The algorithm has no physics of its own for the vertical terms. They are handed to it: evaporation
  prescribed (a rate on the wetted area), groundwater exchange coupled to the solve or prescribed.
- With every vertical term zero and all the water arriving at once, it is the current
  FillSpillMerge. That is the first test.

Where today's code already is: `src/lake_evaporation.hpp` is the vertical-upward term for one lake
(level from budget, partial rate at the edge, splitting at an internal sill), and the whole-step
placement in `src/WTM.cpp` is the lateral term iterated against the solve. They sit around the old
FillSpillMerge, which is called three times per coupling pass.

DEFERRED by Andy on 2026-12-18: "this need not be done right now, especially if we want to make
sure to keep our progress on the water table model stable. As long as it seems like we will not be
sinking too much cost into keeping the current fill-spill merge, we can save our current progress
and keep on marching forward and link it to a generalized fill-spill merge later."
The cost of keeping the current one, as measured so far: three FillSpillMerge calls per coupling
pass, which made a step about 20 % more expensive on four ranks on Corsica (0.070 s to 0.084 s per
step) while the run as a whole was 2.27 times faster. Not measured on a large domain. Nothing built
today stands in the way of the swap: the lake equation is a separate set of pure functions, and the
placement logic is in one place in `src/WTM.cpp`.

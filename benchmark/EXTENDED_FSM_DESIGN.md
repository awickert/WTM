(2026-12-26: files renamed: lake_network.hpp -> extended_fsm.hpp, lake_path.hpp ->
extended_fsm_one_lake.hpp, lake_parts.hpp -> extended_fsm_parts.hpp, extended_fsm.hpp ->
fsm_on_cells.hpp, so `extended_fsm.hpp` here is now src/fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME,
UNITWORK -> EFSMUNIT. 'The walk' here is FillSpillMerge's walk of the depression hierarchy, not the
lake walk, which is now called the extended FSM.)

STATUS: DRAFT FOR ANDY'S MARKUP

# The extended FillSpillMerge: design note

2026-12-18. A design for Andy to mark up. Nothing here is built. It follows
`benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md`, which holds Andy's statement of the idea and his
decision to defer the build. Numbers quoted here are already recorded in the repository; the file
is named each time. Line numbers are those of commit `aa453c3`.

## 1. What it is

Andy, 2026-12-18 (`FLOW_DIRECTED_ROUTING_DESIGN.md`, "The next piece"):

> "I believe that a generalized fill-spill merge algorithm would separate the routing of water from
> the moving of water. In so doing, it could also not just move water laterally, but move water in
> and out, deciding to send it upwards to evaporation, or perhaps downwards into the ground. Of
> course, it will not have internal rules to do that. Evaporation can be prescribed, and groundwater
> interactions can be coupled, or I suppose prescribed. Then, the current fill-spill merge is a
> subset of the extended fill-spill merge."

And earlier the same day: "This is following the same set of rules and same hierarchy, but instead
of moving quantities of water, it is moving rates of change."

So the extended algorithm has four parts, and it owns only the first two.

| part | what it is | who owns it |
|---|---|---|
| ROUTING | where water goes: the depression hierarchy, built once from the terrain | the algorithm |
| BOOKS | one water budget per depression over the step: what came in, what it holds, what left | the algorithm |
| LATERAL terms | inflow gathered from the cells, overflow across a sill to the next depression | the algorithm computes them |
| VERTICAL terms | up to evaporation, down to the ground | handed in from outside |

It holds no physics for the vertical terms. Evaporation is prescribed as a rate on wet area and a
rate on dry area. Groundwater exchange is prescribed, or supplied by the groundwater solve.

The current FillSpillMerge is the special case with every vertical term zero and all the water
arriving at one instant. That sentence is also the first test (section 8).

In the terms of `FLOW_DIRECTED_ROUTING_DESIGN.md`: ROUTING is the intention to move, and the BOOKS
kept over the step are the move happening over time.

## 2. The interface

A sketch a C++ author could start from. Names are placeholders. The algorithm is a pure function:
no PETSc, no MPI, no I/O, like `src/lake_evaporation.hpp`.

**Given once (from the terrain, unchanged between calls):**

```cpp
// The hierarchy as it is today: richdem::dephier::DepressionHierarchy<elev_t> (src/dephier.hpp).
// Per depression it already holds parent, lchild, rchild, odep, geolink, out_cell, out_elev,
// pit_cell, pit_elev, dep_vol, dep_area, cell_count, ocean_parent, ocean_linked.
// Per cell: label (the leaf the cell drains to) and final_label (see section 3).
```

**Given per call, per CELL** (row-major arrays, as `arp` holds them):

```cpp
struct CellInputs {
  const double* z;          // ground elevation (m)
  const double* area;       // cell area (m^2)
  const double* porosity;
  const double* w;          // water table at the start of what is being booked (m; > 0 is standing water)
  const double* arriving;   // water arriving at the cell over the step, as a depth (m): skim, runoff share
  const double* evap_wet;   // evaporation over the step if the cell is under water (m)
  const double* evap_dry;   // evaporation over the step if it is not (m)
  const double* to_ground;  // exchange with the ground over the step (m; + is water leaving downward);
                            // zero, prescribed, or the solve's last answer
};
```

**Returned per DEPRESSION:**

```cpp
struct DepressionBooks {
  double level;         // water level (m), or NaN if it holds no standing water
  double held;          // water it holds at the end (m^3), not counting its children's own
  double inflow;        // gathered from its cells (m^3)
  double from_upstream; // overflow received (m^3)
  double overflow;      // sent across its sill (m^3), and to which depression
  double up, down;      // evaporation and ground exchange over the step (m^3)
  enum { DRY, PARTLY_FULL, AT_SILL, MERGED_INTO_PARENT } state;
};
```

**Returned per CELL:**

```cpp
struct CellOutputs {
  double* placed;       // change in the cell's water over the step from the lateral terms (m): the
                        // source the solve receives
  double* evap;         // evaporation charged over the step (m): evap_wet, evap_dry, or in between
  double* level_above;  // lake level minus ground elevation (m), 0 off lakes: the solve's ceiling
};
```

Per depression is everything that is a budget. Per cell is everything the solve needs back. The
solve never sees a depression, and the algorithm never sees a head.

## 3. The algorithm on the tree

### What the hierarchy already provides (read from the code)

- **The tree.** `parent`, `lchild`, `rchild` (`src/dephier.hpp:98-117`). A parent exists for two
  neighbors that share a sill; it is in use only while the water stands above that sill.
- **The sill and where the overflow goes.** `out_elev`, `out_cell`, `odep` (the depression it
  overflows into) and `geolink` (the leaf at the bottom of `odep`, where the overflow enters)
  (`src/dephier.hpp:95-108`).
- **Capacity above ground.** `dep_vol`, the volume below the sill including the children, and
  `dep_area` (`src/dephier.hpp:131-134`, filled at `:862-898`).
- **Each leaf's cells, sorted by elevation.** `my_cells` is filled for leaf depressions as the
  priority flood reaches each cell, lowest first (`src/dephier.hpp:534-539`). `FillAFullDepression`
  relies on that order (`src/fill_spill_merge.hpp:1417`).
- **Which depression first floods a cell.** `final_label` is the leaf the cell drains to, walked UP
  the tree until the cell lies at or below that depression's sill (`src/dephier.hpp:835-840`). The
  cells whose `final_label` is in a node's subtree are exactly the cells under water when that node
  is full.
- **The walk.** `MoveWaterInDepHier` visits ocean-linked depressions, then both children, then the
  node itself (`src/fill_spill_merge.hpp:747-770`), so children are settled before their parent.
  `OverflowInto` carries excess along `geolink`, then `odep`, then `parent`
  (`src/fill_spill_merge.hpp:1088-1230`), with a jump table to shorten repeated paths.
- **Level from volume.** `FillDepressions` floods outward from the pit in order of elevation until
  the cells reached can hold the water, filling each cell's empty pore space as it goes
  (`src/fill_spill_merge.hpp:1476`); `DetermineWaterLevel` then gives the level
  (`src/fill_spill_merge.hpp:1739`).

**A correction to the main session's account.** While building the lake equation it was said that
the hierarchy's stored labels "are the static top-level ones, not the current lake", and lakes were
therefore rebuilt as connected patches of ponded cells. The first half is not what the code does.
`final_label` is static, but it is the SMALLEST depression that holds the cell below its sill, not
the top one (the header comments at `src/dephier.hpp:309` and `src/fill_spill_merge.hpp:563-566`
say "highest", loosely). Together with the tree it gives every node's cell set directly. The patches
are not needed.

### What is missing

- **A cell list for a parent.** Only leaves carry `my_cells`. A parent's cells below its sill are
  the union of its subtree's leaf lists, cut at its `out_elev`. The sorted order has to be merged, or
  the priority flood rerun as `FillDepressions` does today.
- **Any notion of a split.** There is none, and none is needed today: every call starts from nothing
  (`ResetDH`, `src/fill_spill_merge.hpp:1792`), sweeps all standing water back to the leaf pits
  (`MoveWaterIntoPits`, `:323`) and fills again from the bottom. A lake that should be two lakes
  simply comes out as two. The extended algorithm keeps this property (below).
- **A sink that depends on the level.** Capacity is a fixed number per depression (`wtd_vol`,
  `CalculateWtdVol`, `:541`), and "full" is `water_vol >= wtd_vol`. With evaporation charged on wet
  area, how much a depression can take depends on where its level ends.
- **Per-depression fluxes as outputs.** `water_vol` is overwritten as the walk goes; what crossed
  each sill is not kept.

### The walk

The same post-order walk as today. At each node, one solve.

1. **Gather.** Each cell's `arriving` water and its standing water go to its LEAF, as now
   (`MoveWaterIntoPits`). Each leaf starts with the budget of its own cells.
2. **Solve the node** (section 4): find the level at which the node's budget balances, with
   evaporation and ground exchange charged according to which cells are under water at that level.
3. **If the level is at or below the node's sill:** the node keeps its water. Done.
4. **If the level would be above the sill:** the level is the sill. The node keeps what a full node
   holds and loses at that level; the rest is overflow, sent to `geolink` of `odep` and added to
   that leaf's budget. That leaf is solved again.
5. **If the neighbor is full too:** both budgets go to the parent, which is solved on the cells of
   both, with the sill between them under water. This is the merge.
6. **A split needs no step of its own.** Each call builds the configuration from the leaves up. A
   lake that was one lake last step and no longer has the water to stand above its internal sill is
   never merged: its two children are solved, neither fills, and each keeps the water of its own
   cells. See open question 1 for the water that crossed the sill while they were joined.
7. **A chain of lakes** is step 4 repeated: the overflow of one is the inflow of the next, inside
   the one call. A lake that evaporates or leaks all it receives never reaches its sill, and
   everything below it receives nothing from it. That is the stall Andy described
   (`FLOW_DIRECTED_ROUTING_DESIGN.md`, "A physical consequence").

One thing changes in kind. Today a depression that is full stays full for the rest of the call, so
the walk can finish a subtree and never return. With level-dependent losses, water arriving at a
parent raises the level, wets more area and raises the loss. The unit test in
`src/test_lake_evaporation.cpp` ("random lakes ... rise with more water") shows that the level of a
single lake never falls when its budget grows. UNVERIFIED for the tree as a whole: that the walk
still terminates after one pass over each node when overflow re-enters a neighbor that was already
solved. This is the first thing to prove or to test (section 9, stage 1).

## 4. Where the lake equation sits

**It is the per-node solve itself.** It is not a separate stage, and it is not a special case of
something larger. The solve at each node of the tree IS a lake equation; the current
FillSpillMerge's "water level equation" (`DetermineWaterLevel`, `src/fill_spill_merge.hpp:1739`) is
the special case of it with every vertical term zero.

The reasoning. Both answer the same question for one body of water: given what it has, at what
level does it stand? Both walk the cells in order of elevation. FillSpillMerge asks for the level
at which the cells under water hold the volume. `src/lake_evaporation.hpp` asks for the level at
which the cells under water hold the volume AND the losses, charged by which cells are under water,
have been paid. Set the losses to zero and the second question is the first.

So the generalized node solve is one monotone equation in one unknown, the level h:

    water held at level h  +  losses(h)  =  the node's budget

- "Water held" rises with h: the hypsometry.
- "Losses" rise with h in jumps: each cell that goes under water switches from `evap_dry` to
  `evap_wet`, and takes or gives its ground exchange.
- The left side therefore rises with h and jumps upward at cell elevations. There is one answer.
  Either h lies between two elevations, or h sits ON one and the cells there take the partial rate
  that closes the budget. That is the result `src/lake_evaporation.hpp` already gives
  (`solve_lake_level`, line 65), and the reason no taper or smoothing width is involved.

**Leveling is not a separate act either.** A node has one level. The water placed on each cell is
whatever brings that cell to the level, which is what `BackfillDepression` does today
(`src/fill_spill_merge.hpp:1699`). The third FillSpillMerge call of today's coupling, the one that
levels the reported table (`src/WTM.cpp:1117`), exists only because the table of record and the
level are worked out in different places. In the extended algorithm they come from the same solve.

**The hypsometry is the shared data.** Level as a function of volume, by sorted elevation, is what
`FillDepressions` builds on the fly with a priority flood, and what `solve_lake_level` builds by
sorting its cells. In the extended algorithm it is built once per node per call and used for both
the water held and the losses.

**Four things the lake equation of today does differently from a node solve, to be reconciled:**

1. **Its cells.** It works on connected patches of ponded or open-water-charged cells
   (`solve_lakes_on_grid`, `src/lake_evaporation.hpp:143`; the candidates are chosen in
   `src/WTM.cpp:552` onward). A node solve works on the node's cells from the tree (section 3).
2. **No sill.** It has no upper bound on the level and no overflow. A node solve stops at
   `out_elev` and reports the excess.
3. **Pore space.** FillSpillMerge adds a cell's empty pore space to the water needed only when the
   flood reaches that cell (`src/fill_spill_merge.hpp:1476` onward). The lake equation sums the
   budget of EVERY candidate cell before it starts, including the deficit of cells that end up dry
   (`src/lake_evaporation.hpp:90`). So a dry edge cell standing well below the surface lowers the
   lake's budget although the lake never reaches it. On the bowl of `tests/marginal_lake` the edge
   cells sit within millimeters of the surface and it does not show. UNVERIFIED: that it matters
   anywhere; it has not been measured. In a node solve the deficit of a cell enters as a jump at
   that cell's elevation, which keeps the equation monotone.
4. **No downward term.** It knows evaporation only.

## 5. The coupling with the groundwater solve

**Today, per coupling pass** (`src/WTM.cpp`, `couple_surface_and_recharge` at 895 and
`update_et_eff_for_next_pass` at 541; described in `FLOW_DIRECTED_ROUTING_DESIGN.md`, "What was
built"):

| call | what it is for | where |
|---|---|---|
| FillSpillMerge with nothing offered | what merely rearranges standing water, so it is not carried forward as a rate | `:986` |
| FillSpillMerge with the whole step's offer | the step's placement | the main call |
| FillSpillMerge on the table of record | leveling what is reported | `:1117` |
| the lake equation | evaporation per lake | `:552` |

**With the extended algorithm, per coupling pass: one call.** It is given the table without this
step's placements, the whole step's arriving water, the evaporation rates and the ground exchange,
and it returns the placement, the evaporation and the level together.

- The second row is the call itself.
- The fourth row is inside it (section 4).
- The third row is gone (section 4, leveling).
- The first row is gone if the books separate "arrived this step" from "was already standing",
  which they do: `inflow` and `from_upstream` are reported apart from `held`.

**What it settles exactly, with no iteration:** where the step's water goes; how much each
depression keeps; the overflow down a chain of lakes; the evaporation of each lake including a
partial edge; merges and splits; the level surface of every lake.

**What still needs coupling passes:** the exchange with the ground. A lake leaks through the
groundwater solve, and the leak depends on the lake's level, which depends on the leak. On Corsica
the worst pit leaks about 2.5 m of water per year (`benchmark/corsica_validation/README.md`), far
more than it can hold. The extended algorithm can be handed the solve's last answer for that leak
and will keep the books right for it, but the answer has to come from the solve, pass by pass. This
note does not claim fewer passes for a leaky lake than today. See open question 4.

**Carried from one step to the next.** Today: the placement the offer caused, as a rate; the water
still owed; the lake ceiling with its last rise (`FlowPlacement`, `src/WTM.cpp:489`; the guess at
`:1780`, the ceiling at `:1804`). With the extended algorithm the same three things, kept per
depression where they are budgets (inflow rate, evaporation, ground exchange, level) and per cell
only where the solve needs them. Two limits recorded today would go away, because the first pass of
a step would start from the last step's per-lake rates instead of the either-or rule
(`benchmark/marginal_lake_evaporation/README.md`, "In src", LIMITS): the step that starts wrong and
is corrected after its first pass, and the run capped at one coupling pass that never gets the lake
equation.

## 6. Conservation and the two counts of stored water

FillSpillMerge counts stored water with a sharp corner at the land surface: depth above it,
porosity times depth below. The solve counts it with `storedVolume()`, the same corner rounded over
`solver.smoothing.storativity_surface`. The rounded count is larger by up to 3.75 mm at the surface
for a porosity of 0.25 (`benchmark/impulse_storage_measure/README.md`).

**The extended algorithm keeps its books in the sharp count**, as FillSpillMerge does. The reasons:
the hierarchy's volumes (`dep_vol`) are geometric and sharp; a level surface is exact only in that
count; and zero vertical terms must reproduce the current FillSpillMerge exactly.

**The conversion stays at the boundary with the solve, in the two places it is today:**

- What the solve is handed is a VOLUME in the sharp count, and the solve stores it in its own count
  (`419c76e`; `src/WTM.cpp`, "MEASURED IN FILLSPILLMERGE'S OWN VOLUME").
- A table that is written for the solve or for the report is written through
  `wtdFromStoredVolume()` (`ff4cf75` for `impulse`; `src/WTM.cpp:1117` for the report).

One inconsistency to remove on the way: the lake equation of today reads each cell's water in the
ROUNDED count (`storedVolume(w) - storedVolume(0)`, `src/WTM.cpp:552` onward) and counts standing
water in the sharp one (`src/lake_evaporation.hpp:100-102`). Inside the extended algorithm
everything is sharp.

The check is the one that exists: per call, what the solve is handed equals what arrived less what
went to the ocean, up and down (the `FSMLEDGER` line; 1e-10 of the water in on Corsica,
`benchmark/corsica_validation/README.md`). The ledger gains two columns, up and down.

## 7. Parallel

It runs on rank 0, as FillSpillMerge does, on the gathered table. Nothing in this design changes
that.

What changes is the amount of serial work per coupling pass: one walk of the tree instead of three
FillSpillMerge calls plus the lake equation. On Corsica, four ranks, today's three calls made a
step cost 0.084 s where it cost 0.070 s, in a run that was 2.27 times faster overall
(`benchmark/corsica_validation/results_clean_timing.txt`). Before today FillSpillMerge was 0.142 %
of run time at 384,703 cells on 8 ranks (`benchmark/esquibel/FSM_COST.md`).

To be measured, none of it known:
- The serial share per pass on a large domain, before and after.
- The cost of a parent's sorted cell list (a merge of its leaves' lists, or a priority flood) for
  the largest depressions.
- Whether subtrees that do not exchange water in a call can be solved independently. They can in
  principle; whether it is worth anything depends on the first measurement.

## 8. Tests

**Two that need no judgment.**

1. **The subset test.** With `evap_wet = evap_dry = 0`, `to_ground = 0` and all the water arriving
   at once, the extended algorithm gives the table the current FillSpillMerge gives, on every
   fixture in `tests/` and on the existing unit ledger (`src/test_fsm_water_ledger.cpp`). "The
   same" means to round-off; the bound comes from running it, not from this note.
2. **The reproduction test.** With losses, it reproduces what is in `src/` today:
   `tests/marginal_lake` (lake volume 54.66 / 54.67 / 54.67 at steps of 5, 1 and 0.25 yr, the
   shallowest ring 0.79 of the way from the land rate to the open-water rate) and the Corsica
   results (5-yr against 1-yr step 1.3e-03 m, adaptive against fixed 1.4e-03 m;
   `benchmark/corsica_validation/results_prototype.txt` and `results_lake_equation.txt`).

**Unit tests on the tree,** pure functions on hand-built hierarchies, in the manner of
`src/test_lake_evaporation.cpp`:

- fill: one depression, level between two elevations; level on an elevation (partial rate);
- spill: a depression at its sill passes the excess on, and the books show how much;
- merge: two neighbors both at their sill become one lake with one level;
- split: the same two with less water come out as two lakes with two levels;
- a chain of three lakes, each overflowing into the next, in one call;
- a chain that stalls: the middle lake evaporates all it receives and the last one stays empty;
- every case: the books close (in = held + overflow + up + down), and more water never lowers a
  level.

## 9. A staged plan

**Stage 0 (no code in the model).** A pure-function prototype of the node solve and the walk, with
the unit tests above and the subset test against the current FillSpillMerge on the existing
fixtures. Blast radius: none; new files only. STOP if the subset test cannot be met to round-off:
that would mean the walk differs from FillSpillMerge in a way this note has not seen.

**Stage 1.** Use it in place of the lake equation only: the model keeps its three FillSpillMerge
calls, and evaporation comes from the node solve on the tree's own cells instead of patches. Blast
radius: `tests/marginal_lake`, `default_transient` in `tests/golden` (the one case the lake
equation moved, by 1.7e-05 m; `9ddb13b`), the unit tests. STOP if `tests/marginal_lake` gets worse.

**Stage 2.** Replace the three calls with the one. Blast radius: every suite with lakes
(`lake_fill`, `multilake`, `fsm_cascade`, `fsm_fullness`, `fsm_exit_path`, `coupling_iteration`,
`marginal_lake`), every golden case with surface water, the changelog, and
`FLOW_DIRECTED_ROUTING_DESIGN.md`. A clean timing on Corsica before and after. STOP if the settled
Corsica table moves from today's by more than the differences recorded today between step sizes
(1.3e-03 m), without an explanation.

**Stage 3.** The downward term coupled more tightly than pass by pass, if open question 4 says so.
Not designed here.

`impulse` routing and the current FillSpillMerge stay in the tree through every stage, as the old
method and as the reference for the subset test.

## 10. Open questions for Andy

1. **Water that crossed a sill before a lake split.** A lake that is one lake at the start of a
   step and two at the end traded water across its sill for part of the step. The walk gives each
   side the water of its own cells. Is that the division you want?
2. **What "prescribed" evaporation means for a partly full depression.** Wet area takes the
   open-water rate and dry area the land rate. Should the land rate on dry cells inside a lake's
   basin still be reduced with depth to the water table, as it is elsewhere?
3. **A cell that is dry but inside a lake's basin.** Should its empty pore space be filled from the
   lake only when the level reaches it (FillSpillMerge's way), or does the lake wet its banks?
4. **The ground exchange.** Prescribed, taken from the solve pass by pass as now, or made a
   function of the lake's level so that fewer passes are needed? The last is new physics-facing
   numerics and is the part of this design with the least behind it.
5. **`impulse` routing.** Kept as the old method, untouched, or given the extended algorithm too?
6. **The name.** "Extended FillSpillMerge", "generalized FillSpillMerge", or something else. It
   will be in file names and in the changelog.
7. **When.** You deferred this on 2026-12-18 to keep the model stable. Stage 0 touches nothing in
   the model. Is stage 0 inside the deferral or outside it?

## 11. Andy's answers (2026-12-18)

1. **A lake that splits.** "At the moment that it splits, both sides have exactly the same water
   level." That fixes the rule, and it is better than the first approximation above. At the moment
   of the split both sides stand at the sill, so each side then holds exactly what its own shape
   holds at the sill's elevation. From that moment each side keeps its own budget. In a one-shot
   solve: let the joined lake lose water at the sum of the two sides' own net rates until its
   volume equals the two sides' volumes at the sill; that is the fraction of the step before the
   split. Each side then ends the step with its volume at the sill plus its own net rate over the
   rest of the step. NOT BUILT. Today's code gives each side the budget of its own cells for the
   whole step.
2. **"Land rate"** was my term and was not defined. It is the evaporation a cell gets when it has
   no standing water: the `evaporation` input, reduced with depth to the water table by the
   extinction ramp. A dry cell beside a lake gets exactly that, like any other dry cell. No change.
3. **The banks.** Andy: "we're using the lake along with the groundwater model to choose what
   happens in the banks. That must be something that goes beyond the extended fill-spill merge."
   So the extended algorithm does not wet banks. A cell's empty pore space is filled from the lake
   only when the level reaches the cell; everything else in the banks is the groundwater solve's.
   That is how the lake equation is built since `34f5c02`.
4. **The ground exchange** "should be a function of the lake's level." Direction taken. It is the
   least-developed part of this note: stage 3.
5. **`impulse`** stays as the old method, for comparison. The extended algorithm covers the modern
   (`continuous`) approach.
6. **The name.** Extended or generalized, either. This note and the file names say "extended".
7. **Order of work.** Andy's question is whether to build the extended algorithm first and then
   change the model, or to keep going with the model as it is. See the main session's
   recommendation in the conversation of this date: stage 0 alongside, stages 1 to 3 later.

### Follow-up the same day

- **2.** Yes: a dry cell beside a lake evaporates like any other dry cell, reduced with depth.
- **3.** Andy: the lake, once present, should fill the water table beneath it. With one layer,
  "every cell does need to be brought up to lake level before the lake can fill," and there is no
  good way to limit the rate: "we're just going to, for better or worse, have at infinite vertical
  pace the ability to pour water in and fill up these lakes and their surrounding subsurface."
  This is what is built: a cell's empty pore space is filled at once when the lake's level reaches
  the cell.
- **4.** Andy is no longer sure that the ground exchange should be a function of the lake's level.
  Reading of the main session: with vertical filling instant and already inside the lake equation
  (the deficit), the only ground exchange left is the SIDEWAYS leak through the banks, which the
  groundwater solve computes. So it stays as it is, taken from the solve pass by pass. Making it a
  function of level would only be a way to need fewer passes, to be looked at if passes turn out to
  be the cost. Stage 3 stays undesigned.
- **7.** Agreed: keep going with the model as it is; the extended algorithm stays parked at this
  note.

## 12. Stage 0 as built (2026-12-18)

Stage 0 exists: `src/extended_fsm.hpp` (the algorithm, header only) and `src/test_extended_fsm.cpp`
(its unit tests, compiled into `test_dmda.x`). Nothing in the model called it then. Since 2026-12-25 the
fully coupled model does, with every loss at zero, to move surface water between solves (`move_surface_water`,
`src/WTM.cpp`); its evaporation stays in the solve. The numbers below are printed by the tests.

**The subset test is met.** With every vertical term zero and all the water arriving at once, the
extended algorithm writes the table the current `dh::FillSpillMerge` writes: 336 cases on 68 grids
(the four hand-made profiles, each tilted so that no two cells tie and again with rows alike, and
60 random rough terrains with random runoff, standing water, empty pore space and porosity). The
largest difference in the water table at any cell is 1.510e-14 m. The water sent to the ocean is
identical (largest difference 0.000e+00). The test's bound is 1e-11 m.

**The question section 3 left open is answered: one pass is still enough with losses.** The reason
is short. A depression that is full has every cell below its sill under water, so its losses no
longer depend on how much more water arrives. Its capacity is therefore still one fixed number per
call:

    capacity = volume below the sill + empty pore space + losses with every cell wet.

With that number in place of FillSpillMerge's `wtd_vol`, the walk is FillSpillMerge's walk, line
for line: a full depression stays full, overflow goes along geolink, then odep, then parent, and
each node is evaluated once. The level-dependent part is only in the node solve, which runs once
per lake at the end. Tested on 60 random terrains with random losses (2106 lakes, 879 of them at their
sill, 104 cells at a partial rate): every node evaluated exactly once; every lake's
books and the grid's close to 4.12e-15 of the water handed in; half as much water again never
lowers a water table; and the result, handed to the current FillSpillMerge with nothing arriving,
comes back moved by at most 1.30e-15 m. The last check is the reference implementation agreeing
that every lake is level, none stands above its sill, and no two that should be one are apart.

**A consequence to know about.** A lake reaches its sill only if its water can also pay for a full
lake's losses over the step. A lake with enough water to fill its basin, but not to fill it and
evaporate from all of it for the whole step, ends below its sill and passes nothing on. That is the
one-equation-per-lake reading of section 4 applied at the sill, and it is what makes the stall of
section 3, item 7 come out (unit test "a chain that stalls").

**The node solve** (`solve_node_level`) is `solve_lake_level` of `src/lake_evaporation.hpp` with
three things added: the sill, with the overflow returned; pore space filled in part on the cells
the level sits on; and the books (held, soaked, lost). Without a sill it gives the same level and
the same rates as `solve_lake_level` on 2000 random lakes, to 1e-12. `src/lake_evaporation.hpp` is
untouched and its tests pass unchanged.

**Three choices made on the way. Each is a proposal.**

1. *Who pays for evaporation.* A lake pays `evap_wet` on the cells it covers, for the part of the
   step it covers them. A cell that is not under water pays nothing from the lake's books; its
   `evap_dry` is only reported back as that cell's rate, for the caller to charge to the ground as
   the model does today. (`solve_lake_level` as the model calls it charges the land rate to the
   lake on every candidate cell and is handed the charged evaporation back in the budget. The two
   are the same arithmetic; the extended algorithm's books are the simpler ones.)
2. *Cells at exactly the same elevation, with pore space to fill and not enough water.* The current
   FillSpillMerge saturates them one at a time in its traversal order, so some end at the surface
   and some untouched. The node solve has no order among equal cells: each gets the same share of
   its pore space filled. The volume is the same. This is the one place where the two algorithms
   differ with zero vertical terms; it has its own test ("ties"). On saturated ground, ties make no
   difference and the subset test includes them.
3. *The downward term* (`to_ground`) is charged like evaporation: on a cell while it is under
   water, for the part of the step it is. A cell may not gain water by being under water
   (`evap_wet + to_ground >= 0`), or the level would not be unique; the function refuses such input.

**Not built.**

- Andy's rule for a lake that splits within a step (section 11, item 1). It needs to know whether
  the lake was joined at the start of the step, which is not among the inputs, and a "net rate" for
  each side that the one-equation solve does not have. Each side gets the water gathered by its own
  cells plus what crossed the sill by overflow, as in the current FillSpillMerge. The place is
  marked in `make_lake()`.
- The jump table of `OverflowInto` (a shortcut past depressions already known to be full). Without
  it the result is the same and passing overflow on takes more steps: at most 27 in a call on a
  hierarchy of 15 depressions in the random tests.
- Infiltration along the flow path (`infiltration_on`), which the model does not use.
- The reproduction test of section 8 (`tests/marginal_lake`, Corsica). It needs the model, which is
  stage 1.

**Found on the way.** In a flat, `dephier` lists a cell in its leaf's `my_cells` more than once.
`FillAFullDepression` is not affected (it writes the same value twice). Anything that SUMS over
`my_cells` is, so the extended algorithm takes each cell once. Stage 1 item "take a lake's cells
from the hierarchy" (`LAKE_EQUATION_DESIGN.md`) will meet the same thing.

**The tests were shown to fail** with the algorithm broken on purpose, three ways, each restored
afterwards (`benchmark/extended_fsm_stage0_progress.md` has the output).

## 13. A requirement added 2026-12-19: the time of each event

While a lake fills, the moment it reaches a new cell is placed to within one to three percent of
a time step, and that timing offset is what keeps the coupling short of second order at the
lake's edge (measurements and reasoning: `benchmark/step_control/EVENT_TIMING.md`). The
hierarchy knows the volume at which every such event happens, so the extended algorithm, which
moves rates, can also say WHEN within the step each cell's placement begins. Its answer for a
step should have room for that time per cell. Nothing would read it at first.


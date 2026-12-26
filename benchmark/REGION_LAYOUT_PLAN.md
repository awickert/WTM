# Regions of any shape: a plan

(2026-12-26: 'the lake walk' / 'the walk' here is the extended FSM; files renamed: lake_network.hpp
-> extended_fsm.hpp, lake_path.hpp -> extended_fsm_one_lake.hpp, lake_parts.hpp ->
extended_fsm_parts.hpp, extended_fsm.hpp -> fsm_on_cells.hpp; tags WALKTIME -> EFSMTIME, UNITWORK ->
EFSMUNIT.)
(and later on 2026-12-26, 'walk' being FillSpillMerge's alone: LakeWalkTiming, LakeWalkSpace,
LakeWalkCheck, LakeWalkBeside -> ExtendedFsmTiming, ExtendedFsmSpace, ExtendedFsmCheck,
ExtendedFsmBeside; extended_fsm_walk -> extended_fsm_events; lake_walk_follows ->
extended_fsm_follows; RANKTIME walk= -> efsm=; LAKEREACH walks= -> calls=; 'N lake walks' ->
'N extended FSM calls'; 'LAKE WALK' -> 'EXTENDED FSM'; WTM_WALK_BESIDE -> WTM_EFSM_BESIDE;
WTM_TRACE_WALK_LEDGER -> WTM_TRACE_EFSM_LEDGER; WALKLEDGER, WALKHELD -> EFSMLEDGER, EFSMHELD.)

Status (2026-12-25): a plan, agreed in outline with Andy; the partition tool and the design are built, the model's source is not touched. It joins three open items on the
fork (issues 19, 20, 21) into one design set. Andy's statement of it: land-only vectors mean the model can
solve on irregular patches of cells; that makes a division of the domain by metadepression or subcatchment
straightforward; and that division feeds the speed of the lake component, by splitting the lake work by
metadepression. His decision on evidence: no measurement is needed before starting, "because we know this
will help". The counts in stage 2 below are therefore part of building the partition, not a gate on it.

## Where it stands and the order of work (2026-12-24)

This section is the current one. The stages further down are the plan as first written; section 7 of
`benchmark/REGION_LAYOUT_DESIGN.md` revised them, and the order here follows it.

**Done.** The offline partition tool and its counts on Minneopa, Corsica, Esquibel and a tile of the Pacific
Northwest (`benchmark/region_partition/`). The detailed design. The timing the design was waiting for: the owned
loop of the pass, reaching its neighbors through a list per cell, takes 148.301 s of a one-rank Minneopa run
(median of 3; 148.299 to 153.603) against 149.055 s (148.778 to 149.179) by row and column (Agate job 11080915, a
throwaway build, commit 73cf9e3d). No cost is seen, so ONE implementation serves: a raster supplies lists as any
other grid would, and there is no second, fixed-offset form to keep. What that run did not test: cells numbered in
another order in memory, and more than one rank.

| step | what | issues | it is done when |
|---|---|---|---|
| 0 | the stable version is tagged | | Andy's word |
| 1 | the loops written against cells and their connections, a raster supplying them; 17 commits (design, 7.2), each merged as it passes | 22, for 19 | every raster is the same to the last bit |
| 2 | regions: vectors of land cells only, a rank's cells given by an owner map; first the map that reproduces the rectangles, then the partition tool's (design, 7.3) | 19 | the suites pass under both maps, and restart crosses between them |
| 3 | the rank that holds a region walks its lakes; the separate assignment of lakes to ranks goes | 21; what is left of 17, and 18 | every lake cell of an unsplit unit is walked at home |
| 4 | measured against rectangles at 1, 16 and 64 ranks on the three landscapes and one continental tile; the default chosen; what is superseded removed | 12 | the table is in `benchmark/` |
| later | grids that are not rasters: the hierarchy on a network (23), faces at an angle (24), files (25), first runs (26) | 23 to 26, 27 | |

Issue 20, the hierarchy built in parallel, waits: the serial one takes 0.434 s of a run. Its case is the memory of
rank 0 on a continent, which step 4 measures.

Two things the counts already say about step 4. On one drainage basin the largest lake unit sets the floor of the
lake work at many ranks, whatever the partition (4.687 times the mean rank's on Minneopa at 64). Where basins are
many and small, regions do best (Esquibel at 16 ranks: 46 overflow links cross ranks, against 195).

## What the model does today

- The grid is a PETSc DMDA: every cell of the bounding rectangle is in every vector, land or not, and each
  rank owns one rectangle from a set of columns crossed by a set of rows (`parallel.rank_cut` places the cuts
  by what the cells cost).
- The lake units are assigned to ranks separately (`dev.lake_owners`). Under `cells` a unit goes to the rank
  whose rectangle holds its cells; under `catchment` units follow subcatchments while the grid stays in
  rectangles, so a rank walks lake cells that are mostly not its own (Minneopa, 16 ranks: 125,783 of 314,987
  at home, against 290,024 under `cells`; `benchmark/minneopa/results.txt`, section 49) and the other ranks'
  lake fields move at every evaluation.
- The depression hierarchy is built once in a run, serially, in 0.434 s of the 498 s one-rank Minneopa run.
  It is made again only when the topography changes in a transient. Its labels are available as they are.

## What it should do

Each rank holds a REGION: any set of land cells. Vectors hold land cells only. A region is a whole
metadepression, a group of small ones, or a subcatchment of a large one. The lake units of a region are
walked by the rank that holds it, so every lake cell a rank walks is its own. Two metadepressions that each
drain to the ocean share no overflow link, so ranks that hold whole metadepressions exchange no lake water.

What this buys, by the measurements in hand:

- The solver's own arithmetic stops running over cells outside the mask: 69 s of a 498 s one-rank run on
  Minneopa, where 57 % of the grid's cells are outside the mask.
- The lake fields no longer travel between ranks at every evaluation, and the exchange between ranks holds
  only the links that cross a cut inside one metadepression.
- Balance is no longer limited to what rows and columns can do (at 64 ranks no cut by whole rows and columns
  evens Minneopa's mask).
- Memory per rank falls in proportion to the cells outside the mask.

What it does not buy: inside one drainage basin the chain of full lakes stays, on one rank (about 10 s on
Minneopa, section 46). The gain in the lake component is largest where there are many separate basins.

## What has to be designed with care

- **The groundwater crosses divides.** A catchment-shaped region has a long, winding boundary with its
  neighbors, so more cells are exchanged between ranks than with rectangles. The layout has to make that
  exchange cheap, and the partition has to be allowed to prefer compact regions.
- **Balance.** Basins differ in size by orders of magnitude. The partition is therefore layered: small
  metadepressions grouped onto ranks whole; a large one cut along subcatchments; the weights are the measured
  cost of a land cell in the pass and of a lake unit in the walk, which the model already reports per rank.
- **One partition for two solves.** The pass over the cells and the lake walk are separated by a point where
  all ranks meet, so a region's cost is two numbers, not one. The partition balances both.
- **The loops.** About 200 places ask PETSc for a row-and-column view of an array and about 330 lines use
  it, nearly all in `src/transient_groundwater.cpp` and `src/WTM.cpp`; input, output and restart pass through
  one class (`src/dmda_gather.hpp`). The plan keeps the row-and-column loops: a rank's region is held in the
  padded bounding rectangle of its cells, with a mask, so a cell's neighbors stay at fixed offsets and the
  row stretches of the pass (`wtm::PassRows`, since replaced by a list of the land cells) do the skipping. Only the vectors the solver sees are land-only.

## Stages

Each stage ends in a state that builds, passes the suites and can be merged. The checks named here exist
today: agreement across rank counts and cuts (`tests/lake_in_solve_ranks`, `tests/mpi_consistency`), the
side-by-side pass check (`output.trace.pass_check`, removed once the pass went over the land cells alone), the water handed across rank links sent against
received, restart across layouts (`tests/restart_continues`, `tests/lake_in_solve_restart`), the goldens.

1. **The layout as one object, still rectangles underneath.** Everything that today asks the DMDA for a
   local array, for ghost values, for the owner of a cell or for the order of cells in a file asks one
   layout type instead. No behavior changes; the answer is the same to the last bit. This is the wide,
   shallow change, and it is the one that collides with other work on the same files.
2. **The partition, offline first.** A tool that takes the mask, the depression hierarchy's labels and the
   lake units and gives every land cell an owner: by metadepression, grouped and cut as above, with the
   weights from the model's own timing. It prints what it made: land cells and lake work per rank, links that
   cross ranks, cells on the boundaries, the longest chain left on one rank. Run on Minneopa, Corsica,
   Esquibel and one continental tile.
3. **A second layout: regions.** The same layout type, with a rank's cells given by an owner map: land-only
   vectors (the route PETSc documents as managing the grid oneself: `VecCreateGhost`, an application
   ordering for files, the SNES function set directly), local arrays on the padded bounding rectangle. First
   run with an owner map that reproduces today's rectangles, where it must agree with the first layout to
   rounding on every suite. Then with any owner map.
4. **Lake units follow the regions.** The rank that holds a region walks its units. `dev.lake_owners` and
   the catchment rule's separate assignment go; the lake fields' gathers and scatters for away cells go with
   them. The exchange keeps only the links that cross a cut.
5. **Measure and choose the default** on the three landscapes and the continental tile: the pass, the walk,
   the solver's arithmetic, the exchange, memory, wall, against rectangles cut by cost.
6. **Remove what is superseded,** once the region layout is the default: decide whether rectangles stay as a
   second layout (one type, two owner maps, is cheap to keep) and take out the DMDA-specific paths.

## When to start

- **Now:** stage 2. It is a tool outside the model, touches no source file anyone is changing, and gives the
  numbers the layout must be designed for. Also now: the detailed design of stage 1 (the inventory of every
  place the DMDA is used, and the layout type's interface), written against the code as it will be after the
  work in flight.
- **After the source-changing work in flight has merged:** stages 1 and 3. As of 2026-12-25 that work is the
  pass rule, the step-growth study, the separate path for equilibrium runs, the Newton trial, stage one of
  the margin walk, the profile of the cell loop, and the removed-water books. Stage 1 rewrites how every loop
  gets its arrays; started now it would collide with all of them.
- **Two pieces of work in flight should be finished against this plan, not before it:** stage two of the
  margin walk (the lake fields' gathers and scatters, which stage 4 here removes outright) and whatever the
  profile of the cell loop recommends for how arrays are reached.

## Related

Issues 19, 20, 21 and 12 on awickert/WTM. The feasibility study and its sources:
`benchmark/minneopa/partition_study/`. The cut by cost that rectangles have today: `benchmark/minneopa/results.txt`,
sections 47, 50, 52.

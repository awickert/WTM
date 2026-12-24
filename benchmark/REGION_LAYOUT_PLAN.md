# Regions of any shape: a plan

Status (2026-12-25): a plan, agreed in outline with Andy, nothing built. It joins three open items on the
fork (issues 19, 20, 21) into one design set. Andy's statement of it: land-only vectors mean the model can
solve on irregular patches of cells; that makes a division of the domain by metadepression or subcatchment
straightforward; and that division feeds the speed of the lake component, by splitting the lake work by
metadepression. His decision on evidence: no measurement is needed before starting, "because we know this
will help". The counts in stage 2 below are therefore part of building the partition, not a gate on it.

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
  row stretches of the pass (`wtm::PassRows`) do the skipping. Only the vectors the solver sees are land-only.

## Stages

Each stage ends in a state that builds, passes the suites and can be merged. The checks named here exist
today: agreement across rank counts and cuts (`tests/lake_in_solve_ranks`, `tests/mpi_consistency`), the
side-by-side pass check (`output.trace.pass_check`), the water handed across rank links sent against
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

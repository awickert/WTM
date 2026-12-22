# The lake equation: evaporation solved one lake at a time

2026-12-18. This note describes the approach as it is built today and what I plan for it WITHOUT a
generalized FillSpillMerge. The generalized algorithm is a separate note
(`benchmark/EXTENDED_FSM_DESIGN.md`), deferred by Andy. For Andy to mark up.

Code: `src/lake_evaporation.hpp` (the equation, pure functions), `src/test_lake_evaporation.cpp`
(unit tests), and the call in `update_et_eff_for_next_pass` in `src/WTM.cpp`. Suite:
`tests/marginal_lake`. Record of how it was found: `benchmark/marginal_lake_evaporation/README.md`.

## The problem it solves

A cell evaporates at `open_water_evaporation` while it holds standing water and at the land rate
otherwise. That was chosen cell by cell from the state at one instant and charged for the whole
step. A lake edge holding centimeters of water was charged a full step of open-water evaporation.
It dried within the step, was called land, stayed wet, and was called open water again. On GitHub
issue 6's bowl the lake level saw-toothed by 0.4 m at a 1-yr step and never settled, and the lake's
volume depended on the step.

Andy's proposal (2026-12-18): evaporation as a term "that actually has an internal feedback that it
probably will need to iterate over, so that it changes value where it's high when water is present,
lower when it isn't present, and if it flips in the middle of the time step, it weights itself
based on which one is present."

## The equation

A lake has one level. Take one lake and one time step.

- For each cell `c` of the lake: ground elevation `z_c`, area `A_c`, the open-water evaporation
  over the step `O_c`, and the land evaporation over the step `L_c`.
- The lake's budget `B` is the sum over its cells of three things, each times `A_c`: the cell's
  standing water, the water still owed to it, and the evaporation the pass just charged it.
- A cell whose table stands below the surface has empty pore space, its deficit `D_c`. It is
  charged to the lake only if the lake reaches the cell, as FillSpillMerge does.

The level `h` is the one value at which

    sum over cells of  max(0, h - z_c) A_c   +   sum over cells of  E_c(h) A_c
                                             +   sum over cells below h of  D_c A_c   =   B

with `E_c = O_c` where `z_c < h` and `E_c = L_c` where `z_c > h`.

The left side rises with `h` and jumps up by `(O_c - L_c) A_c` at each cell's elevation. So there
is exactly one answer, and it is one of two kinds:

1. **`h` lies between two elevations.** Every cell is under water or dry.
2. **`h` sits on an elevation.** With those cells wet the lake would fall below them; with them dry
   it would rise above them. They take the rate between `L_c` and `O_c` that closes the budget.
   That is open water for the part of the step they are wet.

Cells at the same elevation wet and dry together and share the partial rate. The solution is found
by sorting the cells by elevation and walking down from "all wet", with running sums, so one lake
costs a sort.

There is no taper and no smoothing width in it.

## What counts as a lake, and which numbers go in

- **A lake cell** is a land cell that FillSpillMerge left ponded (the lake-ceiling record of its
  last call), or that the pass just solved charged more than the land rate. The second clause keeps
  a ring in the lake after it has dried, so that the equation can decide about it.
- **A lake** is a connected group of lake cells (eight neighbors).
- **Stored water** is taken from the table the pass just solved, in the solve's own count
  (`storedVolume`), less the count of a cell exactly at the surface.
- **Owed water** is the placement FillSpillMerge has assigned to the cell that no solve has
  delivered yet.
- **Standing water at level `h`** is counted as `max(0, h - z_c)`, the sharp count. It differs from
  the solve's rounded count by at most 3.75 mm at the surface
  (`benchmark/impulse_storage_measure/README.md`). The coupling passes absorb that.

A lake cell left above the level gets the land rate, reduced with depth by the same extinction ramp
as any land cell. A cell in no lake keeps the cell-by-cell rule.

## A lake that splits

Andy asked what happens when part of a lake becomes an isolated basin. If the level comes out
below a sill inside the lake, the cells still wet fall into more than one connected group. Each
group is then solved again as a lake of its own, with the budget of its own cells; a dry cell goes
with the wet group it touches first. This repeats until every lake is in one piece. It is the
depression hierarchy's tree, read off the lake's own elevations.

## Where it runs in a time step

1. The step's recharge is built. Evaporation starts from the cell-by-cell rule.
2. Coupling pass: the groundwater solve; then FillSpillMerge's whole-step placement, which also
   records the lake ceiling and the owed water.
3. The evaporation update: the lake equation is solved for every lake on rank 0, the result is
   scattered to all ranks, and the recharge grid receives the change in evaporation.
4. Next pass, until the grid stops changing or the cap (default 4) is reached.

It applies under `evaporation.et_iterated` with `routing: continuous` and more than one coupling
pass. It changes only how much evaporation is charged, so water is conserved whatever it decides.

## Measured

`tests/marginal_lake` (the bowl, 8 s), fixed steps of 5, 1 and 0.25 yr:

| | before | after |
|---|---|---|
| lake volume (sum of depth, m) | 54.57 / 58.83 / 55.49 | 54.66 / 54.67 / 54.67 |
| spread of per-step evaporation, last 12 steps | 0.15 to 0.20 | at most 1.2e-06 |

The shallowest ring sits 0.79 of the way from the land rate to the open-water rate. One rank
against four on the bowl: 7.5e-11 m. Within a step the first pass is corrected by 1.5 m at a cell
and the later passes by 3e-03, 3e-03 and 2e-05 m (`benchmark/marginal_lake_evaporation/results.txt`).

Corsica is unchanged to 1.1e-11 m (`benchmark/corsica_validation/results_lake_equation.txt`): with
that example's forcing no lake is marginal. So Corsica shows no harm and tests nothing.

## Done since the first version of this note (2026-12-18)

- **Each iterating step starts from the lake's last answer** (`464509d`). Each lake cell's rate is
  carried as a fraction between land and open water into the next step's build. The first-pass
  correction on the bowl fell from 1.5 m at a cell to 1e-10 m, and the three arms of
  `tests/marginal_lake` agree on lake volume to 1e-05.
- **It does NOT help a run capped at one coupling pass,** which I had expected it would. At one
  pass the carried rate is a correction one step late. On the bowl the per-step evaporation ranges
  over 65.2 to 80.4 cell-m/yr without it and 74.0 to 80.4 with it at a 1-yr step, and over 7 to 255
  against 11 to 238 at a 5-yr step. So one-pass steps keep the plain cell-by-cell rule. A marginal
  lake needs at least two passes.
- **Empty pore space counts only where the lake reaches** (the commit after it). Found by the
  review that wrote `benchmark/EXTENDED_FSM_DESIGN.md`.
- **A correction.** I told Andy the hierarchy does not say which lake a cell is in. It does: each
  cell's `final_label` is the smallest depression that holds it below its sill
  (`src/dephier.hpp:835-840`), and leaves carry their cells in order of elevation. Lakes are still
  found as connected patches today; they need not be.

## What I plan for it, without the generalized algorithm

In order. Each is small and has its own check.

1. **Take a lake's cells from the hierarchy** instead of rebuilding patches. It removes the
   patch search and makes a split exactly the tree's. Check: the unit tests and
   `tests/marginal_lake` unchanged.
2. **A real domain with marginal lakes.** Corsica has none with its forcing. Either a drier forcing
   on Corsica or one of Andy's own domains. Check: the settled table at two step sizes, as for the
   routing.
3. **The split, measured.** It is unit-tested on a five-cell lake and has not been exercised in a
   model run. A fixture with two basins joined over a sill, drying, would show whether dividing the
   budget by each side's own cells is good enough.
4. **Cost on a large domain.** One lake costs a sort, every pass, on rank 0. Not measured at scale.

Not planned here: the legacy ET model and `impulse` routing do not use the lake equation.

## Questions for Andy

1. When a lake splits within a step, some water crossed the sill while the two sides were still
   joined. I give each side the budget of its own cells and leave the rest to the coupling passes.
   Is that acceptable as the rule, or do you want the crossing accounted for?
2. Should a lake cell above the level evaporate at the plain land rate (as built), or is there a
   case for wet-soil evaporation next to a lake?
3. For item 2 above: which domain, or shall I make Corsica drier?

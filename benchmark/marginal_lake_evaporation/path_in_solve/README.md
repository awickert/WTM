# Evaporation along the path, inside the solve: first experiment (2026-12-19)

`dev.evaporation_path: true` takes evaporation inside the groundwater solve. At every trial water
table, each stage asks `src/evaporation_path.hpp` where the cell's inflow would have taken it from
the start of the stage: through standing water at the open-water rate, sitting at the surface
when the inflow lies between the two rates, and below ground at the land rate with the depth
ramp. The residual is the trial minus that. No evaporation is decided between coupling passes and
the lake equation does not run. It is an experiment on one solver path (Anderson, TR-BDF2, active
set, no runoff split) and is refused elsewhere.

Fixture: `tests/marginal_lake` (the bowl whose lake is limited by evaporation).

| file | what |
|---|---|
| `results_settled.txt` | the settled lake at three step lengths, both methods (`compare.py`) |
| `results_transient.txt` | every 5 yr of the filling, each method against itself at 0.05-yr steps (`traj.py`) |

What the numbers say:

- The solver takes the kink at the surface: every run completed and the budget closes.
- The settled lake is the lake equation's lake at 1-yr steps: same level to 0.01 mm and the same
  evaporation per year to 7 digits, with no lake equation.
- At 0.05-yr steps the two methods agree through the whole filling to 6.7e-05 m.
- At 5-yr steps the path method is WORSE during the filling and reaches the pass cap on 38 of 60
  steps (the lake equation: 6 of 60). Each cell follows its own path, but a lake has one level:
  the deep cells and the edge cells trade water only through the routing, between passes. The
  lake equation treats the lake as one unknown and this experiment does not yet.

## Second experiment: each lake as one level inside the solve (2026-12-20)

`dev.lake_path: true` (with `dev.evaporation_path`). Each leaf depression of the hierarchy is
followed through every stage as ONE level (`src/lake_path.hpp`): its cells under water pool their
inflow, the cells above shed to it, and each crossing of a ring has its time. The function itself
is verified: against a brute-force march that levels the lake every tiny step, five regimes agree
to four digits (`src/test_lake_path.cpp`).

In the model it now works on this fixture (`results_lake_level.txt`, `results_first_years.txt`,
`compare_three.py`):

- The budget closes (4e-12 of recharge at 1-yr steps) and the settled evaporation is the shipped
  method's to 7 digits, 6.843242e+09 m^3/yr.
- While the lake is FILLING (its level rises 4.5 m in the first 3 years) the answer is the same at
  0.25, 1, 2 and 4-yr steps to 6e-09 m. The shipped method is 0.11, 0.35, 0.93 and 0.26 m off its
  own 0.05-yr answer there.
- The shipped method at ever shorter steps approaches this one's answer: its level at year 1 is
  95.571, 95.807, 95.917 and 95.931 m at 1, 0.25, 0.05 and 0.0125-yr steps; this method gives
  95.938 m at every step length.
- One coupling pass per step (305 for 300 steps; the shipped method 616), none at the pass cap.
- The routing has nothing left to place on land: 1.5e-04 m^3 per call.

How it got there, in the order found, each by following the water:

1. The commit step cut the lake back to the routing's last level after every solve: 17% of
   recharge dropped. Lake cells the solve follows are no longer projected onto that level.
2. The routing took its whole-step placement back out of cells the solve had already leveled,
   found "standing water" on the lake's dry cells and carried it down a second time: 11% created.
   It no longer un-places on followed cells.
3. THE HIERARCHY'S CELL LIST NAMED THREE CELLS TWICE (127 entries for 124 cells). Their inflow and
   evaporation entered the lake's balance twice and reached the grid once: 3.9% unaccounted. Found
   with a balance summed separately over the lake's cells and the rest (`region_balance_probe.patch`).
4. Every cell of the leaf belongs to its lake, the slopes above the sill included, so what they
   shed reaches the lake inside the solve; and a depression is followed from empty, so a lake is
   born inside a stage. Before this the first 5-yr step was 6.8 m off.
5. A level that reaches ground whose pores are not full waits there while they fill, as a regime
   with its own time.

Not done: water over a sill into the neighbor, merging and splitting (the sill is detected and
the overflow shed to the routing); the runoff split; more than one rank beyond the gathers; cost
at scale.

## First try on a real landscape: Corsica (2026-12-20)

`results_corsica_first_try.txt`. 153 leaf depressions holding 8,843 of the land cells.

- Cells on their own path (`dev.evaporation_path` alone) run through, about four times slower
  than the shipped method (21.7 s against 5.0 s): the path is integrated in 16 sub-intervals for
  every land cell at every solver trial.
- With lakes followed (`dev.lake_path`) the run FAILS: at 5-yr steps in the second step, at 1-yr
  steps in the sixteenth, with the solver not converging. In the failing step the routing and the
  solve exchange 1,500 to 2,200 m of water per pass at one cell.
- Reading, not yet measured cell by cell: on the marginal lake the routing had nothing to place.
  Here lakes reach their sills, the overflow goes to the routing, and the routing's placement is
  for the WHOLE step and accumulates over the passes, while followed cells are no longer
  un-placed. The same water is laid down again every pass. The seam between the two is exactly
  where one lake's water goes to another, which is the part not yet inside the solve.

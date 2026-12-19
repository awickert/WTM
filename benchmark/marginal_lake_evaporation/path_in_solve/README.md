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

In the model (`results_lake_level.txt`, `compare_three.py`) it is NOT yet right:

- What works. The settled lake's level lands on the edge ring's ground, 96.888832 m, the elevation
  the ledger shows. The settled state is the same at 1-yr, 0.25-yr and 0.05-yr steps to 6e-12 m
  (the shipped method: 3e-05 m; cells on their own: 8e-05 m). Passes fall to about one per step
  (311 for 300 steps, against 616).
- What does not. The water budget does not close: 3.9% of recharge is unaccounted and evaporation
  is 4.9% below the shipped method's (6.511e+09 against 6.843e+09 m^3/yr). At 5-yr steps the first
  two saves are 5.3 m and 0.77 m off.
- Why, as far as found. Two things now move a lake's water: the lake path inside the solve, and
  the routing between passes, whose placement is the WHOLE step's and is taken back out and laid
  down again every pass. Two conflicts were found by following the water and removed: the commit
  step cut the lake back to the routing's last level after every solve (17% of recharge dropped),
  and the routing took its placement back out of cells the solve had already leveled, found
  "standing water" on the lake's dry cells, and carried it down a second time (11% created). A
  third is not located. `lake_path_wiring_with_probes.diff` holds the probes used.
- What it says about the design. The lake's interior has to belong to one of the two. Patching
  the seam between them is the wrong repair.

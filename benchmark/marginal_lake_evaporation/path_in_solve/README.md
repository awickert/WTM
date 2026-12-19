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

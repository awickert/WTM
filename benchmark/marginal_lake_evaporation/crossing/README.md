# Finding the crossing: a one-cell study (2026-12-19)

Andy's idea: when a cell changes from water to land within a step, the rates are constant over
the step, so the moment of the crossing can be found exactly, and the step's evaporation taken
along the path instead of from the state at one end. He asked for the feedbacks to be thought
through before anything is built. These scripts are that study. Nothing here is in the model.

One cell that can hold standing water; open-water evaporation above the surface, land
evaporation with the depth ramp below; precipitation; and a lateral exchange `-k (w - wref)` with
a fixed neighbor, which makes the inflow depend on the cell's own level. Reference: 400,000
explicit steps.

| script | what it compares | results |
|---|---|---|
| `toy.py` | rate from the end state, iterated in passes; crossing found from one constant inflow, iterated in passes | `results_toy.txt` |
| `toy_coupled.py` | the crossing rule inside the cell's implicit solve, as one equation | `results_toy_coupled.txt` |
| `toy_two_rates.py` | the step split at the crossing, each part with its own mean inflow | `results_toy_two_rates.txt` |

The lateral exchange is treated to first order (backward Euler) in every scheme of the first two
scripts; rows with no crossing show what that alone costs. The model itself is second order
there, so the sizes with feedback are an upper mark, not a forecast.

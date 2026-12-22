# What controls accuracy under adaptive stepping (2026-12-19)

Question: with the 8-iteration growth gate removed (branch `dt-cost-rule-v2`), seven golden cases
moved by up to 0.80 m. Was the gate protecting accuracy?

Method: three cold-start golden cases (6 yr), each against a fixed-step truth of 1/256 yr; arms
vary the gate (on, off), the error norm (rms, worst cell) and the tolerance, plus the growth-by-cost
branch. `run.sh`, `arms.txt`, `analyze.py` -> `results_arms.txt`; `results_refinement.txt` refines
fixed and adaptive stepping on one case.

Measured:
- The gate is not what protects accuracy here. Gate on and gate off give identical runs in two of
  the three cases at every tolerance, and the same worst-cell error in the third.
- Every arm, the committed code included, is 0.6 to 2.6 m from the truth at its worst cells. These
  cases take about five steps over six years. Their median error is 3e-04 m or less.
- The worst cells are not at fault in the integrator. They are cells at the edge of a filling lake,
  rising from the starting table (-40 m) to the lake. Fixed stepping converges there at first
  order (0.23, 0.031, 0.0073 m at 24, 96, 384 steps). The adaptive controller does not see that
  error: it is in the part of the estimate that belongs to cells FillSpillMerge fills, which by
  design may withhold growth but never shortens a step. Tightening the tolerance 1000 times
  (0.01 to 1e-05 m of water at the worst cell) brings the error from 1.6 m only to 0.084 m.
- So the golden cases moved because any change of step pattern moves those few filling cells by
  decimeters, not because accuracy was lost.

What this does not touch: settled states. Corsica and Esquibel settle to the same table to
millimeters at different step sizes and under growth by cost (benchmark/corsica_validation,
benchmark/esquibel).

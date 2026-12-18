# The scenario (read this first)

We have a numerical model with two parts that are solved separately and iterated to agreement within each time step.

**Part A, an implicit diffusion-type solve.** A 2-D grid of cells. Each cell has one unknown, w (a water level relative to
the cell's ground surface; w > 0 means standing water, w < 0 means the level is below ground). Stored water is a
monotone, nearly piecewise-linear function S(w) with slope 1 for w > 0 and slope ~0.25 for w < 0 (a corner at w = 0,
lightly rounded). Cells exchange water with neighbors by a nonlinear diffusion law. The step is implicit (a
second-order one-step method), solved by a matrix-free fixed-point method with Anderson acceleration. An obstacle
(upper bound on w per cell) is enforced by an active-set / semismooth projection, and whatever exceeds it is shed.

**Part B, an instantaneous graph algorithm.** Given the shed water and a fixed directed graph of basins (a tree of
depressions with spill elevations, computed once from the terrain), it decides which basin each parcel of water ends up
in and spreads it LEVEL across that basin's cells. It is exact, conservative, cheap, serial, and not differentiable.
It knows nothing about time: it places volumes.

**The coupling.** Within a time step we iterate: solve A with a per-cell source term q; run B on the result; B returns a
new per-cell placement P; set q <- q + (P_new - P_old); repeat (default cap 4 passes; stop when q stops changing). This
fixed-point iteration converges, and its fixed point is good.

**The new difficulty: a sink with a switch.** Each cell also has an evaporation sink E for the step. E is HIGH (2.0 per
unit time) while the cell has standing water (w > 0) and LOW (0.1) otherwise. The sink is constant over a step once
chosen. A cell holding a thin film of water (say 0.1) that is charged the high rate for a whole step loses far more
than it has, ends the step far below ground, is then reclassified LOW, ends the next pass wet, is reclassified HIGH,
and so on: a flip-flop between passes, and a sawtooth from step to step. Physically the cell should be at the high rate
for the fraction of the step it is wet (a sliding mode sitting on the switching surface w = 0).

**What we tried.** Replace the either-or by a water-limited rule, updated each pass:
E_new = clamp( S(w_solved) + E_old - S(0), LOW, HIGH ), i.e. charge exactly what leaves the cell at the surface. This
has the right fixed point (the cell sits at w = 0 with a fractional rate) and removes the step-size dependence of the
mean state. But it converges SLOWLY: the remaining oscillation is 0.28, 0.16, 0.036, 0.024, 0.0015 (in the same units)
at 4, 8, 16, 40 and 100 passes. Reason: the update assumes that changing E in one cell changes that cell's water
one-for-one, but Part B levels a basin, so a change of E on m marginal cells is shared across all n cells of the basin
(here m = 8, n = 32): each pass achieves about m/n of its aim. Each pass costs one full implicit solve of Part A, which
is ~99 % of the run time, so passes are expensive. We want a few passes, not tens.

**Constraints.** Part B must stay a black box (no derivatives). Part A is matrix-free. The grids are large (up to 1e8
cells), with thousands of basins of very different sizes; only a small share of cells are marginal at any time. The
method must conserve water exactly and must not reintroduce a dependence of the settled state on the time-step size.
Parallel: Part A is distributed (MPI); Part B runs on one rank.

**What we are asking.** Not only "who has solved this hydrology problem". We want ANY method, from any field, for a
problem that is MATHEMATICALLY compatible with this: slowly converging partitioned fixed-point iterations; switches /
discontinuous right-hand sides inside an implicit step; sinks that must not remove more than is present; sliding modes;
aggregated (one-unknown-per-group) corrections; and so on.

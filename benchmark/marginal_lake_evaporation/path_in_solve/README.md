# Evaporation along the path, inside the solve: first experiment (2026-12-19)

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

## The lake network in the solve, brought through on Corsica (2026-12-20)

**What it is now.** With `dev.evaporation_path: true` and `dev.lake_path: true` the groundwater solve
follows every lake of the landscape through each stage of the step (`src/lake_network.hpp`). The map
is the depression hierarchy. Between events all rates are constant; the events are a level reaching
new ground, a lake reaching its sill and running into the lake the hierarchy names, two full
neighbors becoming one lake, a lake falling back to its saddle and becoming two, and a lake going
over the last sill to the ocean. Nothing is handed to FillSpillMerge: what the solve sheds is booked
as ocean loss where it is decided (`ArrayPack::total_shed_to_ocean`).

**Who carries the overflow.** The first wiring followed each leaf depression alone and left overflow
to the routing between passes; the two then moved the same water. The network took the overflow
into the solve, but the solve's shed water was still handed to the routing, which, seeing only the
end state, refilled lakes that had spilled while full and then fallen. That seam was what did not
converge at 2-yr steps. Every cell of a depression is followed by the network and a cell in no
depression drains to the ocean, so nothing is left to route.

**Ground at the sill** (Andy, 2026-12-20: "Ground at the sill of a full lake is wetted by the lake";
a single water table requires it). It is the lake's last ground: the level reaches it, fills its
pores, and only a lake that has gone over it spills. No water stands on it, so it evaporates as
land. With this the two methods agree on Corsica at 1-yr steps to 7.5 mm at every cell (before: 131
cells over 1 cm, up to 13.6 m, all of them nine sill cells and their neighbors in the ground).

**Results** (`results_corsica_final.txt`; 100 yr, wet forcing, 4 ranks):

| step | shipped: max error (m), cells over 1 cm, wall | lake: max error (m), cells over 1 cm, wall |
|---|---|---|
| 1 yr | 3.16e-03, 0, 5.53 s | 9.49e-05, 0, 15.74 s |
| 2 yr | 7.48e-03, 0, 4.63 s | 4.00e-04, 0, 13.98 s |
| 5 yr | 7.49e-03, 0, 4.39 s | 2.55e-03, 0, 13.27 s |
| 10 yr | 1.03e+01, 584, 18.43 s | 1.06e-02, 2, 20.96 s |

Error is the final water table against the same method at 0.25-yr steps; the two 0.25-yr answers
agree with each other to 9.58e-03 m. The lake method takes about one coupling pass per step at
every step length and no step ends at the pass cap; the shipped method ends 8 of 50, 12 of 20 and
10 of 10 steps at the cap at 2, 5 and 10 yr. Both methods stop at 20-yr steps in the groundwater
solve (TR-BDF2 stage 1 does not converge), so the step limit above 10 yr is not about lakes.
On `tests/lake_in_solve` (two basins filling, mid-filling at 4 yr) the 4-yr and 0.25-yr steps agree
to 4.6e-07 m with the lake method and are 6.5e-01 m apart with the shipped one.

**Defects found on the way, each by following one unit through its steps.** Each was the
sample-and-re-apply pattern inside the new code:
1. two full neighbor lakes, one gaining and one losing, merged and split without end;
2. a dry cell's surplus was given to its lake as an even rate from the start of the stage and not
   from the moment its table reaches the surface;
3. the solve's shed water was handed to the routing between passes (above);
4. filling ground evaporated at the rate of its first depth for the whole interval;
5. a cell that had reached its surface was brought up to date by a second integration and came out a
   rounding error short, so its lake went round on the spot (appeared when the path's steps were
   sized by an error bound; 12 of 2955 walks at 10-yr steps).
A run now reports its lake walks and any that ended on the event guard; that count must be zero.

**Cost.** Corsica, 20 yr at 1-yr steps: 11.6 s to 6.1 s on one rank, 8.7 s to 4.6 s on four (shipped
3.6 s and 2.4 s). What was done: steps below ground sized by an error bound (PATH_TOL 1e-10, my
proposal) and not a count of 16; each lake's grounds built once; every cell's own path computed on
its own rank and handed to the walk. What remains: the walk runs in series on rank 0 (about 2 ms a
call on Corsica, 30 to 40 % of the run), and it is called at every residual evaluation.

**Open.**
- (Done later the same day: the runoff split. See "The runoff split" below.)
- The serial walk as the parallel ceiling; a problem with many more lakes than Corsica (153 leaf
  depressions) has not been run.
- The two switches still require the active set and TR-BDF2. (`et_iterated` does nothing under them:
  it is switched off, with a warning if the config asked for it.)
- PATH_TOL, the sixteenths in filling ground, and the land rate at the sill are choices to confirm.

## The runoff split (2026-12-20)

Andy's decision: with the lakes in the solve the runoff ratio applies to **precipitation alone**. The
shipped model takes the share out of P - ET_eff, which a solve that finds evaporation along the path
does not have beforehand. The share never enters the ground of the cell it falls on. For a cell the
network follows it reaches the cell's lake inside the stage as a rate; for a cell in no depression it
goes to the ocean. Numbers: `results_runoff_split.txt`; suite arms: `tests/lake_in_solve`.

- Ratio 0 is the method without a split, and agrees with the shipped model as before.
- From a saturated start the split changes nothing (4e-14 m): the ground sheds all its rain either way.
- From 3 m below ground, at ratio 0.3: the budget closes to 5e-10 of recharge, steps of 4 and 0.25 yr
  agree to 1.3e-02 m mid-filling (the groundwater's own time error; it falls with the step), and the
  shipped model ends where the lake method ends (1.4e-09 m) while differing by 0.5 to 0.7 m on the way.
- **Ratio 1 does not reproduce the shipped model** (3 to 4 m apart, for good): with the share taken out
  of P all rain runs off and the ground's evaporation draws on its stored water; in the shipped model
  the rain pays the evaporation first.
- Corsica at ratio 0.3: 1 and 5-yr steps agree to 1.35e-03 m at 100 yr, budget 2e-09 to 4e-09.

What was wrong in the first wiring (`results_runoff_split_first_try.txt`): each stage was given the
runoff as the plain rate, where the scheme gives a constant source gamma and C3 of it, so the BDF2
history term counted stage 1's part again (12 % too much, every step); and the runoff of cells
outside the network was booked to the ocean on the first pass only and rolled back with it.


## The depth ramp as a straight line: every cell path exact (2026-12-21)

Why: on a flat, wet tile the single-cell paths were a third of the run, through their number and not
their difficulty (`benchmark/red_lakes/results_path_why.txt`): every cell below ground paid for a
checked Runge-Kutta step at every evaluation of the residual, where the shipped model pays one
evaluation of the ramp. The steps were forced by the ramp's curve. With the ramp a straight line in
stored water from 0 at the extinction depth to 1 at the surface (`wtm::LineRamp`), the cell below
ground relaxes as exp(-t/T) towards the level where evaporation equals its inflow, and reaches the
surface or the extinction depth at a moment given by one logarithm. The path has no steps and no
tolerance.

What it did (`benchmark/red_lakes/results_line_ramp.txt`): the Red Lakes run on four ranks went from
12.2 s to 7.5 s (shipped 4.3 s), Corsica at 1-yr steps from 12.2 s to 6.0 s (shipped 5.4 s). Solver
iterations, steps at the pass cap, budgets, rank agreement and the dependence on the step are as
they were with the curve: the two corners of the line caused no trouble on either landscape.

What it costs: the answer changes where the water table stands below ground, because the shape of
the ramp is physics. Red Lakes at 20 yr: 27,425 of 61,532 cells differ by more than 1 cm from the
curved ramp, at most 0.70 m, and 2 % less water is evaporated. Corsica at 100 yr: 2,804 of 14,064
cells, at most 0.83 m. The lake method and the shipped model therefore no longer end in the same
place wherever ground evaporates at a reduced rate. Which shape is right is Andy's to decide; one
that keeps the curve's values and the exact path is the curve as a chain of straight pieces.

## The residual scaled by each cell's own diagonal: long steps (2026-12-21)

Why: on Corsica neither method could take a time step of 20 yr or more. The failure is in the solve
of the lateral flow, and it is the step's length, not the start: from the fine-step run's own table
at 100 yr a 10-yr step converges and a 20-yr step does not. The solver has no matrix. Each iteration
moves a cell by a part of its residual, which is divided by the specific yield alone, so a cell whose
conductance times the step is large against its storage is moved too far and limits the iteration
(`results_long_steps_solver.txt`).

What was done: `dev.scaled_residual` (on by default under `dev.lake_path`) divides each land cell's
residual also by `1 + theta dt (sum of its face conductances) / (area x specific yield)`, theta the
stage's implicit weight, and a lake cell's residual by that cell's own number. This is Jacobi's
scaling; each equation is multiplied by a positive number, so the root is the same.

What it did: the lake method runs Corsica over 100 yr at every step up to a single 100-yr step. Its
error against a tightly solved 0.25-yr run keeps the trend it had: 1.06 cm at 10-yr steps, 4.4 cm at
20, 6.9 cm at 25, 0.48 m at 50. The cost of the run is nearly flat from 4- to 17-yr steps (798 to
915 solver iterations, 3.1 to 3.4 s on four ranks), so the efficient step there is 4 to 5 yr
(`results_error_accepted_vs_step.txt`). Answers at 1, 5 and 10 yr are unchanged.

What it costs, and what is open:
- At short steps it takes somewhat MORE iterations (Corsica at 1 yr: 1,283 against 1,206; the small
  fixture of `tests/lake_in_solve` at 4 yr: 26 against 14). Not understood yet.
- Wall time on `benchmark/red_lakes` at 1- to 20-yr steps was longer in the one measurement made, on
  a shared machine; it needs a clean timing.
- A lake cell is scaled by its own number. A lake's cells share one level, so the lake's collective
  number is the other candidate; not compared.
- With the shipped method's coupling passes a later pass's solve stalls near a residual of 1e-03;
  not understood, and the key is refused without `dev.lake_path`.
- The trial patch (`trial_jacobi_scaled_residual.patch`) is what the model's code was built from; the
  model's own code gives the same water tables to 0 m on Corsica at 1- and 20-yr steps.

Tests (`tests/lake_in_solve`): TAKES (a stiff 20-yr step that the unscaled solve does not converge on
and the scaled one does), ROOT (solved tightly, the two end on the same water table, 4.0e-09 m), and
CLOSER (at the default tolerances the scaled run ends 7.2e-04 m from that table and the unscaled one
1.2e-02 m). With the lake cells left unscaled the stiff scaled arm does not run.
(CLOSER was withdrawn the same day: that difference was what the coupling passes left at their default
tolerance of 1 cm, not the scaling. See the end of this file.)

## How much of each correction to take: the damping, derived (2026-12-21)

Recorded before it was built, at Andy's request. The derivation is for an idealized problem and is
ours; it is not taken from a source.

**What damping is.** Each iteration the solver has a trial water table and a residual. It moves every
cell by a fraction, beta, of the correction the residual asks for, and Anderson acceleration blends
the last ten such moves. The model's beta has been a fixed 0.5 (`-snes_anderson_beta`,
`src/CreateSNES.cpp`).

**Why there is any.** A cell's correction is worked out with its neighbors held where they are, and
the neighbors are being corrected in the same iteration. Two adjacent cells that each close the
whole gap between them cross over. Before the residual was scaled there was a second reason, that
the correction itself was too large in stiff cells; the scaling removed that one.

**The idealized problem.** A uniform grid, the same conductance on every face, linear. One number
describes a cell's stiffness over a stage:

    s = theta dt (sum of the cell's face conductances) / (area x specific yield)

with theta the stage's implicit weight. The diagonal the residual is scaled by is d = 1 + s. As dt
goes to 0, s goes to 0; s grows in proportion to dt.

**What one damped, scaled iteration does to an error.** Split the error in the water table into
patterns, from smooth (mu = 0) to a checkerboard (mu = 2), mu being the eigenvalue of the grid's
neighbor-averaging operator. One iteration multiplies the pattern mu by

    1 - beta (1 + s mu) / (1 + s)

**Three consequences.**

1. The checkerboard is the pattern that crosses over. It stays bounded only while

       beta < 2 (1 + s) / (1 + 2 s)

   which is 2 at short steps and falls to 1 at long ones: at long steps a full correction sits
   exactly on the edge of oscillating.

2. The damping that removes the checkerboard in one iteration is

       beta = (1 + s) / (1 + 2 s) = d / (2 d - 1) = 1 / (1 + rho),    rho = s / (1 + s) = 1 - 1/d

   It is 1 as dt goes to 0 (cells independent: the scaled correction solves each cell's own equation,
   and anything less than the whole of it only delays) and 1/2 as dt grows (cells ruled by their
   neighbors). rho is also the factor by which one full iteration shrinks the smoothest error, so
   it is a number between 0 and 1 that says how strongly a cell is tied to its neighbors.

3. For the idealized problem alone no damping would be needed: the fastest plain iteration is
   beta = 1 at every step. The real model is not that problem. Its transmissivity moves with the
   water table, cells at the land surface and in lakes obey other rules, and conductance varies from
   cell to cell; each can push the crossing-over pattern past the edge of (1). Expression (2) keeps a
   full margin from that edge.

**What had been measured before this was written** (`results_long_steps_solver.txt`, sections 6 and 7;
Corsica, lake method, 100 yr, solver iterations):

- One beta for all cells: at 1-yr steps 0.85 to 1.0 is best (1,156 to 1,160 against 1,283 at 0.5); at
  20-yr steps 0.5 is best (1,007 against 1,297 at 1.0). The two ends of (2).
- A beta that differs from cell to cell, near (2) with each cell's own d, takes MORE iterations at
  every step (1,375 at 1 yr, 1,756 at 20). So (2) is to be applied as ONE value for the domain, from
  a typical rho, and not cell by cell.

**What is to be built from it.** One damping for the whole domain, the same on every rank, held
through a solve: beta = 1 / (1 + mean rho), the mean taken over the land cells at the start of the
solve. The mean of rho, and not of d or of s, because rho is bounded and is the quantity (2) is
written in; that choice is ours and is the thing to check.

**Built and measured the same day; not switched on** (`derived_damping.patch`,
`results_long_steps_solver.txt` section 8). It does what it was derived to do: the damping it picks
runs from 0.95 at half-year steps to 0.58 at 100-yr steps on Corsica, and the extra iterations of the
scaled solve at short steps are gone (Corsica at 1 yr: 1,153, against 1,283 with the fixed 0.5 and
1,206 unscaled; `benchmark/red_lakes` at 1 yr: 762 against 867 and 749; the small fixture of
`tests/lake_in_solve`: 20 against 26 and 20), with the same answers on both landscapes. At 25- and
50-yr steps on Corsica it takes 11 % more than the fixed 0.5: the mean of rho understates how tightly
the stiff cells are tied there.

It is not on because it uncovers a fault that is not its own. On the small fixture the 4-yr run moves
8.5e-05 m from the 0.25-yr run, where it was 3.8e-07 m; solved tightly, the two steps are still
3.7e-07 m apart, so the difference is error that the run's stopping rules accept. The damping goes in
with the convergence criteria.

CORRECTED the same day, after a probe of which rule ends each solve (`results_long_steps_solver.txt`
section 9): it is not the solve that is accepted early. Every step's last coupling pass is solved in
full, to a residual of 1e-13 on this fixture. What is accepted is the PASSES: the earlier passes of a
step are solved loosely on purpose (a tenfold fall of the residual), and the passes stop when the
largest change of the recharge grid between two of them is under `surface_water.coupling.tolerance`,
1 cm of water, or at the cap of 4 passes. The error left by that rule on this fixture is the
8.5e-05 m. With the fixed 0.5 the same rule happened to leave less. On Corsica the full solves end on
the relative gate (a residual 1e-05 of the step's first), after one loose pass.

**Switched on, 2026-12-21, once the cause of that failed check was known.** The check compares steps of
4, 1 and 0.25 yr to 1e-05 m while the suite's config asked the coupling passes for 1 cm. The suite now
asks for 1e-06 m (and a cap of 12 passes, so that the tolerance and not the cap ends them), and with the
damping on the steps agree to 3.7e-07 m, which is the time-step error. The damping is therefore part of
`dev.scaled_residual`. One claim made earlier in this file is withdrawn: at the default tolerances the
scaled solve did NOT end nearer the true answer than the unscaled one because of the scaling; both
were as far from it as the pass tolerance let them be, and at the tight tolerance both are within
5e-07 m. What remains open is the pass rule itself (the convergence criteria): it stops on how much
the passes last changed, not on how much error is left, and its default of 1 cm leaves up to 9e-05 m
on this fixture at a 4-yr step.

## The passes stopped on the error left, against a share of the time error: tried, not adopted (2026-12-21)

The plan agreed with Andy for the convergence criteria: both loops stop on the estimated error left,
against a target that is a set share of the step's own time-step error. The pass half of it was built
as a trial (`trial_pass_error_share.patch`) and swept (`results_pass_error_share.txt`).

- **The estimate of the error left works.** The last change of the passes times rho / (1 - rho) was
  2.4e-05 m where the true distance was 7e-11 m: honest and cautious.
- **The target does not.** The only time-error estimate the model has is the one its adaptive step
  uses: the difference between the solved head and a straight line through the first stage. It is
  0.5 to 1.3 m a step on Corsica at 5-yr steps, where the run's actual error is 2.6 mm, and 3.3 m on
  the test fixture, where it is 3.7e-07 m. It measures how sharply rates change inside a step, which
  suits a controller of the step's length; it is not the error of the result. A share of it is not
  an accuracy.
- **On Corsica it would not matter in any case.** Every share from 1 to 0.01 gives the same answers
  and the same cost to within 4 %: the steps take two passes whatever the rule, and what those leave
  is already 30 to 370 times below the time-step error.

So the share was never measured, because there is nothing yet for it to be a share of. To derive the
target from the step, the model first needs the scheme's own error estimate (TR-BDF2 has a third-order
companion for this). Until then the passes' target is a depth the user names, and the improvement in
reach is to apply that depth to the error left and not to the last change.

**Held, to return to (Andy, 2026-12-21).** The two test landscapes are small. On a continent, with many
more lakes, dry regions and a wider range of stiffness, the passes and the solve may be where cost or
accuracy is decided, and one fixed depth or one fixed reduction will suit some regions and not others.
The order of work then: (1) build the scheme's own error estimate from TR-BDF2's third-order companion
formula and check it against the measured errors in `results_error_accepted_vs_step.txt`; (2) put the
trial patch back on top of it; (3) sweep the share on more than two landscapes; (4) do the same for
the solve's fixed numbers.


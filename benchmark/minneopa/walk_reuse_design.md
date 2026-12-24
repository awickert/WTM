# Not redoing the whole lake walk at every evaluation: measured, and designed

STATUS (2026-12-25): MEASURED; the reuse forms (a), (b) and (c) are NOT RECOMMENDED, by the numbers below. What the
measurements do support is form (d), the walk's derivative along its event sequence, and that only once a
Newton-type solver has shown how many evaluations it saves (branch `newton-trial`). Nothing here is built into
the model. Branch `walk-reuse-study` holds the instrument (an env-gated hook and probe), the job script, the
reader, this document and `results.txt` section 65, where every number below is pasted from the runs.

LN = `src/lake_network.hpp`, TG = `src/transient_groundwater.cpp`, RES = `benchmark/minneopa/results.txt`. The
run throughout is the Minneopa 30 m run to equilibrium from a saturated start (adaptive steps from 20 days,
error_tol 1.0, residual_water_share 0.001, output.trace.timing), as `agate_chain_ab.sbatch` sets it up.

## 1. The answer in short

- **No unit's inputs are ever the same to the bit from one evaluation to the next.** Of 7.59 million unit-walks
  (2,393 units over 3,173 walks, one rank), none; not one walk in which every unit's inputs were the same; not
  one at 1e-15 relative and four at 1e-12. Exact reuse (a) would save nothing.
- **Within a tolerance it buys little and costs accuracy at the solver's own scale.** At 1e-9 relative: 1.5 % of
  the units, 0.3 % of the units' seconds. At 1e-6: 23.7 % of the units but 9.6 % of the seconds (the units at
  rest are the small ones), and the stored water such reuse would leave out reaches 8.3e-07 m of water against
  the solver's stopping tolerance of 1e-06 m in the worst cell. The time in reach is at most about 5 s of a 450 s
  run (9.6 % of the units' 54 s), and the units' loop is only part of the walk.
- **The event sequences are stable.** A unit's lake events (regime changes, merges and splits, grounds going under
  and coming out) are the previous walk's, token for token, in 97.8 % of unit-walks and 88.6 % of the units'
  seconds over the whole run; after the tenth walk of a solve in 100.0 %. With the dry cells' arrivals counted
  too, 95.3 % and 80.7 %. Where the inputs moved by at most 1e-6 relative, the lake sequence changed in 0 of
  1,685,661 unit-walks. And the output moves in proportion: the relative change of the output over that of the
  input lies between 10^-2 and 10^0 in most unit-walks with the same sequence.
- So **the walk is a piecewise smooth function of its inputs whose pieces almost never change within a solve**.
  That is what a Newton-type solver needs from it (section 5), and it is no help to reuse: every input moves
  at every evaluation, so every event time moves, and the walk has to be made again in any case.

## 2. What was measured, and how (results.txt, section 65)

**The instrument** (`src/walk_reuse_hook.hpp`, `src/walk_reuse_probe.hpp`; on only with `WTM_WALK_REUSE=<dir>`):

- In the walk, one null-pointer test at each of six places (LN: `set_regime` on a change, `set_active`,
  `went_under`, `came_out`, a cell's arrival in `take_arrivals`, and the start of each unit, where everything the
  unit is sent is read with `LakeSeries::each_change`). It writes tokens and moments; it reads the walk's
  state and writes none of it.
- At the call site (TG, after `lake_network_path`), the probe holds each unit's inputs and outputs against the
  previous walk on the same rank:
  - **inputs**: per leaf cell, inflow, starting water, own path (stored at the end, evaporated, time at the
    surface) and direct runoff; every rate change and lump the unit is sent; tau;
  - **outputs**: per cell, stored water at the end, evaporation and shed; and the lakes' levels.
- Its own check: a unit whose inputs are all the same to the bit must give the same answer and the same
  sequence with the same moments. It counts failures (`detbad`, `seqbad`). Both were 0 in every run, so the
  list of inputs is complete. (With no unit ever the same to the bit on Minneopa, the check bites only on the
  small fixture, where 11 unit-walks were the same and gave the same answer.)

**Answer-neutral**: rasters 0.000e+00 against the uninstrumented build of the same commit (122d9855), and the
same evaluations (3174 and 3174 on Minneopa; 237 and 967 on two arms of the `tests/lake_in_solve` fixture). The
lake unit cases pass with the hook in the walk (43 of 43). The 16-rank run is in section 65(c).

**Its cost when on**: about 31 s of walk time on one rank (RANKTIME walk 158.0 s against the parts' 127.0 s);
2.0 MB of output a rank.

## 3. The numbers that decide

### 3a. Where the walk's time is (job 11081058, base build, one rank)

| | seconds |
|---|---|
| RANKTIME walk | 140.683 |
| parts over every cell (setup 6.498, start 29.705, standing 13.897, shedding 6.071, end 24.628) | 80.799 |
| the units' loop (exchange 0.683, unit_setup 2.504, lumps 0.958, rules_spills 12.215, rules_lakes 6.207, sends 2.263, quiet 29.306, next 0.919, advance 0.853, event 1.762) | 57.670 |

(Sums are mine, of the pasted parts.) A form that works unit by unit reaches the 57.7 s by itself. It reaches
the 80.8 s only if the per-cell parts also become per unit, which is what the margin walk (`margin_walk_design.md`)
does for cells no lake reaches.

### 3b. Inputs unchanged, by tolerance (share of units / of their cells / of their seconds)

| walks | bit | 1e-15 | 1e-12 | 1e-9 | 1e-6 |
|---|---|---|---|---|---|
| all 3,173 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1.5 / 0.2 / 0.3 | 23.7 / 12.1 / 9.6 |
| loose passes (1,341) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1.2 / 0.2 / 0.2 | 16.2 / 8.9 / 6.1 |
| full passes (1,832) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1.7 / 0.3 / 0.3 | 29.2 / 14.5 / 12.8 |
| attempts 1-10 (947) | 0 | 0 | 0 | 0 / 0 / 0 | 1.1 / 0.2 / 0.2 |
| attempts 21-30 (779) | 0 | 0 | 0 | 3.5 / 0.5 / 0.7 | 55.6 / 30.3 / 27.7 |
| attempts 41-50 (83) | 0 | 0 | 0 | 6.6 / 1.4 / 1.6 | 43.8 / 29.1 / 26.7 |
| 2nd walk of a solve (265) | 0 | 0 | 0 | 5.3 / 1.1 / 0.9 | 38.8 / 25.1 / 17.1 |
| walks 4-10 of a solve (1,181) | 0 | 0 | 0 | 1.3 / 0.2 / 0.2 | 19.1 / 10.2 / 7.3 |
| last walk of a solve (265) | 0 | 0 | 0 | 4.7 / 0.9 / 0.8 | 41.5 / 25.6 / 18.0 |

The first walk of a solve is held against the last of the solve before, which has another tau (another stage
or another step), so its inputs differ by construction (0.3 % at 1e-6).

**Sent water carries the change downstream, and the own inputs alone are not the reason**: with the own inputs
alone (d_own) the shares are nearly the same (24.9 % at 1e-6 against 23.7 %). Every cell's inflow moves.

### 3c. Event sequences (share of units / cells / seconds with the previous walk's sequence)

| walks | A (lakes) | B (A and the dry cells' arrivals) |
|---|---|---|
| all | 97.8 / 96.4 / 88.6 | 95.3 / 89.2 / 80.7 |
| loose / full | 96.2 / 93.2 / 78.6 against 99.0 / 98.7 / 97.8 | 92.1 / 80.7 / 66.1 against 97.8 / 95.4 / 94.1 |
| attempts 1-10 | 94.8 / 90.7 / 74.9 | 90.4 / 77.8 / 63.2 |
| walks after the tenth of a solve (1,262) | 100.0 / 100.0 / 100.0 | 100.0 / 99.7 / 99.5 |

By the size of the input change (unit-walks, A differs / A same): (1e-9, 1e-6]: 0 / 1,685,661; (1e-6, 1e-3]:
29 / 2,918,953; above 1e-3: 17,265 / 1,722,822; a different count of what it is sent, or another tau: 148,293 /
985,203.

The moments of the events move even where the sequence is the same: the largest shift in a walk is 3.9e-03 of
tau at the median walk, and up to 1.4 tau at the largest. A shift larger than the stage can only come from a
walk held against one of another stage (the first walk of a solve); that reading is mine and was not separated.

### 3d. Is the response smooth? (floor of log10 of d_out_rel / d_in, unit-walks with 0 < d_in < infinity)

Sequence A the same: 0: 3,027,181; -1: 2,525,574; -2: 687,765; -3: 131,968; below that 48,191 together; +1:
17,517; +2: 1,165; +3: 13; output exactly unchanged: 2,825. Sequence A different: -1: 11,813; 0: 5,027;
-2: 347; +1: 86; +2: 6.

So the output's relative change is at most that of the input in all but 0.3 % of unit-walks with the same
sequence. (A relative change is the largest over a unit's cells and fields, so this is a bound, not a slope.)

### 3e. Where the time is by unit

The 24 busiest units (1 %) take 31.3 % of the units' seconds, the busiest 10 % take 59.9 %. All are level 0 on
one rank. The busiest unit (6,372 cells, 3,658 lake events a walk) has inputs within 1e-6 in 1.8 % of walks.
The time is concentrated in large, active units, and those are never at rest: 9.6 % of the units' seconds are
in unit-walks within 1e-6.

### 3f. What the solver asks of the walk

The residual at a lake cell is `(V(w) - target) / Sy` (TG, after the walk), with `target` the walk's stored water
at the end. So an error `e` in a cell's stored water at the end is an error of `e` in meters of water in that
cell's residual, as `residualWater` measures it. A solve stops on `res_max < residual_water_tol`, resolved on this
run to "0.001 of 0.001 m of water ... = 1e-06 m" (the run's output; it ended 144 solves), or on the water-step test
(`water_volume_tol 1e-08`, relative). A reuse that leaves out `e` puts a floor of about `e` under the residual of
that cell, and moves that cell's root by about `e` of water. Against the previous walk, reuse at 1e-6 would have
left out up to 8.274e-07 m (median walk 9.077e-08 m); at 1e-9, up to 9.156e-10 m.

## 4. The candidate forms, by these numbers

### (a) Exact reuse (a memo keyed on the unit's inputs, the pattern of `LakeStandingMemo`)

Saves **nothing**: 0 of 7.59 million unit-walks had the same inputs to the bit (3b). It changes no answer, and
it costs a comparison of every input at every walk (the probe's own comparison is part of its 31 s). Do not
build. The one place where an input is the same to the bit is the starting water within a stage, and that is
already kept (`LakeStandingMemo`, F1 of the margin walk).

### (b) Reuse within a stated tolerance

This is SAMPLING: an answer decided at one evaluation and used at another. By the numbers:

- **What it could save**: at 1e-9, 0.3 % of the units' seconds (about 0.2 s of 57.7 s); at 1e-6, 9.6 % (about
  5.5 s), against a run of 458 s. Not more, because the units at rest are the small ones (3e).
- **What it injects**: at 1e-6, up to 8.3e-07 m of water in a cell's target, against the previous walk. A kept
  answer is held against the inputs it was made for, so its error grows as the inputs drift away within the
  tolerance. The trial (section 65(d): `WTM_WALK_REUSE_TOL`, where the walk is still made but a reusable unit's
  answer is replaced by its kept one) measures what this does to the solve and to the settled table.
- **Verdict**: it cannot pay, whatever the trial shows. The saving is below the run's noise between nodes, and
  the injected error is at the scale of the solver's stopping tolerance. A tolerance that injected much less (1e-9)
  saves nothing. It is also the design the project has ruled out ("couple or mark the event; never sample and
  re-apply").

### (c) Incremental update: keep the sequence, re-time it

The sequence is stable (3c), so this is the form the numbers are most tempting for. What it would actually save:

- **The walk is not piecewise LINEAR in its inputs.** A lake's rate between events is linear in its cells'
  inflows (`ground_in` sums area times inflow; LN `pooled_own`). But the moment of an event is
  (volume to go) / rate, a rational function. And a dry cell's feed and arrival come from `evaporation_path`,
  which inside the extinction ramp is an exponential approach (`src/evaporation_path.hpp`). So re-timing means
  computing every event moment and every cell's plan again from the new numbers, along the kept sequence.
- **Every input moves at every walk (3b)**, so all of that has to be done for every unit at every walk: the per-cell
  parts (80.8 s) and the integration of the rates sent in (quiet, 29.3 s) stay.
- **What re-timing removes is the decisions**: the rules' rounds (rules_spills 12.2 + rules_lakes 6.2 = 18.4 s)
  and part of next/event (2.7 s). The check that keeps it exact must ask, at every event and every interval
  of the kept sequence, the same sign questions the rules ask: would a lake now fall, merge, spill, split, or stop
  giving (`rules_of(k, true)`, the look-only form). That is the rules' own work, minus the actions. On the
  numbers of section 22b of RES, 46 % of rule rounds changed something on the saturated run and 26 % here
  (rule_rounds_changed 7,848,994 of rule_rounds 30,393,921, job 11074945), so most of a round is already the
  look-only part.
- **Upper bound**: about 21 s of a 141 s walk (15 %), less the check, for a second implementation of the walk's
  logic (every rule restated as a predicate on a recorded interval) that must agree with the first to the bit.
- **Verdict**: does not pay for what it costs to build and hold. Not recommended.

### (d) The walk's derivative

What the measurements say for a Newton-type solver (branch `newton-trial`) and for equilibrium runs
(`equilibrium-path`):

1. **A finite-difference Jacobian-vector product through the walk is well posed.** For input changes up to 1e-6
   relative, the lake sequence changed in 0 of 1,685,661 unit-walks and sequence B in 1. PETSc's default
   differencing step is near the square root of machine precision relative to the iterate (unverified for this
   build's options). So a Jv product almost never crosses a switch, and when it does it sees a jump (the
   saddle switch of RES sections 4 and 5 is of this kind).
2. **The response is proportional**: d_out/d_in is O(1) or smaller in 99.7 % of same-sequence unit-walks (3d).
   There is no sign that the walk amplifies small changes, so the differenced Jacobian is not dominated by noise
   from the walk.
3. **The pieces are fixed within a solve** (sequence A in 100.0 % after the tenth walk of a solve). A Newton
   iteration that has settled its active set of lake events will not see them change from iteration to
   iteration. Where they do change (the first walks of a solve, the first ten step attempts: 74.9 % of the
   seconds the same), a Newton step can jump across a switch; a line search or a trust region has to allow for
   it.
4. **The exact derivative is available along the sequence.** With the sequence fixed, every output is a smooth
   function of the inputs: event moments by the implicit function theorem (d t_event = -(d volume to go) / R +
   (volume to go) dR / R^2, with dR linear in the inflows), cell plans by differentiating `evaporation_path` piece
   by piece. A forward-mode TANGENT WALK can compute J v in one pass along the recorded sequence, with no
   decision made (the decisions are those of the base point, which is exactly what the derivative at that
   point means: coupling, not sampling). It costs about as much as a walk's arithmetic without the rules.
5. For **equilibrium runs**: the same holds, and at equilibrium the sequence stops changing altogether (attempts
   41-50: sequence A 99.8 % of the seconds). A Newton iteration on the steady state sees one fixed piece of
   the walk almost everywhere. The lakes resting on a switch (a rate near zero at a saddle) are where it does
   not, and those are few: 29 unit-walks of 2.9 million changed their sequence for input changes in (1e-6, 1e-3].

### (e) What the measurements suggest instead

- **Fewer evaluations, not cheaper ones.** Every input moves at every evaluation, and the walk's response is a
  smooth function with stable pieces. So the gain is in a solver that needs fewer evaluations of that function
  (d), and the reuse question becomes the TANGENT WALK's: within one Newton step the base point is fixed, so its
  recorded sequence is exact for every Krylov iteration of that step. That is the one place where keeping a
  unit's sequence from one walk to the next is coupling, not sampling.
- **The per-cell parts stay the largest part** (80.8 of 140.7 s). They are the margin walk's subject, and the
  margin walk measured them as mostly moved rather than removed (RES 49). Of them, `standing` (13.9 s) depends
  on the starting water alone, which is constant through a stage. The memo already keeps the phase's result; the
  13.9 s is, by my reading of LN (the memo's restore loop), restoring it into the walk's arrays at every walk, which the margin walk's lazy `open(c)` would turn
  into a per-cell read where touched.
- **Units at rest are not worth chasing.** They are the small ones (3e).

## 5. The form recommended, and when

**Recommended: build none of (a), (b), (c).**

**(d), the tangent walk, is the long-term form, but it waits on one measurement**: how many evaluations a
Newton-Krylov solve takes against Anderson's on this run (branch `newton-trial`). It is worth building only if
Newton cuts the evaluations by more than the tangent walk adds per evaluation. A Jv by differencing costs one
full walk, and the tangent would replace that with one pass without the rules: about 15 % less a product by 3c,
plus the accuracy of an exact derivative.

The design, for when that measurement is in:

| Object | Kept per | Keyed on | Decided | Used |
|---|---|---|---|---|
| `LakeSequence` (per unit: the tokens of B with their moments, and at each interval the lake's regime, mg, W, rate, and each dry cell's plan piece) | unit, on the rank that walks it | the base point of a Newton step (the solver's iterate number and stage; the inputs need no key: the tangent is defined AT that point) | the ordinary walk at the base point, which records it | each J v product of that Newton step: the tangent walk reads it |
| `LakeTangentIn` (per cell: d inflow, d own path; per unit: the d of every change and lump it is sent) | cell / unit | the vector v | the model's pass (d inflow is the pass's own linearization) and the units upstream | the tangent walk |
| `LakeTangentOut` (per cell: d stored_end, d evaporated, d shed; per unit: the d of what it sends) | cell / unit | v | the tangent walk | the residual's lake rows, and the units downstream |

- **Decided and used**: the sequence is decided by the base-point walk and used only for products at that point.
  It is never carried to another iterate: the next Newton step's base walk records a new one. Nothing is
  sampled.
- **The identity test, at the place the mechanism acts**: a unit case and a model check flag that, at every J v,
  also difference the full walk: (walk(x + h v) - walk(x)) / h at several h. The test passes when the
  difference approaches the tangent at first order in h. That identity is between the walk and its own
  derivative, on the lake cells' targets, which are the objects the tangent writes. Where the sequence at
  x + h v differs from the recorded one, the difference is not expected to agree; the check counts those cases
  rather than tolerating them.
- **On the margin walk**: the tangent touches exactly the cells the base walk touched (its opened list) plus each
  cell's own path. That is the margin walk's set, so the tangent inherits its lazy state and its `open(c)`.
- **Across ranks**: a unit's sequence lives on the rank that walks it. What crosses a rank link is the tangent of
  what a unit sends: a series of (moment, rate) pairs with their d's, through the same exchange, level by level
  (`LakeParts::exchange` doubles in size). The tangent of a moment matters: a change sent at a moved moment is
  part of the derivative.
- **Build order, each commit keeping the answer** (the tangent is new code that only adds a product):
  T0 record the sequence in the walk (an object, no reader), bit-identical; T1 the tangent of one cell's
  `evaporation_path`, unit-tested against differences; T2 the tangent of one unit with no sends, against
  differences of the walk on every landscape of `src/test_lake_network.cpp`; T3 sends within a rank; T4 across
  ranks; T5 the model's `MatShell` J v using it beside the differenced one under a check flag. Only T5 touches
  the solver.
- **Cost**: LN (the record: about ten places, the six of this instrument plus the cell plans; the tangent walk: a
  new function beside the walk, roughly half its size, since it has no rules), LP (the exchange of tangents), TG
  (the J v shell, the lake rows), `src/test_lake_network.cpp`. It invalidates no result in `benchmark/` until
  the solver uses it; then every timing of RES 18 to 60 is of another solver. The series and windows (RES 44 and
  45) are reused as they are: the tangent of a window is a window on the tangents of its feed's entries.

## 6. What is open

- The 16-rank run (section 65(c)): whether the shares hold when units cross ranks and sends arrive by the
  exchange.
- The trial of (b) (section 65(d)): what injected error does to the evaluations and to the settled table.
- Whether a Newton-type solver needs fewer evaluations here: `newton-trial`'s measurement, which decides (d).
- The 2.2 % of unit-walks where sequence A differs, by input change: whether they are the saddle-type switches of
  RES 4 to 8 (a rate's sign near zero) or ordinary first-walk-of-a-solve changes. Not separated here.

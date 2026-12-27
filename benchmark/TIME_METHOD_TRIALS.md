# Time-method trials, December 2026: what was tried, and why TR-BDF2 stays

Equilibrium and transient runs share one time method: TR-BDF2 (Bank et al. 1985; Hosea and Shampine 1996) with the
default step controller (60-day first step, growth 2, `error_tol` 0.5 for equilibrium). Between 25 and 27 December
2026 we tried three alternatives to it on the Minneopa DEM watershed and on Corsica. None was cheaper where the model
actually runs, so none was adopted. This file records what was tried, what it measured, and where the code is, so
that nobody has to walk the same path again without knowing it.

The agents' full reports, with every job number, are in `time_method_trials/`: `long_step_report.md` (the stall, the
backward-Euler first stage, and SER) and `sdirk2_report.md`.

## The problem the trials aimed at

TR-BDF2's first stage is the trapezoidal rule. Half of its flux is taken at the start of the step, with the
transmissivity of the start. A cell that starts at its surface (transmissivity at its largest, under the exponential
law) beside lower neighbors is drained at that rate for gamma dt / 2. The implicit half can give back only a bounded
inflow, because the cell's own transmissivity falls exponentially as it drains.

- At a 1-yr step the give-back covers the drain, and the cell's equation has a root near -18 m.
- At a 10-yr step it does not: the cell's residual has a positive local minimum near -20 m and no zero within 640 m
  of the surface. Every Anderson setting tried parks the cell at that minimum and runs to the 10,000-iteration cap.

The trapezoid is A-stable but not L-stable; with an exponential transmissivity its overshoot at a stiff cell is
unbounded. Saturated starts and the 60 m hand-down both put cells at their surface beside lower ground, so both meet
this mechanism once the step is long enough. Every capped solve in five fork-master runs was a first-stage solve.

A second mechanism appears only at 50-yr steps once the first is removed: a capped dry cell's residual is still
divided by its Jacobi scale (about 7,500 at a 50-yr step), so the solve moves it about 1/7,500 of what its equation
asks and stalls on a flat floor. A trial that left that residual unscaled (branch `capped-scale-trial`) did not
remove it.

## What was tried

| Trial | Branch (head) | What it is |
|---|---|---|
| Backward-Euler first stage | `stage1-implicit` (bb21f822); `s1-pre` (a4a978ef), the same before the July evaporation rule | The first stage's flux taken wholly at the new state (theta = 1), equilibrium runs only (`dev.equilibrium_first_stage`). First order. |
| SER step growth | `stage1-implicit` | Pseudo-transient continuation (Mulder and Van Leer 1985; Kelley and Keyes 1998): the step grows with the fall of the steady residual, which is the BVP's own stopping norm (`dev.step_growth: ser`). Ratio held between 0.5 and 4. |
| SDIRK2 | `sdirk2-trial` (465a5d13) | Alexander's (1977) two-stage SDIRK, gamma = 1 - 1/sqrt(2): second order, L-stable, every stage implicit (`dev.time_method: sdirk2`). |
| Unscaled capped residual | `capped-scale-trial` (b647d49f) | The second mechanism above. Negative. |
| Stall trace | `long-step` (7c2f549f) | The probes that located the first mechanism. |

None of these branches is merged. Each is kept as a record.

## Results

All Minneopa runs: 8 ranks pinned to cores, the clock fix (d8df8dd5) in, settled precision matched (every arm within
3 mm of the reference, median differences about 1e-9 m). Counts are model evaluations.

**Equilibrium, first stage and step growth** (build 805a931e; jobs 11334399, 11338198):

| Arm | Saturated start | 60 m hand-down |
|---|---|---|
| TR-BDF2, default steps | **4093** | **3362** |
| Backward Euler, default steps | 4757 | 4012 |
| Backward Euler, 1-yr first step, growth 3 | 4948 | 3690 |
| Backward Euler, 10-yr first step | 9156 | 14348 (one cap) |
| Backward Euler + SER, 1-yr first step | 6293 | 4537 |
| Backward Euler + SER, default first step | 7167 | |
| TR-BDF2, 1-yr first step, growth 3 | 14347 | 13008 (one cap) |

The same order holds on a base before the July evaporation rule (0854b666): saturated 3157 against 3362, hand-down
1644 against 1883.

- **Why backward Euler loses.** Its first stage costs more per step on the default path (183 evaluations a step
  against 146 from saturated; 154 against 129 from the hand-down). The long steps it makes possible never pay: the
  default controller does not take the steps where the trapezoid fails, and bold first steps cost more under either
  first stage.
- **Why SER loses.** From the default first step it grows too slowly (270 to 333 steps). It beat backward Euler's
  error controller only from a saturated 1-yr first step on the earlier base (4176 against 7788).

**SDIRK2** (build f9ba4257 against d8df8dd5; jobs 11334615, 11334611, 11334620, 11334621, 11334851, 11334616):

- TR-BDF2 and Alexander's SDIRK2 have the same stability function, so on a linear problem they end every step at the
  same state. The embedded first-order companion, b-hat = (1, 0), is exactly the existing step-error estimate, so
  `error_tol` means the same under both.
- Equilibrium, default steps: 3941 evaluations against TR-BDF2's 4086; tables within 8.1e-4 m.
- Bold 1-yr first step, growth 3: 4242 against 13,628 (TR-BDF2 capped once in its first stage).
- Fixed 1-yr steps from saturated: SDIRK2 runs (1068 evaluations); TR-BDF2's first stage caps at step 1. At 10 and
  50 yr SDIRK2's second stage diverges instead (DIVERGED_DTOL). The second stage carries (1 - gamma) dt f(Y), the
  first stage's rate held over 0.71 dt; that this is the cause is a hypothesis, not measured.
- Transient (P - ET cut 20 %, 20 yr, truth at 2 yr / 1000): the same median error at each step length. At matched
  median precision TR-BDF2 is 5 to 12 % cheaper at fixed steps and SDIRK2 2 to 6 % cheaper under the adaptive
  controller. The benchmark does not resolve the largest single-cell error (two truths differ by up to 6.8e-2 m).
- No realistic transient reached a first-stage cap: the largest accepted steps were 9.1 yr (Corsica, separate model)
  and 21.3 yr (Minneopa, 100-yr transient with one save).

## Decision (Andy, 27 December 2026)

Keep TR-BDF2 and the default step controller for both run types. SDIRK2 wins clearly only at bold steps the
controller never takes, and adopting it would regenerate every transient suite's references for a few percent either
way. The trial branches stay unmerged.

## Worth keeping for later

- **Long steps need a tighter water tolerance.** At one 10-yr backward-Euler step the books residual falls with
  `water_volume_tol` and then stops: 1.62e4 m^3 at 1e-8, 1.82e3 at 1e-9, 38.8 at 1e-10 and 1e-11 (job 11334400). If
  long steps are ever used, that tolerance has to tighten with the step; 1e-9 cost 26 to 47 % more evaluations on
  that step.
- **A check for bold first steps**: `benchmark/minneopa/agate_first_step_long.sbatch` on `stage1-implicit`. It fails
  on the trapezoid, which is its purpose if bold starts are ever wanted.
- **One struct for the two-stage coefficients** (`trbdf2::TwoStageMethod`, on `sdirk2-trial`): every site that uses
  gamma and the step weights reads one definition. TR-BDF2's residual is bit-identical under it. It is the place to
  start if another two-stage method is tried.
- **If the stall must be cured**, the first mechanism is the trapezoid's start-of-step flux at a cell leaving the
  high-transmissivity zone. Taking that flux along the cell's own path within the stage, instead of at the start
  state, was proposed and never built.

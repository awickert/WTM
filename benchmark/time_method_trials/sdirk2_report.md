# SDIRK2 trial report -- COMPLETE

Branch `sdirk2-trial` from fork/master 01406f6a, worktree
/home/awickert/models/WTM/.claude/worktrees/agent-a65a5287cfddcaefb.

## Log (appended as it happens)

- 2026-12-26: branch created at 01406f6a. Reading TR-BDF2 implementation.

## Step 1: what each piece becomes under SDIRK2 (written before coding)

Write SDIRK2 (Alexander 1977, g = 1 - 1/sqrt2 = 0.2929) in the same stored-water form as TR-BDF2, with
F = dt*(net outflow/A + removal), R the step's recharge, E1, E2 the pins' multipliers. Taking the stage-1 rate
from stage 1's own equation, dt*k1 = (V(Y1) - V0)/g (pins and evaporation included), stage 2 becomes a BDF-like line:
  stage 1:  V(Y1) - V0 + g F(Y1) - g R + E1 = 0                       (backward Euler over g dt; NO F(w^n) term)
  stage 2:  V1 - C1 V(Y1) + C2 V0 + C3 F(V1) - C3 R + E2 = 0,  C1 = (1-g)/g = 2.4142, C2 = (1-2g)/g = 1.4142, C3 = g
So the code's stage-2 residual, carries and books are the SAME expressions with other numbers; stage 1 drops
the explicit half. Identities: C1 - C2 = 1; C1*g + C3 = 1 (recharge); flux step weights
W_OLD = C1*s1_old = 0, W_Y = C1*s1_impl = 1 - g = 0.7071, W_NEW = C3 = 0.2929 (sum 1; W_Y*g + W_NEW = g(2-g) = 1/2
exactly: second order); exfiltration WE_STAGE1 = C1, WE_STAGE2 = 1.
Piece by piece:
- coefficients: one struct per method (gamma, C1, C2, C3, stage-1 implicit and old-state shares); step weights derived.
- stage-1 residual: s1_impl*F(iter) + s1_old*F(w^n); SDIRK2 s1_old = 0, so compute_tr_explicit is skipped.
- stage-2 residual: unchanged form, the method's C1, C2, C3.
- scaled residual theta: stage 1 s1_impl (TR 0.2929, SDIRK2 0.2929), stage 2 C3 (0.2929 both).
- books: accumulate_tr_bdf2_step_fluxes with the method's W (W_OLD = 0 for SDIRK2), exfiltration C1*E1 + E2.
- skim debit (SkimDebit, stage1_source, stage2_source): use GAMMA, C1, C3 of the method; C1*s1 + s2 = R holds.
- extended FSM per stage: stage 1 tau = g dt, inflow = (source - s1-weighted flux)/tau; stage 2 tau = (1-g) dt,
  carried = C2*(...). lake_stage2_carried uses C2 only. The runoff part to stage 2 is (C3 + C2 g)/(1-g) = 1 in both
  (TR: C3 + C2 g = 1 - g; SDIRK2: g + (1 - 2g) = 1 - g). lake_moved_step (plain sum) needs only C1 - C2 = 1.
  Nothing in the extended FSM assumes the trapezoid; it sees a start, an inflow rate and a length per stage.
- first stage from a line: h^n + (g dt/dt_before)(h^n - h^(n-1)) with the method's g.
- restart file: holds nothing stage-specific (grep: no tr_/stage fields in restart.hpp, carried_state.hpp). Nothing.
- ERROR ESTIMATE. Embedded first-order companion b_hat = (1, 0): y_hat = y_n + dt f(Y1). Since stage 1 is backward
  Euler, dt f(Y1) = (V(Y1) - V0)/g, so y_hat = V0 + (V(Y1) - V0)/g: EXACTLY the existing line through
  (0, V0), (g, V(Y1)) evaluated at 1 (est_line_volume with s = 1/g). The estimate is y1 - y_hat = g*dt*(k2 - k1).
  Any first-order b_hat gives c*dt*(k2 - k1); only the constant c = b_hat1 - b1 changes. Source: the embedded-pair
  construction of Hairer & Wanner, Solving ODEs II, sec. IV.8 (any b_hat with sum 1 is first order). I did NOT find a
  clean published table naming b_hat = (1, 0) for Alexander's method; arXiv 2602.15271 appears to use (2/3, 1/3)
  ("SDIRK21"), read from a garbled extraction, UNVERIFIED; its c would be 0.0404 against 0.2929 here.
  Chosen (1, 0) because it is the existing estimator term for term, so the controller and error_tol mean the same.
  CONSTANT, computed (sympy, y' = lambda y): the estimate's leading term is 0.20711 z^2 for BOTH methods
  (next 0.12132 z^3 for both); the true local error's leading term is 0.040440 z^3 for both.
  FINDING (computed, not assumed): TR-BDF2 (g = 2 - sqrt2) and Alexander's SDIRK2 have the IDENTICAL stability
  function R(z) (sympy simplify of the difference = 0). On any linear constant-coefficient problem with constant
  source they give the same w^{n+1}. They differ only through the nonlinearity (T(w), evaporation, pins, lakes)
  and in where the stage value sits (Y at 0.586 dt, trapezoid, vs 0.293 dt, backward Euler).
  Consequence for step 2: the linear order test shows order 2 for both, and the two coincide; I add an identity check
  that they coincide, and a smooth nonlinear case where they differ.
Nothing found that cannot be carried over. Proceeding to code.

## Step 2: code (commits on sdirk2-trial)
- a9b6b14d coefficients as one struct per method; residual, books, skim debit, estimate read trbdf2::method()
- af100754 dev.time_method: tr_bdf2 (default) | sdirk2
- 72494f66 unit cases for both methods (identities, books, skim, lake carry, order 2 linear+nonlinear, shared R(z))
- 6b50f41f TR-BDF2 first-stage flux as one product when shares are equal (bit identity with base intended)
Order ratios computed in python beforehand (same algebra as the unit case; NOT the unit binary): linear 4.0897, 4.0452,
4.0227 for both methods (identical to 1e-11); nonlinear V'=1-V^2: TR 4.0884, 4.0381, 4.0176; SDIRK2 4.1184, 4.0549, 4.0264.

## Agate (G=/projects/standard/awickert/awickert/claude-wtm/sdirk2)
Trees: t2 = 6b50f41f (build job 11330751, exit 0), base = 01406f6a (build job 11330752, exit 0).
Submitted: 11331045 unit + bite; 11331046 check.sh --model new timestep budget on t2; 11331047 same on base;
11331048 Minneopa equilibrium arms (base_tr, tr, sd, tr_bold, sd_bold; two rounds, second reversed);
11331049 Minneopa fixed long steps 1, 10, 50 yr from saturated, both methods (3 steps each).

### Unit + bite (job 11331045, acn01, load 60.83, t2 6b50f41f)
- run_unit_tests.sh: n=1, 2, 4 PASS (213 passed each).
- Order case, clean header: linear ratios 4.08967, 4.04516, 4.02266 (both methods); nonlinear TR 4.08838, 4.03814, 4.01764;
  SDIRK2 4.11841, 4.05493, 4.02645. Whole file 15 cases, 118 assertions, all passed.
- BITE sdirk2 C2 x1.001: SDIRK2 linear ratios 0.909325, 0.576436, 0.524319; nonlinear 0.394211, 0.493387, 0.504389;
  order case FAILS; whole file 6 of 15 cases fail.
- BITE sdirk2 C3 x1.001 (C1, C2 untouched): ratios 3.78867, 3.10087, 2.06375 (lin), 3.51631, 2.53422, 1.59837 (nl): FAILS.
- BITE TR-BDF2 s1_old x1.001: TR linear 3.05127, 2.00353, 1.33101; nonlinear 7.42858, 0.322552, 0.851081: FAILS;
  SDIRK2 untouched in that build (4.08967 ...).

### Note on counting caps
In fixed mode a capped solve prints "SOLVE NOT CONVERGED: ... reached the iteration cap" and the run stops (no DTFAIL
line), so the jobs' caps= field reads 0 there; caps are counted from those lines afterwards.
- (b) first result, job 11331049, tr_f1_r1 (TR-BDF2, fixed 1 yr, saturated): exit 1, wall 385 s. Step 1 passed (2 passes;
  pass 2 stage solves 8 and 406 its); "191 land cell(s) ... stand under the head of every neighbor, by up to 91.068 m".
  Step 2: "SOLVE NOT CONVERGED: TR-BDF2 stage 2 (BDF2), step of 3.1536e+07 s (1 yr): reached the iteration cap of 10000
  ... residual 4.656e-04; the run stops." (stage 2, not stage 1.)
- Node acn05 at 16:10: load average 134.15 on 128 cores; jobs 11331048 and 11331049 share it; two of base_tr_r1's ranks sat
  on one core (psr 39, 50.4 % each). WALL TIMES FROM THESE TWO JOBS ARE NOT USABLE FOR TIMING; evaluations are.
- (d) Corsica transient (benchmark/corsica_transient, separate model, adaptive) settle + leg 1 for both methods: job 11332261.
- Area suites, check.sh --model new timestep budget (default method, TR-BDF2): t2 job 11331046 "22 of 22 passed in 339 s";
  base job 11331047 "22 of 22 passed in 237 s". Includes golden_in_solve (references unchanged) and lake_in_solve*.
- (b) job 11331049, sd_f1_r1 (SDIRK2, fixed 1 yr, saturated): exit 1, wall 223 s (load 87.90, node shared; wall not usable).
  Step 1: 2 passes, stage solves 18 and 199 its; "10 land cell(s) ... under the head of every neighbor, by up to 1.107 m"
  (TR-BDF2: 191 cells, 91.068 m); cycle 1 max |dwtd| 20.5499 m (TR-BDF2 97.7178 m); budget d_resid -2.166e+01 m3 of
  d_rech 2.513e+08 m3. Step 2: 142 its, max |dwtd| 4.06314 m. Step 3: "SOLVE NOT CONVERGED: SDIRK2 stage 1 (backward
  Euler), step of 3.1536e+07 s (1 yr): reached the iteration cap of 10000 ... residual 2.904e-04; the run stops."
  So at fixed 1-yr steps from saturated SDIRK2 ALSO caps, at step 3 in its backward-Euler first stage (TR-BDF2 capped at
  step 2, in its BDF2 second stage).

### (a) transient setup (submitted)
Minneopa DEM watershed, 8 ranks pinned. Start: this build's own equilibrium (settle job 11332609: TR-BDF2 default
path from job 11228513's fine_sat_r1 150-yr snapshot). Forcing: precipitation rewritten as ET + 0.8 (P - ET) (P - ET
cut 20 %), inputs fixed, run.type transient, tol 0, 20 yr, saves every 4 yr. Truth: fixed dt = 2 yr/1000 = 63072 s,
both methods (jobs 11332610 TR-BDF2, 11332611 SDIRK2). Ladder fixed 2, 1, 0.5 yr (job 11332612), adaptive error_tol
0.1, 0.03, 0.01 from a 60-day first step (job 11332613); both methods, two rounds alternated, all after the settle.

### (d) Corsica transient, adaptive (job 11332261, acn14, load 70-72, 4 ranks pinned; model: separate, error_tol 0.01)
settle (TR-BDF2, 100 yr): exit 0, largest accepted dt 2.394765e+08 s (7.59 yr), no DTFAIL.
leg 1 (300 yr wet -> dry, forcing re-interpolated every 10 yr), both rounds give the same lines:
  TR-BDF2: exit 0, wall 21 / 18 s, DTTRACE lines 306 (0 rejected), largest accepted dt 2.881921903e+08 s (9.14 yr);
           DTFAIL 2, both stage 2, kind=trial (growth-by-cost stop, 7 and 24 its); caps 0; stage-1 stops 0.
  SDIRK2:  exit 0, wall 18 / 23 s, DTTRACE lines 361 (0 rejected), largest accepted dt 2.394765e+08 s (7.59 yr);
           DTFAIL 1, stage 1, kind=trial (27 its); caps 0.
  300 yr table, SDIRK2 vs TR-BDF2 on land: median 5.947e-05, max 2.702e-02 m, 6 of 14064 cells over 1 cm.
  (Evaluations: the separate model prints no SOLVETIME line; not compared.)
READ: on this realistic transient the controller's steps reach 9.1 yr and no TR-BDF2 stage-1 solve caps or stops.

### (c) first observation, base build 01406f6a, TR-BDF2, default equilibrium path (job 11331048, base_tr_r1)
Step 7: after a growth trial to 1.6477e+07 s stopped at 535 its, the retry at 8.23852e+06 s (0.2612 yr):
"DTFAIL dt=8.238522914e+06 stage=stage1 kind=cap reason=DIVERGED_MAX_IT iters=10000 fnorm=9.871476308e-05
next=2.059630728e+06". STEPTIME since_first_step went from 89.1 s (step 6) to 1425.7 s (step 7): the capped first stage
took about 1300 s of the run (on the overloaded node). So the trapezoidal first stage caps at a 0.26-yr step on the
default equilibrium path of today's master; section 95 (build baf329ca) recorded no cap on this config.
- (b) job 11331049, fixed 10 yr from saturated:
  tr_f10_r1: step 1: "SOLVE NOT CONVERGED: TR-BDF2 stage 1 (trapezoidal), step of 3.1536e+08 s (10 yr): reached the
    iteration cap of 10000 ... residual 2.857e+01; the run stops." (after a 2-iteration loose pass 1)
  sd_f10_r1: step 1: "SOLVE NOT CONVERGED: SDIRK2 stage 2, step of 3.1536e+08 s (10 yr): ended DIVERGED_DTOL after 45
    iterations, residual 8.456e+05; the run stops." Its stage 1 (backward Euler) converged.
  HYPOTHESIS (not measured cell by cell): SDIRK2's stage 2 carries (1 - g) dt f(Y1), the stage-1 rate held over 0.707 dt
  (C2 x (V(Y1) - V0) = 1.414 x stage 1's change). At a cell stage 1 drained hard, stage 2 asks for 2.414 times that
  drainage again at Y1's rate: the same start-of-stage flux that stalls the trapezoid, moved into the second stage.
  Any two-stage SDIRK has this term (a21 = 1 - g != 0).
- Settle job 11332609 (TR-BDF2 default path, from a settled 962871db snapshot) also capped: "DTFAIL dt=3.363025078e+08
  stage=stage2 kind=cap ... fnorm=1.140768123e-03" then "DTFAIL dt=2.101890674e+07 stage=stage1 kind=cap ...
  fnorm=1.888623617e-04".
- The settle ran into repeated caps, so the four transient jobs waiting on it (11332610-13, PENDING, no compute spent)
  were cancelled and resubmitted WITHOUT the settle: START = job 11228513's fine_sat_r1 150-yr snapshot (settled on
  build 962871db). The transient therefore holds two changes at t = 0: this build's evaporation rule (deficit-ramp merge)
  and the P - ET cut. Same for every arm and the truth. Jobs: 11333541 truth TR-BDF2, 11333543 truth SDIRK2,
  11333544 fixed ladder, 11333545 adaptive. The settle job 11332609 keeps running (a measurement of its own).

## COORDINATOR NOTICE (mid-run): base 01406f6a has the flat-clock defect (December rule L*A on the shared flat clock)
Merged d8df8dd5 into sdirk2-trial: f9ba4257 (clean merge). EVERY Minneopa number above (jobs 11331048, 11331049,
11332609, 11333541-45) is on build 6b50f41f / base 01406f6a and MEASURES THE DEFECT; they are superseded and rerun on
t3 = f9ba4257 (build job 11334598) with base2 = d8df8dd5 (build job 11334599) for the identity check. The old jobs
are left running (not stopped). Unit/bite (11331045) and the area suites (11331046/7) were on 6b50f41f/01406f6a too;
rerun on t3. Corsica (11332261) is model: separate (no flat clock); rerun on t3 for a clean build line anyway.
Resubmitted on t3 = f9ba4257 (all depend on build 11334598; base2 runs on 11334599):
  11334611 unit + bite (t3); 11334612 check --model new timestep budget (t3); 11334613 same (base2 d8df8dd5);
  11334614 Minneopa equilibrium arms (base_tr on base2; tr, sd, tr_bold, sd_bold on t3; two rounds);
  11334615 Minneopa fixed 1/10/50 yr from saturated, both methods; 11334616 Corsica (d);
  11334617 settle on t3 (from fine_sat_r1 snapshot); after it: 11334618 truth TR-BDF2, 11334619 truth SDIRK2,
  11334620 fixed ladder, 11334621 adaptive. Caps now counted from DTFAIL kind=cap AND "reached the iteration cap".
SUPERSEDED (6b50f41f, flat-clock defect), kept for the record: job 11331049 fixed from saturated: tr_f1/sd_f1/tr_f10/
sd_f10/tr_f50/sd_f50 all exit 1 (tr_f50 1180 s, sd_f50 25 s). Jobs 11333544/5 transient (from fine_sat_r1): every arm
exit 0, no caps; evals fixed 2/1/0.5 yr TR 1292/1505/1681, SDIRK2 1323/1607/1899; adaptive tol 0.1/0.03/0.01 TR
1842/2716/4402, SDIRK2 1799/2742/3606; largest accepted dt 1.26144e+08 s (4 yr = the report interval) in every adaptive arm.
- (d) Minneopa transient (P-ET cut, from the t3 settle), 100 yr with ONE report (so the report does not cap dt), adaptive error_tol 0.1 (the transient default), both methods, two rounds: job 11334851.

## RESULTS ON t3 = f9ba4257 (merged, flat clock fixed)
Builds: 11334598 (t3) exit 0; 11334599 (base2 d8df8dd5) exit 0.
Unit + bite (job 11334611, t3): run_unit_tests n=1, 2, 4 PASS (219 passed each). Order case and every bite give the same
ratios as on 6b50f41f, to the printed digits (clean 4.08967 / 4.04516 / 4.02266 linear both methods; breaks of SDIRK2 C2,
SDIRK2 C3 and TR-BDF2 s1_old each FAIL the order case; whole file 15/15 clean, 6, 7, 4 cases failing broken).

### (b) t3 f9ba4257, job 11334615 (cn1021), fixed steps from saturated, 3 steps each
- tr_f1 (TR-BDF2, 1 yr): exit 1, wall 993 s (load 9.72), caps 1: "SOLVE NOT CONVERGED: TR-BDF2 stage 1 (trapezoidal),
  step of 3.1536e+07 s (1 yr): reached the iteration cap of 10000 ... residual 3.850e-01; the run stops." (step 1)
- sd_f1 (SDIRK2, 1 yr): exit 0, wall 50 s (load 21.50), attempts 3, passes 4, evals 1068, caps 0. Step 1: 10 cells under
  every neighbor by up to 1.107 m; cycle max |dwtd| 20.5499, 4.06314, 1.67578 m; budget d_resid -1.711e+01, -2.624e-01,
  -3.382e+01 m3 against d_rech 2.513e+08 m3 per step.

### (c) t3, job 11334614 (cn1017), Minneopa DEM watershed to equilibrium, round 1
- base_tr_r1 (base2 d8df8dd5, TR-BDF2, default path): exit 0, wall 104 s (load 10.45), attempts 28, rejected 1, passes 29, evals 4086, caps 0.
- tr_r1 (t3, TR-BDF2 default): exit 0, wall 99 s (load 16.61), attempts 28, rejected 1, passes 29, evals 4086, caps 0.
- sd_r1 (t3, SDIRK2 default path): exit 0, wall 102 s (load 17.70), attempts 27, rejected 0, passes 28, evals 3941, caps 0.
- tr_bold_r1 (t3, TR-BDF2, 1-yr first step, grow 3, error_tol 1.0): exit 0, wall 1041 s, attempts 19, rejected 1,
  evals 13628, caps 2 (counted lines; one event): first step "TR-BDF2 stage 1 (trapezoidal) ... 1 yr: reached the
  iteration cap of 10000 ... residual 3.850e-01; retried at 7.884e+06" (DTFAIL kind=cap).
- sd_bold_r1 (t3, SDIRK2, 1-yr first step, grow 3, error_tol 1.0): exit 0, wall 142 s (load 18.30), attempts 17, rejected 2, passes 18, evals 4242, caps 0.
- sd_bold_r2: exit 0, wall 141 s (load 17.49), attempts 17, rejected 2, evals 4242, caps 0 (same counts as r1).

### (a) t3 transient (start: settle3, this build's equilibrium, job 11334617: exit 0, 157 s, evals 4186, 150 yr)
Evaluations are identical between rounds for every arm (deterministic); walls on loaded nodes (load 17 to 118) vary 2-4x.
Fixed (job 11334620, 20 yr): evals  TR 2 yr 888 | 1 yr 1000 | 0.5 yr 1233;  SDIRK2 2 yr 938 | 1 yr 1129 | 0.5 yr 1367; caps 0.
Adaptive (job 11334621, from 60 d, saves every 4 yr): evals tol 0.1: TR 850, SD 800 (attempts 6, rejected 1);
  tol 0.03: TR 1123, SD 1100 (6, 1); tol 0.01: TR 2544, SD 2403 (16, 2); caps 0; one DTFAIL each at 0.1 and 0.03 (kind to read).
Truths (t3): truth_tr job 11334618: exit 0, 10000 steps, evals 42334, wall 1518 s; truth_sd job 11334619: exit 0, 10000
steps, evals 42505, wall 1197 s. Error |water table - truth_tr| on land (analyze_tr.py, per_save.py; 411856 land cells):
  truth_sd vs truth_tr:  4y med 1.40e-06 max 2.37e-03 | 8y med 2.90e-06 max 6.81e-02 (2294 cells > 1 cm) | 20y med 7.03e-09 max 1.92e-02
  arm        evals  4y median  4y max     20y median  20y max    worst median over saves
  f2_tr       888   6.38e-04   1.29e-01   5.50e-07    4.92e-02   6.378e-04
  f2_sd       938   6.28e-04   3.22e-01   9.45e-08    6.69e-02   6.275e-04
  f1_tr      1000   8.58e-05   3.82e-02   5.54e-08    9.36e-02   8.577e-05
  f1_sd      1129   9.56e-05   1.67e-01   5.46e-08    8.79e-02   9.558e-05
  f05_tr     1233   8.87e-05   4.47e-02   4.37e-08    1.09e-01   8.874e-05
  f05_sd     1367   7.42e-05   1.13e-01   6.39e-08    9.88e-02   7.421e-05
  a01_tr      850   6.75e-03   2.00e-01   1.17e-05    6.99e-02   6.753e-03
  a01_sd      800   6.71e-03   5.09e-01   2.39e-05    5.62e-02   6.710e-03
  a003_tr    1123   (over saves) median <= 7.128e-03, max <= 2.119e-01
  a003_sd    1100   (over saves) median <= 6.788e-03, max <= 5.148e-01
  a001_tr    2544   9.12e-05   3.72e-02   5.68e-09    3.26e-02   9.119e-05
  a001_sd    2403   9.02e-05   1.27e-01   6.30e-09    2.85e-02   9.024e-05
  (adaptive: largest accepted dt 4 yr = the save interval in every arm; caps 0 everywhere; each adaptive arm at 0.1 and
  0.03 had one growth-trial stop of 1 iteration in stage 1, kind=trial, not a cap.)
READ (measurement): the median at 4 yr falls 7.4x from 2 to 1 yr and then stops near 9e-5 m in both methods and in
  the tightest adaptive arms: a floor that is not the truth's (the two truths agree to 1.4e-6 there). HYPOTHESIS: the
  per-solve tolerance (residual_water_share 0.001, water_volume_tol 1e-8) sets it; unmeasured. The max at one cell does
  not fall with dt in any arm, and the two truths differ by up to 6.81e-02 m at 2294 cells: the max is NOT resolved by
  this benchmark and cannot rank the methods. On the median, at matched precision: fixed steps TR-BDF2 is 5-12 % cheaper
  (888/938, 1000/1129, 1233/1367); adaptive SDIRK2 is 2-6 % cheaper (800/850, 1100/1123, 2403/2544). SDIRK2's max at a
  single cell is larger than TR-BDF2's at 4 yr in every arm (e.g. 3.22e-01 vs 1.29e-01 at 2 yr steps).

### Area suites on t3 / base2 (check.sh --model new timestep budget, TR-BDF2 default)
t3 f9ba4257 job 11334612: "22 of 22 passed in 281 s wall"; base2 d8df8dd5 job 11334613: "22 of 22 passed in 306 s wall".

### (d) t3
Corsica (job 11334616, model separate): the same lines as on 6b50f41f to every printed digit: TR-BDF2 leg 1 largest
accepted dt 2.881921903e+08 s (9.14 yr), DTFAIL 2 (stage 2, kind=trial), caps 0; SDIRK2 largest 2.394765e+08 s
(7.59 yr), DTFAIL 1 (stage 1, kind=trial), caps 0.
Minneopa 100-yr transient, P - ET cut 20 % from the t3 equilibrium, one save, adaptive error_tol 0.1 (job 11334851, two
rounds, same counts): TR-BDF2 evals 1348, SDIRK2 863; attempts 9, rejected 1, caps 0 for both. Largest accepted dt
6.726050156e+08 s (21.3 yr) for both. The one stop in each: the first attempt at 1.345210031e+09 s (42.7 yr; the step
length carried in the starting snapshot), stage 1, kind=trial after 35 iterations (fnorm TR 3.806e-01, SDIRK2
1.803e-01), retried at 21.3 yr, which took 470 iterations (TR-BDF2) and 191 (SDIRK2).
READ: at the controller's own steps no transient run here reached a stage-1 cap (Corsica up to 9.1 yr, Minneopa up to
21.3 yr); the controller's first attempt at 42.7 yr was refused by the growth trial, not by a cap.
- (b) t3 job 11334615: tr_f10 (TR-BDF2, 10 yr): exit 1, wall 1618 s, step 1 "TR-BDF2 stage 1 (trapezoidal), step of
  3.1536e+08 s (10 yr): reached the iteration cap of 10000 ... residual 1.856e+02; the run stops."
  sd_f10 (SDIRK2, 10 yr): exit 1, wall 11 s, step 1 "SDIRK2 stage 2, step of 3.1536e+08 s (10 yr): ended DIVERGED_DTOL
  after 45 iterations, residual 5.229e+05; the run stops." (stage 1 converged; the same failure as on 6b50f41f.)
- (c) round 2: tr_bold_r2 exit 0, wall 1038 s, evals 13628, one stage-1 cap (as r1); sd_r2 exit 0, wall 91 s, evals 3941.
- base_tr_r2 exit 0, wall 101 s, evals 4086; tr_r2 exit 0, wall 105 s, evals 4086.
SETTLED TABLES (150 yr, band 1, on 411856 land cells; analyze_eq.py) against tr_r1 (t3, TR-BDF2 default):
  base_tr (d8df8dd5)  median 0          max 0          >1 mm 0   (IDENTITY: all 28 bands of all 4 snapshots bit-identical to tr_r1)
  sd (SDIRK2 default) median 1.517e-09  max 8.110e-04  >1 mm 0
  sd_bold             median 2.709e-09  max 5.232e-04  >1 mm 0
  tr_bold             median 8.040e-09  max 1.755e-03  >1 mm 206
  Both rounds of every arm bit-identical or equal to the printed digits. (Section 95: differences under about 1e-4 m are
  below what a reference resolves.)
  COST (evals; walls on cn1017, load 10 to 18, alternated): TR default 4086 (99/105 s), base 4086 (104/101 s),
  SDIRK2 default 3941 (102/91 s), TR bold 13628 with one stage-1 cap (1041/1038 s), SDIRK2 bold 4242 (142/141 s).
- (b) t3 job 11334615: tr_f50 (TR-BDF2, 50 yr): exit 1, wall 1201 s, step 1 "TR-BDF2 stage 1 (trapezoidal), step of
  1.5768e+09 s (50 yr): reached the iteration cap of 10000 ... residual 1.257e+01". sd_f50 (SDIRK2, 50 yr): exit 1,
  wall 35 s, step 1 "SDIRK2 stage 2, step of 1.5768e+09 s (50 yr): ended DIVERGED_DTOL after 227 iterations, residual
  2.700e+05".
Old-build jobs 11331048 and 11332609 (6b50f41f, the defect) were left running, not stopped; their numbers are not used.
Scripts committed: 465a5d13 benchmark/sdirk2_trial/.

## SUMMARY (t3 = f9ba4257 unless marked)
(b) Fixed long steps from saturated: 1 yr: TR-BDF2 stage-1 cap at step 1 | SDIRK2 3 steps, 1068 evals, no cap.
    10 yr: TR-BDF2 stage-1 cap | SDIRK2 stage 2 DIVERGED_DTOL (45 its). 50 yr: TR-BDF2 stage-1 cap | SDIRK2 stage 2
    DIVERGED_DTOL (227 its). Bold equilibrium (1 yr, grow 3, tol 1.0): TR-BDF2 13628 evals with one stage-1 cap;
    SDIRK2 4242 evals, no cap. SDIRK2 removes the first-stage stall; at 10 and 50 yr the failure moves to its second stage.
(c) Equilibrium: TR-BDF2 default 4086 evals (bit-identical to d8df8dd5), SDIRK2 default 3941, SDIRK2 bold 4242;
    settled tables within 8.110e-04 m (max) of TR-BDF2's, none over 1 mm.
(a) Transient: the same median errors at each step length; cost within 2-12 % either way; median floor ~9e-5 m; the
    max at one cell is not resolved by this benchmark (the two truths differ by 6.81e-02 m).
(d) No transient at the controller's own steps reached a stage-1 cap (Corsica to 9.1 yr, Minneopa to 21.3 yr).

# Second-order placement, then a combined error estimate: design (2026-12-19)

STATUS: design only. No model code written yet. For Andy's markup.

## Why

`results_refinement.txt`: at a filling lake edge TR-BDF2 and backward Euler give the same error
(0.23 against 0.24 m at 24 steps, 0.031 against 0.034 at 96), and it falls at first order. Away from
lakes TR-BDF2 is at its floor. The placement of surface water is what holds the lake edge at first
order: FillSpillMerge is asked once per pass, for the end of the step, and its answer is spread
evenly over both stages of the solve.

## The scheme as it is (src/transient_groundwater.cpp, the residual)

R is the step's source per cell, a depth of water: external recharge plus the placement P.
gamma = 2 - sqrt(2); c1, c3 are TR-BDF2's weights, with c1 gamma + c3 = 1.

    stage 1 (to t + gamma dt):   ... - gamma R / Sy
    stage 2 (to t + dt):         ... - c3 R / Sy          (V(Y_gamma), weighted c1, already carries gamma R)

So the placement reaches the stages as gamma P and P: a constant rate.

## Step 1: the placement at both stages

Let P_g be the placement that belongs to the first stage: what FillSpillMerge places when it is
offered the surface water produced up to t + gamma dt, on the stage-1 table with P_g taken off.
Define the departure from the even spread, per cell:

    D = P_g - gamma P

    stage 1:   ... - (gamma R + D) / Sy
    stage 2:   ... - (c3 R - c1 D) / Sy

The step still receives exactly R (c1 (gamma R + D) + c3 R - c1 D = R), so the water budget is
untouched. D = 0 gives today's scheme bit for bit, which is the first test.

What has to be built:
- one more per-cell array, D, read by the residual in both stages (and by the budget's stage
  quadrature);
- in the pass loop, a second FillSpillMerge call per pass, on the stage-1 table, with its own
  offer: the stage-1 share of the routed runoff and the stage-1 skim (the solve already keeps the
  stage-1 exfiltration separately);
- the lake evaporation rates per stage, from the same two calls;
- P_g carried to the next step as a starting guess, as P is.

Tests, in order:
1. D = 0: every suite unchanged, golden references bit for bit.
2. `benchmark/step_control`: the lake-edge error at 24, 96, 384 fixed steps falls by about 16 per
   fourfold refinement (now 4 to 7).
3. Corsica and Esquibel settled tables do not move (millimeters).
4. The exact budget still closes to 1e-9.

## Step 2: one error estimate for groundwater and surface water

Today the estimate is |solved - extrapolated from the two stages|, in m of water, over cells
FillSpillMerge did not touch; the cells it touched are kept apart and may only withhold growth
(#63, #139: under impulse routing that part did not shrink with the step and drove it to the floor).

With P_g and P both known, the same extrapolation is available for the placement: the end-of-step
placement predicted from the first stage is P_g / gamma, and its departure from P, which is
-D / gamma, is the surface water's part of the local error. A steadily filling lake edge has D near
zero; D is large where filling starts, stops or changes pace. The estimate becomes one quantity
over all land cells and the separate treatment of routed cells is retired.

Tests:
1. `benchmark/step_control` adaptive arms: tightening the tolerance now brings the worst cell down
   in proportion (now 1.6 m to 0.084 m for a thousandfold tightening).
2. The suites that guard the September failure (a step driven to its floor) still pass.

## After both

Growth by cost (branch `dt-cost-rule-v2`) goes in last, so the golden references are regolded once.

## Progress

- 2026-12-19, build step 1 DONE: the array D (`AppCtx::place_dev_vec`) exists, is read by both
  stages of the residual, and is zero. With D = 0 the fixed 1/16-yr run of `default_runoff` is
  identical to the run made before the change (max difference 0.000e+00 m) and all 57 suites pass.
  Wiring test with a uniform D on every cell (a temporary switch, not committed), pasted:

      D =      0 m: total_recharge_added 2.595328534060e+10, exact budget residual / recharge +1.69e-09
      D =   0.02 m: total_recharge_added 2.595328534060e+10, exact budget residual / recharge +7.20e-11, max |wtd - (D = 0)| 2.626e-04 m
      D =  -0.02 m: total_recharge_added 2.595328534060e+10, exact budget residual / recharge -1.65e-09, max |wtd - (D = 0)| 9.696e-05 m

  So the step receives the same water whatever D is, and the budget still closes.
  Not yet done for D: the analytic Jacobian of the Newton path does not include it (Anderson, the
  default, needs none).
- NEXT, build step 2: the routing called on the stage-1 table each pass to fill D.

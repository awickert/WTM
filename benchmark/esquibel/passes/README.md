# How many coupling passes a step needs (Esquibel, divides domain)

2026-12-18. Two years from the padded run's 100-yr table, fixed 18-day step, 4 ranks.

- `run.sh`, `config_4_passes.yaml`: the pass cap at 1, 2, 3, 4 and 8, committed code.
- `analyze.py` -> `results.txt`: the table against the 8-pass run, wall time, and the per-pass trace.
- Arms `w0`, `w1`, `t6`, `t5` use the experimental branch `pass-warm-start` (not merged): `w1`
  starts each later pass from the previous pass's answer; `t6` and `t5` also loosen
  `water_volume_tol` to 1e-6 and 1e-5.
- `residuals_step5_m0.log` (cold) and `residuals_step5_m1.log` (warm start): the residual at every
  iteration of step 5. A PASSTRACE line is printed after its pass, so the residuals that follow
  it belong to the next pass.

Measured: each pass cuts the error to about a third and costs a full solve; the outer stop never
fires, even at 8 passes; the warm start saves 7 % of the iterations; the looser water tolerance
changes nothing, because every solve ends on the residual test (down by 1e-5 from the step's
starting residual). A later pass starts at a residual of 1.6, 0.61 and 0.28 against 5.6 for the
first, and every solve is taken to about 5e-05.

## Passes against solver iterations (same day)

`arms_round*.txt` list the arms (name, pass cap, environment switches of the experimental branch
`pass-warm-start`); `run_one_arm.sh` runs one; `analyze_mix.py <dir>` makes `results_mix_*.txt`.
Rounds 1 to 3 start from the padded run's 100-yr table (still adjusting); "settled" starts from the
100-yr table of the saturated-start run.

Measured: the looseness of the later solves hardly changes accuracy (3x, 10x, 100x), but 3x leaves a
few cells over 1 cm; accepting a step without a full solve breaks the budget (2e-06 against 1e-09);
a loose first pass works; a pass costs about 7 solver iterations of overhead. With all but the
accepted pass at 10x and the passes stopped at 1 cm of water at the worst cell (or 3e-05 of the grid
total), the run is as accurate as today's four full passes at 0.57 of the iterations and 0.69 of the
wall time. The settled table needs as many passes as the adjusting one: `passtrace_settled_10_steps.log`
shows one lake cell (row 288, col 518) starting every step 0.28 m of water off and halving per pass.

## The guess defect, and the rule as built (same day)

The carried placement guess subtracted, at every step, a rearrangement that included a leaky lake
cell's own supply (fixed in 57707a3; subtraction on a run's first step only). Measuring the
rearrangement on the solve's table instead was tried and rejected: 1 rank against 4 ranks then
differ by 8.2e-05 m on tests/et_eff, and tests/multilake's one-pass error rises to 0.245 m.

`run_main_build.sh` runs the rule as committed (cap 12 and cap 4, both regimes). Against the 12-pass
reference with the same guess fix, pasted from that run's analysis:

    adjusting  cap 12  passes/step 3.00  wall 119.45 s  max err 6.490e-03 m  >1cm 0  >1mm 8  budget -1.29e-09
    adjusting  cap 4   passes/step 2.58  wall 113.48 s  max err 9.262e-03 m  >1cm 0  >1mm 75 budget -8.58e-10
    settled    cap 12  passes/step 2.47  wall 120.40 s  max err 7.416e-04 m  >1cm 0  >1mm 0  budget -2.51e-10
    settled    cap 4   passes/step 2.29  wall 118.82 s  max err 2.545e-03 m  >1cm 0  >1mm 4  budget -5.78e-11
    four full passes with the guess fix, same load: 271.20 s (adjusting), 296.33 s (settled)

With one pass and the guess fix the settled table is 6.282e-03 m from the reference at the worst
cell (81 cells over 1 mm, none over 1 cm) in 76.78 s.

Not a clean accuracy test: tests/golden's default_* cases step adaptively, so a change of method
changes their step pattern, and differences of centimeters between arms there mix the two.

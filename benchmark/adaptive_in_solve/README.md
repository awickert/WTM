# Adaptive steps under `routing: in_solve`

How accurate adaptive steps are with the lakes in the solve, and what they cost against fixed steps.
Measured 2026-12-22, the day after `in_solve` became the default routing (the default step mode on
Anderson is `adaptive`, and the two had one run behind them).

- `results.txt`: the numbers, as the scripts printed them, with what they are and how to read them.
- `one.sh`, `table.py`: the two-basin fixture of `tests/lake_in_solve` under either routing, fixed or
  adaptive, and the table of errors against a fixed 1/16-yr run. Paths inside are the session's
  scratch directory; set them before running.
- The Corsica runs use `benchmark/corsica_transient`'s inputs with `mode: adaptive`.

What it found:

1. Under `in_solve`, an adaptive run is at or inside the error it is asked for on both cases, and
   its budget closes.
2. It is not cheaper than fixed steps at the same accuracy on either case. A step under `in_solve`
   costs nearly the same at 1 yr as at 10.
3. Under the FillSpillMerge coupling the error on the fixture is 0.06 to 0.29 m whatever the step or
   the tolerance.
4. The 0.23 m seen in the first adaptive `in_solve` run was the runoff-rate defect fixed in `cfa667f`.

`tests/lake_in_solve` ADAPTIVE and ADAPTIVE-NEAR hold points 1 and 4.

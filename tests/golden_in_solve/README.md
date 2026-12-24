# tests/golden_in_solve: the default model's golden cases

Seven cases (`run.sh`, `CASES`) under the model as a user gets it (`surface_water.routing: in_solve`, every
method setting at its default), each run on one and four ranks against a committed reference
(`reference/<case>.txt`). The machinery is tests/golden's (`../golden/golden_lib.sh`, `../golden/golden.py`): one
way to run a case, refuse an unfinished run, write a reference and compare against it. Each case reports two
numbers, and they answer two different questions; the suite adds three checks of its own.

**The 1e-6 m check is a guard against unintended change.** The final water table must reproduce its reference to
1e-6 m in every cell, at the suite's tight per-solve gates (1e-10, `residual_water_share` 0). It says nothing about
how right the answer is: any change of the step sequence, a better one included, moves a case past it, and the
reference is then remade with a stated reason (tests/README.md, "The pinned fields").

**The distance from truth is the case's accuracy.** The final table against the same case at fixed steps fine
enough to have converged (`truth/<case>.txt`), over land, printed beside each check as
`distance from truth: median M, largest L m (at row R, col C)`, pinned in the reference's header, and not asserted.
A remake that would move the largest distance by more than `DISTANCE_CHANGE_FRACTION` = 10 % of the pinned value is
refused until accepted with `GOLDEN_ACCEPT_DISTANCE=1` (Andy, 2026-12-26). The definition is tests/golden's, in
`golden.py`; nothing of it is copied here.

**The suite's own checks** (`run.sh` header): `PROMISE`, each case at the model's DEFAULT solver settings ends
within the accuracy it asks for (`requested_accuracy()`, read from the run's own line) of its tight reference;
`SPLITS`, the split case's lake splits on every rank count; `DEFAULTS`, the suite's config and the second tier's
runs are what a config that states nothing resolves to.

## Commands

    tests/golden_in_solve/run.sh [wtm.x] [ranks...]          # check (the 1e-6 guard, the distance, PROMISE, SPLITS, DEFAULTS)
    GOLDEN_REASON='why' tests/golden_in_solve/run.sh --generate [wtm.x] 1   # remake the references (refuses past 10 %)
    GOLDEN_REASON='why' GOLDEN_WTM=wtm.x tests/golden_in_solve/run.sh --truth [case ...]   # remake the truths
    SPREAD_RANKS='1 2 4 6' tests/golden_in_solve/run.sh --spread [wtm.x]    # the measurement behind the 1e-6 bound

## The truth

Each case's own config at FIXED steps (`golden.py fixed_steps_config`), one rank, at 1/1460 yr (21600 s), checked
against 1/365 yr. Every case's check rung lies within 1.117e-06 m of its rung (below_ground; the others 3.7e-11 to
1.4e-07 m, the truths' own headers), far below its distance from truth (2.9e-04 to 1.0e-03 m), so no case needs a
finer rung (`case_truth_dt` is not defined here). The split case is the exception that proves nothing: it ends with
both bowls at rest, its distance is round-off (3.7e-10 m) and so is its check (3.7e-11 m). Results:
`benchmark/minneopa/results.txt`, section 68.

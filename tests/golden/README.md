# tests/golden: the FillSpillMerge coupling's golden cases

Eleven cases (`run.sh`, `CASES`), each run on one and four ranks, each against a committed reference
(`reference/<case>.txt`). Every case reports two numbers, and they answer two different questions.

**The 1e-6 m check is a guard against unintended change.** The run's final water table must reproduce its reference
to 1e-6 m in every cell (`golden.py`, `DEFAULT_TOL`). It says nothing about how right the answer is: any change of the
step sequence, a better one included, moves a case past it, and the reference is then regenerated with a stated
reason (`run.sh --generate`, `GOLDEN_REASON`).

**The distance from truth is the case's accuracy.** It is the run's final water table against the same case at fixed
steps fine enough to have converged (`truth/<case>.txt`), over land (the case's mask raster), as
`distance from truth: median M, largest L m (at row R, col C)`, printed beside each check. It is not asserted. It is
pinned in the reference's header (`#   distance  :`), and a regeneration that would move the largest distance by more
than `DISTANCE_CHANGE_FRACTION` = 10 % of the pinned value is REFUSED, printing both, until it is accepted and
written with `GOLDEN_ACCEPT_DISTANCE=1` (Andy, 2026-12-26). A change to the model may move a case's answer; it may
not quietly move its accuracy.

## Commands

    tests/golden/run.sh [wtm.x] [ranks...]          # check: 1e-6 against the reference, and the distance from truth
    GOLDEN_REASON='why' tests/golden/run.sh --generate [wtm.x] 1     # regenerate references (refuses past 10 %)
    GOLDEN_REASON='why' GOLDEN_WTM=wtm.x tests/golden/run.sh --truth [case ...]   # remake the truths
    GOLDEN_WTM=wtm.x tests/golden/run.sh --pin       # write the committed references' own distances into them

## The truth

Each case's own config at FIXED steps (`golden.py fixed_steps_config`: `mode: fixed`, the adaptive-only keys
removed, reports at 2-yr marks), one rank. The rung is 1/1460 yr (21600 s), checked against 1/365 yr; where those two
agreed only to a few percent of the case's distance, the case takes 1/5840 yr checked against 1/1460 yr
(`run.sh`, `case_truth_dt`). Each truth file records its rung, its cost and how far the check rung is from it, so
that a reader can see the truth's own error is far below the distance reported (results: `benchmark/minneopa/results.txt`,
section 61 (n)).

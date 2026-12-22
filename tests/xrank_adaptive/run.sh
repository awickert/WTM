#!/usr/bin/env bash
# ASSUMES: adaptive-dt, rank-invariance   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# CROSS-RANK DETERMINISM UNDER ADAPTIVE dt (task #56).
#
# The adaptive controller chooses the step from an error estimate that is a GLOBAL REDUCTION, so it
# is the one part of the model whose decisions can differ between MPI decompositions without any
# per-cell state differing. When that happens the run takes DIFFERENT STEPS on different core counts
# and therefore lands on a different -- and equally valid -- answer, which no comparison tolerance
# can reconcile. This test exists because that is exactly what happened:
#
#   The active-set pin committed cells a few ULPs ABOVE their constraint (the residual IS the water
#   table there, while the SNES variable is the HEAD of order topo, and snes_stol is a RELATIVE STEP
#   tolerance -- so the constraint could only ever be met to within ULP(topo), and WHICH ulp depended
#   on the arithmetic path). FSM then correctly read wtd > 0 as surface water and rewrote the cell,
#   making its FSM delta nonzero; the estimator excludes delta-carrying cells by an exact `!= 0.0`
#   test, so its RMS DIVISOR became decomposition-dependent (99 / 164 / 100 of 196 land cells) while
#   the NUMERATOR was bit-identical. est moved 22%, the growth factor moved, the step sizes moved.
#   Fixed by projecting pinned cells onto their constraint (99a8eee).
#
# ASSERTS THE ESTIMATE ITSELF, not just the answer: the DTTRACE sequence must be identical across
# rank counts. That is the quantity that was wrong, and asserting it directly means a regression is
# reported as "the controller disagreed" rather than as an unexplained field difference.
#
# WHAT THIS SUITE DOES NOT COVER, stated because its NAME promises more than its fixture delivers
# (measured 2026-09-17). It proves #56's DEFECT is gone -- a decomposition-dependent estimator
# DIVISOR, which shows up immediately and at 22% magnitude, well inside this fixture's 22 steps. It
# does NOT prove that an adaptive run is reproducible across rank counts in general, and that is a
# different question with a much longer time constant:
#
#   On a real fixture (examples/island_equilibrium, corsica at 30" with DEM-derived slope) the
#   estimates agree to 1.7e-10 relative -- pure reduction-order noise, with nest and ncpl IDENTICAL,
#   so #56's signature is absent -- and the FIRST divergence is at STEP 33. This suite's run is over
#   at 22. Over ~100 steps that last-bit difference compounds until the two rank counts take
#   DIFFERENT NUMBERS OF STEPS (108 at n=1 vs 104 at n=4) and the fields then differ by truncation
#   error rather than rounding: 1.3e-03 m at a 1 yr step, 1.0e-01 m at 48 weeks.
#
# So the STEP COUNT assertion below is the one with teeth, and it is binary. The two SEQUENCE
# assertions carry a 1e-04 relative tolerance, six orders looser than the 1.7e-10 they would see, so
# they would pass on corsica right up until the counts part company.
#
# This is a COVERAGE gap, not a defect, and it is recorded rather than closed: the behaviour is
# inherent to an error-controlled step under MPI, it is documented at solver.time_step.mode in
# config.yaml, and a user who needs the same answer on any core count is told there to use `fixed`.
# Lengthening this fixture until compounding is reachable would turn the gap into a stated property;
# that is a decision, not a bug fix, and it has not been taken.
#
# This suite runs the PRODUCTION COMBINATION -- time_step.mode adaptive, fsm_coupling continuous,
# collection.method active_set -- because that is what production runs, and the defect lived only in
# that combination. Those used to be left implicit and taken from the defaults; since #83 they are
# STATED in config.yaml, so the suite cannot silently start testing something else when a default
# moves. (It also no longer says "adaptive_dt auto": `auto` was abolished and the key is
# solver.time_step.mode.)
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM=$(readlink -f "${1:-../../build/wtm.x}")
RANKS="${*:2}"; RANKS="${RANKS:-1 2 4 6}"
# TWO RANK COUNTS OR NOTHING. Every assertion compares a count against the first one in the list, so a
# single count runs once, compares nothing and used to print PASSED (tests/run_all.sh did exactly that).
[ "$(echo $RANKS | wc -w)" -ge 2 ] || { echo "ERROR: xrank_adaptive needs at least two rank counts (the first is the reference); got '$RANKS'" >&2; exit 2; }
[[ -x "$WTM" ]] || { echo "ERROR: WTM binary not found at $WTM" >&2; exit 1; }
[[ -f ../golden/inputs/transient_test_ta_topography.tif ]] || ( cd ../golden && python3 make_transient_inputs.py >/dev/null )
TRANS=$(readlink -f ../golden/inputs)
make_work xrank_adaptive

echo "=== cross-rank determinism under adaptive dt (adaptive, continuous, active_set) ==="
echo "WTM binary: $WTM"
echo

fail=0
for n in $RANKS; do
    # THE CONFIG IS A FILE NOW (#83): tests/xrank_adaptive/config.yaml, read and edited directly
    # rather than translated from legacy key/value lines. Every setting the run resolves to is stated
    # there, and tests/config_identity.py enforces that (this suite is on unconditional since #79 Phase 5).
    # The rank count is NOT a config setting, so all ranks run the SAME file -- only @STEM@ differs.
    sed -e "s|@INPUTS@|$TRANS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|n$n|g" config.yaml > "$WORK/n$n.yaml"
    # Long cycles (8 yr) so the controller is FREE to choose the step. With short cycles the step is
    # quantised by the report interval and the controller never binds -- the arm would pass vacuously.
    ( cd "$WORK" && OMP_NUM_THREADS=1 mpirun -n "$n" "$WTM" "n$n.yaml" \
        > "$WORK/n$n.log" 2>&1 ) || { echo "  n=$n: RUN FAILED"; tail -5 "$WORK/n$n.log" | sed 's/^/      /'; fail=1; continue; }
    grep -oE 'dt=[0-9.e+-]+ est=[0-9.e+-]+' "$WORK/n$n.log" > "$WORK/est_n$n.txt"
done

PY=${PYTHON:-python3}
# PROMOTED FROM A LITERAL (#121) so assertion_probe can tighten it and confirm the assertion
# still fails when it should. A literal in a condition cannot be reached from outside, so its
# liveness was unknown; a bound nothing can exercise is a bound nothing has checked.
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py -- bit-identical across repeat runs.
#             Headroom here therefore measures SENSITIVITY, never flake risk; see
#             tests/ASSERTION_HEALTH.md sec 3 for why that inverts how a low headroom reads.
# DERIVED 2026-09-22, ONE-SIDED, sized by the WORST rank count: n=2 gives 5.043e-11 m, n=6 gives
#   4.978e-11 m, and n=4 is worst at 6.601e-11 m (15.2x headroom). These are NOT zero, unlike the
#   fixed-step MPI checks in fsm_cascade -- the adaptive controller's step sequence depends on a
#   reduction over ranks, so the decomposition changes the last digits of dt and the answer moves
#   at the 1e-11 level. The bound is one order above that floor, and the floor is a real property
#   of the adaptive path rather than something to be tightened away.
# RE-DERIVED 2026-12-15 after the routing fixes (419c76e and the four commits after it). Worst rank
#   count: n=2 at 5.417e-09 m; n=4 gives 4.132e-10 m and n=6 9.539e-10 m. The run now takes 96 steps
#   where it took 76. CLASSIFIED BEFORE THE BOUND MOVED: the same fixture at FIXED dt, 96 steps, agrees
#   across ranks to 8.5e-11 / 1.2e-10 / 1.2e-10 m (n = 2, 4, 6), so the state carries no
#   rank-dependent error of this size. Under adaptive dt the step-size sequences differ between rank
#   counts by up to 6.3e-09 relative (the SIZE check above), and the table moves with them. It rose
#   from 1.7e-10 because FillSpillMerge's change is now handed to the solve as a source in
#   FillSpillMerge's own volume (419c76e); before, the delta was built so that the solve landed
#   exactly on rank 0's post-FillSpillMerge level, which reset each lake cell's cross-rank
#   difference every step. 1e-7 is 18x above the worst value. The value is my choice.
# RE-DERIVED 2026-12-18 after transient runs were made to keep their ocean cells at sea level
#   (0718464). This suite runs the transient golden fixture, so its trajectory changed: 118 trace
#   lines where there were 96. Worst rank count: n=6 at 4.408e-06 m; n=2 gives 1.279e-06 m and n=4
#   9.849e-07 m. CLASSIFIED BEFORE THE BOUND MOVED, the same way: the fixture at FIXED dt (128
#   steps) agrees across ranks to 8.1e-11 / 8.2e-11 / 1.7e-11 m (n = 2, 4, 6). Under adaptive dt
#   the step counts, accept decisions, solver iterations and estimator divisors are identical at
#   every rank count; only the step SIZES differ, and that difference is amplified at each report
#   boundary. The last step of a report is clamped to the time remaining, so a difference of
#   1e-10 relative in the steps before it becomes a far larger relative difference in a small
#   remainder, and the next report starts from 1.5x that remainder and inherits it. Measured n=1
#   against n=2: 7e-10 in the first report, 4.6e-08 in the second, 2.7e-06 in the third, 7.4e-04 on
#   the last remainder. 1e-5 is 2.3x above the worst value. The value is my choice.
# RESTORED TO 1e-7 on 2026-12-18, the same day: the controller now carries its step size across
#   the end of a report (tests/report_boundary_dt), which removes the amplification described
#   above. Worst rank count: n=6 at 1.776e-08 m; n=2 gives 5.105e-09 m and n=4 3.864e-09 m, in 70
#   trace lines where there were 118. 1e-7 is 5.6x above the worst value.
XRANK_TOL="${XRANK_TOL:-1e-7}"   # cross-rank agreement of the final water table
XRANK_TOL="$XRANK_TOL" TESTS="$(readlink -f ..)" "$PY" - "$WORK" $RANKS <<'PYEOF' || fail=1
import sys, glob, os
import numpy as np, rasterio
sys.path.insert(0, os.environ["TESTS"])
xrank_tol = float(os.environ["XRANK_TOL"])
import wtm_volume as VOL              # latest_output: refuses a match from a DIFFERENT stem
work, ranks = sys.argv[1], [int(r) for r in sys.argv[2:]]
ok = True
def check(label, cond, msg):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'}  {label}: {msg}")
    ok = ok and cond

def last(n):
    # latest_output, not a bare glob: `n1_` would also match `n1x_...` if a stem were ever added
    # whose name extends this one, and the last match would silently be the wrong run.
    with rasterio.open(VOL.latest_output(os.path.join(work, f"n{n}_"))) as s:
        a = s.read(1).astype(float); nod = s.nodata
    return np.where(a == nod, np.nan, a) if nod is not None else a

def parse(n):
    dts, ests = [], []
    for l in open(os.path.join(work, f"est_n{n}.txt")):
        a, b = l.split()
        dts.append(float(a.split('=')[1])); ests.append(float(b.split('=')[1]))
    return dts, ests
seq = {n: parse(n) for n in ranks}
est = {n: seq[n][1] for n in ranks}
ref = ranks[0]

# A global reduction cannot be bit-reproducible across decompositions, so compare RELATIVELY. The
# margin is MEASURED, not guessed. Reduction noise on this fixture, accumulated over the 25 steps:
# 2.8e-08 (n=2), 4.4e-08 (n=4), 8.4e-08 (n=6). The defect this test exists for was 2.2e-01 relative
# (est 4.008e-02 at n=1 against 3.114e-02 at n=2). Those are 6.4 orders apart, and 1e-4 is the
# GEOMETRIC MIDDLE of the two -- ~1000x above the noise floor, ~2000x below the defect. Do not tighten
# it toward the noise: the noise is real and will grow with the cell count.
# RE-DERIVED 2026-12-18 (see XRANK_TOL above for the mechanism): the worst sequence difference is
# now 2.537e-03 in step size and 2.270e-03 in the estimate (n=6), all of it on and after the
# clamped last step of a report. 1e-2 is 4x above that and 22x below the defect. The margin on both
# sides is thinner than it was; the step COUNT check is the one that cannot be argued with.
# RESTORED TO 1e-4 on 2026-12-18 with the carry across a report end: the worst sequence difference
# is 8.058e-07 in step size and 1.622e-06 in the estimate (n=6), 62x below this bound.
REL = 1e-4
def relmax(a, b):
    return max(abs(x - y) / max(abs(x), abs(y), 1e-300) for x, y in zip(a, b))

# PRECONDITION -- the controller must actually be choosing steps, or every assertion below is vacuous.
nsteps = len(est[ref])
ncycles = 4
check("PRECONDITION controller binds", nsteps > ncycles,
      f"{nsteps} adaptive steps over {ncycles} cycles (must exceed 1/cycle, else the step is quantised "
      f"by the report interval and nothing is being tested)")
nonzero = sum(1 for e in est[ref] if e > 0.0)
check("PRECONDITION estimate is live", nonzero >= nsteps - 1,
      f"{nonzero}/{nsteps} steps have a nonzero error estimate")

# THE ASSERTIONS: the controller's own decisions must not depend on the decomposition.
for n in ranks[1:]:
    # (a) the number of steps -- a discrete decision, so this must match exactly
    check(f"step COUNT n={ref} vs n={n}", len(est[n]) == len(est[ref]),
          f"{len(est[ref])} vs {len(est[n])} steps")
    if len(est[n]) != len(est[ref]):
        continue
    # (b) the step SIZES -- what actually determines the trajectory
    d = relmax(seq[ref][0], seq[n][0])
    check(f"step SIZE sequence n={ref} vs n={n}", d < REL, f"max relative difference {d:.3e} (tol {REL:.0e})")
    # (c) the estimate itself -- the quantity that was decomposition-dependent
    d = relmax(est[ref], est[n])
    check(f"error ESTIMATE sequence n={ref} vs n={n}", d < REL, f"max relative difference {d:.3e} (tol {REL:.0e})")

# And the answer itself, which follows from the above but is what a user actually sees.
r = last(ref)
for n in ranks[1:]:
    d = float(np.nanmax(np.abs(last(n) - r)))
    check(f"final water table n={ref} vs n={n}", d < xrank_tol,
          f"max|delta| = {d:.3e} m (tol XRANK_TOL={xrank_tol})")

sys.exit(0 if ok else 1)
PYEOF

echo
[[ $fail -eq 0 ]] && echo "CROSS-RANK ADAPTIVE DETERMINISM PASSED" || echo "CROSS-RANK ADAPTIVE DETERMINISM FAILED" >&2
exit $fail

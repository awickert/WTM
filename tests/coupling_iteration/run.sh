#!/usr/bin/env bash
# ASSUMES: adaptive-dt, fixed-dt, pass-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# COUPLING ITERATION (#112): does a step really solve against its OWN surface water, and is the
# state rolled back COMPLETELY between passes?
#
# Under surface_water.routing: continuous, FillSpillMerge's per-cell volume change is fed into the
# NEXT step's recharge source, so a step never sees its own runoff -- the coupling is lagged by one
# step. surface_water.coupling.iterations: k re-solves the step against its own output, k times.
#
# WHY THIS SUITE EXISTS, stated plainly: the feature shipped with every suite declaring
# `iterations: 1`, so it was green only because nothing ran it. That is the vacuous-coverage shape
# this repo has hit six ways (tests/ASSERTION_HEALTH.md), and it is what the RAN assertion below is
# for -- it fails if the passes never happen, which no answer-comparison can detect on its own.
#
# THE TWO REGIMES, on one fixture and both needed:
#   FILLING     the lake rises. The lag is the only place the coupling can be wrong, and the extra
#               passes cost real solves -- which is what RAN measures.
#   AT THE SILL the lake sits at 96 m. Here w_{n+1} = w_n, so FSM(w_n) and FSM(w_{n+1}) are the SAME
#               array and the lag is identically zero BY CONSTRUCTION. Iterating must therefore not
#               move the converged answer at all. INVARIANT pins that.
#
# WHAT INVARIANT IS NOT, MEASURED RATHER THAN ASSUMED: it is NOT a rollback-completeness test, which
# is what it was written to be. Dropping starting_wtd from WTM_COUPLING_ROLLBACK_LIST left it
# passing at 0.000e+00 -- while the run visibly changed, 393 -> 378 solver calls at k=3. EQUILIBRIUM
# IS AN ATTRACTOR: the lake refills to its sill whatever happened on the way, so the same property
# that makes the physics argument work is what makes this assertion blunt. Completeness is pinned
# instead in src/test_coupling_snapshot.cpp, where every member of the set is round-tripped and
# dropping any one name fails three cases by construction. Both are kept; neither substitutes.
#
# Asserts, Anderson + TR-BDF2 + active-set skim + continuous routing:
#   RAN         : on the TRANSIENT arms, k=2 costs measurably more solver calls than k=1 (the
#                 passes are real). Asserted there and not on the equilibrium arms because those
#                 carry no lag on 130 of 131 steps -- see the note at run_arm t1.
#   NO LAG, NO   : on the EQUILIBRIUM arms, k=2 costs almost nothing extra. This pins the #112
#   COST          lag-chain guard from the other side: the iteration must decline to run where
#                 there is nothing to retire. RAN and this one together say "runs when it should,
#                 and only then".
#   LAKE        : the fixture actually ponds water (without a lake there is nothing to couple).
#   INVARIANT   : the converged answer at k=2 and k=3 equals the k=1 answer.
#   CONSERVES   : the exact water budget still closes at k>1.
#   REFUSES     : iterations: 0, and k>1 under routing: impulse and routing: off.
#
# Usage:  tests/coupling_iteration/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/coupling_iteration_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work coupit
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/coupling_iteration/config.yaml. The arms differ in exactly ONE
# key, surface_water.coupling.iterations, which is the subject.
emit() { # $1 stem, $2 iterations, $3 config file (default config.yaml)
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@ITER@|$2|g" \
      "${3:-config.yaml}" > "$WORK/$1.yaml"
}
run_arm() { # $1 stem, $2 iterations, $3 config file (optional; set -u is on, hence the default)
  emit "$1" "$2" "${3:-}"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1 (iterations=$2)"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== coupling iteration: does the step re-solve against its own surface water? ==="
run_arm k1 1
run_arm k2 2
run_arm k3 3
# THE TRANSIENT ARMS, and they are what makes RAN mean anything. The equilibrium arms above spend
# 130 of their 131 steps with the carrier EXACTLY ZERO -- measured, by tracing the lag-chain decision
# -- because the lake reaches its sill in one adaptive step and then sits there with nothing for
# FillSpillMerge to move. RAN used to pass on those arms only because the iteration was re-solving
# identical systems 130 times; once the model stopped doing pointless work, the ratio fell to 1.008
# and the guard fired. It was right to. config_transient.yaml holds dt fixed at 1/32 yr and stops at
# 1 yr, so the run stays in the FILLING regime the fixture was built to provide.
run_arm t1 1 config_transient.yaml
run_arm t2 2 config_transient.yaml
# THE HIGH-CAP ARM, for SATURATES below. The coupling converges in a few passes on this fixture, so
# a cap of 8 must cost far less than eight times a cap of 1 -- the stop should leave most of the
# budget unspent.
run_arm t4 4 config_transient.yaml
run_arm t8 8 config_transient.yaml

# SOLVER CALLS PER ARM. Counted from the solver's own per-solve line, not from a timer: wall time on
# a 24x24 fixture rounds to 0.0 s and could not tell a doubled cost from a dead loop.
n1=$(grep -a -c 'Number of nonlinear iterations' "$WORK/k1.err")
n2=$(grep -a -c 'Number of nonlinear iterations' "$WORK/k2.err")
n3=$(grep -a -c 'Number of nonlinear iterations' "$WORK/k3.err")
t1=$(grep -a -c 'Number of nonlinear iterations' "$WORK/t1.err")
t2=$(grep -a -c 'Number of nonlinear iterations' "$WORK/t2.err")
t4=$(grep -a -c 'Number of nonlinear iterations' "$WORK/t4.err")
t8=$(grep -a -c 'Number of nonlinear iterations' "$WORK/t8.err")
# THE STEP COUNT, read from the run log rather than assumed. params.solves_done is incremented once
# per ACCEPTED STEP (WTM.cpp, "THE PER-STEP BOOKKEEPING, ONCE, however many passes ran"), so this is
# steps and not solves despite the column name.
#
# WHY IT IS READ AT ALL, and this is the hole the first draft of SATURATES had: a low solve count is
# the healthy signature AND the signature of a run that did less work -- fewer steps, an early
# equilibrium stop, a shorter simulation. Those are indistinguishable from saturation by solve count
# alone, so a broken arm would have PASSED. Comparing the arms is only meaningful if they ran the
# same number of steps, and that has to be asserted, not assumed.
# COLUMNS BY NAME (#70). The header is written once by WTM.cpp and the last data row is the run's
# total, so this reads <file> <column-name> and does not care where the column sits -- three columns
# have been APPENDED to this file since these assertions were first written.
col_of() { "$PY" -c 'import sys
hdr=None; last=None
for L in open(sys.argv[1]):
    f=L.split()
    if f and f[0]=="Cycles_done": hdr=f; continue
    if hdr and len(f)==len(hdr) and f[0].replace(".","").isdigit(): last=f
if hdr is None or last is None: sys.exit("no data rows in " + sys.argv[1])
if sys.argv[2] not in hdr: sys.exit("no column %r in %s" % (sys.argv[2], sys.argv[1]))
print(repr(float(last[hdr.index(sys.argv[2])])))' "$1" "$2"; }
# params.solves_done is incremented once per ACCEPTED STEP (WTM.cpp, "THE PER-STEP BOOKKEEPING,
# ONCE, however many passes ran"), so it is steps and not solves despite the column name.
steps_of() { "$PY" -c "print(int(float($(col_of "$1" solves_done))))"; }
steps_t1=$(steps_of "$WORK/t1.txt")
steps_t8=$(steps_of "$WORK/t8.txt")
# FIXED dt ONLY, and that is a correctness condition on the comparison rather than a preference
# (Andy, 2026-10-02: "We should not yet be using adaptive time stepping: all of this work should be
# done with fixed time stepping until we have sorted out the iterations"). On an ADAPTIVE arm the
# pass cap changes the error estimate, so it changes the number of STEPS: measured on the equilibrium
# arms here, 214 steps / 24 rejects at a cap of 1 against 464 / 90 at a cap of 2. Comparing solve
# counts across caps then compares two different discretisations, and the difference is dominated by
# rejected steps rather than by passes. config_transient.yaml holds dt fixed, so its step count is
# 32 at every cap and the comparison means what it says.
steps_t4=$(steps_of "$WORK/t4.txt")

# THE ADAPTIVE ARMS' OWN STEP COUNTS, which is what makes SOURCE below assertable AND is the reason
# no ANSWER on these arms may be compared across caps. Measured 2026-10-03: 367 steps at a cap of 1
# against 131 at caps of 2 and 3 -- the cap changes the error estimate, so it changes the
# discretisation. See the ADAPTIVE ARMS note in this file's header.
steps_k1=$(steps_of "$WORK/k1.txt")
steps_k2=$(steps_of "$WORK/k2.txt")
# TOTAL EXTERNAL SOURCE per arm, the subject of SOURCE.
rech_k1=$(col_of "$WORK/k1.txt" total_recharge_added)
rech_k2=$(col_of "$WORK/k2.txt" total_recharge_added)
rech_k3=$(col_of "$WORK/k3.txt" total_recharge_added)

# SPREAD: 0   measured 2026-09-23 -- a repeat run of the k=2 arm reproduced both the final water
#             table (max|Δwtd| = 0.000e+00 m) and the solver-call count (252) exactly. Headroom here
#             therefore measures SENSITIVITY, never flake risk; see tests/ASSERTION_HEALTH.md sec 3.
# DERIVED 2026-09-23, SEPARATING, and this is the one bound in the suite that cannot be argued from
#   physics -- it is the non-vacuity guard. A DEAD loop gives a ratio of exactly 1.000, because k=2
#   would run one pass like k=1. Measured n2/n1 = 252/131 = 1.924. The bound sits in that gap: 1.5 is
#   50% above the dead value and 22% below the measured one, so neither edge is close.
# RE-DERIVED 2026-09-24 AND MOVED TO THE TRANSIENT ARMS. The old bound was measured on the
#   EQUILIBRIUM arms (252/131 = 1.924) and it was measuring waste: 130 of those 131 steps carry no
#   lag at all, and the iteration was re-solving each of them a second time to reach the same
#   answer. Once the model declined that work the ratio fell to 132/131 = 1.008 and this guard fired,
#   correctly -- but a guard that only passes while the model wastes work is not a guard.
# SPREAD: 0   measured 2026-09-24 -- a repeat of BOTH transient arms reproduced the solver-call
#             counts exactly (32 and 54) and the final water table to 0.000e+00 m.
# DERIVED 2026-09-24, SEPARATING: on config_transient.yaml, t1 = 32 solves (32 steps, one pass each)
#   and t2 = 54, so 22 of the 32 steps actually iterate and the ratio is 1.688. A DEAD loop still
#   gives exactly 1.000. 1.35 sits in that gap: 35% above the dead value and 20% below the measured
#   one, so neither edge is close. The detail string reports the step count, not just the ratio,
#   because "22 of 32 steps carried a lag" is the fact this asserts.
RAN_MIN="${RAN_MIN:-1.35}"   # solver calls at k=2 relative to k=1, on the TRANSIENT arms
# SPREAD: 0   measured 2026-09-24 with the transient bound above.
# DERIVED 2026-09-24, SEPARATING, and this is the OTHER half of RAN -- it pins the lag-chain guard
#   (#112) from the opposite side: where there is NO lag, the iteration must NOT cost anything. On
#   the equilibrium arms the carrier is exactly zero on 130 of 131 steps, so k=2 may spend at most
#   the one step that does carry a delta: measured k2-k1 = 1 extra solve. WITHOUT the guard the same
#   arms measured 252-131 = 121 extra. 10 is 10x above the measured 1 and 12x below the 121 that
#   iterating-regardless produces, so it separates the two regimes with room on both sides.
EQ_EXTRA_MAX="${EQ_EXTRA_MAX:-10}"   # extra solver calls at k=2 on the EQUILIBRIUM arms
# SPREAD: 0   measured 2026-09-23; see the note at this file's first bound.
# DERIVED 2026-09-23, SEPARATING: a fixture that stopped ponding gives 0 cells, and this one gives
#   168 (at a max depth of 4.000 m, which is exactly sill 96 - floor 92, so the lake is full). 50 is
#   3.4x below the measured count and well above the 0 that would make INVARIANT vacuous.
LAKE_MIN="${LAKE_MIN:-50}"   # cells holding standing water at k=1
# SPREAD: 0   measured 2026-09-23; see the note at this file's first bound.
# DERIVED 2026-09-23, ONE-SIDED, and THE MULTIPLIER IS A CONVENTION because one edge of the gap is
#   zero and there is no second edge to cite: measured max|Δwtd| = 0.000e+00 m at BOTH k=2 and k=3
#   against k=1 -- bit-identical, 0 of 576 cells moved. The bound is 1e-6 m, which is 2.5e-7 of the
#   4.000 m lake this fixture produces, and 100x the solver's own volume tolerance (1e-8), below
#   which the answer is not defined anyway. Stated as a tolerance rather than `== 0` so the
#   assertion does not rest on float equality.
#   SENSITIVITY, MEASURED: this bound has enormous headroom and it is NOT sharp -- an incomplete
#   rollback (starting_wtd removed from the set) still measured 0.000e+00. Read it as pinning the
#   physical claim, not as a guard on the machinery; see the header note.
INVAR_TOL="${INVAR_TOL:-1e-6}"   # |wtd(k) - wtd(1)| at the converged answer
# SPREAD: 0   measured 2026-09-23; see the note at this file's first bound.
# DERIVED 2026-09-23, ONE-SIDED, multiplier by CONVENTION: measured |exact_budget_residual|/recharge
#   = 2.20e-14 (k=1), 1.53e-14 (k=2), 1.93e-13 (k=3) -- machine level on every arm. 1e-10 is ~500x
#   above the worst measured, which leaves room for the arithmetic to reassociate under a different
#   pass count without leaving room for a leak: losing even 1e-8 of the recharge would fail.
CONS_TOL="${CONS_TOL:-1e-10}"   # |exact budget residual| / recharge, at every arm
# SPREAD: 0   fixed-dt, serial at OMP_NUM_THREADS=1, and the compared quantity is an INTEGER solve
#             count of the same binary on the same fixture. Exactly reproducible; headroom is pure
#             sensitivity.
# DERIVED 2026-10-02, SEPARATING between two MEASURED regimes:
#   DEGENERATE the stop never fires and all 8 passes run on every step: the solve count reaches the
#              ceiling exactly. Measured by setting solver.convergence.water_volume_tol to 0, which
#              makes the stop unreachable -- see the BITE check at the end of this file.
#   MEASURED 2026-10-02 ON THIS FIXTURE: 3.50 passes/step at cap 4, 5.38 at cap 8, ratio 1.536.
#              THAT IS A FAIL AGAINST THE 1.5 BAR, AND THE BAR IS NOT MOVING TO ACCOMMODATE IT.
#              1.536 sits much nearer the degenerate 2.000 than the ideal 1.0: the stop fires, but
#              late. On this fixture the coupling needs roughly 5-6 passes, not the ~4 measured on
#              tests/fsm_consistency (478 solves / 120 steps = 3.98 at a cap of 8), so the
#              saturation claimed for the 2026-10-02 single-grid change is weaker than it was stated
#              to be and holds on one fixture rather than two. Raising this bar to 1.75 would turn
#              the suite green and record nothing; the fail IS the record. Lower it when the coupling
#              converges sooner, never to make a run pass.
SATURATE_MAX_RATIO="${SATURATE_MAX_RATIO:-1.5}"
# SPREAD: 0   measured 2026-10-03 -- the three adaptive arms reported total_recharge_added
#             BIT-IDENTICALLY (2.591390e+13, equal under ==), so the headroom below is pure
#             sensitivity.
# DERIVED 2026-10-03, SEPARATING, and the two regimes are wide apart:
#   HEALTHY    the step's source is built at the step's ACTUAL dt (8196321), so the total source
#              over a run is the forcing rate times the simulated time and does NOT depend on how
#              the run chopped that time up. Measured relative spread across 367 steps and 131
#              steps: exactly 0.
#   DEGENERATE the source is built at the NOMINAL dt and each step gets a full nominal step's worth
#              whatever its length. MEASURED 2026-10-03 by reverting 8196321 at both build sites and
#              rebuilding: relative spread 1.987e-01 -- eleven orders above this bound, so the check
#              bites. That is what the model did before 8196321.
#              NOT 367/131 = 1.80, which is what this comment first claimed by arithmetic: the
#              reverted build changes the SOURCE, so it changes the solution, so the adaptive
#              controller steps differently and the arms ran 156 / 125 steps instead of 367 / 131.
#              The degenerate value had to be measured; it could not be derived from the healthy
#              run's step counts.
# 1e-12 relative is ~4500 double eps at 2.59e+13, which leaves room for the summation to reassociate
# under a different step count without leaving room for a scaling error.
SOURCE_TOL="${SOURCE_TOL:-1e-12}"   # relative spread in total_recharge_added across the adaptive arms
K1=$(ls "$WORK"/k1_*.tif | tail -1); K2=$(ls "$WORK"/k2_*.tif | tail -1); K3=$(ls "$WORK"/k3_*.tif | tail -1)

RAN_MIN="$RAN_MIN" LAKE_MIN="$LAKE_MIN" INVAR_TOL="$INVAR_TOL" CONS_TOL="$CONS_TOL" \
EQ_EXTRA_MAX="$EQ_EXTRA_MAX" N1="$n1" N2="$n2" N3="$n3" T1="$t1" T2="$t2" T4="$t4" T8="$t8" STEPS_T4="$steps_t4" STEPS_T8="$steps_t8" SATURATE_MAX_RATIO="$SATURATE_MAX_RATIO" RECH_K1="$rech_k1" RECH_K2="$rech_k2" RECH_K3="$rech_k3" STEPS_K1="$steps_k1" STEPS_K2="$steps_k2" SOURCE_TOL="$SOURCE_TOL" "$PY" - "$K1" "$K2" "$K3" "$WORK/k1.txt" "$WORK/k2.txt" "$WORK/k3.txt" <<'PY'
import sys, os, numpy as np, rasterio
ran_min = float(os.environ["RAN_MIN"]); lake_min = float(os.environ["LAKE_MIN"])
eq_extra_max = int(os.environ["EQ_EXTRA_MAX"])
t1n, t2n = int(os.environ["T1"]), int(os.environ["T2"])
invar_tol = float(os.environ["INVAR_TOL"]); cons_tol = float(os.environ["CONS_TOL"])
n1, n2, n3 = (int(os.environ[k]) for k in ("N1", "N2", "N3"))
w1, w2, w3 = [rasterio.open(p).read(1).astype(float) for p in sys.argv[1:4]]

def resid(txt):
    # Columns are read POSITIONALLY and the two used here are named in src/irf.cpp's writer:
    # 9 = global_added_recharge, 17 = exact_budget_residual. 0-indexed 8 and 16.
    rows = [l.split() for l in open(txt) if l and l[0].isdigit()]
    R, X = float(rows[-1][8]), float(rows[-1][16])
    return abs(X) / abs(R) if R else float("nan")

ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

# UNITS: |Δwtd| is a WATER DEPTH in metres and is compared against a depth bound; the lake count is
# dimensionless; the budget ratio is dimensionless. Nothing here needs converting to volume (#65).
d2, d3 = float(np.abs(w2 - w1).max()), float(np.abs(w3 - w1).max())
lake = int((w1 > 1e-6).sum())
ratio = n2 / n1 if n1 else 0.0
r1, r2, r3 = resid(sys.argv[4]), resid(sys.argv[5]), resid(sys.argv[6])

t_ratio = t2n / t1n if t1n else 0.0
check("RAN (the passes are real, in the regime that HAS a lag)", t_ratio > ran_min,
      f"transient arms: {t1n} -> {t2n} solver calls, so {t2n - t1n} of {t1n} steps iterated"
      f" (ratio {t_ratio:.3f}, tol RAN_MIN={ran_min}) -- a DEAD iteration gives exactly 1.000")
check("NO LAG, NO COST (the #112 guard declines pointless passes)", (n2 - n1) <= eq_extra_max,
      f"equilibrium arms: {n1} -> {n2} -> {n3} solver calls, so k=2 spent {n2 - n1} extra"
      f" (tol EQ_EXTRA_MAX={eq_extra_max}) -- iterating regardless measured 121 extra")
# SOURCE: the step's source is built at the step's ACTUAL dt, so the total external input over a
# run is set by the forcing and the simulated time -- NOT by how many steps the run took to cover
# it. The adaptive arms are the only place in this suite that can test it, because they are the only
# arms whose step count MOVES: the cap changes the error estimate, which changes the discretisation.
# That is a defect in any ANSWER comparison across these arms (see the header), and it is exactly
# what makes this assertion possible.
#
# NON-VACUITY IS ASSERTED, NOT ASSUMED: if the two arms happened to take the same number of steps,
# equal totals would be trivially true and this check would pass while testing nothing. The step
# counts must DIFFER for the comparison to mean anything, so that is the first clause.
rech_k1, rech_k2, rech_k3 = (float(os.environ[k]) for k in ("RECH_K1", "RECH_K2", "RECH_K3"))
steps_k1, steps_k2 = int(os.environ["STEPS_K1"]), int(os.environ["STEPS_K2"])
source_tol = float(os.environ["SOURCE_TOL"])
rech = [rech_k1, rech_k2, rech_k3]
spread = (max(rech) - min(rech)) / abs(rech_k1) if rech_k1 else float("nan")
check("SOURCE (the total source does not depend on the step pattern)",
      steps_k1 != steps_k2 and spread < source_tol,
      f"adaptive arms took {steps_k1} steps (cap 1) and {steps_k2} (caps 2 and 3), and all three "
      f"report total_recharge_added = {rech_k1:.6e} (relative spread {spread:.3e}, tol "
      f"SOURCE_TOL={source_tol}) -- building at the NOMINAL dt instead measured a spread of "
      f"1.987e-01 here (8196321 reverted, 2026-10-03)")
check("LAKE (the fixture ponds water)", lake >= lake_min,
      f"{lake} cells with standing water, max depth {w1.max():.3f} m (tol LAKE_MIN={lake_min})")
check("INVARIANT (iterating does not move the converged answer)", max(d2, d3) < invar_tol,
      f"max|Δwtd| = {max(d2, d3):.3e} m (k=2: {d2:.3e}, k=3: {d3:.3e}) (tol INVAR_TOL={invar_tol})")
# COMPARABLE must come FIRST: a lower pass count on a SHORTER run is not saturation, and SATURATES
# cannot tell the two apart on its own. Fixed dt means the step count must be identical.
t4, t8 = int(os.environ["T4"]), int(os.environ["T8"])
steps_t4, steps_t8 = int(os.environ["STEPS_T4"]), int(os.environ["STEPS_T8"])
sat_max = float(os.environ["SATURATE_MAX_RATIO"])
check("COMPARABLE (the two high-cap arms ran the same fixed steps)",
      steps_t4 == steps_t8 and steps_t8 > 0,
      f"steps: cap 4 ran {steps_t4}, cap 8 ran {steps_t8} -- fixed dt, so these must match; if they "
      f"do not, the arms are different discretisations and SATURATES below is meaningless")
# SATURATES: `iterations` is a CAP the stop may leave unspent, not an amount of work to perform. So
# DOUBLING the cap must barely change the passes actually taken. Measured as a RATIO, which is what
# makes the degenerate case unambiguous: if the cap governs instead of the stop, every pass of the
# budget is spent and doubling the cap doubles the work -- ratio 2.00 exactly.
pps4, pps8 = t4 / steps_t4, t8 / steps_t8
check("SATURATES (doubling the cap barely changes the passes taken)",
      (pps8 / pps4) < sat_max,
      f"passes/step went {pps4:.2f} (cap 4) -> {pps8:.2f} (cap 8), ratio {pps8 / pps4:.3f} "
      f"(max {sat_max}) -- a cap that GOVERNS instead of the stop gives exactly 2.000")
check("CONSERVES (exact budget closes at every k)", max(r1, r2, r3) < cons_tol,
      f"max |residual|/recharge = {max(r1, r2, r3):.3e}"
      f" (k=1: {r1:.2e}, k=2: {r2:.2e}, k=3: {r3:.2e}) (tol CONS_TOL={cons_tol})")
print("PASS: the passes run, and the converged answer and the budget survive them" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?

# REFUSALS. A request to iterate that quietly does not iterate is the #27/#35 defect class, and this
# key is expensive enough that finding out afterwards would waste a production run. Each case must
# exit NON-ZERO and name the key -- exiting nonzero for some other reason would pass a weaker test,
# so the message is matched too.
echo "  -- refusals --"
refuse() { # $1 label, $2 sed expression applied to the k2 config, $3 required substring
  sed -e "$2" "$WORK/k2.yaml" > "$WORK/refuse.yaml"
  out=$("$WTM" "$WORK/refuse.yaml" 2>&1); rc=$?
  if [ "$rc" -eq 0 ]; then
      echo "  FAIL REFUSES ($1): the run SUCCEEDED; the request was silently accepted"; return 1
  elif ! printf '%s' "$out" | grep -q "$3"; then
      echo "  FAIL REFUSES ($1): exited $rc but did not say why (no '$3' in the output)"; return 1
  fi
  echo "  OK   REFUSES ($1): exits $rc naming surface_water.coupling.iterations"; return 0
}
rf=0
refuse "iterations: 0"      's|iterations: 2|iterations: 0|'          "coupling.iterations must be >= 1" || rf=1
refuse "k>1 with impulse"   's|routing: continuous|routing: impulse|' "coupling.iterations > 1 needs"    || rf=1
refuse "k>1 with off"       's|routing: continuous|routing: off|'     "coupling.iterations > 1 needs"    || rf=1

[ "$asserts" -eq 0 ] && [ "$rf" -eq 0 ] && { echo "COUPLING ITERATION TESTS PASSED"; exit 0; }
echo "COUPLING ITERATION TESTS FAILED"; exit 1

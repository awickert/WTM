#!/usr/bin/env bash
# ASSUMES: adaptive-dt, fixed-dt, pass-invariance, conservation, step-source-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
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
# ★ EVERY ANSWER COMPARISON HERE IS ON THE FIXED-dt ARMS, and that is a correctness condition on
# the comparison rather than a preference. Under `mode: adaptive` the pass cap changes the error
# estimate, so it changes the STEP COUNT: measured 2026-10-03, the equilibrium arms ran 367 steps at
# a cap of 1 against 131 at caps of 2 and 3. Two such arms are two different discretisations, and a
# difference between their water tables is not attributable to the coupling. The adaptive arms are
# still run, and they still assert things -- SOURCE, LAKE, CONSERVES -- but never an answer.
#
# THE ASSERTION NAMED `INVARIANT` IS GONE, 2026-10-03, and the reason is worth keeping because it is
# how a green test becomes a wrong one. It compared the cap-2 and cap-3 water tables against cap 1
# on the ADAPTIVE arms, and it carried two dead premises at once: cap 1 is the LAGGED scheme, so it
# is SUPPOSED to differ; and the arms were different discretisations anyway. It read 0.000e+00 for
# months and then 5.054 m, and neither number was about the coupling. The model had been building
# each step's source at the NOMINAL dt, which makes the total source proportional to the step count,
# and an equilibrium fixture hid that by spilling the surplus to the ocean -- EQUILIBRIUM IS AN
# ATTRACTOR, the lake refills to its sill whatever happened on the way. 8196321 fixed the build, the
# surplus went away, and the two discretisations stopped agreeing. What replaced it: SOURCE pins the
# build, CAP CONVERGENCE makes the invariance claim where it is true (successive caps, fixed dt), and
# LAG asserts the cap-1 difference instead of forbidding it.
#
# INVARIANT was also NOT the rollback-completeness test it was written to be: dropping starting_wtd
# from WTM_COUPLING_ROLLBACK_LIST left it passing at 0.000e+00 while the run visibly changed,
# 393 -> 378 solver calls at k=3. Completeness is pinned in src/test_coupling_snapshot.cpp, where
# every member of the set is round-tripped and dropping any one name fails three cases by
# construction. That remains the place for it.
#
# THE TWO REGIMES, on one fixture and both needed:
#   FILLING     the lake rises, dt is held fixed (config_transient.yaml), and the lag is real on 30
#               of 32 steps. Every answer comparison lives here.
#   AT THE SILL the lake sits at 96 m under `mode: adaptive`. Used for SOURCE, which needs arms whose
#               step counts DIFFER, and for CONSERVES.
#
# Asserts, Anderson + TR-BDF2 + active-set skim + continuous routing:
#   RAN         : on the TRANSIENT arms, k=2 costs measurably more solver calls than k=1 (the
#                 passes are real). Asserted there and not on the equilibrium arms because those
#                 carry no lag on 130 of 131 steps -- see the note at run_arm t1.
#   GUARD       : the #112 lag-chain guard, as two exact integer identities on run-log column 28
#                 (the passes actually taken): at cap 1 passes == steps, and at cap 2
#                 passes == 2 * steps because every step iterates, the first two included. Replaces
#                 an assertion named NO LAG, NO COST that compared SOLVER CALLS across two
#                 different adaptive discretisations and passed while reading -140.
#   LAKE        : the fixture actually ponds water (without a lake there is nothing to couple).
#   FILLS       : THE GUARD OF CAP CONVERGENCE (2026-12-29). At the end of each fixed-step arm at caps 2, 4 and 8 the
#                 lake stands AT ITS SILL: every one of the 168 cells of its floor is 4 m under water (sill 96 m,
#                 floor 92 m). (1) the lake's level at the end of those arms; (2) the final water table on the floor's
#                 cells; (3) the same. WHY IT IS NEEDED: CAP CONVERGENCE holds on this fixture BECAUSE the lake is
#                 full at the end. Step 1 takes a third pass at cap 4 (its second is not a full solve), so caps 2 and
#                 4 are different schemes at step 1, and a lake that is still rising keeps the difference in its
#                 level, while a full lake's level is its sill's whatever the cap. Measured when the hierarchy's rule
#                 for ties changed and the then level plain went to the sea (make_inputs.py, TILT): the lake ended
#                 3.407585561 m deep, caps 2 and 4 differed by 1.215e-04 m on its 168 cells, and CAP CONVERGENCE
#                 failed against 1e-06 with LAKE still passing ("168 cells with standing water"). On the build
#                 before that change the lake was full for the last 24 of the 32 steps (its depression filled
#                 to its sill 48 times at cap 2) and the check read 2.842e-14 m. So the words "the run stays in
#                 the FILLING regime" below describe the first steps only, and a difference between caps on a
#                 lake that is still rising is NOT covered by this suite (Agate jobs 11567003, 11567004,
#                 11565213, 11566112, 11575957). The plain is tilted now, so that which way it drains is
#                 the ground's to say and not a tie's.
#   LAG         : at FIXED dt, cap 1 (the lagged scheme) DIFFERS from cap 2 in what its accepted
#                 solve still skims: nearly all the recharge at cap 1, little at cap 2. RE-POINTED
#                 2026-12-15 from the reported water table, which no longer differs (see LAG_MIN).
#   CAP         : at FIXED dt, the answer stops moving once the outer stop fires -- cap 2 vs cap 4
#   CONVERGENCE   vs cap 8. This is the invariance claim, made where it is true.
#   SOURCE      : the total external input is the same on arms that took 131 and 253 steps, because
#                 each step's source is built at that step's ACTUAL dt (8196321). The second arm is
#                 g1, cap 1 with grow 1.2: since 2026-12-15 the cap no longer changes the step count.
#   CONSERVES   : the exact water budget closes on all SEVEN arms. The bar was derived in 2026-09
#                 on the three adaptive arms alone and the fixed-dt arms, added later, measure five
#                 orders higher -- see the bound.
#   RESIDUAL    : RETIRED 2026-12-15, printed and no longer asserted. It required the cap-1 residual
#   FALLS         to be at least 5x the cap-4 one, to classify it as the coupling's lag. The cap-1
#                 residual has since fallen to the cap-4 level (3.3e-09 against 1.9e-09), so there
#                 is no lag residual left to classify. CONSERVES bounds both.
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
# THE SECOND STEP PATTERN, for SOURCE. Cap 1 again, with the controller allowed to grow dt by 1.2 per
# step instead of 1.5, which covers the same 200 yr in 253 steps instead of 131.
emit g1 1
sed -i 's|^    grow: 1.5 .*|    grow: 1.2   # THIS ARM ONLY: a different step pattern over the same time, for SOURCE|' "$WORK/g1.yaml"
grep -q '^    grow: 1.2 ' "$WORK/g1.yaml" || { echo "ERROR: arm g1 did not get its grow factor"; exit 2; }
"$WTM" "$WORK/g1.yaml" > "$WORK/g1.err" 2>&1 || { echo "RUN FAILED: g1"; tail -3 "$WORK/g1.err"; exit 2; }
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
# PASSES ACTUALLY TAKEN, run-log column 28 (a203760), the subject of GUARD. This is the decision the
# lag-chain guard makes, read directly instead of inferred from solver calls -- a solver call is also
# spent on a REJECTED step, and the cap changes the reject count on an adaptive arm.
passes_of() { "$PY" -c "print(int(float($(col_of "$1" coupling_passes_total))))"; }
passes_k1=$(passes_of "$WORK/k1.txt"); passes_k2=$(passes_of "$WORK/k2.txt")
passes_t1=$(passes_of "$WORK/t1.txt"); passes_t2=$(passes_of "$WORK/t2.txt")
passes_t4=$(passes_of "$WORK/t4.txt"); passes_t8=$(passes_of "$WORK/t8.txt")
steps_t2=$(steps_of "$WORK/t2.txt")
# TOTAL EXTERNAL SOURCE per arm, the subject of SOURCE.
rech_k1=$(col_of "$WORK/k1.txt" total_recharge_added)
rech_k2=$(col_of "$WORK/k2.txt" total_recharge_added)
rech_k3=$(col_of "$WORK/k3.txt" total_recharge_added)
rech_g1=$(col_of "$WORK/g1.txt" total_recharge_added)
steps_g1=$(steps_of "$WORK/g1.txt")
# THE ACCEPTED PASS'S SKIM as a share of the recharge, the subject of LAG.
skim_of() { "$PY" -c "print(repr($(col_of "$1" total_surface_removed) / $(col_of "$1" total_recharge_added)))"; }
skim_t1=$(skim_of "$WORK/t1.txt"); skim_t2=$(skim_of "$WORK/t2.txt")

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
# EQ_EXTRA_MAX IS GONE, 2026-10-03, and it is replaced by GUARD below -- an exact identity with no
# bound at all. Two things were wrong with it. It compared SOLVER CALLS between an adaptive cap-1 arm
# and an adaptive cap-2 arm, which took 367 and 131 steps with 33 and 0 rejects, so the difference it
# bounded was dominated by the discretisation: it read "k=2 spent -140 extra" and PASSED a
# "<= 10 extra" test. A one-sided bound that a meaningless quantity satisfies is not a guard.
# And its premise -- "the carrier is exactly zero on 130 of 131 steps" -- is REFUTED by the pass
# column added in a203760: the cap-2 arm takes 260 passes over 131 steps, so all but the startup pair
# iterate. Whatever was true in 2026-09, the lake at its sill is not idle now.
# SPREAD: 0   measured 2026-09-23; see the note at this file's first bound.
# DERIVED 2026-09-23, SEPARATING: a fixture that stopped ponding gives 0 cells, and this one gives
#   168 (at a max depth of 4.000 m, which is exactly sill 96 - floor 92, so the lake is full). 50 is
#   3.4x below the measured count and well above the 0 that would make INVARIANT vacuous.
LAKE_MIN="${LAKE_MIN:-50}"   # cells holding standing water at k=1
# FILL_TOL: m. How far below 4 m (sill 96 - floor 92) a cell of the lake's floor may stand at the end of a fixed-step
#   arm for the lake to count as full (FILLS, above). Measured 2026-12-29: 4.000000000 m on all 168 cells at caps 2
#   and 4, and 3.407585561 m when the lake did not fill. 1e-6 is a PROPOSAL (mine), far from both.
FILL_TOL="${FILL_TOL:-1e-6}"
# SPREAD: 0   measured 2026-10-03 -- these are fixed-dt serial arms at OMP_NUM_THREADS=1 on one
#             fixture, and a repeat reproduced each arm's final water table exactly.
# DERIVED 2026-10-03, SEPARATING between two MEASURED regimes, both on the fixed-dt arms:
#   CONVERGED  raising the cap past the point where the outer stop fires must stop moving the
#             answer. Measured max|Δwtd|: 2.091e-09 m from cap 2 to cap 4, and 1.928e-08 m from cap
#             4 to cap 8.
#   NOT YET    the cap-1 arm is the LAGGED scheme and differs from cap 2 by 4.197e-05 m -- see
#             LAG_MIN below. That is the scale of an answer that has NOT retired the lag.
# 1e-6 m sits in that gap: 52x above the largest converged motion and 42x below the lag. It is also
# 100x the solver's own water-volume tolerance (1e-8), below which the answer is not defined.
CAP_TOL="${CAP_TOL:-1e-6}"   # |wtd(2k) - wtd(k)| once the outer stop is firing
# ONE LINE, TWO ASSERTIONS, OPPOSITE SIDES -- which is why this is derived from CAP_TOL rather than
# given a number of its own. CAP_TOL is the water-table difference this suite treats as the boundary
# between "the same answer" and "a different scheme". CAP CONVERGENCE requires the converged motion
# to fall BELOW it; LAG requires the lagged scheme to sit ABOVE it. Neither bound can be loosened to
# rescue a failing run without tightening the other, so the gap cannot be quietly widened from one
# side. If the two ever need different values, the gap has closed and that is the finding.
# SPREAD: 0   measured 2026-10-03 with CAP_TOL above.
# DERIVED 2026-10-03, SEPARATING: measured max|Δwtd| = 4.197e-05 m between cap 1 and cap 2 at fixed
#   dt. A DEAD iteration -- k=2 doing what k=1 does -- gives exactly 0.000e+00, and the converged
#   cap-to-cap motion is 1.9e-08. 1e-6 m is 42x below the measured lag and 52x above that motion.
# RE-POINTED 2026-12-15, AND THE DERIVATION ABOVE IS HISTORY. The 4.197e-05 m between cap 1 and cap 2
#   was not the lag: it came from the handoff debiting the skim a second time (17ef07e). With that
#   fixed the REPORTED table is the same at cap 1 and cap 2 to 7.3e-12 m, because the reported state
#   is post-FillSpillMerge and the water one pass leaves in transit is already in it. What still
#   separates the two schemes is the state the SOLVE carries: at cap 1 the accepted solve skims nearly
#   all the recharge and FillSpillMerge places it a step late; at cap 2 the re-solve holds it.
# SPREAD: 0   fixed-dt serial arms.
# DERIVED 2026-12-15, SEPARATING: total_surface_removed / total_recharge_added, measured 0.875 at
#   cap 1 and 0.056 at cap 2, a fall of 0.819. A DEAD iteration gives a fall of exactly 0. 0.4 is
#   half the measured fall. The value is my choice.
LAG_MIN="${LAG_MIN:-0.4}"   # skim share at cap 1 minus skim share at cap 2, fixed dt
# SPREAD: 0   measured 2026-10-03 -- every arm is serial at OMP_NUM_THREADS=1 and reproduced its
#             residual exactly on a repeat; on the fixed-dt arms the values are also bit-identical
#             across a rebuild with 8196321 reverted (see below).
# RE-DERIVED 2026-10-03, AND THE OLD VALUE WAS NOT SURVIVABLE. The 1e-10 bar was derived 2026-09-23
#   from 2.20e-14 / 1.53e-14 / 1.93e-13 on the three ADAPTIVE arms, which were then the only arms in
#   this suite. The fixed-dt arms were added 2026-09-24 and 2026-10-02 and they measure five orders
#   higher. Current values, all seven arms, |exact_budget_residual| / total_recharge_added:
#
#     adaptive  cap 1  1.145e-09     fixed  cap 1  3.652e-09
#               cap 2  2.664e-11            cap 2  2.286e-09
#               cap 3  2.664e-11            cap 4  1.922e-10
#                                           cap 8  2.277e-10
#
#   CLASSIFIED BEFORE NAMED, because "not zero" is not "defect": the residual FALLS as the cap rises
#   and then plateaus, which is the signature of the coupling's own lag and not of a leak -- a leak
#   does not shrink when you iterate harder. CONS_FALL_MIN below asserts that fall, which is the
#   claim that does the classifying. The lagged arm is first-order in dt under `routing: continuous`
#   (#48), so a nonzero of this size there is the scheme, measured.
#   AND IT IS NOT NEW: the four fixed-dt values above are BIT-IDENTICAL on a build with 8196321
#   reverted (measured 2026-10-03), which is as expected -- at fixed dt the nominal and actual dt are
#   the same number, so that commit is a no-op there. What changed in 2026-10-02 was the ARMS this
#   bar is applied to, not the model's conservation.
# ONE-SIDED, multiplier by CONVENTION: 1e-7 is 27x above the worst arm (3.652e-09). Losing 1e-6 of
#   the source would fail it, and the whole budget is 1.3e+11 m3, so the bar still refuses a leak of
#   1.3e+05 m3.
CONS_TOL="${CONS_TOL:-1e-7}"   # |exact budget residual| / recharge, at EVERY arm
# SPREAD: 0   measured 2026-10-03 with CONS_TOL above.
# DERIVED 2026-10-03, SEPARATING, and this is the assertion that says WHAT the nonzero residual is:
#   ITERATION RESIDUAL  raising the cap retires more of the lag, so the residual falls. Measured on
#                       the fixed-dt arms, cap 1 against cap 4: 3.652e-09 / 1.922e-10 = 19.0.
#   LEAK                a leak is indifferent to the pass count, so the ratio would be ~1.0.
#   5 is 3.8x below the measured 19.0 and 5x above the 1.0 a leak gives.
CONS_FALL_MIN="${CONS_FALL_MIN:-5}"   # residual at cap 1 over residual at cap 4, fixed dt
# SPREAD: 0   fixed-dt, serial at OMP_NUM_THREADS=1, and the compared quantity is an INTEGER solve
#             count of the same binary on the same fixture. Exactly reproducible; headroom is pure
#             sensitivity.
# DERIVED 2026-10-02, SEPARATING between two MEASURED regimes:
#   DEGENERATE the stop never fires and all 8 passes run on every step, so passes/step reaches the
#              cap and doubling the cap doubles it: ratio exactly 2.000. Measured by hand by setting
#              solver.convergence.water_volume_tol to 0, which makes the stop unreachable.
#              NOT ENCODED AS AN ARM, and that is a gap rather than a decision -- this file used to
#              point at "the BITE check at the end of this file", which does not exist. Encoding it
#              needs a fourth transient arm with water_volume_tol: 0; until then the degenerate
#              value above is a hand measurement and is labelled as one.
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
# RE-POINTED 2026-12-15: the arms that differ are now k1 (131 steps) and g1 (253 steps, grow 1.2).
#   Caps 1, 2 and 3 all take 131 steps since the routing fixes, so they no longer supply two step
#   patterns. The reverted-build figure above was measured on the old pair and has not been re-measured.
SOURCE_TOL="${SOURCE_TOL:-1e-12}"   # relative spread in total_recharge_added across the adaptive arms
# k1's output is read for LAKE only; the k2/k3 fields are no longer compared to anything.
K1=$(ls "$WORK"/k1_*.tif | tail -1)
# THE FIXED-dt ARMS' OUTPUTS. Every ANSWER comparison in this suite reads these and not the k*
# arms: the k* arms are adaptive, where the pass cap changes the error estimate and therefore the
# step count (measured 367 steps at cap 1 against 131 at cap 2), so two of them are two different
# discretisations and a difference between their answers is not attributable to the coupling.
# LOWERCASE, deliberately: the env prefix below already assigns T2/T4/T8 from the per-arm SOLVE
# COUNTS, and bash makes an earlier prefix assignment visible to a LATER expansion in the same
# prefix. `T2="$t2" ... TIF_T2="$T2"` therefore shipped the solve count where the path belonged,
# and rasterio failed on a filename of "62". Verified: `t2=99; T2=/p.tif; T2="$t2" TIF_T2="$T2"
# bash -c 'echo $TIF_T2'` prints 99.
tif_t1=$(ls "$WORK"/t1_*.tif | tail -1)
tif_t2=$(ls "$WORK"/t2_*.tif | tail -1); tif_t4=$(ls "$WORK"/t4_*.tif | tail -1)
tif_t8=$(ls "$WORK"/t8_*.tif | tail -1)

RAN_MIN="$RAN_MIN" LAKE_MIN="$LAKE_MIN" FILL_TOL="$FILL_TOL" CONS_TOL="$CONS_TOL" \
RECH_G1="$rech_g1" STEPS_G1="$steps_g1" SKIM_T1="$skim_t1" SKIM_T2="$skim_t2" \
PASSES_K1="$passes_k1" PASSES_K2="$passes_k2" PASSES_T1="$passes_t1" PASSES_T2="$passes_t2" PASSES_T4="$passes_t4" PASSES_T8="$passes_t8" STEPS_T1="$steps_t1" STEPS_T2="$steps_t2" CONS_FALL_MIN="$CONS_FALL_MIN" N1="$n1" N2="$n2" N3="$n3" T1="$t1" T2="$t2" T4="$t4" T8="$t8" STEPS_T4="$steps_t4" STEPS_T8="$steps_t8" SATURATE_MAX_RATIO="$SATURATE_MAX_RATIO" RECH_K1="$rech_k1" RECH_K2="$rech_k2" RECH_K3="$rech_k3" STEPS_K1="$steps_k1" STEPS_K2="$steps_k2" SOURCE_TOL="$SOURCE_TOL" CAP_TOL="$CAP_TOL" LAG_MIN="$LAG_MIN" TIF_T1="$tif_t1" TIF_T2="$tif_t2" TIF_T4="$tif_t4" TIF_T8="$tif_t8" "$PY" - "$K1" "$WORK/k1.txt" "$WORK/k2.txt" "$WORK/k3.txt" \
  "$WORK/t1.txt" "$WORK/t2.txt" "$WORK/t4.txt" "$WORK/t8.txt" <<'PY'
import sys, os, numpy as np, rasterio
ran_min = float(os.environ["RAN_MIN"]); lake_min = float(os.environ["LAKE_MIN"])
t1n, t2n = int(os.environ["T1"]), int(os.environ["T2"])
cons_tol = float(os.environ["CONS_TOL"])
n1, n2, n3 = (int(os.environ[k]) for k in ("N1", "N2", "N3"))
w1 = rasterio.open(sys.argv[1]).read(1).astype(float)   # LAKE reads this; nothing else does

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
lake = int((w1 > 1e-6).sum())
ratio = n2 / n1 if n1 else 0.0
# EVERY ARM, not the three adaptive ones the bar was first derived on. The fixed-dt arms measure
# five orders higher and were simply not being checked.
res = {n: resid(p) for n, p in zip(("k1", "k2", "k3", "t1", "t2", "t4", "t8"), sys.argv[2:9])}

t_ratio = t2n / t1n if t1n else 0.0
check("RAN (the passes are real, in the regime that HAS a lag)", t_ratio > ran_min,
      f"transient arms: {t1n} -> {t2n} solver calls, so {t2n - t1n} of {t1n} steps iterated"
      f" (ratio {t_ratio:.3f}, tol RAN_MIN={ran_min}) -- a DEAD iteration gives exactly 1.000")
# GUARD -- THE LAG-CHAIN RULE, ASSERTED WHERE IT ACTS AND WITH NO TOLERANCE.
#
# The iteration exists to retire a lag, so it is meaningless until there IS one. A run does not
# start with one: the carrier is zeroed at startup, so step 0 consumes nothing and instead disposes
# of the initial condition's surface water, and step 1's source IS that disposal. The guard declines
# both (WTM.cpp, `if (!params.coupling_prev_step_consumed_delta) passes = 1;`). Two exact
# consequences, and this reads the PASS COUNT rather than the solver-call count because a solver call
# is also spent on a rejected step:
#
#   at cap 1   passes == steps. One pass per step, nothing to decline, no stop to fire. If this fails
#              the pass accounting itself is wrong and every other number here is suspect.
#   at cap 2   passes == 2 * steps. Every step takes both passes, THE FIRST TWO INCLUDED.
#
# THE CAP-2 IDENTITY WAS TURNED ROUND ON 2026-12-19. Until then the startup pair took one pass each
# (passes <= 2 + (steps-2)*2: measured 62 of an allowed 62 at 32 fixed steps), for the reason in the
# paragraph above. The first step no longer disposes of anything: a supplied table is leveled before
# it (level_supplied_table in WTM.cpp), and each pass asks for the whole step's placement, so the
# first step iterates like any other. What the single-pass start cost is in benchmark/first_steps: a
# settled Corsica table moved 8 m in ten years at 5-yr steps. The identity is exact on both
# fixtures because the outer stop does not fire at cap 2 on either: a start that went back to
# declining its first two steps would read 62 and fail by exactly those 2.
# NO BOUND IS INVOLVED. These are integer identities between two quantities the mechanism itself
# relates, so there is nothing to derive and nothing to widen.
pk1, pk2 = int(os.environ["PASSES_K1"]), int(os.environ["PASSES_K2"])
pt1, pt2 = int(os.environ["PASSES_T1"]), int(os.environ["PASSES_T2"])
sk1, sk2 = int(os.environ["STEPS_K1"]), int(os.environ["STEPS_K2"])
st1, st2 = int(os.environ["STEPS_T1"]), int(os.environ["STEPS_T2"])
check("GUARD, cap 1 (one pass per step, exactly)", pk1 == sk1 and pt1 == st1,
      f"adaptive: {pk1} passes over {sk1} steps; fixed: {pt1} over {st1} -- these must be equal")
check("GUARD, cap 2 (every step iterates, the first two included)",
      pk2 == 2 * sk2 and pt2 == 2 * st2,
      f"adaptive: {pk2} passes over {sk2} steps; fixed: {pt2} over {st2} -- each must be exactly twice"
      f" (a start that declined its first two steps would read {2 * sk2 - 2} and {2 * st2 - 2})")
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
steps_k1, steps_k2 = sk1, sk2   # read from the environment at GUARD above
source_tol = float(os.environ["SOURCE_TOL"])
rech_g1, steps_g1 = float(os.environ["RECH_G1"]), int(os.environ["STEPS_G1"])
rech = [rech_k1, rech_k2, rech_k3, rech_g1]
spread = (max(rech) - min(rech)) / abs(rech_k1) if rech_k1 else float("nan")
check("SOURCE (the total source does not depend on the step pattern)",
      steps_k1 != steps_g1 and spread < source_tol,
      f"adaptive arms took {steps_k1} steps (cap 1), {steps_k2} (caps 2 and 3) and {steps_g1} (cap 1, "
      f"grow 1.2), and all four report total_recharge_added = {rech_k1:.6e} (relative spread "
      f"{spread:.3e}, tol SOURCE_TOL={source_tol}) -- building at the NOMINAL dt instead measured a "
      f"spread of 1.987e-01 on the arm pair this used until 2026-12-15 (8196321 reverted, 2026-10-03)")
check("LAKE (the fixture ponds water)", lake >= lake_min,
      f"{lake} cells with standing water, max depth {w1.max():.3f} m (tol LAKE_MIN={lake_min})")
# CAP CONVERGENCE. `iterations` is a CAP the outer stop may leave unspent, so once the stop is
# firing, raising the cap must stop moving the answer. Compared at FIXED dt, between SUCCESSIVE caps
# -- 2 against 4 and 4 against 8 -- which is the only comparison the code's own assumptions permit:
#
#   NOT against cap 1. Cap 1 is the LAGGED scheme, a different scheme, and it is SUPPOSED to differ.
#                      LAG below asserts that it does, and by how much.
#   NOT on the k* arms. Those are adaptive; the cap changes their step count (367 vs 131), so the
#                      difference between two of their answers is dominated by the discretisation.
#
# THIS REPLACES THE ASSERTION NAMED `INVARIANT`, which compared cap 2 and cap 3 against cap 1 on the
# ADAPTIVE arms and so carried both defects at once. It read 0.000e+00 until 2026-10-02 and 5.054 m
# after, and neither number was about the coupling: the model had been building each step's source at
# the NOMINAL dt, which made the total source proportional to the step count, and an equilibrium
# fixture absorbed the surplus by spilling it to the ocean. 8196321 fixed that build (SOURCE above
# now pins it), the surplus went away, and the two discretisations stopped agreeing -- correctly.
w_t1, w_t2, w_t4, w_t8 = [rasterio.open(os.environ[k]).read(1).astype(float)
                          for k in ("TIF_T1", "TIF_T2", "TIF_T4", "TIF_T8")]
cap_tol = float(os.environ["CAP_TOL"])
c24, c48 = float(np.abs(w_t4 - w_t2).max()), float(np.abs(w_t8 - w_t4).max())
# FILLS: the guard of CAP CONVERGENCE (the header says why). The lake's floor is rows 6 to 17, columns 5 to 18
# (make_inputs.py); full, it stands 4 m deep.
fill_tol = float(os.environ["FILL_TOL"])
floor = {name: w[6:18, 5:19] for name, w in (("cap 2", w_t2), ("cap 4", w_t4), ("cap 8", w_t8))}
shallowest = min(float(f.min()) for f in floor.values())
check("FILLS (the lake stands at its sill at the end of the fixed-dt arms, which CAP CONVERGENCE rests on)",
      all(f.size == 168 for f in floor.values()) and shallowest > 4.0 - fill_tol,
      "lowest depth over the 168 cells of the lake's floor: " + ", ".join(f"{n} {float(f.min()):.9f} m" for n, f in floor.items())
      + f"; full is 4 m (tol FILL_TOL={fill_tol})")
# LAG. The coupling iteration exists to retire a ONE-STEP LAG: under `routing: continuous`
# FillSpillMerge's per-cell volume change is fed into the NEXT step's source, so with one pass a step
# never sees its own runoff. `iterations: 1` is therefore a DIFFERENT SCHEME, not a less-converged
# version of the same one, and it is byte-identical to the pre-#112 model.
#
# This asserts the thing the retired INVARIANT forbade. A difference between cap 1 and cap 2 is the
# lag being retired, and if it were ever ZERO the iteration would be doing nothing -- which is the
# vacuous-coverage shape this suite was built around (see the header). RAN catches a dead loop by
# COST; this catches one by ANSWER, and the two fail for different reasons: an iteration that spends
# the passes and reaches the same place would pass RAN and fail here.
#
# READ ON THE ACCEPTED PASS'S SKIM since 2026-12-15, not on the reported table (see LAG_MIN).
skim_t1, skim_t2 = float(os.environ["SKIM_T1"]), float(os.environ["SKIM_T2"])
lag = skim_t1 - skim_t2
lag_min = float(os.environ["LAG_MIN"])
check("LAG (one pass really is a different scheme)", lag > lag_min,
      f"fixed-dt arms, accepted-pass skim / recharge: {skim_t1:.3f} at cap 1 -> {skim_t2:.3f} at cap 2,"
      f" a fall of {lag:.3f} (min LAG_MIN={lag_min}) -- a dead iteration gives exactly 0."
      f" [reported table, max|Δwtd| cap 1 -> cap 2 = {float(np.abs(w_t2 - w_t1).max()):.3e} m]")
check("CAP CONVERGENCE (raising a cap past the stop does not move the answer)",
      max(c24, c48) < cap_tol,
      f"fixed-dt arms, max|Δwtd| = {max(c24, c48):.3e} m (cap 2->4: {c24:.3e}, cap 4->8: {c48:.3e})"
      f" (tol CAP_TOL={cap_tol}) -- an answer that has not retired the lag differs by 4.2e-05 m")
# COMPARABLE must come FIRST: a lower pass count on a SHORTER run is not saturation, and SATURATES
# cannot tell the two apart on its own. Fixed dt means the step count must be identical.
pt4, pt8 = int(os.environ["PASSES_T4"]), int(os.environ["PASSES_T8"])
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
# READ FROM THE PASS COLUMN (a203760), not from the solver-call count this used before: a solver
# call is also spent on a REJECTED step. The two agree on these arms, which are fixed-dt with zero
# rejects (112 and 172 either way), so this changes no number today -- it stops the assertion from
# being quietly wrong the first time an arm here rejects a step.
pps4, pps8 = pt4 / steps_t4, pt8 / steps_t8
check("SATURATES (doubling the cap barely changes the passes taken)",
      (pps8 / pps4) < sat_max,
      f"passes/step went {pps4:.2f} (cap 4) -> {pps8:.2f} (cap 8), ratio {pps8 / pps4:.3f} "
      f"(max {sat_max}) -- a cap that GOVERNS instead of the stop gives exactly 2.000")
check("CONSERVES (the exact budget closes on every arm)", max(res.values()) < cons_tol,
      "max |residual|/recharge = {:.3e} (tol CONS_TOL={}) -- ".format(max(res.values()), cons_tol)
      + ", ".join(f"{n}: {v:.3e}" for n, v in res.items()))
# THE RESIDUAL IS AN ITERATION RESIDUAL, NOT A LEAK, and this is the clause that says so rather than
# asserting it in a comment. Raising the cap retires more of the one-step lag, so the residual must
# FALL; a leak is indifferent to how many passes ran. Read on the fixed-dt arms, where cap 1 and cap
# 4 are the same discretisation and the only difference is the pass count.
#
# RETIRED AS AN ASSERTION 2026-12-15; the ratio is still printed. The cap-1 residual it classified is
# gone: both arms now sit at a few 1e-09 of the recharge, so the ratio is of two floors.
fall = res["t1"] / res["t4"] if res["t4"] else float("inf")
fall_min = float(os.environ["CONS_FALL_MIN"])
print(f"       [RESIDUAL FALLS, retired: fixed-dt arms, |residual|/recharge {res['t1']:.3e} (cap 1) ->"
      f" {res['t4']:.3e} (cap 4), a factor of {fall:.1f}; the retired bound was {fall_min}]")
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

#!/usr/bin/env bash
# RUNOFF_RATIO SPLIT: is the share routed to FillSpillMerge EXACT, and is r = 0 exactly nothing?
#
# surface_water.runoff_ratio = r sends r of the step's recharge to FSM as runoff and leaves (1 - r)
# as direct recharge. That split is ARITHMETIC, so the answer is known WITHOUT running the model.
# Both assertions below are therefore CONTROLS in the sense of tests/ASSERTION_HEALTH.md sec 4a --
# the suite demonstrates its metric against a value it did not have to simulate -- rather than bounds
# on a simulated quantity whose true value nobody knows.
#
# CONSTANT dt, because that is the order: constant-dt build, then adaptive, then a test OF adaptive
# (Andy, 2026-10-02). With the controller on, the step count differs between arms and a ratio across
# arms compares two discretisations rather than two runoff ratios. config.yaml pins mode: fixed.
#
# WHY IT EXISTS. #16 was this channel failing silently -- "runoff_ratio with FSM OFF silently
# discards that share of P-ET, unrecorded" -- and nothing asserted that the split is exact or that
# r = 0 routes nothing. The neighbouring suites have other subjects: runoff_collector tests the
# COLLECTOR selector, serial_recharge the SERIAL recharge path, direct_to_runoff the FSM-off routing.
#
# ★ STATUS 2026-10-02: ZERO PASSES. BOTH SPLIT CHECKS FAIL, AND THE EXPECTATION IS THE SUSPECT.
#
# Measured, taper ON, constant dt: recharge_direct = -6.433785512e+10 at r = 0.3 against the
# arithmetic (1 - r) x recharge_direct(r=0) = -4.315766278e+10, i.e. 4.91e-01 relative. The total is
# NEGATIVE, which already says the quantity is not the forcing integral the arithmetic assumes.
#
# TWO EXPLANATIONS TRIED AND BOTH WRONG, recorded so the next person does not repeat them:
#   taper OFF  recharge above standing water is P - open_water_evaporation, state-dependent and
#              signed, and the split only applies where rech > 0 -- so a mixed-sign domain cannot
#              scale by (1 - r). Measured 4.91e-01. Switching the taper ON did not change it.
#   taper ON   rech = precip, which I expected to be positive everywhere and state-independent. It
#              still came back negative at -6.165e+10 for r = 0, so that expectation is also wrong
#              and I do not yet know what recharge_direct is accumulating on this fixture.
#
# SO THE FAILING ASSERTION IS A CLAIM ABOUT MY EXPECTATION, NOT YET ABOUT THE MODEL. It is committed
# red deliberately: the split may well be exact and the control wrong, and finding out means reading
# what total_recharge_direct accumulates under a taper-ON evaporating lake rather than adjusting the
# fixture a third time until a number agrees. ZERO -- r = 0 routes exactly 0.000000e+00 -- is the one
# result here that is trustworthy, because its expected value needs no derivation.
#
# TWO ASSERTIONS, and this is the whole list:
#   ZERO    at r = 0, runoff_to_surface is EXACTLY zero. Not small -- zero. The degenerate case is a
#           path that routes something when asked for nothing, which no tolerance should excuse.
#   SPLIT   at r > 0, recharge_direct = (1 - r) x recharge_direct(r = 0), and
#           recharge_direct + runoff_to_surface = recharge_direct(r = 0). The first says the aquifer
#           got its share; the second says the split neither created nor destroyed input.
#
# Usage:  tests/runoff_split/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }

FSMDIR=$(readlink -f ../fsm_consistency)
[[ -f "$FSMDIR/inputs/fsm_test_t0_topography.tif" ]] || ( cd "$FSMDIR" && python3 make_inputs.py >/dev/null )
INP="$FSMDIR/inputs"
make_work rs
export OMP_NUM_THREADS=1

# SPREAD: 0   constant dt, serial, OMP_NUM_THREADS=1; the compared quantities are run-log totals of
#             the same binary on the same fixture. Exactly reproducible.
# DERIVED 2026-10-02: both bounds are on a RELATIVE error against a value computed by arithmetic, not
#   simulated, so the only thing they must absorb is floating-point accumulation over the run. The
#   measured values are recorded beside the checks when the suite runs. 1e-12 is ~4 orders above
#   double round-off accumulated over this many cells and steps, and ~10 orders below a real routing
#   error -- misrouting one cell's share would show at O(1e-2) relative.
SPLIT_TOL="${SPLIT_TOL:-1e-12}"

emit() { sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@RR@|$2|g" \
             config.yaml > "$WORK/$1.yaml"; }
run() { emit "$1" "$2"
        "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
          || { echo "RUN FAILED: $1 (runoff_ratio=$2)"; tail -3 "$WORK/$1.log"; exit 2; }; }

echo "=== runoff_ratio split: is the routed share exact? ==="
run r0 0
run r3 0.3
run r6 0.6

WORK="$WORK" SPLIT_TOL="$SPLIT_TOL" python3 - <<'PY'
import os, sys
W, tol = os.environ["WORK"], float(os.environ["SPLIT_TOL"])
def totals(stem):
    hdr, last = None, None
    for L in open(os.path.join(W, stem + ".txt")):
        f = L.split()
        if f and f[0] == "Cycles_done": hdr = f; continue
        if hdr and len(f) == len(hdr) and f[0].replace(".", "").isdigit(): last = f
    if last is None: sys.exit("no run-log rows for arm %s" % stem)
    return {k: float(last[hdr.index(k)]) for k in ("recharge_direct", "runoff_to_surface")}
r0, r3, r6 = totals("r0"), totals("r3"), totals("r6")
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

# ZERO is exact, not toleranced: asking for no routing and getting some is a wrong path, not noise.
check("ZERO (r = 0 routes exactly nothing)",
      r0["runoff_to_surface"] == 0.0,
      f"runoff_to_surface at r=0 = {r0['runoff_to_surface']:.6e} -- must be exactly 0, and a nonzero "
      f"value means the split fired when it was not asked to")
# THE CONTROL: (1 - r) is arithmetic. No simulation produced it.
for stem, d, r in (("r3", r3, 0.3), ("r6", r6, 0.6)):
    want = (1.0 - r) * r0["recharge_direct"]
    rel = abs(d["recharge_direct"] - want) / abs(want)
    check(f"SPLIT (r = {r}: the aquifer keeps 1 - r of the recharge)", rel < tol,
          f"recharge_direct = {d['recharge_direct']:.9e} against the arithmetic "
          f"{want:.9e} (rel {rel:.2e}, tol {tol:.0e})")
    tot = d["recharge_direct"] + d["runoff_to_surface"]
    rel2 = abs(tot - r0["recharge_direct"]) / abs(r0["recharge_direct"])
    check(f"SPLIT (r = {r}: the split neither creates nor destroys input)", rel2 < tol,
          f"recharge_direct + runoff_to_surface = {tot:.9e} against r=0's "
          f"{r0['recharge_direct']:.9e} (rel {rel2:.2e}, tol {tol:.0e})")
print("PASS: the routed share is exact" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "RUNOFF SPLIT TESTS PASSED"
exit $rc

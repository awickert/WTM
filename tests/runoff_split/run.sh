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
# ★ REWRITTEN 2026-10-03 (#136 step 5). THE OLD `SPLIT` CHECK WAS IN THE WRONG PLACE, and no
# tolerance could have saved it. It asserted recharge_direct(r) == (1-r) x recharge_direct(r=0) --
# a relation between TWO DIFFERENT RUNS, about a quantity r does not scale. Andy, 2026-10-03:
# "It scales the initial recharge input (your forcing), but not everything."
#   WHAT r SCALES: the forcing at the moment of the split, per cell, per step --
#                  infiltration_excess = r x (precip - ET) x dt.
#   WHAT I MEASURED: recharge_direct, a whole-run accumulated total sitting DOWNSTREAM of
#                  add_recharge's per-cell clip (which reads starting_wtd) and of the build's
#                  surface-water branch (which reads wtd > 0 and swaps ET for open-water
#                  evaporation). Both move when r moves, because r changes how much water reaches
#                  the lakes. So the two arms are different simulations, not one scaled by (1-r).
# Measured 4.91e-01 and 1.74e+00 relative; two fixture guesses failed before the diagnosis. The
# general rule this cost is now in ~/.claude/CLAUDE.md: assert where the mechanism ACTS, and if
# that quantity is not observable, MAKE IT OBSERVABLE rather than substituting a downstream proxy.
#
# THE REPLACEMENT IS AN IDENTITY INSIDE ONE RUN, so there is no expectation to derive and no
# cross-arm assumption to be wrong about. The model now books both sides of the channel:
#   col 20  runoff_to_surface            the DEPOSIT: volume handed to FillSpillMerge
#   col 27  infiltration_excess_debited  the DEBIT:   volume taken OUT of the recharge grid for it
# The debit-once-per-parcel invariant (src/WTM.cpp, couple_surface_and_recharge) says these are
# equal. MEASURED EXACTLY EQUAL at r = 0, 0.3 and 0.6: relative gap 0.000e+00 at all three.
# col 27 was ADDED for this test, because a debit inferred from the deposit could not disagree with
# it and so could not test anything.
#
# OBSERVED BUT NOT ASSERTED: the debit is exactly linear in r here (4.084446616530e+09 at r = 0.3,
# 8.168893233050e+09 at r = 0.6, a ratio of 2.000 to the log's 12 digits). That IS the scalar
# relation the old check was groping for, now on the right quantity -- but it is exact only because
# this fixture runs the evaporation taper ON, where rech = precip and the build is
# state-independent. With the taper OFF the arms diverge and linearity would fail for a reason that
# has nothing to do with the split. Left as an observation, deliberately.
#
# TWO ASSERTIONS, and this is the whole list:
#   ZERO      at r = 0, runoff_to_surface is EXACTLY zero. Not small -- zero. The degenerate case is
#             a path that routes something when asked for nothing, which no tolerance should excuse.
#   ONE_DEBIT at every r, the volume DEPOSITED into arp.runoff equals the volume DEBITED from the
#             recharge grid: col 20 == col 27. Water handed to FillSpillMerge was taken out of the
#             grid exactly once -- no deposit without a debit (water created), no debit without a
#             deposit (water destroyed). At r = 0 it is 0 == 0 and therefore degenerate; the r = 0.3
#             and r = 0.6 arms are what carry it.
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

# SPREAD: 0   constant dt, serial, OMP_NUM_THREADS=1; the compared quantities are two run-log
#             totals from the SAME run of the same binary. Exactly reproducible.
# DERIVED 2026-10-03 for the IDENTITY, and the scale is the RUN LOG'S PRINT PRECISION, not physics:
#   the two sides are mathematically the same sum, so the only thing between them is the text
#   round-trip. The log carries 12 significant digits, so the finest relative difference it can
#   express is ~1e-12, and the measured gap is 0.000e+00 at r = 0, 0.3 and 0.6 -- the bound sits at
#   the print floor with the measurement exactly at zero. A real mismatch is not small: misrouting
#   or double-debiting one cell's share shows at O(1e-2) relative, ten orders above this.
#   ONE-SIDED, and it must never be loosened -- there is nothing between 0 and a routing error.
IDENTITY_TOL="${IDENTITY_TOL:-1e-12}"

emit() { sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@RR@|$2|g" \
             config.yaml > "$WORK/$1.yaml"; }
run() { emit "$1" "$2"
        "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
          || { echo "RUN FAILED: $1 (runoff_ratio=$2)"; tail -3 "$WORK/$1.log"; exit 2; }; }

echo "=== runoff_ratio split: is the routed share exact? ==="
run r0 0
run r3 0.3
run r6 0.6

WORK="$WORK" IDENTITY_TOL="$IDENTITY_TOL" python3 - <<'PY'
import os, sys
W, tol = os.environ["WORK"], float(os.environ["IDENTITY_TOL"])
# BY NAME, not by index (#70): three scripts parse this log positionally and column 27 was APPENDED,
# so reading by name is what keeps that safe.
def totals(stem):
    hdr, last = None, None
    for L in open(os.path.join(W, stem + ".txt")):
        f = L.split()
        if f and f[0] == "Cycles_done": hdr = f; continue
        if hdr and len(f) == len(hdr) and f[0].replace(".", "").isdigit(): last = f
    if last is None: sys.exit("no run-log rows for arm %s" % stem)
    for k in ("runoff_to_surface", "infiltration_excess_debited"):
        if k not in hdr: sys.exit("run log has no column %r -- the model did not write it" % k)
    return {k: float(last[hdr.index(k)]) for k in ("runoff_to_surface", "infiltration_excess_debited")}
arms = [("r = 0", "r0", 0.0), ("r = 0.3", "r3", 0.3), ("r = 0.6", "r6", 0.6)]
vals = {stem: totals(stem) for _, stem, _ in arms}
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

# ZERO is exact, not toleranced: asking for no routing and getting some is a wrong path, not noise.
check("ZERO (r = 0 routes exactly nothing)",
      vals["r0"]["runoff_to_surface"] == 0.0,
      f"runoff_to_surface at r=0 = {vals['r0']['runoff_to_surface']:.6e} -- must be exactly 0, and a "
      f"nonzero value means the split fired when it was not asked to")

# THE IDENTITY: deposit == debit, inside ONE run. No derived expectation, no cross-arm assumption.
for label, stem, r in arms:
    dep, deb = vals[stem]["runoff_to_surface"], vals[stem]["infiltration_excess_debited"]
    rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb), 1e-300)
    degenerate = (dep == 0.0 and deb == 0.0)
    check(f"ONE_DEBIT ({label}: deposited == debited)", rel < tol,
          f"deposited {dep:.12e} vs debited {deb:.12e} (rel {rel:.3e}, tol {tol:.0e})"
          + ("  [DEGENERATE: both zero, carried by the r > 0 arms]" if degenerate else ""))

# NON-DEGENERATE: at least one arm must move real water, or the identity above is 0 == 0 three times
# over and asserts nothing. This is the guard the old SPLIT check never had.
moved = max(abs(vals[s]["infiltration_excess_debited"]) for _, s, _ in arms)
check("NON-DEGENERATE (some arm actually debited water)", moved > 0.0,
      f"largest debit across arms = {moved:.6e} -- if this were 0 the identity would be 0 == 0 and "
      f"would pass on a channel that never ran")
print("PASS: every parcel handed to FSM was debited exactly once" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "RUNOFF SPLIT TESTS PASSED"
exit $rc

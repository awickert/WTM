#!/usr/bin/env bash
# ASSUMES: fixed-dt, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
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
# THE ASSERTIONS:
#   ZERO      at r = 0, runoff_to_surface is EXACTLY zero. Not small -- zero. The degenerate case is
#             a path that routes something when asked for nothing, which no tolerance should excuse.
#   ONE_DEBIT at every r, the volume DEPOSITED into arp.runoff equals the volume DEBITED from the
#             recharge grid: col 20 == col 27. Water handed to FillSpillMerge was taken out of the
#             grid exactly once -- no deposit without a debit (water created), no debit without a
#             deposit (water destroyed). At r = 0 it is 0 == 0 and therefore degenerate; the r = 0.3
#             and r = 0.6 arms are what carry it.
#   ROUTING OFF (2026-12-24) the same identity at EVERY report with routing: off, twelve steps to a report, where the
#             share leaves the model instead of reaching FillSpillMerge. The hand-over was made once a report from the
#             last step's share; it is made every step now. This arm runs evaporation.method: netted, so that
#             the share depends on the water table. Guard: the share taken out differs between reports, or the last
#             step would stand for all of them and this could not see the defect.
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
# SPREAD: 0   same run, same binary, serial, fixed dt. Exactly reproducible.
# DERIVED 2026-10-03 for the EXTERNAL-INPUT checks, and the scale is FLOAT32 FORCING, not the print:
#   the forcing fields are float32 and the (1 - r) product is formed in float before accumulation, so
#   the law holds to single-precision relative error, ~1e-7, not to the log's 1e-12. MEASURED
#   increments: 2.895535307e+08 (r=0), 2.026874680e+08 (r=0.3), 1.158214054e+08 (r=0.6); worst
#   deviation from (1-r) x the r=0 value is ~2e-08, so 1e-06 leaves ~50x. A real mis-split shows at
#   O(1e-1). ONE-SIDED.
FORCING_TOL="${FORCING_TOL:-1e-06}"
# DERIVED 2026-10-03: the per-cycle increment of col 19 under a STEADY forcing must be the SAME every
#   cycle -- it is one cycle's external input and nothing else. Measured relative spread across all 36
#   cycles: 1.036e-10 (r=0), 4.934e-11 (r=0.3), 8.634e-11 (r=0.6), i.e. accumulation round-off over 36
#   additions. 1e-08 leaves ~100x. THIS IS THE CHECK THAT BITES THE #136-step-6 DEFECT: before the
#   booking moved above the handoff consume, cycle 0 alone carried -7.178879e+10 (FSM's initial ocean
#   spill) and the first increment differed from the rest by eleven orders. ONE-SIDED.
STEADY_TOL="${STEADY_TOL:-1e-08}"

emit() { sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@RR@|$2|g" -e "$(ratio_of_sed "$2" precipitation)" \
             config.yaml > "$WORK/$1.yaml"; }
run() { emit "$1" "$2"
        "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
          || { echo "RUN FAILED: $1 (runoff_ratio=$2)"; tail -3 "$WORK/$1.log"; exit 2; }; }

echo "=== runoff_ratio split: is the routed share exact? ==="
run r0 0
run r3 0.3
run r6 0.6
# ROUTING OFF: one coupling pass (the most routing: off allows), a report a year (12 steps), and method: netted.
emit off3 0.3
sed -i -e 's|^  routing: continuous.*|  routing: off   # this arm'"'"'s subject|' -e 's|^    iterations: 2.*|    iterations: 1   # the most routing: off allows|' \
       -e 's|^  report_interval: "2"|  report_interval: "12"|' \
       -e 's|^  runoff_ratio_of: precipitation.*|  runoff_ratio_of: surplus   # the tapers off: v2.0.1'"'"'s r of max(0, P - ET), which this arm has always measured|' "$WORK/off3.yaml"
# The evaporation section becomes method: netted, which takes no extinction or surface_transition section, so the
# section is rewritten whole rather than line by line: extinction_depth as it was, and the method.
python3 - "$WORK/off3.yaml" <<'OFFPY'
import re, sys
p = sys.argv[1]; s = open(p).read()
m = re.search(r"^evaporation:\n((?:[ #].*\n|\n)*)", s, re.M)
depth = re.search(r"^  extinction_depth: .*$", m.group(1), re.M).group(0)
s = s[:m.start()] + "evaporation:\n  method: netted   # so that the share depends on the water table\n" + depth + "\n" + s[m.end():]
open(p, "w").write(s)
OFFPY
[ "$(grep -cE '^  routing: off |^    iterations: 1 |^  report_interval: "12"|^  method: netted |^  runoff_ratio_of: surplus ' "$WORK/off3.yaml")" = 5 ] \
  || { echo "ERROR: the routing-off arm's config was not made as meant"; exit 2; }
"$WTM" "$WORK/off3.yaml" > "$WORK/off3.log" 2>&1 || { echo "RUN FAILED: off3 (routing: off)"; tail -3 "$WORK/off3.log"; exit 2; }

WORK="$WORK" IDENTITY_TOL="$IDENTITY_TOL" FORCING_TOL="$FORCING_TOL" STEADY_TOL="$STEADY_TOL" python3 - <<'PY'
import os, sys
W, tol = os.environ["WORK"], float(os.environ["IDENTITY_TOL"])
# BY NAME, not by index (#70): three scripts parse this log positionally and column 27 was APPENDED,
# so reading by name is what keeps that safe.
COLS = ("runoff_to_surface", "infiltration_excess_debited", "recharge_direct")
def series(stem):
    hdr, rows = None, []
    for L in open(os.path.join(W, stem + ".txt")):
        f = L.split()
        if f and f[0] == "Cycles_done": hdr = f; continue
        if hdr and len(f) == len(hdr) and f[0].replace(".", "").isdigit(): rows.append(f)
    if not rows: sys.exit("no run-log rows for arm %s" % stem)
    for k in COLS:
        if k not in hdr: sys.exit("run log has no column %r -- the model did not write it" % k)
    return {k: [float(r[hdr.index(k)]) for r in rows] for k in COLS}
def totals(stem):
    sr = series(stem)
    return {k: v[-1] for k, v in sr.items()}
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

# ROUTING OFF: the identity at every report, of each report's own water.
def per_report(v): return [v[0]] + [b - a for a, b in zip(v, v[1:])]
off = series("off3")
dep, deb = per_report(off["runoff_to_surface"]), per_report(off["infiltration_excess_debited"])
worst = max(abs(a - b) for a, b in zip(off["runoff_to_surface"], off["infiltration_excess_debited"])) / abs(off["infiltration_excess_debited"][-1] or 1e-300)
vary = (max(deb) - min(deb)) / max(map(abs, deb)) if any(deb) else 0.0
check("ROUTING OFF (r = 0.3: what leaves is what was taken out of the recharge, at every report)",
      worst < tol and vary > 1e-3,
      f"{len(deb)} reports; largest difference {worst:.3e} of the run's (tol {tol:.0e}); taken out per report "
      f"{min(deb):.6e}..{max(deb):.6e} m3, a spread of {vary:.3e} (guard: above 1e-3)")

# NON-DEGENERATE: at least one arm must move real water, or the identity above is 0 == 0 three times
# over and asserts nothing. This is the guard the old SPLIT check never had.
moved = max(abs(vals[s]["infiltration_excess_debited"]) for _, s, _ in arms)
check("NON-DEGENERATE (some arm actually debited water)", moved > 0.0,
      f"largest debit across arms = {moved:.6e} -- if this were 0 the identity would be 0 == 0 and "
      f"would pass on a channel that never ran")

# ---------------------------------------------------------------------------------------------
# EXTERNAL INPUT (#136 step 6). Column 19 is documented as the (1 - r) share of the forcing that
# goes into the aquifer. Two things follow, and NEITHER needs a simulated reference: under a steady
# forcing its per-cycle increment is the same every cycle, and across arms that increment scales as
# (1 - r). Both are properties of the FORCING, which is what r acts on -- unlike the whole-run total
# this suite used to compare, which sits downstream of add_recharge's clip and of the build's
# state-dependent surface-water branch. Those checks DO assume the forcing is state-independent,
# which is true here because config.yaml pins the evaporation taper ON (rech = precip).
ftol, stol = float(os.environ["FORCING_TOL"]), float(os.environ["STEADY_TOL"])
inc = {}
for label, stem, r in arms:
    v = series(stem)["recharge_direct"]
    d = [v[0]] + [v[i] - v[i - 1] for i in range(1, len(v))]
    inc[stem] = d[0]
    lo, hi = min(d), max(d)
    spread = 0.0 if hi == lo else (hi - lo) / max(abs(hi), abs(lo), 1e-300)
    check(f"STEADY ({label}: col 19 gains the same amount every cycle)",
          spread < stol and lo > 0.0,
          f"{len(d)} cycles, increment {lo:.9e}..{hi:.9e} (rel spread {spread:.3e}, tol {stol:.0e}), "
          f"all positive={lo > 0.0} -- a one-off jump here is FSM's initial spill being booked as "
          f"external input, which is what #136 step 6 removed")
for label, stem, r in arms:
    if stem == "r0": continue
    want = (1.0 - r) * inc["r0"]
    rel = abs(inc[stem] - want) / abs(want)
    check(f"FORCING_SHARE ({label}: the aquifer keeps 1 - r of the forcing)", rel < ftol,
          f"per-cycle external input {inc[stem]:.9e} against (1 - {r}) x {inc['r0']:.9e} = {want:.9e} "
          f"(rel {rel:.3e}, tol {ftol:.0e})")

print("PASS: every parcel handed to FSM was debited exactly once" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "RUNOFF SPLIT TESTS PASSED"
exit $rc

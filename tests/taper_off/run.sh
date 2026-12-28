#!/usr/bin/env bash
# ASSUMES: fixed-dt, phreatic-et, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# TAPER OFF: the evaporation rule and the DISPOSAL of above-surface water are SEPARATE decisions.
#
# `evaporation.method: netted` (until 2026-12-27 `evaporation.tapers.surface_transition: false` with
# et_iterated off) is the classic WTM / Fan Reinfelder et al. (2013) groundwater-alone mode: below ground the recharge is max(0, P - ET), above ground it is
# P - open_water_evaporation. Until #130 that branch ALSO deleted every cell's standing water once
# per cycle -- so choosing an EVAPORATION rule silently chose a DISPOSAL too, and stacked it on top
# of whatever surface_water.collection.method the config asked for.
#
# THE DISPOSAL IS NOW ITS OWN SWITCH: `surface_water.remove_after_step`. It was briefly a member of
# the collector enum (`collection.method: discard`) and this suite was written against that spelling;
# the enum member is retired, so the suite is rewritten here. The collector now decides how
# above-surface water is handled DURING the solve, and remove_after_step decides whether any of it
# survives the step. Those are the two switches that give the three surface-water modes.
#
# BEFORE THIS SUITE, NOTHING RAN THE TAPER OFF. Three files in the tree set surface_transition:
# false (now method: netted) and not one was a test config. An entire regime had zero coverage, which is how the
# conflation survived and how the two recharge paths came to disagree about it unnoticed.
#
# FOUR ASSERTIONS, and this is the whole list:
#   SEPARATED       remove_after_step true vs false must DIFFER. If they agree, the disposal is still
#                   being forced by the taper and the separation did nothing.
#   REMOVES         with remove_after_step: true, above-surface water is gone at the end of the step.
#   KEEPS           with remove_after_step: false, above-surface water SURVIVES. This is the arm that
#                   was impossible before #130: the taper's wipe deleted what the collector collected.
#   SERIAL PATH     the SERIAL recharge path must remove too. It never did: its own comment claimed
#                   it wiped and named distributed_recharge() as its twin, and it was not one, so the
#                   disposal meant different things depending on infiltration_during_flow.
#
# ...plus a REFUSAL: a file that states the OLD taper-off, `evaporation.tapers.surface_transition: false`,
# must exit nonzero, and the message must name surface_water.remove_after_step and evaporation.method: netted.
# Until 2026-12-27 such a file without an explicit remove_after_step was refused for that alone, because the
# historical disposal is no longer implied and must not be silently re-chosen (#109, #130). The key is now
# refused by name whatever goes with it, and the #130 rule travels in that message: `method` was never written
# to mean the deletion, so method: netted without the key keeps standing water, like every other method.
#
# Usage:  tests/taper_off/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }

# Reuse the fsm_consistency fixture (a plateau with an off-centre depression), as active_set and
# golden do -- it ponds, which is the only way any of this is observable.
FSMDIR=$(readlink -f ../fsm_consistency)
[[ -f "$FSMDIR/inputs/fsm_test_t0_topography.tif" ]] || ( cd "$FSMDIR" && python3 make_inputs.py >/dev/null )
INP="$FSMDIR/inputs"
make_work to
export OMP_NUM_THREADS=1

# BITE GUARDS. RE-DERIVED on 2026-10-02 against the remove_after_step mechanism. The previous values
# (SEP_MIN 0.5, DISC_MAX 1.0, KEEP_MIN 1.0, SERIAL_MAX 0.5) were measured against
# `collection.method: discard`, which no longer exists; carrying them over would have been a bound
# with no provenance, so they were re-measured rather than reused. Each records the value measured on
# this fixture and the degenerate value it must separate from. Raise one only with a new measurement.
#
# SPREAD: 0  -- these arms are deterministic at OMP_NUM_THREADS=1 and serial; the suite compares runs
#               of the same binary on the same fixture, so headroom reads as pure sensitivity.
#
# DERIVED 2026-10-02, SEPARATING: measured max|V(remove) - V(keep)| = 9.9963 m of water volume. The
#   degenerate case -- the taper still forcing the disposal regardless of the switch -- is exactly 0,
#   so the 0.5 floor sits 20x below the measured 9.9963 and above 0 by construction.
SEP_MIN="${SEP_MIN:-0.5}"
# DERIVED 2026-10-02, SEPARATING: measured max wtd with remove_after_step: true = 0.0000 m against
#   10.0000 m with it false. The bar sits between the two measured values.
REM_MAX="${REM_MAX:-1.0}"
# DERIVED 2026-10-02: same bar approached from the other side -- measured max wtd with
#   remove_after_step: false = 10.0000 m. The broken value is MEASURED history: before #130 the
#   taper's wipe held this down to 0.0928 m.
KEEP_MIN="${KEEP_MIN:-1.0}"
# DERIVED 2026-10-02: on the SERIAL recharge path the disposal measured 0.0000 m of standing water.
#   The broken value is measured history: 2.1191 m before the serial path was made to remove at all.
SERIAL_MAX="${SERIAL_MAX:-0.5}"

emit() { # stem  method  remove  routing  iterations  infiltration
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@METHOD@|$2|g" -e "s|@REMOVE@|$3|g" -e "s|@ROUTING@|$4|g" \
      -e "s|@ITER@|$5|g" -e "s|@INFILT@|$6|g" \
      config.yaml > "$WORK/$1.yaml"
}
run() { # stem  method  remove  routing  iterations  infiltration
  emit "$@"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
    || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.log"; exit 2; }
}

echo "=== taper off: the taper sets the evaporation rate, remove_after_step sets the fate ==="
# iterations: 2 on the continuous arms, not 1: a pass ends with the recharge-grid update, so one pass
# computes FillSpillMerge's redistribution and discards it, and the model refuses it by name.
run rem  active_set true  continuous 2 false    # disposal ON,  distributed recharge path
run keep active_set false continuous 2 false    # disposal OFF, the combination the wipe used to defeat
run ser  active_set true  impulse    1 true     # SERIAL recharge path (infiltration selects it)

PHI="$INP/fsm_test_porosity.tif" WORK="$WORK" SEP_MIN="$SEP_MIN" REM_MAX="$REM_MAX" \
KEEP_MIN="$KEEP_MIN" SERIAL_MAX="$SERIAL_MAX" \
python3 - <<'PY'
import os, glob, re, sys
import numpy as np, rasterio
sys.path.insert(0, os.path.abspath(".."))   # run.sh cd's to tests/taper_off, so .. is tests/
import wtm_volume as VOL   # ONE verified V(wtd); see tests/verify_wtm_volume.sh
W = os.environ["WORK"]
def final(stem):
    fs = sorted(glob.glob(os.path.join(W, stem + "_0*.tif")),
                key=lambda f: int(re.search(r'_(\d{9})_', f).group(1)))
    if not fs: sys.exit("no output for arm %s" % stem)
    return rasterio.open(fs[-1]).read(1).astype(float)
r, k, s = final("rem"), final("keep"), final("ser")
# WATER VOLUME, not head (tests/lint_norms.sh). A head difference at the surface, where storativity
# is ~1, is not commensurate with one at depth, where it is the porosity -- the same #61/#62
# discipline that made `volume` the per-solve convergence metric. The max-wtd checks below are NOT
# converted and must not be: above the surface the quantity of interest IS the standing depth.
phi = VOL.read_band(os.environ["PHI"])
sep = float(VOL.volume_diff(r, k, phi).max())
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond
check("SEPARATED (remove_after_step, not the taper, decides disposal)",
      sep > float(os.environ["SEP_MIN"]),
      f"max|V(remove) - V(keep)| = {sep:.4f} m of water volume (min SEP_MIN={os.environ['SEP_MIN']}) -- 0 would mean the taper still forces the wipe")
check("REMOVES (above-surface water is gone)",
      r.max() < float(os.environ["REM_MAX"]),
      f"max wtd with remove_after_step: true = {r.max():.4f} m (max REM_MAX={os.environ['REM_MAX']})")
check("KEEPS (the collector's water survives -- impossible before #130)",
      k.max() > float(os.environ["KEEP_MIN"]),
      f"max wtd with remove_after_step: false = {k.max():.4f} m (min KEEP_MIN={os.environ['KEEP_MIN']}) -- the wipe used to leave 0.0928")
check("SERIAL PATH removes too (it never did)",
      s.max() < float(os.environ["SERIAL_MAX"]),
      f"max wtd on the serial recharge path = {s.max():.4f} m (max SERIAL_MAX={os.environ['SERIAL_MAX']}) -- measured 2.1191 before the fix")
print("PASS: the taper sets the rate, remove_after_step sets the fate" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "  -- refusal --"
# The OLD taper-off with NO remove_after_step, as a pre-#130 config wrote it, must be refused by name, and the
# message must carry the #130 rule: silently picking either disposal would change every such config.
emit refuse active_set true continuous 2 false
sed -i -e '/^  remove_after_step:/d' \
       -e 's|^  method: netted.*|  et_iterated: false\n  tapers:\n    surface_transition: false|' "$WORK/refuse.yaml"
if "$WTM" "$WORK/refuse.yaml" > "$WORK/refuse.log" 2>&1; then
  echo "  FAIL REFUSES (the old taper-off key, without remove_after_step): exited 0"
  rc=1
elif grep -q "surface_water.remove_after_step" "$WORK/refuse.log" && grep -q "method: netted" "$WORK/refuse.log"; then
  echo "  OK   REFUSES (the old taper-off key, without remove_after_step): exits nonzero naming remove_after_step and method: netted"
else
  echo "  FAIL REFUSES: exited nonzero but did not name surface_water.remove_after_step and method: netted"
  rc=1
fi
[ $rc -eq 0 ] && echo "TAPER OFF TESTS PASSED"
exit $rc

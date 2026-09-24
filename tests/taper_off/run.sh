#!/usr/bin/env bash
# TAPER OFF: the evaporation rule and the DISPOSAL of above-surface water are SEPARATE decisions.
#
# `evaporation.tapers.surface_transition: false` is the classic WTM / Fan Reinfelder et al. (2013)
# groundwater-alone mode: below ground the recharge is max(0, P - ET), above ground it is
# P - open_water_evaporation. Until #130 that branch ALSO deleted every cell's standing water once
# per cycle -- so choosing an EVAPORATION rule silently chose a DISPOSAL too, and stacked it on top
# of whatever surface_water.collection.method the config asked for. The disposal is now its own enum
# member, `collection.method: discard`.
#
# BEFORE THIS SUITE, NOTHING RAN THE TAPER OFF. Three files in the tree set surface_transition:
# false and not one was a test config. An entire regime had zero coverage, which is how the
# conflation survived and how the two recharge paths came to disagree about it unnoticed.
#
# FOUR ASSERTIONS, and this is the whole list:
#   SEPARATED       discard and active_set must DIFFER. If they agree, the disposal is still being
#                   forced regardless of the collector and the separation did nothing.
#   DISCARDS        under `discard`, above-surface water is removed -- the residue left in the final
#                   snapshot is the last cycle's FSM output, not yet wiped, and stays small.
#   KEEPS           under `active_set`, above-surface water SURVIVES. This is the arm that was
#                   impossible before #130: the wipe deleted what the active set had collected.
#   SERIAL PATH     the SERIAL recharge path must discard too. It never did: its own comment claimed
#                   it wiped and named distributed_recharge() as its twin, and it was not one, so
#                   `discard` meant different things depending on infiltration_during_flow.
#
# ...plus a REFUSAL: taper-off with no explicit collection.method must exit 1 naming the key,
# because the historical behaviour is no longer implied and must not be silently re-chosen (#109).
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

# BITE GUARDS. Each is DERIVED from a measurement taken on this fixture on 2026-09-24, and each
# records the BROKEN value it must separate from -- history, not a guess. Raise one only with a new
# measurement, never to make a run pass.
# DERIVED: measured max|V(discard) - V(active_set)| = 9.9070 m OF WATER VOLUME. Floor at 0.5 sits
#   19.8x below it. The degenerate case -- the wipe still firing regardless of collector -- is
#   exactly 0. The head norm measured 9.9072 on the same pair, which is NOT a coincidence and not a
#   reason to treat the two as interchangeable: the difference here lives almost entirely ABOVE the
#   surface, where storativity is ~1 and depth and volume coincide. Deeper in the column they would
#   diverge by the porosity, which is why tests/lint_norms.sh requires the volume form (#61/#62).
SEP_MIN="${SEP_MIN:-0.5}"
# DERIVED: measured max wtd under `discard` = 0.0928 m (one cycle of un-wiped FSM output). Bar at
#   1.0 sits 10.8x above it, and 10.8x BELOW the 10.0 m that active_set keeps -- so it separates the
#   two regimes without straddling either.
DISC_MAX="${DISC_MAX:-1.0}"
# DERIVED: measured max wtd under `active_set` = 10.0000 m. Same 1.0 bar, approached from the other
#   side. The broken value is MEASURED history: before #130 the wipe left this at 0.0928 m.
KEEP_MIN="${KEEP_MIN:-1.0}"
# DERIVED, and the sharpest of the four: on the SERIAL recharge path `discard` measured 2.1191 m of
#   standing water BEFORE the fix and 0.0000 m after. Bar at 0.5 sits 4.2x below the broken value
#   and above the fixed one by construction.
SERIAL_MAX="${SERIAL_MAX:-0.5}"

emit() { # stem  method  routing  iterations  infiltration
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@METHOD@|$2|g" -e "s|@ROUTING@|$3|g" -e "s|@ITER@|$4|g" -e "s|@INFILT@|$5|g" \
      config.yaml > "$WORK/$1.yaml"
}
run() { # stem  method  routing  iterations  infiltration
  emit "$1" "$2" "$3" "$4" "$5"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
    || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.log"; exit 2; }
}

echo "=== taper off: the taper sets the evaporation rate, the collector sets the disposal ==="
run disc   discard    continuous 4 false    # distributed recharge path
run as     active_set continuous 4 false    # the combination the wipe used to defeat
run ser    discard    impulse    1 true     # SERIAL recharge path (infiltration selects it)

PHI="$INP/fsm_test_porosity.tif" WORK="$WORK" SEP_MIN="$SEP_MIN" DISC_MAX="$DISC_MAX" KEEP_MIN="$KEEP_MIN" SERIAL_MAX="$SERIAL_MAX" \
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
d, a, s = final("disc"), final("as"), final("ser")
# WATER VOLUME, not head (tests/lint_norms.sh). A head difference at the surface, where storativity
# is ~1, is not commensurate with one at depth, where it is the porosity -- the same #61/#62
# discipline that made `volume` the per-solve convergence metric. The max-wtd checks below are NOT
# converted and must not be: above the surface the quantity of interest IS the standing depth.
phi = VOL.read_band(os.environ["PHI"])
sep = float(VOL.volume_diff(d, a, phi).max())
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond
check("SEPARATED (the collector, not the taper, decides disposal)",
      sep > float(os.environ["SEP_MIN"]),
      f"max|V(discard) - V(active_set)| = {sep:.4f} m of water volume (min SEP_MIN={os.environ['SEP_MIN']}) -- 0 would mean the wipe still fires regardless")
check("DISCARDS (above-surface water is removed)",
      d.max() < float(os.environ["DISC_MAX"]),
      f"max wtd under discard = {d.max():.4f} m (max DISC_MAX={os.environ['DISC_MAX']}) -- one cycle of un-wiped FSM output")
check("KEEPS (active_set's water survives -- impossible before #130)",
      a.max() > float(os.environ["KEEP_MIN"]),
      f"max wtd under active_set = {a.max():.4f} m (min KEEP_MIN={os.environ['KEEP_MIN']}) -- the wipe used to leave 0.0928")
check("SERIAL PATH discards too (it never did)",
      s.max() < float(os.environ["SERIAL_MAX"]),
      f"max wtd on the serial recharge path = {s.max():.4f} m (max SERIAL_MAX={os.environ['SERIAL_MAX']}) -- measured 2.1191 before the fix")
print("PASS: the taper sets the rate, the collector sets the fate" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
echo "  -- refusal --"
# Taper-off with NO collection.method must be refused by name: the historical disposal is no longer
# implied, and defaulting to active_set would silently change every pre-#130 taper-off config.
emit refuse discard continuous 4 false
sed -i '/^    method: discard/d' "$WORK/refuse.yaml"
if "$WTM" "$WORK/refuse.yaml" > "$WORK/refuse.log" 2>&1; then
  echo "  FAIL REFUSES (taper off without an explicit collection.method): exited 0"
  rc=1
elif grep -q "surface_water.collection.method" "$WORK/refuse.log"; then
  echo "  OK   REFUSES (taper off without an explicit collection.method): exits 1 naming the key"
else
  echo "  FAIL REFUSES: exited nonzero but did not name surface_water.collection.method"
  rc=1
fi
[ $rc -eq 0 ] && echo "TAPER OFF TESTS PASSED"
exit $rc

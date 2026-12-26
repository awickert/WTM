#!/usr/bin/env bash
# ASSUMES: fixed-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# surface_water.coupling.tolerance: does the key decide when the coupling passes of a step stop?
#
# The passes of a step stop when the water exchanged between the surface and the ground (the
# routing's placement, the skim, and evaporation) changes from one pass to the next by less than
# the tolerance at every cell, in meters of water. surface_water.coupling.iterations is the cap.
# The key was a constant in the code until 2026-12-19.
#
# One fixture, tests/lake_fill's slug of water settling into a lake (inputs_slug), four years at 4 steps per year, cap 12,
# at three tolerances: 1 m (any second pass satisfies it), 0.01 m (the default) and 1e-06 m.
#
# Asserts:
#   BITES     : a tighter tolerance takes more passes. Read from the run log's coupling_passes_total,
#               which is what the loop the key controls counts.
#   LOOSE     : at 1 m no step takes more than its second pass and the one after it (a step is
#               accepted only after a pass with a full solve).
#   CONVERGES : the final table at the default tolerance is close to the one at 1e-06 m.
#   REFUSED   : a tolerance of 0 stops the run at the config, naming the key.
#
# Usage:  tests/coupling_tolerance/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../lake_fill/inputs_slug/lake_fill_t0_topography.tif ]] || (cd ../lake_fill && python3 make_inputs.py >/dev/null)
make_work ctol
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

mk() { # $1 stem, $2 tolerance
  sed -e "s|@INPUTS@|$(readlink -f ../lake_fill/inputs_slug)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@ROUTING@|continuous|" -e "s|@ITER@|12|" -e "s|@CTOL@|$2|" -e "s|@DT@|7884000|" -e "s|@REPORT@|4|" \
      -e "s|@TOTAL@|4yr|" -e "s|@ETI@|true|" -e "s|@T2@|false|" -e "s|@RR@|0|" -e "$(ratio_of_sed 0 surplus)" config.yaml > "$WORK/$1.yaml"
}
echo "=== surface_water.coupling.tolerance: does it decide when the passes stop? ==="
for a in loose:1 default:0.01 tight:1e-06; do
  mk "${a%%:*}" "${a##*:}"
  "$WTM" "$WORK/${a%%:*}.yaml" > "$WORK/${a%%:*}.err" 2>&1 \
    || { echo "RUN FAILED: ${a%%:*}"; tail -3 "$WORK/${a%%:*}.err"; exit 2; }
done
mk zero 0
"$WTM" "$WORK/zero.yaml" > "$WORK/zero.err" 2>&1; ZERO_RC=$?

# CONV_TOL: stored water at 0.01 m against 1e-06 m, worst cell, m of water. Measured 1.571e-11 m
#   (2026-12-19, with the skim debited per stage), with 33, 33 and 65 passes over 16 steps at the
#   three tolerances. Before the per-stage debit, at 32 steps per year: 3.421e-03 m and 31, 31 and
#   45 passes; at that step the passes now settle in two whatever the tolerance, which is why the
#   step here is a quarter year. 1e-6, the tight tolerance itself, is the bar. My choice.
export CONV_TOL="${CONV_TOL:-1e-6}" ZERO_RC
WORK="$WORK" INP="$(readlink -f ../lake_fill/inputs_slug)" TESTS="$(readlink -f ..)" "$PY" - <<'PY'
import os, sys, glob
import numpy as np
sys.path.insert(0, os.environ["TESTS"])
import wtm_log, wtm_volume as VOL
W = os.environ["WORK"]; ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and bool(cond)
P = {s: wtm_log.read_log(f"{W}/{s}.txt").last("coupling_passes_total") for s in ("loose", "default", "tight")}
S = {s: wtm_log.read_log(f"{W}/{s}.txt").last("solves_done") for s in ("loose", "default", "tight")}
check("BITES", P["tight"] > P["default"] >= P["loose"],
      f"coupling passes over {S['default']:.0f} steps at 1 m, 0.01 m, 1e-06 m: {P['loose']:.0f}, {P['default']:.0f}, {P['tight']:.0f}")
check("LOOSE", P["loose"] <= 3 * S["loose"], f"at 1 m: {P['loose']:.0f} passes in {S['loose']:.0f} steps (at most 3 each)")
def tab(s): return VOL.read_band(VOL.latest_output(f"{W}/{s}_")).astype(float)
phi = VOL.read_band(VOL.only_match(os.environ["INP"] + "/*porosity*.tif")).astype(float)
d = float(VOL.volume_diff(tab("default"), tab("tight"), phi).max()); tol = float(os.environ["CONV_TOL"])
check("CONVERGES", d < tol, f"final table, 0.01 m against 1e-06 m: worst cell {d:.3e} m of water (tol CONV_TOL={tol})")
err = open(f"{W}/zero.err", errors="replace").read()
check("REFUSED", os.environ["ZERO_RC"] != "0" and "surface_water.coupling.tolerance must be > 0" in err,
      f"tolerance 0: exit code {os.environ['ZERO_RC']}, message names the key: {'surface_water.coupling.tolerance must be > 0' in err}")
print("\nCOUPLING TOLERANCE: " + ("ALL PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PY

#!/usr/bin/env bash
# ASSUMES: run-type-equivalence, conservation, adaptive-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# TRANSIENT RUN, FIXED INPUTS: is a transient run the same model as an equilibrium run?
#
# WHY THIS SUITE EXISTS. A transient run re-interpolates its inputs between a start and an end time
# on every report. The startup code sets the elevation of every ocean cell to 0; the per-report
# update then rewrote the topography from the rasters and put the ocean cells back at their raster
# elevation. On tests/golden's transient fixture, whose 100 m plateau runs through its ocean ring,
# 17 % of the recharge went missing from the budget, and nothing compared the two run types. Record:
# benchmark/transient_ocean_elevation/README.md.
#
# The fixture is tests/golden's (inputs/, region transient_test). Three arms, 8 yr each:
#   trans_fixed   run.type transient, time_end = time_start, so no input changes in time
#   equil         run.type equilibrium from the same starting water table (given by path)
#   trans_moving  run.type transient, the pit moves from ta to tb
#   trans_sat     as trans_fixed, but run.initial_water_table: saturated
#   trans_path    as trans_fixed, but the starting table named by its path
#
# Asserts:
#   OCEAN  : the fixture's ocean cells have a nonzero raster elevation and the starting table is not
#            flat at zero. Without the first, nothing here can see the defect.
#   SAME   : trans_fixed and equil end on the same water table, cell for cell. They are given the
#            same inputs and the same starting state, so any difference is the run type's own.
#   CLOSES : the water budget closes on both transient arms, read from the run log's
#            budget_residual column over total_recharge_added.
#   START  : a transient run starts from the table run.initial_water_table names. Until
#            2026-12-21 it loaded the wtd raster whatever the key said and reported "saturated".
#            What the code touches is the table the run begins with; what is read is the first
#            table the run saves, at 0 yr, which is that table. `saturated` must give the surface
#            (0 on land), `supplied` the raster, and a path the same run as `supplied`.
#
# Usage:  tests/transient_fixed_inputs/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
INPUTS=$(readlink -f ../golden/inputs)
[[ -f "$INPUTS/transient_test_ta_topography.tif" ]] || (cd ../golden && python3 make_transient_inputs.py >/dev/null)
make_work transfixed
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/transient_fixed_inputs/config.yaml.
run_arm() { # $1 stem, $2 run type, $3 initial water table, $4 time_end
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@RUNTYPE@|$2|" -e "s|@IWT@|$3|" -e "s|@TEND@|$4|" config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1 (run.type=$2, time_end=$4)"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== transient run, fixed inputs: the same model as an equilibrium run? ==="
run_arm trans_fixed  transient   supplied  ta
run_arm equil        equilibrium "'$INPUTS/transient_test_ta_wtd.tif'" ta
run_arm trans_moving transient   supplied  tb
run_arm trans_sat    transient   saturated ta
run_arm trans_path   transient   "'$INPUTS/transient_test_ta_wtd.tif'" ta

# TOLERANCES, each with the measurement it was set against.
# SAME_TOL: max |difference| of the two final water tables, m. Measured 0.000e+00 with the ocean
# reset re-applied on every report, and 2.024e+01 without it.
export SAME_TOL=1e-9
# CLOSES_TOL: |budget_residual| / recharge. Measured 2.6e-05 (trans_fixed) and 4.8e-08
# (trans_moving) with the reset, and 1.7e-01 on both without it. trans_fixed's 2.6e-05 is the
# equilibrium arm's too (the same run): it is this fixture's own, not the run type's.
export CLOSES_TOL=1e-4
INPUTS="$INPUTS" WORK="$WORK" "$PY" - <<'PY'
import os, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
from wtm_log import RunLog
import wtm_volume as VOL
W, I = os.environ["WORK"], os.environ["INPUTS"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(path):
    with rasterio.open(path) as s:
        return s.read(1).astype(np.float64)
def final(stem):
    return tif(VOL.latest_output(f"{W}/{stem}_"))

mask = tif(f"{I}/transient_test_ta_mask.tif")
topo = tif(f"{I}/transient_test_ta_topography.tif")
wtd0 = tif(f"{I}/transient_test_ta_wtd.tif")
ocean = mask == 0
check("OCEAN (the fixture can show the defect)",
      ocean.any() and np.abs(topo[ocean]).min() > 1.0 and np.abs(wtd0[~ocean]).max() > 0,
      f"{int(ocean.sum())} ocean cells, raster elevation there {topo[ocean].min():.1f} to "
      f"{topo[ocean].max():.1f} m; starting table on land up to {wtd0[~ocean].max():.1f} m")

tol = float(os.environ["SAME_TOL"])
a, b = final("trans_fixed"), final("equil")
d = float(np.nanmax(np.abs(a - b)))
check("SAME (fixed inputs: transient and equilibrium end on the same water table)", d < tol,
      f"max |difference| = {d:.3e} m over {a.size} cells; the field spans "
      f"{np.nanmin(b):.3f} to {np.nanmax(b):.3f} m (tol SAME_TOL={tol})")

ctol = float(os.environ["CLOSES_TOL"])
def open_fraction(stem):
    log = RunLog(f"{W}/{stem}.txt")
    return log.last("budget_residual") / log.last("total_recharge_added")
f = {s: open_fraction(s) for s in ("trans_fixed", "trans_moving", "equil")}
check("CLOSES (the budget closes on both transient arms)",
      abs(f["trans_fixed"]) < ctol and abs(f["trans_moving"]) < ctol,
      ", ".join(f"{s}: budget_residual / recharge = {v:.3e}" for s, v in f.items())
      + f" (tol CLOSES_TOL={ctol}; equil is printed for comparison)")
import glob
def first(stem):
    return tif(sorted(glob.glob(f"{W}/{stem}_0*.tif"))[0])
land = ~ocean
s_sat, s_sup = first("trans_sat"), first("trans_fixed")
d_sat  = float(np.abs(s_sat[land]).max())                     # saturated: the surface
d_sup  = float(np.abs(s_sup[land] - wtd0[land]).max())        # supplied: the raster
d_path = float(np.nanmax(np.abs(final("trans_path") - final("trans_fixed"))))
d_end  = float(np.nanmax(np.abs(final("trans_sat") - final("trans_fixed"))))
check("START (a transient run starts from the table its config names)",
      d_sat == 0.0 and d_sup == 0.0 and d_path == 0.0 and d_end > 1e-3,
      f"first saved table on land: `saturated` is within {d_sat:.3e} m of the surface, `supplied` within {d_sup:.3e} m "
      f"of the raster (which reaches {np.abs(wtd0[land]).max():.1f} m from the surface); the path arm ends {d_path:.3e} m "
      f"from the supplied arm; the saturated arm ends {d_end:.3e} m from it (must differ)")
print("PASS: a transient run with fixed inputs is the equilibrium run" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "TRANSIENT FIXED INPUTS TESTS PASSED"; exit 0; }
echo "TRANSIENT FIXED INPUTS TESTS FAILED"; exit 1

#!/usr/bin/env bash
# ASSUMES: row-geometry, fixed-dt   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# Does raster row 0 get the NORTHERNMOST latitude band? (benchmark/GRID_ROW_ORIENTATION.md)
#
# WHY THIS SUITE EXISTS. GDAL reads a north-up raster top down, so array row 0 is the raster's north
# row. From 2021-02-19 (2af9ecc) to 2026-12-10, src/grid_geometry.cpp gave row j the band j cells up
# from the SOUTHERN edge, so every row carried the cell size, area and N-S face lengths of its mirror
# row. Nothing caught it: the unit tests hand-set southern_edge and never passed through a raster,
# identities (conservation, rank invariance) hold exactly on the reflected domain, golden references
# are captured from the model itself, and most fixtures sit at 0-0.17 N, where a row and its mirror
# differ in area by less than 4e-6. This is the run-level check the diagnosis named: a raster spanning
# 60 degrees of latitude, precipitation on its northernmost land row only, one step.
#
# FOR EVERY ASSERTION, the three questions (CLAUDE.md, "assert where the mechanism acts"):
#   (1) the quantity the code touches, (2) the quantity the test reads, (3) the same object?
#
# NORTH_ROW  (1) the volume the recharge build books at step 0: P * dt * cell_area[j] summed over the
#            cells with P > 0, all of them in array row 1, the raster's northernmost land row.
#            (2) run-log col 19 + col 27 at step 0 (recharge_direct + infiltration_excess_debited, which
#            together are the gross precipitation over land: tests/et_eff AREA), against P * dt times
#            the area of the band raster row 1 covers, 48-54 N, from its edge latitudes in the
#            geotransform, with the model's trapezoid. (3) The same object: the booking is the area the
#            model gave that row times a forcing the test wrote; only the band can be wrong.
# DISCRIMINATES  non-vacuity: the prediction a mirrored assignment would give (band 6-12 N) must miss
#            the true one by far more than PRINT_TOL, or NORTH_ROW could not tell the two apart.
#
# Usage:  tests/row_geometry/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/rowgeom_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work rowgeom
export OMP_NUM_THREADS=1

# SPREAD: 0   fixed dt, serial, OMP_NUM_THREADS=1, one step. Exactly reproducible.
# DERIVED 2026-12-10, from the RUN LOG'S PRINT PRECISION, as tests/et_eff's PRINT_TOL: the cumulative
#   columns carry 13 significant digits, so a correct booking reads back within ~5e-13 relative.
#   Measured on the corrected binary: see the commit that added this suite. Broken (the mirrored
#   assignment, the binary before the fix): the band 6-12 N in place of 48-54 N, rel 5.7e-01.
PRINT_TOL="${PRINT_TOL:-2e-11}"

sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|nr|g" config.yaml > "$WORK/nr.yaml"
"$WTM" "$WORK/nr.yaml" > "$WORK/nr.log" 2>&1 || { echo "RUN FAILED: nr"; tail -3 "$WORK/nr.log"; exit 2; }

echo "=== row geometry: precipitation on the northernmost land row of a 60-0 N raster ==="
WORK="$WORK" INP="$INP" PRINT_TOL="$PRINT_TOL" python3 - <<'PY'
import os, sys
import numpy as np, rasterio, yaml
sys.path.insert(0, "..")
from wtm_log import read_log
W, INP, tol = os.environ["WORK"], os.environ["INP"], float(os.environ["PRINT_TOL"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

src = rasterio.open(f"{INP}/rowgeom_t0_precipitation.tif")
P, tr = src.read(1).astype(np.float32), src.transform
ny, nx = P.shape
rows = sorted(set(np.nonzero(P)[0]))
cfg = yaml.safe_load(open(f"{W}/nr.yaml"))
DT, SYR = float(cfg["solver"]["time_step"]["dt"]), 31536000.0
mpd = 6371000.0 * np.pi / 180.0
ns, ew, north = abs(tr.e), tr.a, tr.f
def band_area(latN, latS):   # the model's trapezoid (src/grid_geometry.cpp), on a band named by its edges
    return mpd * ns * mpd * ew * (np.cos(np.radians(latN)) + np.cos(np.radians(latS))) / 2.0
def predict(latN_of_row):
    return sum(float(P[j, i]) / SYR * DT * band_area(latN_of_row(j), latN_of_row(j) - ns)
               for j in range(ny) for i in range(nx) if P[j, i] > 0)
true_pred   = predict(lambda j: north - j * ns)               # raster row j, counted down from the north edge
mirror_pred = predict(lambda j: north - (ny - 1 - j) * ns)    # the band j cells up from the south edge
print(f"  forcing rows {rows}; raster north edge {north} N, {ns}-degree rows; row {rows[0]} is "
      f"{north - rows[0] * ns:.1f}-{north - (rows[0] + 1) * ns:.1f} N")
L = read_log(f"{W}/nr.txt")
got = L.col("recharge_direct")[0] + L.col("infiltration_excess_debited")[0]
rel = abs(got - true_pred) / true_pred
check("NORTH_ROW (step-0 booking = P * dt * area of the northernmost land band)", rel < tol,
      f"col 19 + col 27 = {got:.12e} vs predicted {true_pred:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={tol}); "
      f"vs the mirrored prediction {mirror_pred:.12e}, |rel| = {abs(got - mirror_pred) / mirror_pred:.3e}")
sep = abs(mirror_pred - true_pred) / true_pred
check("DISCRIMINATES (the mirrored prediction is far from the true one)", sep > 1e3 * tol,
      f"|mirrored - true| / true = {sep:.3e}")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "ROW GEOMETRY PASSED" || echo "ROW GEOMETRY FAILED"
exit $rc

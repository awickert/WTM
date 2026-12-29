#!/usr/bin/env bash
# ASSUMES: solver-invariance   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE BVP (model: bvp) AGAINST ANSWERS IN CLOSED FORM (benchmark/BVP_DESIGN.md; the fixtures: make_inputs.py).
#
# UNITS: HEAD, and it must be: each reference is a parabola in head.
#
# A strip between two coasts, constant transmissivity, uniform recharge R, no evaporation. Three fixtures, each solved
# by all three BVP solvers (anderson, picard, newton):
#   PARABOLA  land far above the table: h = R/(2T) x (L - x), the model's discrete answer exactly (the second
#             difference of a quadratic is exact), so the table must match it to the solve's tolerance.
#   SEEPAGE   land at 1 m, under the parabola's crest: the table must stand at the ground over the middle and nowhere
#             above it, and match the DISCRETE obstacle problem, which this script solves on its own (a primal-dual
#             active set on the same cells); and the continuum's face edge, a = sqrt(2 T G / R), must fall within one
#             cell of the first cell at the ground. This is the arm the active set is for: without the cap the table
#             rises to the parabola, 1.2 m above the ground.
#   LAKE      a lake held at 3 m in the middle column (bvp.lakes: raster:<path>): two parabolas, each with a linear
#             part from 0 at the coast to 3 m at the lake, and the lake cell's own depth 2.5 m in the answer.
# Every run must also say CONVERGED, and its BVP budget must close: recharge - evaporation - seepage - outflow, a
# sum of the free cells' residuals, under 1e-6 of the recharge.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/stpar_ta_topography.tif ]] || python3 make_inputs.py > /dev/null
INP=$(readlink -f inputs)
make_work stanl
export OMP_NUM_THREADS=1
# DERIVED, ONE-SIDED: the tolerance_share in config.yaml (1e-9 of the mean recharge per cell) is about 1e-11 m of
# head here, and the closed forms are exact on the grid, so 1e-8 m leaves the solve 1000 times its own error.
FIT_TOL="${FIT_TOL:-1e-8}"
fail=0

emit() {   # $1 stem, $2 region, $3 lakes, $4 solver
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@REGION@|$2|g" -e "s|@LAKES@|$3|g" \
      -e "s|@SOLVER@|$4|g" config.yaml > "$WORK/$1.yaml"
}
for solver in anderson picard newton; do
  for arm in parabola:stpar:ground seepage:stsee:ground lake:stlak:raster:$INP/stlak_lake_level.tif; do
    name=${arm%%:*}; rest=${arm#*:}; region=${rest%%:*}; lakes=${rest#*:}
    stem="${name}_${solver}"
    emit "$stem" "$region" "$lakes" "$solver"
    if ! "$WTM" "$WORK/$stem.yaml" > "$WORK/$stem.log" 2>&1; then
      echo "  FAIL  $stem: the run failed:"; grep -a "ERROR\|bvp:" "$WORK/$stem.log" | tail -4 | sed 's/^/        /'; fail=1; continue
    fi
    out=$(ls "$WORK"/${stem}_0*.tif 2>/dev/null | tail -1)
    [ -n "$out" ] || { echo "  FAIL  $stem: no output raster"; fail=1; continue; }
    grep -a "^bvp: CONVERGED" "$WORK/$stem.log" | sed "s/^/  $stem  /"
    FIT_TOL="$FIT_TOL" python3 - "$name" "$out" "$INP/${region}_ta_topography.tif" "$WORK/$stem.log" <<'PY' || fail=1
import os, re, sys
import numpy as np, rasterio
arm, out, topo_path, log = sys.argv[1:5]
tol = float(os.environ["FIT_TOL"])
wtd = rasterio.open(out).read(1).astype(float)[1]          # the middle row (the rows are the same)
topo = rasterio.open(topo_path).read(1).astype(float)[1]
h = wtd + topo
NX = len(h)
# THE MODEL'S OWN CELL WIDTH: src/grid_geometry.cpp, earth radius 6371000 m, cos of the row's latitude.
lat = (1.5 / 1000.0) * np.pi / 180.0                         # the middle row's center, 1000 cells per degree from 0
dx = 6371000.0 * np.pi / 180.0 / 1000.0 * np.cos(lat)
R = float(np.float32(0.1)) / 31536000.0                     # the precipitation raster is float32: 0.1 is 0.100000001490116
T = 1.0e-3
x = np.arange(NX) * dx                                       # from the left ocean cell's center
L = x[-1]
ok = True
def judge(what, value, bound):
    global ok
    good = np.isfinite(value) and value <= bound
    print(f"  {'PASS' if good else 'FAIL'}  {arm:8s} {what}: {value:.3e} (bound {bound:g})")
    ok &= bool(good)
if arm == "parabola":
    ref = R / (2 * T) * x * (L - x)
    judge("max |h - R/(2T) x (L - x)| (m)", np.max(np.abs(h - ref)[1:-1]), tol)
elif arm == "seepage":
    G = topo[1]
    # THE DISCRETE OBSTACLE PROBLEM, solved here on its own: T (2 h_i - h_{i-1} - h_{i+1}) / dx^2 = R where free,
    # h_i = G where pinned, h_i <= G, and a pinned cell's equation asks to lose water (seepage >= 0).
    n = NX - 2
    pinned = np.zeros(n, bool)
    for _ in range(200):
        A = np.zeros((n, n)); b = np.full(n, R * dx * dx / T)
        for i in range(n):
            if pinned[i]:
                A[i, i] = 1.0; b[i] = G; continue
            A[i, i] = 2.0
            if i > 0: A[i, i - 1] = -1.0
            if i < n - 1: A[i, i + 1] = -1.0
        hh = np.linalg.solve(A, b)
        full = np.concatenate([[0.0], hh, [0.0]])
        need = (2 * full[1:-1] - full[:-2] - full[2:]) - R * dx * dx / T   # > 0 : the cell's flow out exceeds R
        new = (hh > G + 1e-14) | (pinned & (need <= 0.0))
        if np.array_equal(new, pinned): break
        pinned = new
    ref = np.concatenate([[0.0], hh, [0.0]])
    judge("max |h - the discrete obstacle problem| (m)", np.max(np.abs(h - ref)[1:-1]), tol)
    judge("most the table stands above the ground (m)", max(0.0, np.max(h[1:-1] - G)), tol)
    a = np.sqrt(2 * T * G / R)
    at_ground = np.where(np.abs(h[1:-1] - G) <= tol)[0] + 1
    judge("cells at the ground (none would be a missing seepage face)", 0.0 if at_ground.size else 1.0, 0.0)
    if at_ground.size:
        judge("|first cell at the ground - a| in cells", abs(x[at_ground[0]] - a) / dx, 1.0)
    print(f"  INFO  seepage: {at_ground.size} of {NX - 2} land cells at the ground; continuum face edge a = {a:.1f} m = {a/dx:.2f} cells")
elif arm == "lake":
    mid = NX // 2
    level = 3.0
    L1 = x[mid]
    left = R / (2 * T) * x * (L1 - x) + level * x / L1
    xr = L - x
    right = R / (2 * T) * xr * (L1 - xr) + level * xr / L1
    ref = np.where(np.arange(NX) <= mid, left, right)
    judge("max |h - the two parabolas to the lake| (m)", np.max(np.abs(h - ref)[1:-1]), tol)
    judge("|the lake cell's depth - 2.5 m|", abs(wtd[mid] - 2.5), tol)
    # THE LAKE'S EXCHANGE (bvp_lakes.csv): what the lake gives the ground through its two faces in each of the 3
    # rows, T x (wall / center distance) x (level - the neighbor's head), with the neighbor's head the closed form's.
    import csv
    rows_csv = list(csv.DictReader(open(out.split("_000000000_")[0] + "_bvp_lakes.csv")))
    ns = 6371000.0 * np.pi / 180.0 / 1000.0
    want = 2 * 3 * T * (ns / dx) * (level - left[mid - 1]) * 31536000.0
    got = sum(float(r["net_exchange_m3_per_yr"]) for r in rows_csv)
    judge(f"lakes in the table (1 expected): {len(rows_csv)}; |exchange - closed form| / closed form", abs(got - want) / want if len(rows_csv) == 1 else float("nan"), 1e-6)
txt = open(log, errors="replace").read()
m = re.search(r"bvp budget .*?\(([-0-9.e+]+) of the recharge\)", txt)
judge("|budget closure| / recharge", abs(float(m.group(1))) if m else float("nan"), 1e-6)
judge("converged (0 = yes)", 0.0 if re.search(r"^bvp: CONVERGED", txt, re.M) else 1.0, 0.0)
sys.exit(0 if ok else 1)
PY
  done
done
[ $fail -eq 0 ] && { echo "PASS: bvp_analytic -- the parabola, the seepage face and the held lake, by all three solvers"; exit 0; }
echo "FAIL: bvp_analytic"; exit 1

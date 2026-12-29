#!/usr/bin/env bash
# ASSUMES: model-equivalence, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A BVP ANSWER (model: bvp) AS THE START OF AN EQUILIBRIUM RUN (model: fully_coupled; benchmark/BVP_DESIGN.md).
#
# The fixture is tests/lake_in_solve's landscape (two basins, a saddle, a channel over the sill to the ocean) on cells of
# about 110 m (make_inputs.py says why not on lake_in_solve's own 11-km cells). Three equilibrium
# runs, the model's defaults but a tight equilibrium stop (config_eq.yaml), each to the same stop:
#   sat     from a saturated table
#   spill   from the BVP answer with every lake full to its own sill (bvp.lakes: spill)
#   ground  from the BVP answer with no lakes (bvp.lakes: ground)
# and what each cost, in residual evaluations ("residual evaluations: N made") and wall time, the BVP's own
# included. The settled tables are compared with sat's: median and largest |difference| over the land, and the cells
# over 1 mm.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one:
#   FEWER  the equilibrium run from the spill answer takes fewer residual evaluations than the one from saturation.
#          (1) the start the equilibrium run is given; (2) its count of evaluations, printed by the run; (3) the count
#          is what the start is for, so yes.
#   SAME   the two settled tables are one equilibrium: largest difference over the land within SAME_TOL, IN WATER
#          VOLUME (tests/wtm_volume.volume_diff, the fully coupled model's storage law: taper, smoothing 0.01 m, the
#          fixture's porosity), as the equilibrium stop judges it; the head difference is printed beside it.
#          (1) the start; (2) the settled table; (3) yes.
# SAME_TOL = 1e-2 m of water is a PROPOSAL, sized after the stop's tolerance (1e-5 m of water a cycle) left room for
# the slowest cells to differ; the measured differences are printed beside it.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/twobasin1k_t0_topography.tif ]] || python3 make_inputs.py > /dev/null
INP=$(readlink -f inputs)
make_work ststart
export OMP_NUM_THREADS=1
SAME_TOL="${SAME_TOL:-1e-2}"
fail=0

emit() {   # $1 template, $2 stem, $3 start or lakes
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$2|g" -e "s|@START@|$3|g" -e "s|@LAKES@|$3|g" "$1" > "$WORK/$2.yaml"
}
run() {   # $1 stem
  local t0=$SECONDS
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 || { echo "  FAIL  $1: the run failed:"; grep -a "ERROR" "$WORK/$1.log" | tail -3; fail=1; return 1; }
  echo "  $1: $(grep -ao 'residual evaluations: [0-9]* made' "$WORK/$1.log" | tail -1 || true) $(grep -a '^bvp: CONVERGED' "$WORK/$1.log" | sed 's/ m\/yr.*//') ($((SECONDS - t0)) s)"
}
emit config_eq.yaml eq_sat saturated; run eq_sat || exit 1
for lakes in spill ground; do
  emit config_bvp.yaml "bvp_$lakes" "$lakes"; run "bvp_$lakes" || continue
  start=$(ls "$WORK"/bvp_${lakes}_0*.tif | tail -1)
  emit config_eq.yaml "eq_$lakes" "$start"; run "eq_$lakes"
done
python3 - "$WORK" "$INP/twobasin1k_t0_mask.tif" "$SAME_TOL" "$INP/twobasin1k_porosity.tif" <<'PY' || fail=1
import glob, re, sys
import numpy as np, rasterio
sys.path.insert(0, "..")
import wtm_volume as VOL
work, mask_path, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
land = rasterio.open(mask_path).read(1) > 0
phi = rasterio.open(sys.argv[4]).read(1).astype(float)
SMOOTH = 0.01   # solver.smoothing.storativity_surface, as config_eq.yaml states it
def evals(stem):
    txt = open(f"{work}/{stem}.log", errors="replace").read()
    m = re.findall(r"residual evaluations: (\d+) made", txt) or re.findall(r"^bvp: \S+ after \d+ iterations, (\d+) residual evaluations", txt, re.M)
    return int(m[-1]) if m else None
def table(stem):
    f = sorted(glob.glob(f"{work}/{stem}_0*.tif"))
    return rasterio.open(f[-1]).read(1).astype(float) if f else None
ok = True
sat = table("eq_sat"); n_sat = evals("eq_sat")
for lakes in ("spill", "ground"):
    t, n = table(f"eq_{lakes}"), evals(f"eq_{lakes}")
    if t is None or n is None:
        print(f"  FAIL  {lakes}: no settled table or no count"); ok = False; continue
    d = VOL.volume_diff(t, sat, phi, smoothing=SMOOTH, taper=True)[land]
    dh = np.abs(t - sat)[land]   # head, printed beside the water; not judged
    ns = evals(f"bvp_{lakes}")
    print(f"  INFO  {lakes}: equilibrium evaluations {n} against {n_sat} from saturation ({n / n_sat:.3f}); the BVP's own "
          f"{ns}; settled table against saturation's, in water: median {np.median(d):.3e} m, max {d.max():.3e} m, "
          f"{int((d > 1e-3).sum())} of {land.sum()} land cells over 1 mm; in head: median {np.median(dh):.3e} m, "
          f"max {dh.max():.3e} m")
    if lakes == "spill":
        good = n < n_sat
        print(f"  {'PASS' if good else 'FAIL'}  FEWER  spill start: {n} evaluations against {n_sat}"); ok &= good
    good = d.max() <= tol
    print(f"  {'PASS' if good else 'FAIL'}  SAME   {lakes} start: largest difference in water {d.max():.3e} m (bound {tol:g})"); ok &= good
sys.exit(0 if ok else 1)
PY
[ $fail -eq 0 ] && { echo "PASS: bvp_start"; exit 0; }
echo "FAIL: bvp_start"; exit 1

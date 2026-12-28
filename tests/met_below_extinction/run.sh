#!/usr/bin/env bash
# ASSUMES: fixed-dt, conservation   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# BELOW THE EXTINCTION DEPTH, EVAPORATION TAKES THE RAIN THAT REACHES THE GROUND AND NO MORE (model: fully_coupled).
#
# WHY THIS SUITE EXISTS (2026-12-26). Below the extinction depth a land cell evaporates min(L, P_ground), the part of
# its land rate L that the rain reaching the ground meets (wtm::land_rate). Andy decided that P_ground is the rain
# left after the runoff ratio's share, (1 - r) P: "ET should apply only to what infiltrates"
# (wtm::precip_reaching_ground, src/evaporation_path.hpp). With the raw P in its place a cell below the extinction
# depth evaporates more than reaches it and falls at r min(L, P) at any depth, so the extinction depth no longer caps
# its drawdown (golden_in_solve arid, r = 0.3, 300 yr: -40.528 m against -35.920 m at (12,17); Agate jobs 11275334,
# 11275726). The unit cases of the path take the precipitation as given and cannot see which one the model passes.
#
# The fixture (make_inputs.py): a flat plateau in an ocean ring, ground that holds its own water (1e-10 m/s), the
# table 12 m down everywhere, P 0.5, L 0.4 m/yr, runoff ratio 0.5: (1 - r) P = 0.25 m/yr < L. Two runs, 10 yr at 1-yr
# steps, one rank: model: fully_coupled, and model: sequentially_coupled with evaporation.extinction.acts_on: deficit (the July rule as
# the sequentially coupled model's option, 2026-12-26), whose ET_eff the books count the same way. Under acts_on: all (the default
# under method: iterated) the sequentially coupled arm evaporates nothing below the extinction depth and fails MET and STILL.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   SEES   : every land cell is below the extinction depth at the end, so the rule acted on all of them (guard).
#            (1) the table; (2) the last snapshot; (3) yes.
#   MET    : the land's evaporation over the run is (1 - r) P per unit of land area and time, to 1e-9 of it. (1) each
#            cell's evaporation along its path, met part times the stage (the cell path's evaporated, booked);
#            (2) the run log's total_evap_removed, divided by the land's area and the run's length; (3) yes: the books
#            sum the path's own evaporation, and every cell's rate is its met part. With the raw P it is 0.4 / 0.25 =
#            1.6 times that.
#   UNMET  : the land's unmet ET over the run is L - (1 - r) P per unit of land area and time, to 1e-9 of it (2026-12-26).
#            (1) each cell's unmet ET along its path (EvapPath::unmet: the land rate the ramp turned off, made on the
#            path's own pieces), booked beside the evaporation; (2) the run log's total_et_not_applied_in_local_water_deficit, divided as MET's;
#            (3) yes. With the raw P it is 0. ADDS: MET's and UNMET's totals together are L, to 1e-9: met + unmet is the
#            land rate below ground. L is the raster's float32 value, 0.4000000059604645: read as 0.4, UNMET is off by
#            4.0e-08 (job 11330549), forty times the tolerance.
#            BITES (2026-12-26, job 11330549, a throwaway tree): the residual writing each cell's unmet ET from its end
#            state with the raw P, not from the path: UNMET 0.000000000000 m/yr against 0.15, ADDS 0.25 against 0.4.
#   STILL  : the stored water of every land cell not next to the ocean is what it started with, to 1e-6 m: what
#            reaches the ground is exactly what evaporates. (1) the stored water; (2) the snapshot, as stored water
#            (tests/wtm_volume.py); (3) yes. With the raw P each such cell loses 0.15 m of water a year, 1.5 m over
#            the run (6 m of table).
# Tolerances (my choice, proposals): MET 1e-9 relative (a sum of rounding), STILL 1e-6 m of water.
#
# MEASURED on Agate, job 11314394: with the rule MET off by 3.2e-13, STILL 8.4e-12 m of table (in head, before this
# measure was taken in water); with the raw P (precip_reaching_ground returning P) MET 0.400000005960 m/yr, off by
# 6.0e-01, and STILL 6.0 m of table: both fail.
#
# Usage:  tests/met_below_extinction/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/flat_start.tif ]] || python3 make_inputs.py >/dev/null
make_work metbelow
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
echo "=== below the extinction depth, does a cell evaporate the rain that reaches the ground, and no more? ==="
sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|flat|g" config.yaml > "$WORK/flat.yaml"
"$WTM" "$WORK/flat.yaml" > "$WORK/flat.err" 2>&1 || { echo "RUN FAILED"; tail -3 "$WORK/flat.err"; exit 2; }
# THE SEQUENTIALLY COUPLED MODEL'S JULY RULE (evaporation.extinction.acts_on: deficit, 2026-12-26): the same file turned over to
# model: sequentially_coupled (tests/to_model.py) with SEQUENTIALLY_COUPLED_FOR_LAKES (tests/lib.sh, method: iterated), and the taper asked for.
sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|flat_sep|g" config.yaml \
  | "$PY" ../to_model.py sequentially_coupled "surface_water.routing=continuous   # the FillSpillMerge coupling" "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}" \
      "evaporation.extinction.acts_on=deficit   # this arm's subject: the July rule in the sequentially coupled model" > "$WORK/flat_sep.yaml" || exit 2
"$WTM" "$WORK/flat_sep.yaml" > "$WORK/flat_sep.err" 2>&1 || { echo "RUN FAILED: flat_sep"; tail -3 "$WORK/flat_sep.err"; exit 2; }
WORK="$WORK" "$PY" - <<'PY'
import glob, os, sys
import numpy as np
import rasterio
sys.path.insert(0, ".."); sys.path.insert(0, ".")
from wtm_log import RunLog
import wtm_volume as VOL
import make_inputs as FIX
W = os.environ["WORK"]
YEAR, TOTAL_YR, DEXT = 31536000.0, 10.0, 8.0   # config.yaml: time.total, evaporation.extinction_depth
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
with rasterio.open("inputs/flat_t0_mask.tif") as s:
    land = s.read(1) > 0
    t = s.transform
ny, nx = land.shape
mpd = 6371000.0 * np.pi / 180.0   # the model's cell areas (tests/lake_in_solve_evaporation/expect.py, cell_areas)
latN = t.f - np.arange(ny) * abs(t.e)
area = np.repeat((mpd * abs(t.e) * mpd * t.a * (np.cos(np.radians(latN)) + np.cos(np.radians(latN - abs(t.e)))) / 2.0)[:, None], nx, axis=1)
inner = land.copy(); inner[1, :] = inner[-2, :] = inner[:, 1] = inner[:, -2] = False   # not next to the ocean
for stem in ("flat", "flat_sep"):   # model: fully_coupled; model: sequentially_coupled with evaporation.extinction.acts_on: deficit
    snaps = sorted(glob.glob(f"{W}/{stem}_0*.tif"))
    with rasterio.open(snaps[-1]) as s:
        w = s.read(1).astype(np.float64)
    check(f"{stem}: SEES (every land cell below the extinction depth at the end)", bool((w[land] < -DEXT).all()),
          f"deepest {w[land].min():.6f} m, shallowest {w[land].max():.6f} m (extinction depth {DEXT} m)")
    log = RunLog(f"{W}/{stem}.txt")
    E = log.last("total_evap_removed")
    want = min(FIX.L, (1.0 - FIX.R) * FIX.P)
    rate = E / (float(area[land].sum()) * TOTAL_YR)
    check(f"{stem}: MET (the land evaporates (1 - r) P below the extinction depth)", abs(rate / want - 1.0) < 1e-9,
          f"{rate:.12f} m/yr against (1 - r) P = {want:.12f} (raw P would give {min(FIX.L, FIX.P):.3f}); off by {abs(rate / want - 1.0):.1e} (tol 1e-9)")
    if stem == "flat":   # the unmet ET column is the fully coupled model's (the sequentially coupled model's is not built)
        U = log.last("total_et_not_applied_in_local_water_deficit")
        L32 = float(np.float32(FIX.L))   # the land rate as the raster holds it (float32: 0.4000000059604645), which the model reads
        unmet_rate, unmet_want = U / (float(area[land].sum()) * TOTAL_YR), L32 - want
        check("UNMET (the land's unmet ET is L - (1 - r) P below the extinction depth)", abs(unmet_rate / unmet_want - 1.0) < 1e-9,
              f"{unmet_rate:.12f} m/yr against L - (1 - r) P = {unmet_want:.12f} (raw P would give {FIX.L - min(FIX.L, FIX.P):.3f}); "
              f"off by {abs(unmet_rate / unmet_want - 1.0):.1e} (tol 1e-9)")
        check("ADDS (met + unmet is the land rate)", abs((E + U) / (float(area[land].sum()) * TOTAL_YR) / L32 - 1.0) < 1e-9,
              f"total_evap_removed + total_et_not_applied_in_local_water_deficit = {(E + U) / (float(area[land].sum()) * TOTAL_YR):.12f} m/yr against L = {L32:.12f}")
    with rasterio.open("inputs/flat_porosity.tif") as s:
        poro = s.read(1).astype(np.float64)
    moved = float(VOL.volume_diff(w, np.full_like(w, FIX.START_WTD), poro, taper=True)[inner].max())
    check(f"{stem}: STILL (cells not next to the ocean keep their water)", moved < 1e-6, f"largest change {moved:.3e} m of water (tol 1e-6)")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "MET BELOW EXTINCTION TESTS PASSED"; exit 0; }
echo "MET BELOW EXTINCTION TESTS FAILED"; exit 1

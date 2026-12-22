#!/usr/bin/env bash
# ASSUMES: fixed-dt, dt-invariance, conservation, phreatic-et, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# MARGINAL LAKE: does a lake whose size is set by evaporation come to rest, and at the same size
# whatever the time step?
#
# WHY THIS SUITE EXISTS. A cell evaporates at the open-water rate while it holds standing water and
# at the land rate otherwise. Chosen cell by cell and charged for a whole step, that rule let the
# shallow edge of a lake be charged far more open-water evaporation than it had water. The edge
# dried within the step, was called land, stayed wet, and was called open water again. On this
# fixture (the bowl of GitHub issue 6) the lake level saw-toothed by 0.4 m at a 1-yr step and never
# settled, and the lake's mean depended on the step. Each lake is now solved as ONE unknown, its
# level, from its own water budget (src/lake_evaporation.hpp), and the cells the level sits on take
# a partial rate. Record: benchmark/marginal_lake_evaporation/README.md.
#
# The fixture (make_inputs.py): a 16 x 16 bowl with an ocean ring, precipitation 0.5, land ET 0.1,
# open-water evaporation 2.0 m/yr. Three arms, 300 yr each, at fixed steps of 5, 1 and 0.25 yr.
#
# Asserts:
#   LAKE     : a lake forms (at least 20 ponded cells) and it is marginal: its level stands well
#              below the bowl's rim, so evaporation and not a sill sets its size.
#   SETTLES  : at each step size the evaporation of the last 12 steps is the same number. Read from
#              BUDGETTRACE d_evap, which is the quantity the lake equation sets. A saw-tooth shows
#              here as steps that evaporate less.
#   SAME     : the three arms end with the same lake: the sum of water depth over the ponded cells,
#              and the evaporation per year.
#   PARTIAL  : that evaporation per year lies strictly between "the shallowest ring fully open
#              water" and "the shallowest ring land", i.e. the ring is at a partial rate. Without
#              this the first two checks could pass on a lake with no marginal edge at all.
#   CLOSES   : the water budget closes in every arm.
#
# Usage:  tests/marginal_lake/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/bowl_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
make_work marginal
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/marginal_lake/config.yaml.
run_arm() { # $1 stem, $2 dt in seconds, $3 report interval in steps (one report per 5 yr)
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1 (dt=$2 s)"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== marginal lake: does it settle, and at the same size at every step? ==="
run_arm dt5    157680000 1
run_arm dt1     31536000 5
run_arm dt0p25   7884000 20

# TOLERANCES, each with the measurement it was set against. "Before" is the commit before the lake
# equation was wired in (cell-by-cell choice of the evaporation rate).
# SETTLES_TOL: (max - min) / mean of the per-step evaporation over the last 12 steps.
#   Measured at most 1.19e-06; before, 1.49e-01 to 1.95e-01 across the three arms.
export SETTLES_TOL=1e-3
# SAME_TOL: (max - min) / mean across the three arms, of the lake volume and of the evaporation per year.
#   Measured 3.11e-04 (volume) and 5.05e-08 (evaporation); before, 7.56e-02 and 1.80e-02.
export SAME_TOL=5e-3
# CLOSES_TOL: |budget_residual| / recharge. Measured at most 8.65e-09.
export CLOSES_TOL=1e-6
# All three values are my choice.
export YEAR=31536000
WORK="$WORK" "$PY" - <<'PY'
import os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
from wtm_log import RunLog
import wtm_volume as VOL
W = os.environ["WORK"]; YEAR = float(os.environ["YEAR"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
arms = {"dt5": 5.0, "dt1": 1.0, "dt0p25": 0.25}
mask = tif("inputs/bowl_t0_mask.tif") > 0
topo = tif("inputs/bowl_t0_topography.tif")
land_et = tif("inputs/bowl_t0_evaporation.tif"); open_et = tif("inputs/bowl_t0_open_water_evaporation.tif")
final = {a: tif(VOL.latest_output(f"{W}/{a}_")) for a in arms}
lake  = {a: mask & (final[a] > 1e-3) for a in arms}
level = {a: float((topo + final[a])[lake[a]].mean()) if lake[a].any() else float("nan") for a in arms}
rim = float(topo[mask].max())
check("LAKE (a lake forms, and evaporation sets its size, not a sill)",
      all(lake[a].sum() >= 20 and level[a] < rim - 1.0 for a in arms),
      ", ".join(f"{a}: {int(lake[a].sum())} ponded cells, level {level[a]:.3f} m" for a in arms) + f" (rim {rim:.2f} m)")

# Evaporation per step, as a rate, from the trace. One rank, so the line carries the whole domain.
def evap_per_year(a):
    v = [float(x) for x in re.findall(r"BUDGETTRACE .*d_evap=(\S+)", open(f"{W}/{a}.err", errors="replace").read())]
    return np.array(v) / arms[a]
ev = {a: evap_per_year(a) for a in arms}
stol = float(os.environ["SETTLES_TOL"])
spread = {a: (ev[a][-12:].max() - ev[a][-12:].min()) / ev[a][-12:].mean() for a in arms}
check("SETTLES (the last 12 steps evaporate the same amount)", all(len(ev[a]) >= 12 and spread[a] < stol for a in arms),
      ", ".join(f"{a}: spread {spread[a]:.2e}" for a in arms) + f" (tol SETTLES_TOL={stol})")

tol = float(os.environ["SAME_TOL"])
vol = {a: float(final[a][lake[a]].sum()) for a in arms}
rate = {a: float(ev[a][-12:].mean()) for a in arms}
rel = lambda d: (max(d.values()) - min(d.values())) / np.mean(list(d.values()))
check("SAME (the lake is the same at steps of 5, 1 and 0.25 yr)", rel(vol) < tol and rel(rate) < tol,
      "lake volume (sum of depth, m) " + ", ".join(f"{a}: {vol[a]:.3f}" for a in arms) + f" (spread {rel(vol):.2e}); "
      f"evaporation per year spread {rel(rate):.2e} (tol SAME_TOL={tol})")

# PARTIAL: express the settled evaporation in cell-equivalents, using the 1-yr arm's lake.
a = "dt1"
z_ring = float(topo[lake[a]].max())                       # the lake's shallowest ring
ring = lake[a] & (np.abs(topo - z_ring) < 1e-6)
inner = lake[a] & ~ring
unit = rate[a] / 1.0                                       # m^3 per year over the domain
# cell area cancels in the ratio below only if cells were equal; rows differ by latitude, so weight by row
with rasterio.open("inputs/bowl_t0_mask.tif") as s: tr = s.transform
ny, nx = topo.shape
latN = np.deg2rad(tr.f + tr.e * np.arange(ny)); latS = np.deg2rad(tr.f + tr.e * (np.arange(ny) + 1))
area = (6371000.0 * np.deg2rad(abs(tr.e))) * (6371000.0 * np.deg2rad(tr.a) * 0.5 * (np.cos(latN) + np.cos(latS)))
A = np.repeat(area[:, None], nx, axis=1)
base = float((A * np.where(inner, open_et, land_et))[mask].sum())        # ring as land
full = float((A * np.where(lake[a], open_et, land_et))[mask].sum())      # ring as open water
frac = (rate[a] - base) / (full - base)
check("PARTIAL (the shallowest ring evaporates at a rate between land and open water)",
      int(ring.sum()) >= 4 and 0.05 < frac < 0.95,
      f"ring of {int(ring.sum())} cells at {z_ring:.2f} m; evaporation sits {frac:.3f} of the way from "
      f"'ring as land' to 'ring as open water' (must be between 0.05 and 0.95)")

ctol = float(os.environ["CLOSES_TOL"])
res = {}
for a in arms:
    L = RunLog(f"{W}/{a}.txt"); res[a] = L.last("budget_residual") / L.last("total_recharge_added")
check("CLOSES (the water budget closes)", all(abs(v) < ctol for v in res.values()),
      ", ".join(f"{a}: {v:.2e}" for a, v in res.items()) + f" (tol CLOSES_TOL={ctol})")
print("PASS: the marginal lake settles, at the same size at every step" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "MARGINAL LAKE TESTS PASSED"; exit 0; }
echo "MARGINAL LAKE TESTS FAILED"; exit 1

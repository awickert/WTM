#!/usr/bin/env bash
# ASSUMES: fixed-dt, conservation, phreatic-et, surface-water-routing, distributed-recharge-path   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# ET_eff (#137): is phreatic ET, taken as ET_eff = ET_input * A(wtd) BEFORE the runoff split, booked
# as it is applied, conserved, bounded by its ramp, and split in the right order?
#
# WHY THIS SUITE EXISTS. evaporation.et_iterated nets ET_eff out of the recharge grid in the build
# (src/WTM.cpp, distributed_recharge), before the infiltration-excess split, and books it in column
# 18. Until 2026-12-10 no fixture had land evaporation above precipitation anywhere, so on every
# fixture ET_eff never entered the ramp and NOTHING exercised it. The first measurement on an arid
# fixture found the exact budget open by exactly the ET booked (-2.616717e+09 against 2.616717e+09,
# fixed in e87c951). make_inputs.py builds that fixture: a humid half with a pit lake (A = 1), an arid
# half where ET = 4 P (0 < A < 1), and a hill drained below the extinction depth (A = 0).
#
# ARMS, all at FIXED dt (0.25 yr, 160 steps), so every arm takes the same steps:
#   e1    et_iterated, ONE coupling pass. ET_eff is evaluated once per step, at the table the step
#         starts from, which at one pass is the same thing as per pass.
#   cmp   the COMPARATOR: et_iterated off, taper 2 on, taper 3 OFF -- ET with no extinction ramp at
#         all. The arm that should run away. It is what BOUNDED separates from.
#
# FOR EVERY ASSERTION, the three questions (CLAUDE.md, "assert where the mechanism acts"):
#   (1) the quantity the code touches, (2) the quantity the test reads, (3) the same object?
#
# AREA       (1) the cell areas WTM uses (src/grid_geometry.cpp). (2) Python's copy of that formula,
#            checked against a known answer: col 19 + col 27 per step is the gross precipitation over
#            land plus the infiltration excess over the ocean ring, neither of which depends on the
#            water table. (3) No -- it is a CONTROL on the instrument the next two checks use. It is
#            row-ORIENTATION-sensitive because the humid precipitation varies by row: the right
#            orientation matches to 9.5e-13, the flipped one misses by 2.2e-04.
# CLASSES    non-vacuity. The table ET_eff reads must hold cells at A = 1 (including standing water),
#            inside the ramp, and below the extinction depth, or the checks below assert nothing about
#            the ramp.
# BOOKED     (1) the build's ET booking, sum of ET_input * A(starting_wtd) * dt * area over land cells,
#            added to total_evap_removed. (2) column 18, cumulative, against the same sum recomputed in
#            Python from the post-groundwater raster -- under `continuous` with remove_after_step off,
#            that raster IS the starting_wtd the next build reads (measured: the step-0 raster equals
#            the supplied initial table exactly). (3) The same table and the same booking; A is
#            recomputed independently from src/et_access_ramp.hpp's formula.
# CONSERVES  (1) the exact budget: solver source (gross of ET_eff) - storage - ocean - surface -
#            evaporation. (2) column 17 over column 9, at every report. (3) The same object; this is
#            the identity the model computes, and the one e87c951 repaired.
# ORDER      (1) the infiltration-excess debit: r * max(0, P*dt - ET_eff) per cell, all cells.
#            (2) column 27, cumulative, against that sum recomputed from the same raster -- and,
#            printed beside it, the same sum with r acting on P alone, which is what a split taken
#            BEFORE ET would book. (3) The same object.
# ONE_DEBIT  (1) the debit at the build and the deposit at the handoff. (2) columns 27 and 20.
#            (3) The same objects; an identity, as in tests/runoff_split.
# BOUNDED    (1) the drawdown the ramp exists to stop. (2) the mean fall of the arid land cells' water
#            table over the LAST year of the run, e1 against cmp. (3) Yes: the table is the object the
#            ramp acts on, read directly from the rasters. A hand-derived balance depth is NOT
#            asserted -- with lateral flow there is none to derive exactly (an isolated cell would sit
#            at A(w*) = P/ET; these cells are not isolated).
#
# Usage:  tests/et_eff/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/et_eff_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work eteff
export OMP_NUM_THREADS=1

# SPREAD: 0   fixed dt, serial, OMP_NUM_THREADS=1. Exactly reproducible.
# DERIVED 2026-12-10, from the RUN LOG'S PRINT PRECISION: the model's cumulative columns carry 12
#   significant digits, so a recomputation that is arithmetically the same sum can only differ from
#   them by ~5e-12 relative. Measured: AREA 9.5e-13 at step 0 and BOOKED 4.269e-12 / ORDER 4.584e-12
#   at worst over 160 cumulative reports -- at the print floor. Broken values, each MEASURED on this
#   fixture: the flipped area orientation 2.2e-04; ET booked on ocean cells too (the pre-e87c951
#   build) BOOKED 2.269e-01 and AREA 1.979e-02; the split taken BEFORE ET_eff, ORDER 3.083e-01; the
#   ramp replaced by 1, BOOKED 5.231e-01. The bound sits 4x above the print floor and >= 7 orders
#   below the nearest broken value.
PRINT_TOL="${PRINT_TOL:-2e-11}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: |col 17| / col 9, worst over every report of the e1 arm. Measured
#   2.687e-09; the solve is converged to water_volume_tol = 1e-08 per step, which is the scale of what
#   a step can leave unexplained. Broken, measured: 6.075e-01 with the ET_eff add-back removed from
#   accumulate_budget_terms (the pre-e87c951 identity, which subtracts the booked ET twice), and
#   1.178e-01 with ET booked on the ocean ring. The bound sits 37x above the healthy value and six
#   orders below the nearest broken one.
CONS_TOL="${CONS_TOL:-1e-7}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: the mean fall of the arid land cells' table over the final year.
#   Measured 1.0908e-02 m under ET_eff (e1) against 4.5841e-01 m with no ramp (cmp), and 4.0404e-01 m
#   with ET_eff built with the ramp replaced by 1. The bound sits between the MEASURED values, 9x
#   above the healthy one and 4x below the nearest broken one. cmp must ALSO exceed it, asserted
#   below, or the fixture is not arid enough for the ramp to have anything to stop. BLUNT for small
#   changes by design: it asks whether the drawdown stops, not where.
FALL_MAX="${FALL_MAX:-0.1}"

emit() {   # stem eti t2 t3 iter
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@ETI@|$2|g" \
      -e "s|@T2@|$3|g" -e "s|@T3@|$4|g" -e "s|@ITER@|$5|g" config.yaml > "$WORK/$1.yaml"; }
run() { emit "$@"
        "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
          || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.log"; exit 2; }; }

echo "=== ET_eff on an arid fixture ==="
run e1  true  false true  1
run cmp false true  false 1

WORK="$WORK" INP="$INP" PRINT_TOL="$PRINT_TOL" CONS_TOL="$CONS_TOL" FALL_MAX="$FALL_MAX" python3 - <<'PY'
import glob, os, sys
import numpy as np, rasterio
sys.path.insert(0, "..")
from wtm_log import read_log
W, INP = os.environ["WORK"], os.environ["INP"]
print_tol, cons_tol, fall_max = (float(os.environ[k]) for k in ("PRINT_TOL", "CONS_TOL", "FALL_MAX"))
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

rd = lambda f: rasterio.open(f).read(1)
P = rd(f"{INP}/et_eff_t0_precipitation.tif").astype(np.float32)
E = rd(f"{INP}/et_eff_t0_evaporation.tif").astype(np.float32)
LAND = rd(f"{INP}/et_eff_t0_mask.tif") > 0
W0 = rd(f"{INP}/et_eff_t0_starting_wt.tif").astype(float)
ARID = LAND & (E > P)
# The run's own constants, read from what it was given rather than restated: dt and d_ext from the
# arm's config, r from the same. seconds_in_a_year is WTM.cpp's.
import yaml
cfg = yaml.safe_load(open(f"{W}/e1.yaml"))
DT = float(cfg["solver"]["time_step"]["dt"]); DEXT = float(cfg["evaporation"]["extinction_depth"])
R = float(np.float32(cfg["surface_water"]["runoff_ratio"]))   # the ratio vec holds double(float)
SYR = 31536000.0

# AREAS -- a COPY of src/grid_geometry.cpp's cell_size_area, as it stands: row j of the array is
# given the latitude band j cells up from the southern edge. AREA below checks it against the model.
tr = rasterio.open(f"{INP}/et_eff_t0_mask.tif").transform
ny, nx = LAND.shape
mpd = 6371000.0 * np.pi / 180.0
ns, ew = abs(tr.e), tr.a
south = tr.f - ny * ns
def band_area(k):
    latS, latN = np.radians(south + k * ns), np.radians(south + (k + 1) * ns)
    return mpd * ns * (mpd * ew * np.cos(latN) + mpd * ew * np.cos(latS)) / 2.0
AREA = np.array([band_area(j) for j in range(ny)])[:, None] * np.ones((1, nx))

def ramp(w):   # src/et_access_ramp.hpp, etAccessRamp
    u = np.clip((w + DEXT) / DEXT, 0.0, 1.0)
    return np.where(w >= 0.0, 1.0, np.where(w <= -DEXT, 0.0, u * u * u * (u * (6.0 * u - 15.0) + 10.0)))

def table_read_by_step(stem, c):
    """The table step c's build evaluated A at: the supplied initial table at c = 0, else the
    post-groundwater raster written at the start of cycle c."""
    if c == 0: return W0
    f = glob.glob(f"{W}/{stem}_postgw_{c:09d}_*.tif")
    if len(f) != 1: sys.exit(f"expected one post-groundwater raster for {stem} cycle {c}, found {f}")
    return rd(f[0]).astype(float)

G = P.astype(np.float64) / SYR * DT                                    # P * dt, every cell
L = read_log(f"{W}/e1.txt")
c17, c9 = np.array(L.col("exact_budget_residual")), np.array(L.col("total_recharge_added"))
c18, c19 = np.array(L.col("total_evap_removed")), np.array(L.col("recharge_direct"))
c20, c27 = np.array(L.col("runoff_to_surface")), np.array(L.col("infiltration_excess_debited"))
n = len(c18)

# AREA -- the known answer, which does not depend on the water table.
known = (np.where(LAND, G, 0.0) * AREA).sum() + (np.where(~LAND, R * G, 0.0) * AREA).sum()
got0 = c19[0] + c27[0]
check("AREA (the test's cell areas reproduce the model's)", abs(got0 - known) / known < print_tol,
      f"col 19 + col 27 at step 0 = {got0:.12e} vs gross P over land + r P over ocean = {known:.12e}, "
      f"|rel| = {abs(got0 - known) / known:.3e} (tol PRINT_TOL={print_tol})")

# CLASSES -- on the table the LAST step's build read, and on the arid half specifically.
wl = table_read_by_step("e1", n - 1)
n1, nr, n0 = int((wl[LAND] >= 0).sum()), int(((wl < 0) & (wl > -DEXT))[LAND].sum()), int((wl[LAND] <= -DEXT).sum())
npond, nar = int((wl[LAND] > 0).sum()), int(ARID.sum())
check("CLASSES (all three regions of the ramp are populated)",
      min(n1, nr, n0, npond, nar) >= 1,
      f"{n1} land cells at A = 1 ({npond} with standing water), {nr} inside the ramp, {n0} below -{DEXT:g} m, "
      f"{nar} arid land cells (ET > P) -- each must be at least 1")

# BOOKED and ORDER -- cumulative, against the recomputation, at every report.
cet = cie = cieP = 0.0; w_et = w_ie = 0.0; ieP_rel = 0.0
for c in range(n):
    w = table_read_by_step("e1", c)
    et = np.where(LAND, E.astype(np.float64) / SYR * DT * ramp(w), 0.0)
    net = G - et
    cet  += (et * AREA).sum()
    cie  += (np.where(net > 0, R * net, 0.0) * AREA).sum()
    cieP += (np.where(G > 0, R * G, 0.0) * AREA).sum()
    w_et = max(w_et, abs(cet - c18[c]) / abs(c18[c]))
    w_ie = max(w_ie, abs(cie - c27[c]) / abs(c27[c]))
ieP_rel = abs(cieP - c27[-1]) / abs(c27[-1])
check("BOOKED (col 18 is the ET_eff the builds applied, sum ET * A(w) * dt * area over land)", w_et < print_tol,
      f"worst over {n} reports |rel| = {w_et:.3e} (tol PRINT_TOL={print_tol})")
check("ORDER (the runoff ratio acts on P - ET_eff)", w_ie < print_tol,
      f"col 27 vs r * max(0, P - ET_eff), worst over {n} reports |rel| = {w_ie:.3e} (tol PRINT_TOL={print_tol})")
print(f"       [r acting on P alone would book {cieP:.6e} against col 27 = {c27[-1]:.6e}: |rel| {ieP_rel:.3e}]")

# CONSERVES and ONE_DEBIT.
cons = float(np.max(np.abs(c17) / np.abs(c9)))
check("CONSERVES (the exact budget closes with ET_eff booked as evaporation)", cons < cons_tol,
      f"worst |col 17| / col 9 over {n} reports = {cons:.3e} (tol CONS_TOL={cons_tol})")
dep, deb = c20[-1], c27[-1]
rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb))
check("ONE_DEBIT (deposited == debited)", rel < print_tol and deb > 0.0,
      f"col 20 {dep:.12e} vs col 27 {deb:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")

# BOUNDED -- the last year's fall of the arid table, e1 against the no-ramp comparator.
def last_year_fall(stem):
    snaps = sorted(glob.glob(f"{W}/{stem}_0*.tif"))
    steps_per_year = int(round(SYR / DT))
    a, b = rd(snaps[-1 - steps_per_year]).astype(float), rd(snaps[-1]).astype(float)
    return float((a - b)[ARID].mean())
f_e1, f_cmp = last_year_fall("e1"), last_year_fall("cmp")
check("BOUNDED (with the ramp, the arid drawdown stops)", f_e1 < fall_max,
      f"mean fall of the arid table over the last year = {f_e1:.4e} m (tol FALL_MAX={fall_max})")
check("BOUNDED, the comparator (without the ramp it does not)", f_cmp > fall_max,
      f"same quantity, taper 2 with no extinction ramp = {f_cmp:.4e} m (min FALL_MAX={fall_max})")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "ET_EFF TESTS PASSED"
exit $rc

#!/usr/bin/env bash
# ASSUMES: fixed-dt, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# AN OUTLET UNDER model: sequentially_coupled (Andy, 2026-12-27: "If it keeps the old functionality and adds new comparison
# capacity, it grows in its usefulness"). Until 2026-12-27 only model: fully_coupled took a mask with an outlet (2). Now
# the sequentially coupled model takes one too: its surface water runs on the fully coupled model's network of the study area (an
# exit at the outlet at its own ground, the rest of the outline closed; src/WTM.cpp, build_depressions), and
# FillSpillMerge moves it on that network. Its groundwater meets the outlet as the fully coupled model's does (the face
# table, which reads no model). This suite holds the sequentially coupled model to what an outlet means, and to the fully
# coupled model where the two must agree.
#
# THE FIXTURES (make_inputs.py): a valley inside a ring of cells without data, one outlet in the ring, no sea.
#   soslope  no closed depression: the outlet 1 m below the land beside it.
#   sopond   three depressions the closed outline makes: the OUTLET POND (the outlet's ground above the land beside
#            it, so water stands there up to the outlet's level), a bowl, and a TRENCH against the north outline.
#
# THE ARMS, all on one rank at fixed steps:
#   sep_slope, int_slope   soslope, sequentially_coupled and fully_coupled, 100 yr at 0.25-yr steps, a report every 10 yr
#   sep_pond, int_pond     sopond, the same
#   sep_fill               sopond, sequentially_coupled, 0.3 yr at steps of 1/200 yr, a report every step: the outlet pond filling
#   sep_rise               sopond, sequentially_coupled, TRANSIENT to an end state whose outlet ground is 2 m higher, 100 yr
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one:
#   WAYS     every land cell's water leaves through the outlet, none to a sea or over the outline. (1) the hierarchy the
#            sequentially coupled model's FillSpillMerge runs on (labels and flow directions written from it); (2) the startup
#            line that counts each land cell's way out in that same hierarchy (report_ways_out, WTM.cpp); (3) yes: one
#            hierarchy object, counted before its labels are written.
#   TRENCH   water stands in the trench against the closed outline, level, at the end of sep_pond. (1) the outline's
#            closure in the network; (2) the trench cells' water table; (3) the table is what FillSpillMerge leaves
#            where the network let the water stand. Bites: the network of the raster (outline = sea) drains it dry.
#   LEVEL    at every report of sep_fill and at the end of sep_pond: the outlet pond's water is level, and every pond
#            cell whose ground lies below that level is under it. (1) FillDepressions and FillAFullDepression on the
#            outlet pond, whose sill cell lies below the sill; (2) the written table on the pond's cells; (3) yes.
#            SEES: at least one report holds the pond partly full (more than 1 cm of water, more than 1 cm below the
#            outlet), or the partial filling, where FillDepressions acts, was not seen.
#   HOLDS    the outlet's level holds: the full pond stands at the outlet's ground (sep_pond, end), and in sep_rise at
#            the outlet's STARTING ground, though the end state's is 2 m higher. (1) the outlet's level, kept from the
#            starting topography (irf.cpp, UpdateTransientArrays) and read by the network and the face table; (2) the
#            pond's water level; (3) the pond spills at that level, so its surface is it.
#   BOOKS    each arm's books close: |budget_residual| / total_recharge_added at the last report. (1) the losses booked
#            where water leaves; (2) the run log; (3) yes, the residual is made of those columns.
#   BOOKED   where outlet water is booked, by model: the sequentially coupled model's surface water in total_loss_to_ocean (col
#            10) and none in total_loss_over_boundary (col 31); the fully coupled model's the other way round. With no sea
#            each column is all the surface water out. Groundwater out (total_ocean_outflow, col 13) is above 0 in
#            every arm: it is all the outlet's.
#   SAME     sequentially coupled against fully coupled on soslope, at the end: the water table as stored water at every land cell,
#            and the books of the last report (groundwater out; surface water out, cols 10 + 31). (1) both models' whole
#            run; (2) the written tables and the run logs; (3) yes. SAME-PONDS: the same on sopond, where both must
#            have filled every depression to its sill by 100 yr.
#
# THE TOLERANCES ARE PROPOSALS (Andy decides). Not yet run: written 2026-12-27 offline; no number below is measured
# on this suite.
#   LEVEL_TOL   1e-6 m: the coupling tolerance both models are given (config.yaml). A lake that FillSpillMerge
#               spreads is level to rounding; a sill cell left dry under it is off by its depth, 0.03 m or more here.
#   CLOSES_TOL  1e-8 of the recharge: tests/lake_in_solve's, which measured at most 1.2e-11.
#   SAME_TOL    1e-6 m of stored water: tests/lake_in_solve's OUTSIDE_TOL, the sequentially coupled model against the fully
#               coupled one at 40 yr on a filling and spilling lake, measured there 1.5e-09.
#   BOOK_TOL    1e-6 of the last report's recharge, each term (tests/bvp_equals_equilibrium's BOOK_TOL).
#
# TO SHOW EACH BITES (revert one change, rebuild, run; restore):
#   WAYS, TRENCH, SAME-PONDS   src/WTM.cpp build_depressions: take hierarchy_of_raster whatever has_outlet says (the
#                              outline is then sea to the surface water): no "drain through an outlet" line; the trench
#                              dry; the sequentially coupled pond table differs from the fully coupled one.
#   LEVEL                      src/fill_spill_merge.hpp FillDepressions: skip out_cell whatever its ground (as before
#                              2026-12-27): row 4, column 1, the sill cell, stays dry under the filling pond.
#   HOLDS (sep_rise)           src/irf.cpp UpdateTransientArrays: drop the outlet's branch: the pond rises with the
#                              interpolated outlet towards 12.6037 m.
#   BOOKS                      src/fill_spill_merge.hpp MoveWaterIntoPits: drop the booking of water that reaches an
#                              OCEAN cell (`arp.total_loss_to_ocean += ...`, both branches): the outlet's surface water
#                              goes unbooked.
#
# Usage:  tests/sequential_outlet/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/sopond_t1_topography.tif ]] || python3 make_inputs.py >/dev/null
make_work seqoutlet
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
YR=31536000

run_arm() { # $1 stem, $2 model (sequentially_coupled|fully_coupled), $3 region, $4 type, $5 end time, $6 total, $7 dt (s), $8 report (steps)
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@REGION@|$3|" \
      -e "s|@TYPE@|$4|" -e "s|@END@|$5|" -e "s|@TOTAL@|$6|" -e "s|@DT@|$7|" -e "s|@REPORT@|$8|" config.yaml > "$WORK/$1.yaml"
  grep -q '@' "$WORK/$1.yaml" && { echo "SETUP FAILED: $1: unsubstituted token in config"; exit 2; }
  if [ "$2" = sequentially_coupled ]; then
    mv "$WORK/$1.yaml" "$WORK/$1.fully_coupled"
    python3 ../to_model.py sequentially_coupled "surface_water.routing=continuous   # the FillSpillMerge coupling" "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}" \
      < "$WORK/$1.fully_coupled" > "$WORK/$1.yaml" || exit 2
  fi
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== an outlet under model: sequentially_coupled ==="
run_arm sep_slope sequentially_coupled soslope equilibrium t0 100yr $((YR / 4)) 40
run_arm int_slope fully_coupled        soslope equilibrium t0 100yr $((YR / 4)) 40
run_arm sep_pond  sequentially_coupled sopond  equilibrium t0 100yr $((YR / 4)) 40
run_arm int_pond  fully_coupled        sopond  equilibrium t0 100yr $((YR / 4)) 40
run_arm sep_fill  sequentially_coupled sopond  equilibrium t0 0.3yr $((YR / 200)) 1
run_arm sep_rise  sequentially_coupled sopond  transient   t1 100yr $((YR / 4)) 40

export LEVEL_TOL=1e-6 CLOSES_TOL=1e-8 SAME_TOL=1e-6 BOOK_TOL=1e-6
WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
sys.path.insert(0, ".")
from wtm_log import RunLog
import wtm_volume as VOL
import make_inputs as FX
W = os.environ["WORK"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
def snaps(a): return [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))]
land = FX.land
poro = tif("inputs/sopond_porosity.tif")
topo = {r: tif(f"inputs/{r}_t0_topography.tif") for r in ("soslope", "sopond")}
apart = lambda a, b: float(np.abs(VOL.volume_diff(a, b, poro, taper=True))[land].max())
said = lambda a: open(f"{W}/{a}.err", errors="replace").read()
ltol, ctol, stol, btol = (float(os.environ[k]) for k in ("LEVEL_TOL", "CLOSES_TOL", "SAME_TOL", "BOOK_TOL"))
arms = ["sep_slope", "int_slope", "sep_pond", "int_pond", "sep_fill", "sep_rise"]
S = {a: snaps(a) for a in arms}
check("(every arm wrote its reports)", all(len(S[a]) == 11 for a in arms if a != "sep_fill") and len(S["sep_fill"]) == 61,
      ", ".join(f"{a}: {len(v)}" for a, v in S.items()))
if not ok: sys.exit(1)

# ---- WAYS ----
nland = int(land.sum())
ways = {a: re.search(r"surface water: (\d+) land cells drain through an outlet, (\d+) to the sea and (\d+) over a catchment "
                     r"boundary", said(a)) for a in arms}
check("WAYS (every land cell's water leaves through the outlet, none to a sea or over the outline)",
      all(m and int(m.group(1)) == nland and int(m.group(2)) == 0 and int(m.group(3)) == 0 for m in ways.values()),
      ", ".join(f"{a}: {m.group(1)} / {m.group(2)} / {m.group(3)}" if m else f"{a}: NO LINE" for a, m in ways.items())
      + f" (through the outlet / to the sea / over the outline; {nland} land cells)")
pond_said = re.search(r"closed outline: water ponds against it in (\d+) depressions", said("sep_pond"))
print(f"  note startup, sep_pond: {pond_said.group(0) if pond_said else 'no line on ponds against the outline'}")

# ---- TRENCH ----
end = S["sep_pond"][-1]
z = topo["sopond"]
tlev = [z[c] + end[c] for c in FX.TRENCH]
check("TRENCH (water stands in the trench against the closed outline, level)",
      all(end[c] > 0.0 for c in FX.TRENCH) and max(tlev) - min(tlev) < ltol,
      "water depth " + ", ".join(f"{end[c]:.3f}" for c in FX.TRENCH) + f" m; level {min(tlev):.6f} to {max(tlev):.6f} m")

# ---- LEVEL ----
pond = FX.outlet_pond(z)
def lake_of(w):
    """(level, worst spread among the wet pond cells, pond cells below the level that are not under it)."""
    wet = pond & (w > 0.0)
    if not wet.any(): return None, 0.0, 0
    lev = z + w
    level = float(lev[wet].max())
    return level, float(lev[wet].max() - lev[wet].min()), int((pond & (z < level - ltol) & (w <= 0.0)).sum())
rows = [(k, *lake_of(w)) for k, w in enumerate(S["sep_fill"])] + [("pond end", *lake_of(S["sep_pond"][-1]))]
partial = [k for k, lv, sp, dry in rows if lv is not None and lv - z[5, 1] > 0.01 and lv < FX.POND_LEVEL - 0.01]
bad = [(k, lv, sp, dry) for k, lv, sp, dry in rows if lv is not None and (sp > ltol or dry > 0)]
check("LEVEL (the outlet pond is level, and covers every pond cell below its level, at every report)",
      not bad and len(partial) > 0,
      f"{len(rows)} reports, {len(partial)} with the pond partly full (SEES, must be > 0); "
      + ("; ".join(f"report {k}: level {lv:.6f} m, spread {sp:.2e} m, {dry} cells dry under it" for k, lv, sp, dry in bad[:4])
         or "none off"))

# ---- HOLDS ----
outlet_start = z[FX.OUTLET]                                   # the outlet's ground as the model reads it (float32)
outlet_end = tif("inputs/sopond_t1_topography.tif")[FX.OUTLET]
full_lev = lake_of(S["sep_pond"][-1])[0]
rise_lev = lake_of(S["sep_rise"][-1])[0]
check("HOLDS (the full outlet pond stands at the outlet's ground; in the transient arm at the STARTING ground)",
      full_lev is not None and rise_lev is not None and abs(full_lev - outlet_start) < ltol and abs(rise_lev - outlet_start) < ltol,
      f"sep_pond {full_lev} m, sep_rise {rise_lev} m; the outlet at {outlet_start} m at the start, {outlet_end} m in the end state")

# ---- BOOKS and BOOKED ----
L = {a: RunLog(f"{W}/{a}.txt") for a in arms}
res = {a: L[a].last("budget_residual") / L[a].last("total_recharge_added") for a in arms}
check("BOOKS (each arm's books close)", all(abs(v) < ctol for v in res.values()),
      ", ".join(f"{a}: {v:.2e}" for a, v in res.items()) + f" (tol CLOSES_TOL={ctol})")
sw = {a: (L[a].last("total_loss_to_ocean"), L[a].last("total_loss_over_boundary"), L[a].last("total_ocean_outflow")) for a in arms}
booked = all((s > 0.0 and o == 0.0) if a.startswith("sep") else (s == 0.0 and o > 0.0) for a, (s, o, g) in sw.items()) \
    and all(g > 0.0 for s, o, g in sw.values())
check("BOOKED (outlet surface water: col 10 under the sequentially coupled model, col 31 under the fully coupled model; groundwater out col 13 > 0)", booked,
      ", ".join(f"{a}: {s:.4e} / {o:.4e} / {g:.4e}" for a, (s, o, g) in sw.items()) + " m3 (col 10 / col 31 / col 13)")

# ---- SAME ----
def last_report(a, col):
    c = L[a].col(col); return c[-1] - c[-2]
def books(a):
    r = last_report(a, "total_recharge_added")
    return r, last_report(a, "total_ocean_outflow"), last_report(a, "total_loss_to_ocean") + last_report(a, "total_loss_over_boundary")
for case, s, i in (("SAME (soslope: no closed depression)", "sep_slope", "int_slope"),
                   ("SAME-PONDS (sopond: every depression full)", "sep_pond", "int_pond")):
    table = apart(S[s][-1], S[i][-1])
    rs, gs, ss = books(s); ri, gi, si = books(i)
    db = max(abs(gs - gi), abs(ss - si)) / rs
    check(case, table < stol and db < btol,
          f"at 100 yr {table:.2e} m of stored water (tol SAME_TOL={stol}); last report, groundwater out {gs:.6e} / {gi:.6e}, "
          f"surface water out {ss:.6e} / {si:.6e} m3, worst {db:.2e} of the recharge (tol BOOK_TOL={btol}); for the record "
          f"at 10 yr {apart(S[s][1], S[i][1]):.2e} m")
print("PASS: an outlet under model: sequentially_coupled" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "SEQUENTIAL OUTLET TESTS PASSED"; exit 0; }
echo "SEQUENTIAL OUTLET TESTS FAILED"; exit 1

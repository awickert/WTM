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
#   LEVEL    at every report of sep_fill and sep_pond: the outlet pond's water is level within LEVEL_TOL, and no pond
#            cell whose ground lies more than LEVEL_TOL below that level is dry. (1) FillDepressions and
#            FillAFullDepression on the outlet pond, whose sill cell lies below the sill; (2) the written table on the
#            pond's cells; (3) the written table is the table of record, which carries FillSpillMerge's lake through the
#            solve's count of stored water: level to 5.6e-07 m when full, within 3.6e-04 m while filling (below).
#            SEES: at least one report holds the pond partly full (more than 1 cm of water, more than 1 cm below the
#            outlet), or the partial filling, where FillDepressions acts, was not seen.
#   HOLDS    the outlet's level holds. An IDENTITY: sep_rise, whose end state raises the outlet's ground 2 m and nothing
#            else, ends on the table of sep_pond, bit for bit, because the outlet keeps its starting level; and the full
#            pond stands within LEVEL_TOL of that starting ground. (1) the outlet's level, kept from the starting
#            topography (irf.cpp, UpdateTransientArrays) and read by the network and the face table; (2) the two
#            written tables, and the pond's level; (3) yes.
#   BOOKS    each arm's books close: |budget_residual| / total_recharge_added at the last report. (1) the losses booked
#            where water leaves; (2) the run log; (3) yes, the residual is made of those columns.
#   BOOKED   where outlet water is booked, by model: the sequentially coupled model's surface water in total_loss_to_ocean (col
#            10) and none in total_loss_over_boundary (col 31); the fully coupled model's the other way round. With no sea
#            each column is all the surface water out. Groundwater (total_ocean_outflow, col 13), all the outlet's,
#            leaves on soslope (> 0). On sopond it ENTERS (< 0, printed, not asserted): that outlet stands 0.54 m above
#            the land beside it, a fixed head over the pond's floor (-2.79e+03 m3 sequentially coupled, -2.59e+03 fully coupled over
#            100 yr, Agate job 11427282).
#   SAME     sequentially coupled against fully coupled on soslope, at the end: the water table as stored water at every land cell,
#            and the books of the last report (groundwater out; surface water out, cols 10 + 31). (1) both models' whole
#            run; (2) the written tables and the run logs; (3) yes.
#   SAME-PONDS (XFAIL, measured, printed every run) the same on sopond. The two models do NOT agree there (job
#            11427282): 5.371e-03 m of stored water at the bowl's west sill cell (row 5, column 9, ground 11.665 m),
#            which the fully coupled model holds at its ground and the sequentially coupled one 7.46e-03 m below it, and up to
#            3.6e-04 m on the cells beside it; and the full outlet pond stands at the outlet's level, 10.6036997 m,
#            in the fully coupled model and 7.7e-06 m below it in the sequentially coupled one, with 1.19 m3/yr of groundwater coming
#            in through the outlet. THE CAUSE OF THE SILL DIFFERENCE (measured 2026-12-29 on 30094f78, Agate jobs
#            11553155, 11553282-4, 11553709; WTM-data/handoffs/2026-12-29_sopond_sill_trace.md): the sequentially
#            coupled model counts that cell's water by two laws. FillSpillMerge refills the leaking sill cell to its
#            ground every step and counts what it placed with its sharp corner; the solve's smoothed corner holds
#            0.5 s (1 - phi) = 3.75e-03 m at the ground, so the solve rests 7.4559e-03 m below it. The difference
#            scales with the smoothing width s (5.39e-04 to 4.85e-02 m at s from 0.001 to 0.1 m), does not move with
#            100 times tighter tolerances, and shrinks as the step shortens; the fully coupled model holds the cell
#            at its ground to 7.1e-15 m at every step, width, tolerance and start tried. So the check cannot pass
#            while the two laws stand. The 7.7e-06 m at the outlet pond is NOT EXAMINED. The bowl is no outlet's:
#            whether the same sill difference appears without an outlet is NOT MEASURED. The check fails the day the
#            two agree (XPASS), so that it is promoted.
#
# THE TOLERANCES, ACCEPTED by Andy on 2026-12-29 as they stand; measured on Agate job 11427282 (build d12dc13c):
#   LEVEL_TOL   0.01 m, the storage law's smoothing at the surface (solver.smoothing.storativity_surface): the table of
#               record carries the lake through that count. Measured: 3.572e-04 m among the wet pond cells while the
#               pond fills (1.582e-04 among those more than 1 cm deep; mechanism NOT MEASURED), 5.623e-07 m full;
#               the full pond 7.7e-06 m below the outlet. A sill cell left dry under the lake is off by its depth: 0.03
#               m or more here. (Written offline at 1e-6 m, the coupling tolerance; that was a guess and failed.)
#   CLOSES_TOL  1e-8 of the recharge: tests/lake_in_solve's. Measured here at most 7.16e-09 (sep_fill).
#   SAME_TOL    1e-6 m of stored water: tests/lake_in_solve's OUTSIDE_TOL. Measured on soslope 8.74e-11.
#   BOOK_TOL    1e-6 of the last report's recharge, each term. Measured on soslope 1.93e-11.
#
# TO SHOW EACH BITES (revert one change, rebuild, run; restore):
#   WAYS, TRENCH               src/WTM.cpp build_depressions: take hierarchy_of_raster whatever has_outlet says (the
#                              outline is then sea to the surface water): no "drain through an outlet" line; the trench
#                              dry.
#   LEVEL                      src/fill_spill_merge.hpp FillDepressions: skip the sill cell whatever the level it is
#                              visited at (as before 2026-12-27): row 4, column 1, the sill cell, stays dry under the
#                              filling pond. (With the fallback at the cell's ground too, as before a2986c22, sep_fill
#                              does not end: the hang of Agate jobs 11425341 and 11426249.)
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

export LEVEL_TOL=0.01 CLOSES_TOL=1e-8 SAME_TOL=1e-6 BOOK_TOL=1e-6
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
rows = [(f"fill {k}", *lake_of(w)) for k, w in enumerate(S["sep_fill"])] + [(f"pond {k}", *lake_of(w)) for k, w in enumerate(S["sep_pond"])]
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
same_table = float(np.abs(S["sep_rise"][-1] - S["sep_pond"][-1])[land].max())
check("HOLDS (the transient arm, its outlet 2 m higher in the end state, ends on the equilibrium arm's table; the full pond at the outlet's starting ground)",
      same_table == 0.0 and full_lev is not None and abs(full_lev - outlet_start) < ltol,
      f"sep_rise against sep_pond, largest difference {same_table:.2e} m (must be 0); pond {full_lev} m (sep_rise {rise_lev} m), "
      f"the outlet at {outlet_start} m at the start, {outlet_end} m in the end state (tol LEVEL_TOL={ltol})")

# ---- BOOKS and BOOKED ----
L = {a: RunLog(f"{W}/{a}.txt") for a in arms}
res = {a: L[a].last("budget_residual") / L[a].last("total_recharge_added") for a in arms}
check("BOOKS (each arm's books close)", all(abs(v) < ctol for v in res.values()),
      ", ".join(f"{a}: {v:.2e}" for a, v in res.items()) + f" (tol CLOSES_TOL={ctol})")
sw = {a: (L[a].last("total_loss_to_ocean"), L[a].last("total_loss_over_boundary"), L[a].last("total_ocean_outflow")) for a in arms}
booked = all((s > 0.0 and o == 0.0) if a.startswith("sep") else (s == 0.0 and o > 0.0) for a, (s, o, g) in sw.items()) \
    and all(sw[a][2] > 0.0 for a in ("sep_slope", "int_slope"))
check("BOOKED (outlet surface water: col 10 under the sequentially coupled model, col 31 under the fully coupled model; groundwater out col 13 > 0 on soslope; "
      "on sopond it enters, not asserted)", booked,
      ", ".join(f"{a}: {s:.4e} / {o:.4e} / {g:.4e}" for a, (s, o, g) in sw.items()) + " m3 (col 10 / col 31 / col 13)")

# ---- SAME ----
def last_report(a, col):
    c = L[a].col(col); return c[-1] - c[-2]
def books(a):
    r = last_report(a, "total_recharge_added")
    return r, last_report(a, "total_ocean_outflow"), last_report(a, "total_loss_to_ocean") + last_report(a, "total_loss_over_boundary")
for case, s, i, xfail in (("SAME (soslope: no closed depression)", "sep_slope", "int_slope", False),
                          ("SAME-PONDS (sopond: every depression full)", "sep_pond", "int_pond", True)):
    table = apart(S[s][-1], S[i][-1])
    rs, gs, ss = books(s); ri, gi, si = books(i)
    db = max(abs(gs - gi), abs(ss - si)) / rs
    agree = table < stol and db < btol
    d = np.abs(VOL.volume_diff(S[s][-1], S[i][-1], poro, taper=True)); d[~land] = 0
    r, c = divmod(int(np.argmax(d)), d.shape[1])
    detail = (f"at 100 yr {table:.2e} m of stored water, largest at row {r}, column {c} (tol SAME_TOL={stol}); last report, "
              f"groundwater out {gs:.6e} / {gi:.6e}, surface water out {ss:.6e} / {si:.6e} m3, worst {db:.2e} of the recharge "
              f"(tol BOOK_TOL={btol}); for the record at 10 yr {apart(S[s][1], S[i][1]):.2e} m")
    if not xfail:
        check(case, agree, detail)
    elif agree:
        check(case + " XPASS: the two models now agree here; promote this to an assertion", False, detail)
    else:
        print(f"  xfail KNOWN {case}: {detail} (Agate job 11427282: 5.371e-03 m at row 5, column 9, the bowl's west sill)")
print("PASS: an outlet under model: sequentially_coupled" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "SEQUENTIAL OUTLET TESTS PASSED"; exit 0; }
echo "SEQUENTIAL OUTLET TESTS FAILED"; exit 1

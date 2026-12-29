#!/usr/bin/env bash
# ASSUMES: model-equivalence, surface-water-routing, phreatic-et   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE TIME-STEPPING MODEL AT EQUILIBRIUM MUST EQUAL THE BVP (Andy Wickert, 2026-12-26: "consider whether you
# can create special cases in which our time variable solution should go to equilibrium and therefore equal our
# boundary value problem solution").
#
#   run.sh [<wtm.x>] [--ladder]
#
# AN IDENTITY, NOT A REFERENCE. With the same physics and the same lakes, the equilibrium of the time-stepping run
# (model: fully_coupled, run.type: equilibrium, config_eq.yaml) and the BVP (model: bvp, config_bvp.yaml)
# are the same mathematical object, so nothing is stored: each case is run both ways and the two answers are held to
# each other. compare.py has the cases and the fixtures' list; make_inputs.py says what each landscape isolates.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one:
#   TABLE  the largest difference in WATER VOLUME, |V(wtd_eq) - V(wtd_bvp)|, over the land cells (wtm_volume,
#          the fully coupled model's storage law; the head difference is printed beside it). (1) the table each solve
#          settles, whose stopping tests are in water; (2) the table each writes; (3) yes: the written table is the
#          solved one.
#   BOOKS  with no lake, the time run's last report against the BVP budget, each term over the recharge:
#          groundwater out net of the edge inflow, surface water out against seepage, evaporation. (1) the fluxes each
#          solve's cells exchange; (2) the run log's sums and the BVP budget line; (3) each is the solve's own sum
#          of its cells' fluxes, so yes for the terms each model books; the time run's are over its last report.
#   LADDER (--ladder) the TABLE gap at three tolerance levels (compare.py LEVELS): noise falls with the tolerances,
#          a defect stays (Andy's rule, "noise scales, a defect plateaus"). Asserted: a passing case's tight gap is
#          below its loose one. Run on demand: it is three times the work.
#
# CASE NAMES. Since 2026-12-27 a lake case is named <fixture>_<arm> (compare.py CASES); the Agate jobs cited below ran
# under the earlier names (two_wet, spill_noet_spill, ...; CHANGELOG lists old -> new).
#
# The bounds are PROPOSALS (Andy decides), from Agate jobs 11269139 (the ladder) and 11269140-11269143 (the bites),
# build of fork-master ee8103ec + this suite (b22cc8c4), every number a difference of stored water:
#   GAP_TOL   1e-7 m of water. The largest tight gap of a case that agrees is 8.105e-09 m (two_bowls_wet; et_runoff
#             5.986e-09), 12 times under it; the smallest gap a broken BVP term made on a case that agrees is
#             6.133e-07 m (an arithmetic face mean, seep), 6 times over it. (In head the bound was 1e-6 m, from
#             2.395e-08 and 2.453e-06 m: carried over to water unchanged it would have let that bite pass on seep.)
#   BOOK_TOL  1e-6 of the recharge, each term of the books. The largest measured is 6.9e-09 (outlet, groundwater out).
#
# THE BITES (each one line in the BVP path of src/transient_groundwater.cpp, the time path untouched; jobs
# 11269140-11269143, largest difference in water at the tight level):
#   no evaporation in the BVP residual   the BVP solve no longer converges on et_runoff, hetero,
#                                           bowl_open_water_et_* and bowl_unequal_cells_wet; two_bowls_wet 1.606e-01 m
#   no runoff share in the BVP recharge  et_runoff 1.339e-01 m
#   arithmetic face mean, BVP path       every case: seep 6.133e-07, deep 1.019e-05, latlon 6.364e-05 m, outlet
#                                           4.319e-02 m; hetero's BVP solve no longer converges
#   one cell's area for every cell          latlon 1.928e-02 m, bowl_unequal_cells_wet 2.635e-02 m, deep 5.627e-06 m
#
# A LAKE AT A FLAT SILL (bowl_spilling_flat_sill: the sill's side of the bowl is a column of 7 cells with the ground
# at the full lake's level, 12.000 m). The time run's rest there: the lake stands at that ground and gives its whole
# surplus to the 7 cells as one even sheet (4.350660 m/yr), each resting 0.76 to 1.36 m below its ground. Four starts
# agree on it to 4.968133e-10 m (Agate job 11442341; before 2026-12-28, branch flat-at-level, they settled
# 1.616424e-01 m apart, job 11330012). The BVP has no lake budget, so what the lake hands that ground must be GIVEN
# to it, as the lake's level is. The case bowl_spilling_flat_sill_atground_sheet (compare.py, sheet=True) does that:
# the BVP given the lake's level AND the lake's give (the time run's own sheet, added to the precipitation of the 7
# cells) must equal the time run, an ordinary case held to GAP_TOL. Measured 1.262e-07, 5.785e-09 and 1.075e-08 m of
# water at the loose, mid and tight levels (jobs 11506474, 11506851). Its floor, about 1e-8 m, is the precipitation
# raster's float32 (the sheet rounded by up to 2.4e-07 m/yr). It asserts that the ground around a lake that feeds its
# level ground is the BVP's ground; the size of the give it takes from the run.
# RETIRED 2026-12-29 (Andy): bowl_spilling_flat_sill_spill and bowl_spilling_flat_sill_full, carried as expected
# failures from 2026-12-26. They asked the BVP to hold the 7 cells at the lake's level (bvp.lakes: spill, full), a
# state this model's lake cannot supply: 3.438e-01 m of water from the time run at every tolerance (job 11442339);
# started FROM the BVP's spill answer the time run does not stay, and returns to its own rest (1.950040e-09 m from the
# run from saturation, job 11504651); and by its own books the lake has 4.996602e+05 m3/yr where the held cells need
# 5.768383e+05. (How much seepage the model sends the lake decides that, and east of the bowl it is a tie order: by
# steepest descent the lake would have 3.21e+04 m3/yr to spare.) The whole record: benchmark/BVP_DESIGN.md and
# benchmark/flat_at_level_checks.
#
# NO CASE IS CARRIED AS AN EXPECTED FAILURE NOW. EXPECT below is empty and its XFAIL / XPASS handling is kept for the
# next one: a case listed there has its gap measured and printed each run, is never loosened, and the suite FAILS the
# day it agrees (XPASS), so that it is promoted to an assertion.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="$(readlink -f ../../build/wtm.x)"; LADDER=0
for a in "$@"; do case "$a" in --ladder) LADDER=1 ;; *) WTM="$a" ;; esac; done
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
python3 make_inputs.py > /dev/null
make_work sse
export OMP_NUM_THREADS=1
GAP_TOL="${GAP_TOL:-1e-7}"
BOOK_TOL="${BOOK_TOL:-1e-6}"
LEVEL=tight; [ $LADDER -eq 1 ] && LEVEL=all
python3 compare.py "$WTM" "$WORK" --level "$LEVEL" | tee "$WORK/sse.txt"
GAP_TOL="$GAP_TOL" BOOK_TOL="$BOOK_TOL" python3 - "$WORK/sse.txt" "$LADDER" <<'PY'
import os, sys
gap_tol, book_tol = float(os.environ["GAP_TOL"]), float(os.environ["BOOK_TOL"])
ladder = sys.argv[2] == "1"
# EXPECT: the cases measured to DISAGREE, with why. NONE NOW: the two arms of bowl_spilling_flat_sill that were here
# (spill, full) were retired 2026-12-29, the header says why. What follows is how that fixture and bowl_land_et came
# to be two.
# HISTORY. bowl_land_et was first the bowl with no evaporation (the fixture now kept as bowl_spilling_flat_sill), which
# fills to its sill and spills; its spill side is a column of cells with the ground exactly at the full lake's level
# (12.000 m). There all three of its cases failed (in water 2.278e-01 m wet, 3.295e-01 m spill and full; job 11269139,
# reproduced on fork-master 01406f6a, job 11330012), and the cause was the time model, not the BVP: its equilibrium
# there is not unique, four starts settling up to 0.162 m apart at the rim (job 11330012; 0.163 m, job 11269040).
# NOW bowl_land_et has land evaporation 0.1 m/yr (make_inputs.py; Andy approved it 2026-12-26). The lake settles at
# 11.096 m, 0.9 m below its sill, four starts agree to 2.2e-09 m, and bowl_land_et_wet agrees to 3.821e-11 m (job
# 11330012). It keeps only that wet arm: spill and full would hold the lake at the sill, 12.0 m, against the time run's
# 11.096 m (9.043e-01 m of water, job 11331119), two answers to two different problems. The land evaporation does not
# resolve the spilling case; it lowers the lake off its sill (benchmark/BVP_DESIGN.md, the sweep).
EXPECT = {}
# ET MUST ACT on the cases whose fixture is given land evaporation for what it does (bowl_land_et: make_inputs.py), or
# they no longer test what make_inputs.py says of them. (1) the quantity the code touches: each land cell's evaporation;
# (2) the quantity read: the BVP budget's evaporation (the sum over the cells it does not hold at a lake level) and
# the time run's total_evap_removed over its last report; (3) each is a sum of those cells' rates, none negative on
# bowl_land_et (land 0.1 m/yr, open water 0), so a sum above zero is some land cell evaporating. Both must be.
ET_ACTS = ("bowl_land_et_wet",)
rows = {}
for line in open(sys.argv[1]):
    if not line.startswith("SSE "):
        continue
    t = line.split()
    kv = dict(x.split("=", 1) for x in t[3:])
    rows[(t[1], t[2])] = kv
ok = True
cases = list(dict.fromkeys(c for c, _ in rows))
for c in cases:
    r = rows.get((c, "tight"))
    if r is None or r.get("status") != "RAN":
        print(f"  FAIL  {c}: {r.get('status') if r else 'no tight run'}"); ok = False; continue
    gap = float(r["max"])
    good = gap <= gap_tol
    books = []
    if "gwout_eq" in r and int(r["held"]) == 0:
        rech = float(r["rech_st"])
        for a, b in (("gwout_eq", "gwout_st"), ("swout_eq", "seep_st"), ("evap_eq", "evap_st")):
            books.append((a[:-3], abs(float(r[a]) - float(r[b])) / rech))
        good_books = all(v <= book_tol for _, v in books)
    else:
        good_books = True
    word = "PASS" if (good and good_books) else "FAIL"
    if c in EXPECT:
        word = "XFAIL" if not (good and good_books) else "XPASS"
    if word in ("FAIL", "XPASS"):
        ok = False
    bk = " ".join(f"{n}={v:.1e}" for n, v in books)
    print(f"  {word:5s} {c:30s} largest water difference {gap:.3e} m (bound {gap_tol:g}), median {float(r['median']):.3e}, "
          f"{r['over1mm']} cells over 1 mm, head {float(r['max_head']):.3e} m; books/recharge {bk or '(lake: not compared)'}"
          + (f"  [{EXPECT[c]}]" if c in EXPECT else ""))
    if c in ET_ACTS:
        ev = (float(r.get("evap_st", "nan")), float(r.get("evap_eq", "nan")))
        acts = all(v > 0.0 for v in ev)
        if not acts:
            ok = False
        print(f"  {'PASS' if acts else 'FAIL'}  {c:30s} land evaporation acts: BVP {ev[0]:.6e}, time run {ev[1]:.6e} m3/yr "
              f"(each must be > 0)")
    if ladder:
        g = {lv: float(rows[(c, lv)]["max"]) for lv in ("loose", "mid", "tight")
             if (c, lv) in rows and rows[(c, lv)].get("status") == "RAN"}
        falls = "loose" in g and "tight" in g and g["tight"] < g["loose"]
        lw = "falls" if falls else "does not fall"
        if c not in EXPECT and not falls:
            ok = False
            lw = "FAIL: " + lw
        print(f"        ladder loose/mid/tight: {' / '.join(f'{g[l]:.3e}' for l in g)}  ({lw})")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && { echo "PASS: bvp_equals_equilibrium"; exit 0; }
echo "FAIL: bvp_equals_equilibrium"; exit 1

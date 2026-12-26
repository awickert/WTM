#!/usr/bin/env bash
# THE TIME-STEPPING MODEL AT EQUILIBRIUM MUST EQUAL THE STEADY SOLVE (Andy Wickert, 2026-12-26: "consider whether you
# can create special cases in which our time variable solution should go to equilibrium and therefore equal our
# boundary value problem solution").
#
#   run.sh [<wtm.x>] [--ladder]
#
# AN IDENTITY, NOT A REFERENCE. With the same physics and the same lakes, the equilibrium of the time-stepping run
# (run.type: equilibrium, config_eq.yaml) and the steady boundary-value solve (run.type: steady, config_steady.yaml)
# are the same mathematical object, so nothing is stored: each case is run both ways and the two answers are held to
# each other. compare.py has the cases and the fixtures' list; make_inputs.py says what each landscape isolates.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one:
#   TABLE  the largest difference in WATER VOLUME, |V(wtd_eq) - V(wtd_steady)|, over the land cells (wtm_volume,
#          the integrated model's storage law; the head difference is printed beside it). (1) the table each solve
#          settles, whose stopping tests are in water; (2) the table each writes; (3) yes: the written table is the
#          solved one.
#   BOOKS  with no lake, the time run's last report against the steady budget, each term over the recharge:
#          groundwater out net of the edge inflow, surface water out against seepage, evaporation. (1) the fluxes each
#          solve's cells exchange; (2) the run log's sums and the steady budget line; (3) each is the solve's own sum
#          of its cells' fluxes, so yes for the terms each model books; the time run's are over its last report.
#   LADDER (--ladder) the TABLE gap at three tolerance levels (compare.py LEVELS): noise falls with the tolerances,
#          a defect stays (Andy's rule, "noise scales, a defect plateaus"). Asserted: a passing case's tight gap is
#          below its loose one. Run on demand: it is three times the work.
#
# The bounds are PROPOSALS (Andy decides), from Agate jobs 11269139 (the ladder) and 11269140-11269143 (the bites),
# build of fork-master ee8103ec + this suite (b22cc8c4), every number a difference of stored water:
#   GAP_TOL   1e-7 m of water. The largest tight gap of a case that agrees is 8.105e-09 m (two_wet; et_runoff
#             5.986e-09), 12 times under it; the smallest gap a broken steady term made on a case that agrees is
#             6.133e-07 m (an arithmetic face mean, seep), 6 times over it. (In head the bound was 1e-6 m, from
#             2.395e-08 and 2.453e-06 m: carried over to water unchanged it would have let that bite pass on seep.)
#   BOOK_TOL  1e-6 of the recharge, each term of the books. The largest measured is 6.9e-09 (outlet, groundwater out).
#
# THE BITES (each one line in the STEADY path of src/transient_groundwater.cpp, the time path untouched; jobs
# 11269140-11269143, largest difference in water at the tight level):
#   no evaporation in the steady residual   the steady solve no longer converges on et_runoff, hetero, bowl_* and
#                                           latlon_lake_wet; two_wet 1.606e-01 m
#   no runoff share in the steady recharge  et_runoff 1.339e-01 m
#   arithmetic face mean, steady path       every case: seep 6.133e-07, deep 1.019e-05, latlon 6.364e-05 m, outlet
#                                           4.319e-02 m; hetero's steady solve no longer converges
#   one cell's area for every cell          latlon 1.928e-02 m, latlon_lake_wet 2.635e-02 m, deep 5.627e-06 m
#
# THE LAKE CASES THAT DO NOT AGREE are carried as expected failures (XFAIL, with the gap measured each run), never
# loosened: each is a finding about the two models. The suite FAILS the day one of them agrees (XPASS), so that it is
# promoted to an assertion. EXPECT below lists them with the reason.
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
# EXPECT: the cases measured to DISAGREE, with why. Filled from the measurements (the report on branch steady-vs-time).
# All three on svspill, whose bowl's spill side is a column of cells with the ground exactly at the full lake's level
# (12.000 m). The time run leaves those cells 0.52 to 1.64 m BELOW their ground and feeds them: the steady equation
# evaluated at its settled table is out by +5.0 to +7.1 m/yr there and nowhere else (Agate job 11258885). Given the
# wet cells, the steady run leaves them free (its table LOWER); given spill or full it holds them AT the lake's level
# (HIGHER, by what the time run's table lies below the ground). Build of fork-master ee8103ec (job 11269139): in water
# 2.278e-01 m (wet) and 3.295e-01 m (spill, full), in head 9.112e-01 and 1.303e+00 m; on the build of 68cdbce1,
# before the vendored depression hierarchy, the head gaps were 1.277 and 0.948 m. The same bowl on a tilted plane,
# one sill cell at the lake's level, agrees to 6.4e-12 m of water (spilltilt_*). The gaps are the same at all three
# levels of the ladder: a plateau, not noise.
EXPECT = {
    "spill_wet":   "the time model feeds rim cells at the lake's level that stand below the ground; steady lower",
    "spill_spill": "the same rim cells: steady holds them at the lake's level; steady higher",
    "spill_full":  "the same rim cells: steady holds them at the lake's level; steady higher",
}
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
    print(f"  {word:5s} {c:20s} largest water difference {gap:.3e} m (bound {gap_tol:g}), median {float(r['median']):.3e}, "
          f"{r['over1mm']} cells over 1 mm, head {float(r['max_head']):.3e} m; books/recharge {bk or '(lake: not compared)'}"
          + (f"  [{EXPECT[c]}]" if c in EXPECT else ""))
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
[ $rc -eq 0 ] && { echo "PASS: steady_equals_equilibrium"; exit 0; }
echo "FAIL: steady_equals_equilibrium"; exit 1

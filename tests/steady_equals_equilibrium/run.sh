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
#   TABLE  the largest |h_eq - h_steady| over the land cells. (1) the head each solve settles; (2) the head each writes;
#          (3) yes: the written table is the solved one (wtd = h - z).
#   BOOKS  with no lake, the time run's last report against the steady budget, each term over the recharge:
#          groundwater out net of the edge inflow, surface water out against seepage, evaporation. (1) the fluxes each
#          solve's cells exchange; (2) the run log's sums and the steady budget line; (3) each is the solve's own sum
#          of its cells' fluxes, so yes for the terms each model books; the time run's are over its last report.
#   LADDER (--ladder) the TABLE gap at three tolerance levels (compare.py LEVELS): noise falls with the tolerances,
#          a defect stays (Andy's rule, "noise scales, a defect plateaus"). Run on demand: it is three times the work.
#
# The bounds are PROPOSALS (Andy decides), set from the gaps measured at the tight level (the report on branch
# steady-vs-time has the table):
#   GAP_TOL   1e-6 m, the largest |h_eq - h_steady| a passing case may show
#   BOOK_TOL  1e-6 of the recharge, each term of the books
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
GAP_TOL="${GAP_TOL:-1e-6}"
BOOK_TOL="${BOOK_TOL:-1e-6}"
LEVEL=tight; [ $LADDER -eq 1 ] && LEVEL=all
python3 compare.py "$WTM" "$WORK" --level "$LEVEL" | tee "$WORK/sse.txt"
GAP_TOL="$GAP_TOL" BOOK_TOL="$BOOK_TOL" python3 - "$WORK/sse.txt" "$LADDER" <<'PY'
import os, sys
gap_tol, book_tol = float(os.environ["GAP_TOL"]), float(os.environ["BOOK_TOL"])
ladder = sys.argv[2] == "1"
# EXPECT: the cases measured to DISAGREE, with why. Filled from the measurements (the report on branch steady-vs-time).
EXPECT = {
    # Agate job 11258885 (loose level): 1.277 m, 259 of 435 land cells over 1 mm, the steady table lower everywhere it
    # differs. The steady equation evaluated at the settled table is out by +5.0 to +7.1 m/yr on the seven rim cells
    # whose ground is the full lake's level and whose table is below their ground: the time model feeds them.
    "spill_wet": "a spilling lake: the time model feeds its rim cells at the lake's level (near-lakes, Minneopa)",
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
    print(f"  {word:5s} {c:20s} max |h_eq - h_st| {gap:.3e} m (bound {gap_tol:g}), median {float(r['median']):.3e}, "
          f"{r['over1mm']} cells over 1 mm; books/recharge {bk or '(lake: not compared)'}"
          + (f"  [{EXPECT[c]}]" if c in EXPECT else ""))
    if ladder:
        g = [float(rows[(c, lv)]["max"]) for lv in ("loose", "mid", "tight") if (c, lv) in rows]
        print(f"        ladder loose/mid/tight: {' / '.join(f'{x:.3e}' for x in g)}")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && { echo "PASS: steady_equals_equilibrium"; exit 0; }
echo "FAIL: steady_equals_equilibrium"; exit 1

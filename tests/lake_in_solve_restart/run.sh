#!/usr/bin/env bash
# ASSUMES: fixed-dt, adaptive-dt, restart-equivalence, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A RUN OF THE LAKES IN THE SOLVE, SPLIT IN TWO: with model: fully_coupled, does a run started from a
# snapshot continue the run that wrote it, through a split, a spill and a merge, with groundwater flowing,
# under adaptive steps, on another rank count and under another cut of the grid?
#
# WHY THIS SUITE EXISTS. tests/lake_in_solve's CONTINUES holds one case: fixed steps, one rank, lakes rising.
# tests/restart_continues holds the rest for the FillSpillMerge coupling only. Under the fully coupled model the lakes are
# not carried in the file: the extended FSM settles the standing lakes again from the water table it starts from
# (wtm::LakeStandingMemo), and what the file must carry is the table, the table one step back (table_before)
# and the step controller's memory.
#
# Fixtures, each run whole and as two halves, the second started from the first's last snapshot:
#   fall   tests/lake_in_solve_evaporation's fall arm at 0.25-yr steps, 4 yr against 1 + 3: the snapshot is
#          written while one lake is falling, and the second half splits it.
#   rise   its rise arm at 1-yr steps, 12 yr against 6 + 6: the snapshot is written while B is full and
#          spilling into A, which then fills and merges with it.
#   chains tests/lake_in_solve_ranks' fixture (groundwater flowing, a runoff split, overflow from lake to
#          lake), 6 yr against 2 + 4, at fixed 1-yr steps and with adaptive steps; on 1 rank continued on 4;
#          and on 4 ranks under the equal cut continued on 4 under the land cut. Every arm but CUT runs under
#          the model's default cut, `work`, since 2026-12-24 (tests/CONFIG_BASELINE.md); the bites below were
#          shown under `equal`.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   CARRIES   : the last snapshot's first band is the water table and it carries table_before.
#   CONTINUES : fixed steps, one rank: every band of the final snapshot is the same, split or unbroken, on
#               all three fixtures. An identity. (1) everything a step reads from the step before; (2) every
#               band of the final snapshot; (3) yes: anything not carried shows as a difference.
#   ADAPTIVE  : the same with adaptive steps (chains), to a bound: the split run's clock starts from zero
#               (tests/restart_continues, ADAPTIVE). The run must take other steps than the configured one.
#   RANKS     : written on 1 rank, continued on 4, against the unbroken run on 1 rank (chains).
#   CUT       : written on 4 ranks under the equal cut, continued on 4 under the land cut, against the
#               unbroken run on 1 rank; guard: by the two runs' own RANKTIME lines (output.trace.timing, on in
#               this arm alone) some rank holds another number of cells, or of land cells, in one than in the other.
#   BITES     : the second half started from the water table alone (band 1 of the same snapshot) is NOT the
#               unbroken run, on the chains fixture. Without this CONTINUES could pass on a fixture that carries
#               nothing. Under the fully coupled model the difference is small: table_before is where the first stage's solve
#               starts (a line through the starts of the last two steps), so without it the solves stop at
#               another place within their tolerance, 4.3e-14 m here (tests/lake_in_solve measured 1.3e-10 m on
#               its fixture). CONTINUES is an exact identity, so it sees that.
#   MOVES     : the table moves after every split point (it must, or nothing is tested).
#
# THE BOOKS CONTINUE TOO (2026-12-25; benchmark/minneopa/results.txt, section 60). A continued run's budget baseline is
# the stored volume the writing run ended with: its water table's water and the water in transit
# (ArrayPack::water_in_transit, water owed to the next step that the table of record does not show), both carried by
# the snapshot. Until snapshot version 2 a snapshot did not carry the water in transit, and the second half's books
# were short of it for the whole run: 6253.55 m3 on the chains fixture split at 8 yr (job 11076036; carried as KNOWN
# TRANSIT BOOKS until the fix).
# NOTHING IS IN TRANSIT UNDER THE FULLY COUPLED MODEL (since 99d05143, 2026-12-25, and 6d0bc210, 2026-12-26):
# couple_from_the_solve (WTM.cpp) does not level the table of record, and sets the water in transit to 0 at every
# pass. So where these arms once asked, as a guard, that water be in transit at the split, they now ASSERT THAT NONE
# IS, EXACTLY: a change that puts water in transit again, however little, fails BASELINE and BOOKS. The books of a
# continued run WITH water in transit, under model: sequentially_coupled, are tests/restart_continues' (the same BASELINE and
# BOOKS, tests/restart_books.py).
# WHERE THE SPLIT FALLS (2026-12-25). The arms were placed where water was in transit under the fully coupled model's
# pass rule of that day, measured at every yearly report of the unbroken chains run (job 11081836), m3: at 1e-6 m,
# fixed, 0 0 0 4.1e-01 1.1e-04 1.8e-05 3.0e-01 1.9e-06 ...; adaptive 0 0 0 4.1e-01 0 0 4.272e+01 1.9e-06 ...; at
# tolerance_share 0.01 (here 1e-3 m), fixed, 0 0 0 1.4e-01 1.939e+04 7.1e-05 2.4e-05 ...; adaptive 0 0 0 1.4e-01 0
# 2.1e-05 1.2e-04 1.9e-06 .... They are kept as they were: the fixed arms at tolerance_share 0.01 split at 5 yr, the
# adaptive arm at the fixture's 1e-6 m at 7 yr, and every books arm reports each year, so that the split falls on a
# report. The water in transit at every one of those reports is now 0.
#   BASELINE  : the second half's printed budget baseline is the stored volume the first half ended with, read from
#               the snapshot, EXACTLY; and its water in transit is the snapshot's (tests/restart_books.py has the
#               three questions), which is 0, EXACTLY, on every arm. (1) water_in_transit; (2) the snapshot's
#               water_in_transit and the printed baseline; (3) yes.
#   BOOKS     : the second half's budget_residual at its first report against the unbroken run's change over the same
#               report, within BOOKS_TOL of the report's recharge (tests/restart_books.py); and the run log's water in
#               transit (its column water_in_transit) is 0, EXACTLY, at every report of every books arm, whole run and
#               both halves. (1) water_in_transit; (2) the run log's column, written from it at each report; (3) yes.
#               Until 2026-12-26 the guard asked, at fixed steps, for water in transit at the split far above the
#               bound (1.94e+04 m3 at 5 yr then; 0 since, job 11253517).
#   CHECKED   : the second half's RESTARTCHECK (output.trace.budget): the snapshot's solve table and owed water, leveled
#               with the coupling's own functions, give its band 1 and its water in transit bit for bit.
#
# SHOWN TO BITE 2026-12-24, on Agate, by breaks put one at a time into a throwaway build of the same commit, never
# committed (each switched on by an environment variable, WTM_BITE_*). Without a break the build passes.
#   table_before not taken from the snapshot (WTM.cpp, the restart read): CONTINUES fails on all three fixtures
#     (2.2e-12, 5.7e-14 and 3.7e-12 m), ADAPTIVE fails (1.1e-03 m: the same block carries the step history).
#     Job 11056526.
#   what a rank receives over an overflow link x0.9: CUT fails (1.4e-03 m); RANKS does not (1.2e-13 m): on 4 ranks
#     by cells under the equal cut the table does not show it (tests/lake_in_solve_ranks says the same of its own
#     arms). Job 11056710.
#   2026-12-25, the books: the continued run's baseline taken BEFORE the water in transit is read (the defect, put
#     back by WTM_BITE_BASELINE): BASELINE fails, apart -6.254e+03 m3 (fixed, 1 rank then 4, cut) and -4.982e-01 m3
#     (adaptive); BOOKS fails, -6.254e+03 m3. Job 11077792. The binary before the fix (8f4af4e9): BASELINE and CHECKED
#     fail (no baseline line, no RESTARTCHECK), BOOKS fails (-6.254e+03, -4.945e-01 m3). Job 11077791.
#   2026-12-26, nothing in transit: the build of checks-zero ab971fd1 passes BASELINE and BOOKS (job 11266541: water
#     in transit printed 0 against 0; 0 at the split). With 1e-3 m3 put in transit at every pass (WTM_BITE_TRANSIT in
#     a throwaway build, couple_from_the_solve), BASELINE fails (in transit 0.001 against 0.001: the identity holds,
#     the zero does not) and BOOKS fails (in transit at 45 of 45 reports of 9 runs), though the books' bound does not
#     see it (apart 1.7e-14 to 4.4e-14 of the report's recharge). CHECKED fails too (RESTARTCHECK MISMATCH: the
#     fully coupled model's check rebuilds a transit of 0). Job 11266544.
#
# Usage:  tests/lake_in_solve_restart/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
EV=$(readlink -f ../lake_in_solve_evaporation); CH=$(readlink -f ../lake_in_solve_ranks)
[[ -f "$EV/inputs/fall_start_two_lakes.tif" ]] || ( cd "$EV" && python3 make_inputs.py >/dev/null )
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
make_work lakerestart
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
# AD_TOL: the ADAPTIVE arm's error_tol. 0.1 (the fixture's) sufficed while the estimate drew its line in head, whose
# floor at the surface made the controller shrink; with the line in stored water (2026-12-26, results.txt 61) the
# controller takes the configured 1-yr steps at 0.1 and the arm tests nothing adaptive (its guard fails: steps per
# report (2, 2) three times, laptop 2026-12-26). At 0.01: (2, 2), (6, 2), (17, 2), the split against the unbroken
# run 0.0 m, the suite passes (laptop, one rank, load 3.8). 0.01 is a PROPOSAL.
AD_TOL="${AD_TOL:-0.01}"
AD_SHARE=$(python3 -c "print(f'{1e-6 / $AD_TOL:g}')")   # the coupling tolerance is a share of error_tol: 1e-6 m whatever AD_TOL is
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    max_retries: 15\n    norm: rms|'
last_of() { ls "$WORK/$1"_0*.tif | sort | tail -1; }
go() { # $1 stem, $2 ranks; runs $WORK/$1.yaml
  if [ "$2" -gt 1 ]; then $MPIRUN -n "$2" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
ev() { # $1 stem, $2 region, $3 dt (s), $4 report interval (steps), $5 total, $6 start
  sed -e "s|@INPUTS@|$EV/inputs|g" -e "s|@REGION@|$2|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|$3|" \
      -e "s|@REPORT@|$4|" -e "s|@TOTAL@|$5|" -e "s|@START@|$6|" "$EV/config.yaml" > "$WORK/$1.yaml"
  go "$1" 1
}
ch() { # $1 stem, $2 total, $3 start ("" = the fixture's), $4 fixed|adaptive, $5 ranks, $6 rank cut
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|$6|" \
      -e "s|^  total: \"12yr\".*|  total: \"$2\"|" "$CH/config.yaml" > "$WORK/$1.yaml"
  [ -n "$3" ] && sed -i -e "s|^  initial_water_table: .*|  initial_water_table: '$3'|" "$WORK/$1.yaml"
  [ "$4" = adaptive ] && sed -i -e "$ADAPT" -e "s|^    error_tol: 0.1 .*|    error_tol: $AD_TOL   # the ADAPTIVE arm's: tight enough that the controller takes other steps (see AD_TOL)|" \
      -e "s|^    tolerance_share: 1e-5 .*|    tolerance_share: $AD_SHARE   # x this arm's error_tol = 1e-6 m of water, as the fixture asks for|" "$WORK/$1.yaml"
  case "$1" in cut_*) sed -i "s|^    timing: false.*|    timing: true   # the CUT arm's guard reads the cells each rank holds|" "$WORK/$1.yaml" ;; esac
  go "$1" "$5"
}
echo "=== the lakes in the solve, a run split in two: does the second half continue the first? ==="
FALL="'$EV/inputs/fall_start_lake.tif'"
ev fall_whole fall 7884000 4 4yr "$FALL"
ev fall_h1    fall 7884000 4 1yr "$FALL"
ev fall_h2    fall 7884000 4 3yr "'$(last_of fall_h1)'"
ev rise_whole rise 31536000 2 12yr saturated
ev rise_h1    rise 31536000 2 6yr  saturated
ev rise_h2    rise 31536000 2 6yr  "'$(last_of rise_h1)'"
ch fix_whole 6yr "" fixed 1 work
ch fix_h1    2yr "" fixed 1 work
ch fix_h2    4yr "$(last_of fix_h1)" fixed 1 work
ch ad_whole  6yr "" adaptive 1 work
ch ad_h1     2yr "" adaptive 1 work
ch ad_h2     4yr "$(last_of ad_h1)" adaptive 1 work
ch rk_h2     4yr "$(last_of fix_h1)" fixed 4 work
ch cut_h1    2yr "" fixed 4 equal
ch cut_h2    4yr "$(last_of cut_h1)" fixed 4 land
# BITES: the table alone (band 1 of the same snapshot), written to a file of its own
"$PY" - "$(last_of fix_h1)" "$WORK/table_alone.tif" <<'PY'
import sys
from osgeo import gdal
gdal.UseExceptions()
src = gdal.Open(sys.argv[1])
dst = gdal.GetDriverByName("GTiff").Create(sys.argv[2], src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Float64)
dst.SetGeoTransform(src.GetGeoTransform()); dst.SetProjection(src.GetProjection())
dst.GetRasterBand(1).WriteArray(src.GetRasterBand(1).ReadAsArray()); dst = None
PY
ch alone_h2 4yr "$WORK/table_alone.tif" fixed 1 work
# BASELINE and BOOKS: split where water was in transit until 2026-12-25 (WHERE THE SPLIT FALLS, above): the fixed arms
# at share 0.01 (1e-3 m) at 5 yr, the adaptive arm at 1e-6 m at 7 yr; a report every year.
BK_REPORT='s|^  report_interval: "2".*|  report_interval: "1"   # the books arms: a report every year, so that the split falls on one|'
BK_SHARE='s|^    tolerance_share: 1e-5 .*|    tolerance_share: 0.01   # NOT the default (0.1): the books arms at fixed steps (WHERE THE SPLIT FALLS)|'
bk() { # as ch, then the books arms' settings: $7 = share (0.01, so 1e-3 m) or keep (the fixture's 1e-6)
  local mode=$4 extra=$7
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|$6|" \
      -e "s|^  total: \"12yr\".*|  total: \"$2\"|" -e "$BK_REPORT" "$CH/config.yaml" > "$WORK/$1.yaml"
  [ -n "$3" ] && sed -i -e "s|^  initial_water_table: .*|  initial_water_table: '$3'|" "$WORK/$1.yaml"
  [ "$mode" = adaptive ] && sed -i -e "$ADAPT" "$WORK/$1.yaml"
  [ "$extra" = share ] && sed -i -e "$BK_SHARE" "$WORK/$1.yaml"
  go "$1" "$5"
}
bk bk_whole  10yr "" fixed 1 work share
bk bk_h1      5yr "" fixed 1 work share
bk bk_h2      2yr "$(last_of bk_h1)" fixed 1 work share
bk bka_whole 10yr "" adaptive 1 work keep
bk bka_h1     7yr "" adaptive 1 work keep
bk bka_h2     2yr "$(last_of bka_h1)" adaptive 1 work keep
bk bkr_h2     2yr "$(last_of bk_h1)" fixed 4 work share
bk bkc_h1     5yr "" fixed 4 equal share
bk bkc_h2     2yr "$(last_of bkc_h1)" fixed 4 land share

# TOLERANCES (proposals). ADAPT_TOL is tests/restart_continues' (1e-8, the per-solve water tolerance); RANKS_TOL for
# RANKS and CUT the rank bound of tests/lake_in_solve and tests/lake_in_solve_ranks (1e-7: ten times the per-solve
# water tolerance). BITES_MIN 0: the start from the table alone must differ at all. Measured 2026-12-24 (Agate):
# ADAPTIVE 0.0, RANKS 1.2e-13, CUT 1.7e-12, BITES 4.3e-14.
export ADAPT_TOL=1e-8 RANKS_TOL=1e-7 BITES_MIN=0
# BOOKS_TOL (BOOKS) is tests/lake_in_solve_ranks' REPORT_TOL (1e-10 of the report's recharge), a proposal. Measured
# 2026-12-24 (job 11076036) where nothing was in transit at the split: 2.7e-03 to 7.9e-03 m3 of a report's
# 6.59e+10 m3 of recharge, about 1e-13; the water in transit at 8 yr is 9.5e-08 of it.
export BOOKS_TOL=1e-10
WORK="$WORK" "$PY" - <<'PY'
import glob, os, sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
W = os.environ["WORK"]; ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and bool(cond)
def bands(stem, which=-1):
    ds = gdal.Open(sorted(glob.glob(f"{W}/{stem}_0*.tif"))[which]); out = {}
    for b in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(b); out[band.GetDescription()] = band.ReadAsArray().astype(float)
    return out
def worst(a, b):
    """Largest difference in any band, and the band. A band one side lacks is infinitely different."""
    out = (0.0, "none")
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b: return (float("inf"), k + " (in one file only)")
        x, y = a[k], b[k]
        if (np.isnan(x) != np.isnan(y)).any(): return (float("inf"), k + " (NaN in different cells)")
        d = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        if d > out[0]: out = (d, k)
    return out
whole = {k: bands(f"{k}_whole") for k in ("fall", "rise", "fix", "ad")}
names = list(whole["fix"])
check("CARRIES (band 1 is the water table; the snapshot carries table_before)",
      all(list(w)[0] == "water_table" and "table_before" in w for w in whole.values()), f"bands: {', '.join(names)}")
cont = {k: worst(whole[k], bands(f"{k}_h2")) for k in ("fall", "rise", "fix")}
check("CONTINUES (fixed steps: every band the same, split or unbroken, on all three fixtures)",
      all(d == 0.0 for d, _ in cont.values()),
      ", ".join(f"{k}: {d:.1e} ({b})" for k, (d, b) in cont.items()) + "; must be 0")
moved = {k: float(np.abs(bands(f"{k}_h1")["water_table"] - whole[k]["water_table"]).max()) for k in ("fall", "rise", "fix", "ad")}
check("MOVES (the table moves after each split point, or nothing is tested)", all(v > 0.1 for v in moved.values()),
      ", ".join(f"{k}: {v:.2f} m" for k, v in moved.items()))
at, rt, bm = (float(os.environ[k]) for k in ("ADAPT_TOL", "RANKS_TOL", "BITES_MIN"))
d, b = worst(whole["ad"], bands("ad_h2"))
import re
took = [(int(n), int(m)) for n, m in re.findall(r"adaptive dt: (\d+) steps \(\d+ rejected\) to cover \S+ s \(fixed would be (\d+)\)",
                                                 open(f"{W}/ad_whole.err", errors="replace").read())]
check("ADAPTIVE (adaptive steps: split against unbroken, to a bound; the run took other steps than the configured one)",
      d < at and any(n != m for n, m in took), f"{d:.2e} m ({b}) (tol ADAPT_TOL={at}); steps per report against fixed: {took}")
d, b = worst(whole["fix"], bands("rk_h2"))
check("RANKS (written on 1 rank, continued on 4)", d < rt, f"{d:.2e} m ({b}) (tol RANKS_TOL={rt})")
sys.path.insert(0, "..")
import restart_books as RB   # held, cells: the cells each rank of a run holds
a, c = RB.held(W, "cut_h1"), RB.held(W, "cut_h2")
d, b = worst(whole["fix"], bands("cut_h2"))
check("CUT (written on 4 ranks under the equal cut, continued on 4 under the land cut)",
      len(a) == len(c) == 4 and a != c and d < rt,   # the ranks hold other cells, whatever the cuts are called
      f"ranks that hold {RB.cells(a)} cells (land cells), then {RB.cells(c)}: {d:.2e} m ({b}) (tol RANKS_TOL={rt})")
d = float(np.abs(whole["fix"]["water_table"] - bands("alone_h2")["water_table"]).max())
check("BITES (started from the water table alone, the second half is NOT the unbroken run)", d > bm,
      f"{d:.2e} m from the unbroken run (must exceed BITES_MIN={bm})")
# ---- BASELINE, BOOKS, CHECKED ----
bt = float(os.environ["BOOKS_TOL"])
arms = {"fixed": ("bk_whole", "bk_h1", "bk_h2"), "adaptive": ("bka_whole", "bka_h1", "bka_h2"),
        "1 rank then 4": ("bk_whole", "bk_h1", "bkr_h2"), "equal cut then land cut": ("bk_whole", "bkc_h1", "bkc_h2")}
base = {k: RB.baseline(W, a[1], a[2]) for k, a in arms.items()}
check("BASELINE (chains split at 5 yr, fixed, and 7 yr, adaptive: the second half's budget baseline is the stored volume the first half "
      "ended with, exactly; nothing in transit at the split, exactly)",
      all(e and t == 0.0 for e, _, t in base.values()),
      "; ".join(f"{k}: {d}" for k, (_, d, _) in base.items()) + "; the snapshot's water in transit must be exactly 0")
bk = {k: RB.books(W, *a) for k, a in arms.items()}
from wtm_log import RunLog
stems = sorted({s for a in arms.values() for s in a})
transit = {s: [t for t in RunLog(f"{W}/{s}.txt").col("water_in_transit") if t != 0.0] for s in stems}
reports = sum(len(RunLog(f"{W}/{s}.txt").col("water_in_transit")) for s in stems)
check("BOOKS (chains split at 5 yr, fixed, and 7 yr, adaptive: the second half's budget_residual at its first report against the unbroken "
      "run's change; nothing in transit at any report, exactly)",
      all(abs(ap) < bt * r for ap, r, _ in bk.values()) and all(t == 0.0 for _, _, t in bk.values())
      and reports > 0 and not any(transit.values()),
      "; ".join(f"{k}: apart {ap:.3e} m3 = {abs(ap) / r:.1e} of the report's recharge, in transit at the split {t:.6e} m3"
                for k, (ap, r, t) in bk.items()) + f" (tol BOOKS_TOL={bt}); water in transit nonzero at "
      f"{sum(len(v) for v in transit.values())} of {reports} reports of {len(stems)} runs "
      f"(largest {max((abs(t) for v in transit.values() for t in v), default=0.0):.3e} m3; must be 0)")
said = {k: re.search(r"^RESTARTCHECK .*$", open(f"{W}/{a[2]}.err", errors="replace").read(), re.M) for k, a in arms.items()}
check("CHECKED (each second half: its snapshot's solve table and owed water, leveled, give band 1 and the water in transit)",
      all(m and m.group(0).startswith("RESTARTCHECK agrees") for m in said.values()),
      "; ".join(f"{k}: {m.group(0)[:150] if m else 'NO RESTARTCHECK LINE'}" for k, m in said.items()))
print("PASS: a run of the lakes in the solve split in two continues the run that wrote the snapshot" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE RESTART TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE RESTART TESTS FAILED"; exit 1

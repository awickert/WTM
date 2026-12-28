#!/usr/bin/env bash
# ASSUMES: fixed-dt, dt-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# LAKES SET BY EVAPORATION, IN THE SOLVE: with model: fully_coupled, does a lake whose level is set by
# evaporation follow the exact path its water budget gives, through filling, spilling and merging, and
# through falling and splitting, and come to rest where that budget says?
#
# WHY THIS SUITE EXISTS. Lakes whose size evaporation sets are what the lake method was built for
# (benchmark/marginal_lake_evaporation/path_in_solve), but tests/lake_in_solve has precipitation far
# above evaporation, so its lakes only rise, and until this suite no model-level test had a lake fall,
# or split at the saddle between two basins.
#
# The fixture (make_inputs.py): two bowls in a closed rim, no outlet. The ground holds its own water
# (conductivity 1e-10 m/s), so every lake is set by precipitation, land evaporation and open-water
# evaporation alone. Then everything about the lakes can be worked out from the inputs without the
# model (expect.py): between events every rate is constant and a level is a straight line in time, so
# track_two_bowls() follows both bowls event by event, exactly, by the rules src/extended_fsm.hpp
# states; and rest_level() says where each lake stops. Three kinds of arm, 40 yr each, one report per
# 4 yr, at fixed steps of 4 and 0.25 yr (and 1 yr for the first two):
#   rise   from a saturated start the bowls fill; B reaches the saddle and runs into A; they merge,
#          and the one lake comes to rest above the saddle.
#   fall   from one lake at 59.5 m the lake falls to the saddle, splits, and each part comes to rest
#          below the saddle at its own level.
#   two    the fall's forcing from a lake in each bowl at 58.0 m: they fall to the same rest with no
#          split. The control that says where a fault in `fall` lies.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether
# they are one object:
#   SEES    : the runs did what the suite is for. rise: fills to a sill and merges are reported, and
#             the lake ends as one level above the saddle; fall: splits are reported, and the bowls end
#             at two levels below the saddle; two: no split, and two levels below the saddle throughout.
#             (1) the extended FSM's event counters and the lake levels; (2) the end-of-run report line and the
#             water table at the pits; (3) yes.
#   TRACK   : at every report each bowl's level is where track_two_bowls() puts it. (1) the level the
#             extended FSM leaves at the end of each step; (2) topography + water table at each pit; (3) yes.
#             The expectation is made from the inputs alone.
#   REST    : every lake's final level is the ground rest_level() names: rise 58.7481 m (one lake), fall
#             and two 53.3941 m (A) and 55.3941 m (B). Same objects as TRACK; a separate check because it
#             holds even where TRACK does not (below).
#   STILL   : the lakes are at rest: the last two reports hold the same water over both catchments, cell by
#             cell, and over the last report the catchments together store nothing, as a share of the rain on
#             them. Without it REST could pass on a lake passing through that level. (1) storage; (2) the
#             snapshots, over `basin` (the catchments: the rim left out) in both measures; (3) yes. (The
#             second measure read BUDGETTRACE d_stor_acc over all land, rim included, until 2026-12-26; LEDGER
#             holds d_stor_acc to the state, so the snapshots read the same object, and they can be taken over
#             the catchments alone.)
#   PARTIAL : at rest the ground the lake stands on evaporates at a partial rate: the evaporation per
#             year (BUDGETTRACE d_evap) lies strictly inside that ground's span [F(k-1), F(k)]. (1) the
#             stage's booked evaporation, the sum of the extended FSM's two parts (transient_groundwater.cpp);
#             (2) d_evap; (3) yes. At rest d_evap must equal the supply if the books are right, so this
#             says that the books are right AND the supply falls inside the span (the fixture's margin).
#   SAME    : the whole water table, as stored water at every land cell, is the same at steps of 4, 1
#             and 0.25 yr at every report. (1) the lakes and the ground through each stage; (2) the
#             snapshots; (3) yes.
#   LEDGER  : every step's ledger closes, and the solver's accumulated storage change equals the one
#             recomputed from the state (tests/budget_step_ledger's two checks); nothing is reported
#             DROPPED; no call of the extended FSM ran out of its guard. (1) the accumulators; (2) BUDGETTRACE; (3) yes.
#   CLOSES  : the water budget closes at every report and cumulatively. (1)(2) the run log's
#             budget_residual; (3) yes.
#
# A FAULT THIS SUITE FOUND, AND ITS REPAIR (2026-12-24). When the fall arm's lake split, the model gave
# the two bowls other volumes than the exact split: at 0.25-yr steps A stood 1.05e-03 m high and B
# 1.72e-03 m low right after it, and the offsets then stayed as each bowl fell on its own (2.1e-04 m at
# 1/16 yr, 1.7e-03 m at 0.5 yr: not in proportion to the step, because the error was set by where the
# split fell within its step). Stage 2 of TR-BDF2 carried C2 x each lake cell's change of stored water
# from stage 1, and that change held what stage 1's merged lake moved between the bowls; after the split
# it reached each bowl as its own inflow (benchmark/minneopa/results.txt, section 51). Now a lake cell
# carries its own stage-1 inflow (trbdf2::lake_stage2_carried), and the fall arms are on the exact line
# as the others are. Until the repair TRACK and SAME on the fall arms were held as an expected failure
# (KNOWN SPLIT); they are plain checks now.
#
# SHOWN TO BITE 2026-12-24, on Agate (job 11056526), by breaks put one at a time into a throwaway build of the
# same commit, never committed (each switched on by an environment variable, WTM_BITE_*), and by changes of
# input or expectation in a copy of this suite. Without a break the build passes the suite as the real one does.
#   open-water evaporation x1.1 in the lake network: SEES rise (the lake stops at the saddle), TRACK (8.8e-01 m)
#     and REST (5.1e-01 m) fail.
#   no split (a merged lake's split level set to minus infinity): SEES fall fails (0 splits). REST still passes.
#   evaporation booked x(1 + 1e-5): LEDGER (1.6e-05) and CLOSES (1.0e-05) fail; booked x1.2: PARTIAL fails too
#     (5.38 of the span), job 11055940.
#   storage change accumulated x(1 + 1e-5): LEDGER fails, |acc - state| 2.7e+10 eps (job 11055941).
#   STILL read at 8 yr instead of at the end: fails, 2.0 m of water moved (job 11055942).
#   the rise arms given the fall's forcing: SEES rise fails, 0 fills and 0 merges (job 11055942).
#   the carried term put back as it was before the repair (a lake cell carries its change of stored water
#     into stage 2): TRACK fails on the split arms (2.7e-02 m at 4 yr, 8.8e-03 at 1 yr, 1.5e-03 at 0.25 yr)
#     and SAME too (2.53e-02 and 7.31e-03 m), job 11060294.
#
# Usage:  tests/lake_in_solve_evaporation/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/fall_start_two_lakes.tif ]] || python3 make_inputs.py >/dev/null
make_work lakeevap
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/lake_in_solve_evaporation/config.yaml.
run_arm() { # $1 stem (rise_* | fall_* | two_*), $2 dt in seconds, $3 report interval in steps (one report per 4 yr)
  local region=fall start
  case "$1" in
    rise_*) region=rise; start=saturated ;;
    fall_*) start="'$(readlink -f inputs)/fall_start_lake.tif'" ;;
    two_*)  start="'$(readlink -f inputs)/fall_start_two_lakes.tif'" ;;
  esac
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@REGION@|$region|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" -e "s|@TOTAL@|40yr|" -e "s|@START@|$start|" config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== lakes set by evaporation, in the solve: on the exact path, and at rest where their budget says? ==="
for r in rise fall; do
  run_arm ${r}_dt4    126144000  1
  run_arm ${r}_dt1     31536000  4
  run_arm ${r}_dt0p25   7884000 16
done
run_arm two_dt4    126144000  1
run_arm two_dt0p25   7884000 16

# TOLERANCES, each with the measurement it was set against (2026-12-24, Agate). All are my choice (proposals).
# TRACK_TOL: |level - track_two_bowls()| (m) at a pit, any report. Measured 6.2e-08 (rise), 2.7e-07 (two) and
#   1.5e-07 (fall, after the repair; job 11059917); the miss grows slowly with the years (why has not been
#   measured). Before the repair the split arms missed by 1.5e-03 (0.25 yr) to 2.7e-02 (4 yr).
export TRACK_TOL=1e-5
# REST_TOL: |final level - the ground rest_level() names| (m). Measured 2.8e-14.
export REST_TOL=1e-6
# STILL_TOL: stored water (m) over both catchments between the last two reports, cell by cell; and the stored water
#   the catchments gained or lost over the last report, summed, as a share of the rain on them. Measured 0.0 and 7.2e-09
#   (the second as |d_stor_acc| / d_rech over the last four steps, rim included, before 2026-12-26). THE RIM IS LEFT OUT
#   OF BOTH, by the one mask `basin`: it is drawn down by the ocean at 1e-10 m/s, 1.5e-08 m between the last two
#   reports. Under the deficit ramp (2026-12-26) it has no depth at which it balances that draw: the fixture's rim has
#   P = L, so it evaporates L at every depth and drains to the ocean at the lateral rate, 4.3e-06 m of water per 4 yr
#   at the corners, the same every 40 yr to 400 yr (Agate job 11274997), while the catchments moved by 1e-14 m. Read
#   over all land the second measure called that 2.5e-07 to 3.5e-07 and failed on the rim, not on the lakes.
export STILL_TOL=1e-7
# SAME_TOL: largest difference in stored water (m) at any land cell between an arm and its 0.25-yr arm, at
#   every report. Measured 9.2e-10 (rise), 1.2e-09 (two) and 1.1e-09 (fall, after the repair; job 11059917).
#   Before the repair the split arms: 2.5e-02 (4 yr), 7.3e-03 (1 yr).
export SAME_TOL=1e-6
# RESID_TOL and STATE_EPS_MAX: tests/budget_step_ledger's, with its derivations. Measured 1.3e-09 and 141 eps.
export RESID_TOL=1e-6
export STATE_EPS_MAX=1048576
# CLOSES_TOL: |budget_residual| / recharge, per report and cumulative (tests/lake_in_solve's). Measured 8.5e-11.
export CLOSES_TOL=1e-8
WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, ".."); sys.path.insert(0, ".")
from wtm_log import RunLog
import wtm_volume as VOL
import expect
import make_inputs as FIX
W = os.environ["WORK"]
YEAR = 31536000.0
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
z, tr = expect.read("inputs/rise_t0_topography.tif")
land = tif("inputs/rise_t0_mask.tif") > 0
poro = tif("inputs/rise_porosity.tif")
area = expect.cell_areas(tr, z.shape)
lab = expect.catchments(z, land, [FIX.PIT_A, FIX.PIT_B])
basin = land & (lab >= 0)
SADDLE = expect.saddle(z, land, FIX.PIT_A, FIX.PIT_B, expect.NB4)
check("(the fixture: one saddle with 4 and 8 neighbors, two catchments of cells)",
      SADDLE == expect.saddle(z, land, FIX.PIT_A, FIX.PIT_B, expect.NB8) and (lab == 0).sum() > 50 and (lab == 1).sum() > 50,
      f"saddle {SADDLE:.4f} m; catchment cells A {int((lab == 0).sum())}, B {int((lab == 1).sum())}")
region = lambda a: "rise" if a.startswith("rise") else "fall"
def lake(reg, cells):
    P, E, OWE = FIX.FORCING[reg]
    Pr = tif(f"inputs/{reg}_t0_precipitation.tif")
    return expect.Lake(z[cells], area[cells], float(np.sum(Pr[cells] * area[cells])) / YEAR, E / YEAR, OWE / YEAR)
def rest(reg, cells):
    P, E, OWE = FIX.FORCING[reg]
    Pr = tif(f"inputs/{reg}_t0_precipitation.tif")
    return expect.rest_level(z[cells], area[cells], Pr[cells], np.full(cells.sum(), E), np.full(cells.sum(), OWE))
apart = lambda a, b, where=land: float(np.abs(VOL.volume_diff(a, b, poro, taper=True))[where].max())
arms = [f"{r}_{d}" for r in ("rise", "fall") for d in ("dt4", "dt1", "dt0p25")] + ["two_dt4", "two_dt0p25"]
snap = {a: [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))] for a in arms}
check("(every arm wrote its 11 reports)", all(len(v) == 11 for v in snap.values()), ", ".join(f"{a}: {len(v)}" for a, v in snap.items()))
if not ok: sys.exit(1)
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
said = {a: re.search(r"lakes in the solve: (\d+) extended FSM calls; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+); "
                     r"calls that ran out of their event guard: (\d+)", err[a]) for a in arms}
if not all(said.values()):
    check("(every arm printed its lake report)", False, ", ".join(a for a, m in said.items() if not m)); sys.exit(1)
level = lambda f, pit: float(z[pit] + f[pit])
levels = {a: [(level(f, FIX.PIT_A), level(f, FIX.PIT_B)) for f in snap[a]] for a in arms}

# ---- SEES ----
kind = lambda k: [a for a in arms if a.startswith(k)]
check("SEES rise (fills to a sill and merges reported; one lake above the saddle at the end)",
      all(int(said[a].group(3)) > 0 and int(said[a].group(4)) > 0 and abs(levels[a][-1][0] - levels[a][-1][1]) < 1e-9
          and levels[a][-1][0] > SADDLE + 0.1 for a in kind("rise")),
      ", ".join(f"{a}: {said[a].group(3)} fills, {said[a].group(4)} merges, end {levels[a][-1][0]:.4f} / {levels[a][-1][1]:.4f} m"
                for a in kind("rise")) + f" (saddle {SADDLE:.4f} m)")
check("SEES fall (splits reported; one lake above the saddle at the start, two below it at the end)",
      all(int(said[a].group(5)) > 0 and levels[a][0][0] > SADDLE + 0.5 and max(levels[a][-1]) < SADDLE - 0.5
          and abs(levels[a][-1][1] - levels[a][-1][0]) > 0.5 for a in kind("fall")),
      ", ".join(f"{a}: {said[a].group(5)} splits, start {levels[a][0][0]:.2f} m, end A {levels[a][-1][0]:.4f} B {levels[a][-1][1]:.4f} m"
                for a in kind("fall")))
check("SEES two (no split, no merge; both bowls below the saddle from start to end, and falling)",
      all(int(said[a].group(5)) == 0 and int(said[a].group(4)) == 0 and max(max(l) for l in levels[a]) < SADDLE
          and levels[a][-1][0] < levels[a][0][0] - 1.0 for a in kind("two")),
      ", ".join(f"{a}: {said[a].group(5)} splits, {said[a].group(4)} merges, A from {levels[a][0][0]:.2f} to {levels[a][-1][0]:.4f} m"
                for a in kind("two")))

# ---- TRACK ----
tt = float(os.environ["TRACK_TOL"])
LA, LB = {r: lake(r, lab == 0) for r in ("rise", "fall")}, {r: lake(r, lab == 1) for r in ("rise", "fall")}
LM = {r: lake(r, lab >= 0) for r in ("rise", "fall")}
start = {"rise": ("pits", None), "fall": ("one", FIX.FALL_START_LEVEL), "two": ("two", FIX.FALL_LOW_START_LEVEL)}
miss = {}
for a in arms:
    k, r = a.split("_")[0], region(a)
    every = 4 * YEAR
    exact = expect.track_two_bowls(LA[r], LB[r], LM[r], SADDLE, start[k], [i * every for i in range(11)], 40 * YEAR + 1)
    miss[a] = max(max(abs(m[0] - e[0]), abs(m[1] - e[1])) for m, e in zip(levels[a], exact))
check("TRACK (each bowl on the exact event-by-event line at every report: rise, fall and two)", all(miss[a] < tt for a in arms),
      ", ".join(f"{a}: {miss[a]:.1e} m" for a in arms) + f" (tol TRACK_TOL={tt})")

# ---- REST ----
rtol = float(os.environ["REST_TOL"])
want = {"rise": (rest("rise", lab >= 0), rest("rise", lab >= 0)), "fall": (rest("fall", lab == 0), rest("fall", lab == 1))}
off = {a: max(abs(levels[a][-1][i] - want[region(a)][i][0]) for i in (0, 1)) for a in arms}
margins = [m for r in want for (_, m) in want[r]]
check("REST (each lake ends on the ground its water budget names, worked out from the inputs alone)",
      max(off.values()) < rtol and all(0.1 < m < 0.9 for m in margins),
      f"expected rise {want['rise'][0][0]:.6f} m, fall and two A {want['fall'][0][0]:.6f} m, B {want['fall'][1][0]:.6f} m; "
      f"largest miss {max(off.values()):.2e} m (tol REST_TOL={rtol}); the supply lies inside its ground's span at "
      + ", ".join(f"{m:.2f}" for m in margins) + " (guard: between 0.1 and 0.9, not on a knife edge)")

# ---- the per-step ledger, read once ----
def trace(a):
    rows = [dict(kv.split("=") for kv in l.split()[1:]) for l in err[a].splitlines() if l.startswith("BUDGETTRACE")]
    return [{k: float(v) for k, v in d.items()} for d in rows]
bt = {a: trace(a) for a in arms}

# ---- STILL ----
stol = float(os.environ["STILL_TOL"])
moved = {a: apart(snap[a][-1], snap[a][-2], basin) for a in arms}
def basin_share(a, k=-1):   # stored water the catchments' cells gained or lost over report k, summed without sign, / the rain on them in it
    Pr = tif(f"inputs/{region(a)}_t0_precipitation.tif")
    dv = VOL.stored_volume(snap[a][k], poro, taper=True) - VOL.stored_volume(snap[a][k - 1], poro, taper=True)
    return float(np.sum((np.abs(dv) * area)[basin])) / float(np.sum((Pr * 4.0 * area)[basin]))   # Pr m/yr; one report is 4 yr (run_arm)
stored = {a: basin_share(a) for a in arms}
check("STILL (the last two reports hold the same water; over the last report the catchments store nothing)",
      all(v < stol for v in moved.values()) and all(v < stol for v in stored.values()),
      ", ".join(f"{a}: {moved[a]:.1e} m, {stored[a]:.1e}" for a in arms) + f" (tol STILL_TOL={stol})")

# ---- PARTIAL ----
def F_bracket(reg, cells, lvl):
    """F(k-1) and F(k) of expect.py for the ground at `lvl`, in m3/yr."""
    P, E, OWE = FIX.FORCING[reg]
    zc, ac = z[cells], area[cells]
    return (float(np.sum(np.where(zc < lvl - 1e-6, OWE, E) * ac)), float(np.sum(np.where(zc <= lvl + 1e-6, OWE, E) * ac)))
part = {}
for a in arms:
    r = region(a)
    dt = float(re.search(r"^    dt: (\S+)", open(f"{W}/{a}.yaml").read(), re.M).group(1))
    evap = bt[a][-1]["d_evap"] / dt * YEAR
    br = [F_bracket(r, lab >= 0, want[r][0][0])] if r == "rise" else [F_bracket(r, lab == k, want[r][k][0]) for k in (0, 1)]
    outside = FIX.FORCING[r][1] * float(area[land & (lab < 0)].sum())   # the rim evaporates the land rate
    part[a] = (sum(b[0] for b in br) + outside, evap, sum(b[1] for b in br) + outside)
check("PARTIAL (at rest the evaporation per year lies strictly inside its ground's span: that ground is at a partial rate)",
      all(lo < e < hi and min(e - lo, hi - e) > 0.05 * (hi - lo) for lo, e, hi in part.values()),
      ", ".join(f"{a}: {(e - lo) / (hi - lo):.3f}" for a, (lo, e, hi) in part.items()) + " of the way across the span")

# ---- SAME ----
sm = float(os.environ["SAME_TOL"])
ref = lambda a: a.split("_")[0] + "_dt0p25"
same = {a: max(apart(x, y) for x, y in zip(snap[a], snap[ref(a)])) for a in arms if not a.endswith("dt0p25")}
mid = {k: max(apart(snap[f"{k}_dt4"][i], snap[f"{k}_dt4"][-1]) for i in (1, 2)) for k in ("rise", "fall", "two")}
check("SAME (the same water table at steps of 4, 1 and 0.25 yr, at every report: rise, fall and two)",
      all(v < sm for v in same.values()) and all(v > 0.1 for v in mid.values()),
      ", ".join(f"{a} vs 0.25 yr: {v:.2e} m" for a, v in same.items()) + f" (tol SAME_TOL={sm}); "
      "the table is still moving at 4 and 8 yr, by " + ", ".join(f"{k} {v:.2f} m" for k, v in mid.items()) + " of water from its end (guard: > 0.1 m)")

# ---- LEDGER ----
EPS = sys.float_info.epsilon
rt, se = float(os.environ["RESID_TOL"]), float(os.environ["STATE_EPS_MAX"])
res = max(abs(d["d_resid"]) / abs(d["d_rech"]) for a in arms for d in bt[a])
sta = max(abs(d["d_stor_acc"] - d["d_stor_state"]) / abs(d["d_rech"]) / EPS for a in arms for d in bt[a])
nsteps = {a: len(bt[a]) for a in arms}
dropped = [a for a in arms if "DROPPED" in err[a]]
ranout = sum(int(said[a].group(6)) for a in arms)
check("LEDGER (every step closes; storage accumulated == storage from the state; nothing DROPPED; no call of the extended FSM ran out)",
      res < rt and sta < se and nsteps == {a: {"dt4": 10, "dt1": 40, "dt0p25": 160}[a.split("_")[1]] for a in arms}
      and not dropped and ranout == 0,
      f"{sum(nsteps.values())} steps: worst |d_resid|/d_rech {res:.2e} (tol RESID_TOL={rt}); worst |acc - state| {sta:.3g} eps of "
      f"d_rech (tol STATE_EPS_MAX={se:.3g}); DROPPED in: {dropped or 'none'}; calls that ran out: {ranout}")

# ---- CLOSES ----
ct = float(os.environ["CLOSES_TOL"])
cyc = {}
for a in arms:
    L = RunLog(f"{W}/{a}.txt")
    R, B = L.col("total_recharge_added"), L.col("budget_residual")
    per = [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))]
    cyc[a] = (max(per), abs(B[-1]) / R[-1])
check("CLOSES (the water budget closes at every report and at the end)", all(max(v) < ct for v in cyc.values()),
      ", ".join(f"{a}: {p:.1e} / {c:.1e}" for a, (p, c) in cyc.items()) + f" (worst per report / cumulative; tol CLOSES_TOL={ct})")
print("PASS: lakes set by evaporation follow their exact path and come to rest where their budget says" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE EVAPORATION TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE EVAPORATION TESTS FAILED"; exit 1

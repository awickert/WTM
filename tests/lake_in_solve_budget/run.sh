#!/usr/bin/env bash
# ASSUMES: fixed-dt, adaptive-dt, conservation, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE WATER BUDGET OF THE LAKES IN THE SOLVE, step by step and report by report: with model: fully_coupled,
# does every step's ledger close, does every report's budget close, is the input booked once whatever the
# steps, and does the water the solve sends to the ocean over the surface arrive in the ocean's column?
#
# WHY THIS SUITE EXISTS. Under the fully coupled model the budget has terms the old coupling did not: what the solve takes
# to the ocean over the surface (ArrayPack::total_shed_to_ocean: a full lake's overflow over its last sill,
# and what ground in no depression sheds; booked where it is decided, transient_groundwater.cpp, and summed
# into total_loss_to_ocean, irf.cpp; none of these fixtures has a catchment boundary, whose water has a counter of
# its own, total_shed_over_boundary), evaporation as the sum of the extended FSM's two stage parts, and the runoff
# share taken out of precipitation alone. tests/lake_in_solve read only the last cumulative row;
# tests/budget_closure and tests/budget_step_ledger run no arm of the fully coupled model.
#
# Fixtures. make_inputs.py: the two bowls of tests/lake_in_solve_evaporation with an outlet at 59.2 m, the
# ground holding its own water, so the ocean's share can be worked out from the inputs. And tests/lake_in_solve's
# own fixture and config (read, not changed) from 3 m below ground with a runoff split and adaptive steps,
# where groundwater flows and the ocean also takes water through the ground. Arms, 40 yr each, one report
# per 4 yr: fixed 1-yr and 0.25-yr steps and adaptive steps; with a runoff ratio of 0.3 at fixed and adaptive
# steps and on 4 ranks; tests/lake_in_solve's fixture with adaptive steps and the split.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   SEES    : the lake fills and reaches its sill (fills to a sill reported; the level at both pits is the
#             sill at the end), and the adaptive arms took other steps than the configured one.
#   OCEAN   : over the last 20 yr, at rest, the water leaving for the ocean per year (total_loss_to_ocean,
#             which holds the solve's shed water, plus total_ocean_outflow, the Darcy flux) equals what the
#             inputs say must leave: the lake's catchment's rain less the open-water rate over the cells
#             below the sill and the land rate over the rest, plus the rain less the land rate on the land
#             that lies in no depression; the same with the runoff split, which moves water within the land.
#             (1) total_shed_to_ocean and the Darcy flux; (2) the run log's two
#             columns; (3) yes, the shed water is one of the three parts of the first column and the other
#             two are 0 here (no FillSpillMerge; the gw part only by Darcy, tiny).
#   INPUT   : the input booked (total_recharge_added) is the rain on the land, sum(P a)
#             x 40 yr, from the inputs, at fixed 1-yr and 0.25-yr steps and adaptive steps, with and
#             without the runoff split. (1) the input accumulators; (2) the run log; (3) yes.
#   ONCE    : with the runoff split, the share debited from the recharge grid equals the share delivered
#             (runoff_to_surface and infiltration_excess_debited; tests/runoff_split's identity).
#             (1)(2) the two accumulators; (3) yes.
#   SHARE   : with the runoff split, the share delivered is the runoff ratio's share of the rain on the
#             land and of nothing else. (1) build_cell's split; (2) runoff_to_surface; (3) yes.
#   LEDGER  : every step's ledger closes (BUDGETTRACE d_resid) and storage accumulated equals storage from
#             the state, in every arm, adaptive and 4 ranks included; nothing is reported DROPPED; no call of the
#             extended FSM ran out of its guard. (1) the accumulators; (2) BUDGETTRACE; (3) yes.
#   CLOSES  : the budget closes at every report and cumulatively (budget_residual, which holds the ocean
#             term above), in every arm.
#
# A FAULT THIS SUITE FOUND, REPAIRED (2026-12-24). With a runoff ratio of 0.3, at rest, the input column booked
# 7.04e-02 more than the rain on the land, the runoff channel 1.2346 times 0.3 of the rain, and the ocean's
# share 1.47e-01 more than the inputs allow, while the budget closed (the same excess on both sides). It was the
# rain on the 76 ocean cells: the runoff split was taken on every cell, and the ocean ring's share was debited,
# handed over, booked as runoff and then as water leaving for the ocean (0.3 x the rain on the ocean cells is
# 7.036680e-02 of the rain on the land; job 11065549). The split is now taken on land only (build_cell), and
# INPUT, OCEAN and SHARE hold on the split arms as on the others.
#
# SHOWN TO BITE 2026-12-24, on Agate (job 11056526), by breaks put one at a time into a throwaway build of the
# same commit, never committed (each switched on by an environment variable, WTM_BITE_*), and by changes of
# input or expectation in a copy of this suite. Without a break the build passes the suite as the real one does.
#   the solve's shed water left out of total_loss_to_ocean (irf.cpp): OCEAN (-1.0) and CLOSES (4.8e-01) fail.
#   evaporation booked x(1 + 1e-5): LEDGER (5.2e-06) and CLOSES (5.2e-06) fail.
#   storage change accumulated x(1 + 1e-5): LEDGER fails, |acc - state| 2.1e+10 eps.
#   the runoff split taken on the ocean cells again (the repair of 2026-12-24 reverted, WTM_BITE_SPLIT; job 11066723):
#     on the split arms INPUT (+7.0e-02), OCEAN (+1.5e-01) and SHARE (+2.3e-01) fail; ONCE and CLOSES pass, as they
#     did on the model before the repair (the same excess on both sides). Without the break the build passes.
#   NOT SHOWN TO BITE: ONCE (no break of the debit or the delivery was built; tests/runoff_split bites the
#   same identity under the old coupling).
#
# Usage:  tests/lake_in_solve_budget/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/spill_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
TB=$(readlink -f ../lake_in_solve)
[[ -f "$TB/inputs/twobasin_start_3m_below.tif" ]] || ( cd "$TB" && python3 make_inputs.py >/dev/null )
make_work lakebudget
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
# THE ADAPTIVE CONTROLLER, as tests/lake_in_solve's adaptive arms state it.
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    max_retries: 15\n    norm: rms|'

# THE CONFIG IS A FILE (#83): tests/lake_in_solve_budget/config.yaml.
run_arm() { # $1 stem, $2 dt in seconds, $3 report interval in steps, $4 runoff ratio, $5 fixed|adaptive, $6 ranks
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" \
      -e "s|@RATIO@|$4|" -e "$(ratio_of_sed "$4" precipitation)" config.yaml > "$WORK/$1.yaml"
  [ "$5" = adaptive ] && sed -i -e "$ADAPT" "$WORK/$1.yaml"
  if [ "$6" -gt 1 ]; then $MPIRUN -n "$6" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi \
    || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== the budget of the lakes in the solve: every step, every report, and the ocean's share? ==="
run_arm f1      31536000  4 0   fixed    1
run_arm f025     7884000 16 0   fixed    1
run_arm ad      31536000  4 0   adaptive 1
run_arm rr      31536000  4 0.3 fixed    1
run_arm ad_rr   31536000  4 0.3 adaptive 1
run_arm n4_rr   31536000  4 0.3 fixed    4
# tests/lake_in_solve's fixture and config, as its adapt_dry arm renders them
sed -e "s|@INPUTS@|$TB/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|tb_ad|g" -e "s|@DT@|31536000|" -e "s|@REPORT@|4|" \
    -e "s|@RATIO@|0.3|" -e "$(ratio_of_sed 0.3 precipitation)" -e "s|@START@|'$TB/inputs/twobasin_start_3m_below.tif'|" -e "$ADAPT" "$TB/config.yaml" > "$WORK/tb_ad.yaml"
"$WTM" "$WORK/tb_ad.yaml" > "$WORK/tb_ad.err" 2>&1 || { echo "RUN FAILED: tb_ad"; tail -3 "$WORK/tb_ad.err"; exit 2; }

# TOLERANCES (proposals), each with the measurement it was set against.
# OCEAN_TOL: |(what left for the ocean per year) - (what the inputs say)| / (what the inputs say). Measured 2.4e-12
#   (2026-12-24, Agate); the Darcy flux is 2.5e-07 of it, so the bound sees it. The split arms: 1.47e-01 before the
#   repair of 2026-12-24, +2.4e-12 after (job 11066266).
export OCEAN_TOL=1e-6
# INPUT_TOL: |total_recharge_added - sum(P a) x T| / that (tests/dt_invariance's INPUT_TOL); SPLIT_TOL: the runoff
#   identities (tests/runoff_split's IDENTITY_TOL). Measured 1.2e-12 and 0.0. The split arms: 7.04e-02
#   before the repair, -1.2e-12 after (job 11066266). SHARE reads INPUT_TOL too: 2.35e-01 before, +3.5e-13 after.
export INPUT_TOL=1e-9 SPLIT_TOL=1e-12
# RESID_TOL, STATE_EPS_MAX: tests/budget_step_ledger's. CLOSES_TOL: tests/lake_in_solve's, at the end and per report.
#   Measured 1.8e-09 (tb_ad; 9.8e-10 f025), 1.3e+03 eps, 1.2e-10 per report and 1.4e-11 cumulative.
export RESID_TOL=1e-6 STATE_EPS_MAX=1048576 CLOSES_TOL=1e-8
WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, ".."); sys.path.insert(0, "../lake_in_solve_evaporation")
from wtm_log import RunLog
import expect                     # tests/lake_in_solve_evaporation's: cell areas and catchments from the inputs
sys.path.insert(0, os.getcwd())
import make_inputs as FIX         # this suite's: the sill and the pits
W = os.environ["WORK"]
YEAR = 31536000.0
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
z, tr = expect.read("inputs/spill_t0_topography.tif")
land = tif("inputs/spill_t0_mask.tif") > 0
P = tif("inputs/spill_t0_precipitation.tif"); E = tif("inputs/spill_t0_evaporation.tif"); OWE = tif("inputs/spill_t0_open_water_evaporation.tif")
area = expect.cell_areas(tr, z.shape)
lab = expect.catchments(z, land, [FIX.PIT_A, FIX.PIT_B])
spill = ["f1", "f025", "ad", "rr", "ad_rr", "n4_rr"]
arms = spill + ["tb_ad"]
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
log = {a: RunLog(f"{W}/{a}.txt") for a in arms}
EFSM = re.compile(r"lakes in the solve: (\d+) extended FSM calls; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+); "
                  r"calls that ran out of their event guard: (\d+)")
efsm = {a: EFSM.search(err[a]) for a in arms}
if not all(efsm.values()):
    check("(every arm printed its lake report)", False, ", ".join(a for a in arms if not efsm[a])); sys.exit(1)

# ---- SEES ----
end = {a: tif(sorted(glob.glob(f"{W}/{a}_0*.tif"))[-1]) for a in spill}
at_sill = {a: max(abs(float(z[p] + end[a][p]) - FIX.SILL) for p in (FIX.PIT_A, FIX.PIT_B)) for a in spill}
took = {a: [(int(n), int(m)) for n, m in re.findall(r"adaptive dt: (\d+) steps \(\d+ rejected\) to cover \S+ s \(fixed would be (\d+)\)", err[a])]
        for a in ("ad", "ad_rr", "tb_ad")}
other = {a: any(n != m for n, m in v) for a, v in took.items()}
check("SEES (the lake reaches its sill and spills; the adaptive arms took other steps than the configured one)",
      all(int(efsm[a].group(3)) > 0 and at_sill[a] < 1e-5 for a in spill) and all(other.values()),
      ", ".join(f"{a}: {efsm[a].group(3)} fills, level {at_sill[a]:.1e} m from the sill" for a in spill)
      + "; other steps taken: " + ", ".join(f"{a} {v}" for a, v in other.items()))

# ---- OCEAN ----
otol = float(os.environ["OCEAN_TOL"])
C = lab >= 0
below = C & (z < FIX.SILL)
want = (float(np.sum(P[C] * area[C])) - float(np.sum(OWE[below] * area[below])) - float(np.sum(E[C & ~below] * area[C & ~below]))
        + float(np.sum((P - E)[land & ~C] * area[land & ~C])))   # m3/yr
ocean = {}
for a in spill:
    L = log[a]; t = L.col("elapsed_time_s"); o = [x + y for x, y in zip(L.col("total_loss_to_ocean"), L.col("total_ocean_outflow"))]
    k0 = next(i for i, x in enumerate(t) if x >= 20 * YEAR - 1)
    rate = (o[-1] - o[k0]) / (t[-1] - t[k0]) * YEAR
    still = abs(L.col("stored_volume")[-1] - L.col("stored_volume")[k0]) / (o[-1] - o[k0])
    ocean[a] = (rate, still)
darcy = log["f1"].last("total_ocean_outflow") / log["f1"].last("total_loss_to_ocean")
nosplit, withsplit = ["f1", "f025", "ad"], ["rr", "ad_rr", "n4_rr"]
oc_off = {a: (r - want) / want for a, (r, s) in ocean.items()}
check("OCEAN (at rest, what leaves for the ocean per year is what the inputs say must leave; with and without the runoff split)",
      all(abs(oc_off[a]) < otol and ocean[a][1] < otol for a in spill),
      f"expected {want:.9e} m3/yr; " + ", ".join(f"{a}: {oc_off[a]:+.1e} (storage change {ocean[a][1]:.0e} of it)" for a in spill)
      + f" (tol OCEAN_TOL={otol}); of it the Darcy flux is {darcy:.1e} (f1)")

# ---- INPUT ----
itol, stol = float(os.environ["INPUT_TOL"]), float(os.environ["SPLIT_TOL"])
rain = float(np.sum(P[land] * area[land])) * 40.0
inp = {a: log[a].last("total_recharge_added") / rain - 1.0 for a in spill}
check("INPUT (the rain on the land, booked once whatever the steps: fixed 1-yr, 0.25-yr and adaptive steps; with and without the runoff split)",
      all(abs(inp[a]) < itol for a in spill),
      ", ".join(f"{a}: {inp[a]:+.1e}" for a in spill) + f" of sum(P a) x 40 yr (tol INPUT_TOL={itol})")
deb = {a: log[a].last("infiltration_excess_debited") / log[a].last("runoff_to_surface") - 1.0 for a in withsplit}
check("ONCE (with the runoff split, the share debited from the recharge grid is the share delivered)",
      all(abs(v) < stol for v in deb.values()), ", ".join(f"{a}: {v:+.1e}" for a, v in deb.items()) + f" (tol SPLIT_TOL={stol})")
# ---- SHARE ----
# The runoff channel is the runoff ratio's share of the rain on the LAND: an ocean cell is a Dirichlet boundary, and
# the rain on it never enters the model (build_cell, src/WTM.cpp). (1) the share debited and handed over by
# build_cell's split; (2) runoff_to_surface; (3) yes. The ratio as the model holds it, a float (0.3 is 4.0e-08 off).
r32 = float(np.float32(0.3))
share = {a: log[a].last("runoff_to_surface") / (r32 * rain) - 1.0 for a in withsplit}
check("SHARE (with a runoff ratio of 0.3, the runoff channel is 0.3 of the rain on the land, and no more)",
      all(abs(v) < itol for v in share.values()),
      ", ".join(f"{a}: {v:+.1e}" for a, v in share.items()) + f" of 0.3 sum(P a) x 40 yr over land (tol INPUT_TOL={itol})")

# ---- LEDGER ----
EPS = sys.float_info.epsilon
rt, se = float(os.environ["RESID_TOL"]), float(os.environ["STATE_EPS_MAX"])
def trace(a):
    rows = [dict(kv.split("=") for kv in l.split()[1:]) for l in err[a].splitlines() if l.startswith("BUDGETTRACE")]
    return [{k: float(v) for k, v in d.items()} for d in rows]
bt = {a: trace(a) for a in arms}
res = {a: max(abs(d["d_resid"]) / abs(d["d_rech"]) for d in bt[a]) for a in arms}
sta = {a: max(abs(d["d_stor_acc"] - d["d_stor_state"]) / abs(d["d_rech"]) / EPS for d in bt[a]) for a in arms}
steps_ok = {a: len(bt[a]) == int(log[a].last("solves_done")) and len(bt[a]) > 0 for a in arms}
dropped = [a for a in arms if "DROPPED" in err[a]]
ranout = sum(int(efsm[a].group(6)) for a in arms)
check("LEDGER (every step closes; storage accumulated == storage from the state; nothing DROPPED; no call of the extended FSM ran out)",
      all(v < rt for v in res.values()) and all(v < se for v in sta.values()) and all(steps_ok.values()) and not dropped and ranout == 0,
      ", ".join(f"{a}: {len(bt[a])} steps, {res[a]:.1e}, {sta[a]:.3g} eps" for a in arms)
      + f" (tol RESID_TOL={rt}, STATE_EPS_MAX={se:.3g}); one trace line per accepted step: {all(steps_ok.values())}; "
      f"DROPPED in: {dropped or 'none'}; ran out: {ranout}")

# ---- CLOSES ----
ct = float(os.environ["CLOSES_TOL"])
cyc = {}
for a in arms:
    R, B = log[a].col("total_recharge_added"), log[a].col("budget_residual")
    per = [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))]
    cyc[a] = (max(per), abs(B[-1]) / R[-1])
check("CLOSES (the water budget closes at every report and at the end)", all(max(v) < ct for v in cyc.values()),
      ", ".join(f"{a}: {p:.1e} / {c:.1e}" for a, (p, c) in cyc.items()) + f" (worst per report / cumulative; tol CLOSES_TOL={ct})")
print("PASS: the budget of the lakes in the solve closes at every step and report, and the ocean gets what it must" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE BUDGET TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE BUDGET TESTS FAILED"; exit 1

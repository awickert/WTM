#!/usr/bin/env bash
# ASSUMES: fixed-dt, pass-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# FILLING LAKE: does the coupling between the groundwater solve and FillSpillMerge keep the water
# while a lake RISES?
#
# WHY THIS SUITE EXISTS. Under surface_water.routing: continuous a filling lake lost 44 to 51 % of
# its recharge, and no suite saw it: every coupling check was read on a lake sitting AT ITS SILL,
# where the surplus spills to the ocean whatever happened on the way, so a wrong path and a right one
# give the same answer. Every check here is read while the lake is still rising. Record:
# benchmark/adaptive_dt_lake_fill/README.md.
#
# Two fixtures (make_inputs.py), both stopped at half a year with the lake below its sill:
#   fill   all surface water comes from rain
#   slug   the same, plus 2 m of standing water on 60 rim cells at the start, so FillSpillMerge
#          empties cells to the surface as well as filling them
#
# Asserts, Anderson + TR-BDF2 + active-set skim + continuous routing, the shipped ET model:
#   LAKE        : the fixture ponds water and the lake is still below its sill at the end (without
#                 that, nothing here is being tested).
#   LEDGER      : for every FillSpillMerge call, the water the solve is handed (the area-weighted sum
#                 of FillSpillMerge's per-cell change) equals the surface water FillSpillMerge was
#                 given less what it spilled to the ocean. Read from the FSMLEDGER trace line, which
#                 is computed from the same array the solve receives.
#   STORES      : with one coupling pass, the water budget closes on the rain-only fixture:
#                 recharge = change in storage + evaporation + ocean loss, read from the run log's
#                 budget_residual column. One pass is the case where everything FillSpillMerge
#                 places reaches the solve through the handoff to the next step, so this is the
#                 handoff's own check.
#   CLOSES      : with four coupling passes, the same budget closes on both fixtures. Later passes
#                 route only what is still moving, so the ocean loss of a step is the sum over its
#                 passes; this fails if the run log keeps only the last pass's spill.
#   HOLDS       : with four coupling passes, the solve of the accepted pass holds its own lake
#                 water: what it still skims is a small share of the recharge. Read from
#                 total_surface_removed, which books the accepted pass's skim. One pass skims nearly
#                 everything (that is the lagged scheme); four passes must not.
#   ROUTES ONCE : with a runoff ratio of 0.3 and four passes, the budget still closes. The routed
#                 share must reach FillSpillMerge once per step; handed over once per pass it is
#                 placed in the lake once per pass and the budget shows water from nowhere.
#   IMPULSE     : under routing: impulse (the original coupling, kept for comparison) FillSpillMerge
#                 writes the table directly. Two arms, slug and rain with a runoff ratio of 0.3. The
#                 same ledger identity must hold on the table as written -- what the solve will find
#                 placed equals what FillSpillMerge was handed less its ocean spill -- and the budget
#                 must close. FillSpillMerge counts stored water with a sharp corner at the surface
#                 and the solve with a rounded one; written without converting, the table made water
#                 every step (benchmark/impulse_storage_measure/README.md).
#
# Usage:  tests/lake_fill/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs_slug/lake_fill_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
make_work lakefill
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/lake_fill/config.yaml. Every arm runs half a year at 32 steps per
# year under the shipped ET model; the arms differ in the fixture, the routing and the pass cap.
run_arm() { # $1 stem, $2 fixture, $3 routing, $4 iterations, $5 runoff ratio (default 0)
  sed -e "s|@INPUTS@|$(readlink -f "inputs_$2")|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@ROUTING@|$3|" -e "s|@ITER@|$4|" -e "s|@DT@|985500|" -e "s|@REPORT@|4|" \
      -e "s|@TOTAL@|0.5yr|" -e "s|@ETI@|true|" -e "s|@T2@|false|" -e "s|@RR@|${5:-0}|" -e "$(ratio_of_sed "${5:-0}" surplus)" config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1 ($2, routing=$3, iterations=$4)"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== filling lake: does the coupling keep the water while the lake rises? ==="
run_arm fill_k1 fill continuous 1
run_arm slug_k1 slug continuous 1
run_arm fill_k4 fill continuous 4
run_arm slug_k4 slug continuous 4
run_arm fill_r_k4 fill continuous 4 0.3
run_arm slug_imp slug impulse 1
run_arm fill_r_imp fill impulse 1 0.3

# TOLERANCES, each with the measurement it was set against.
# LEDGER_TOL: |open| / largest runoff_in over the run. Measured 4.5e-13 with the delta taken in
# FillSpillMerge's own volume (round-off) and 1.5e-02 with it taken in the solver's stored volume.
export LEDGER_TOL=1e-9
# STORES_TOL: |budget_residual| / recharge at one pass. Measured 8.9e-08 with the handoff carrying
# FillSpillMerge's placement alone, and 4.5e-01 with the skim debited from it a second time.
export STORES_TOL=1e-6
# CLOSES_TOL: the same fraction at four passes. Measured 1.1e-07 (fill) and 8.0e-08 (slug) with every
# pass's ocean spill booked, and 1.4e-01 on both with only the last pass's.
export CLOSES_TOL=1e-6
# HOLDS_MAX: total_surface_removed / recharge at four passes. Measured 0.118 (fill) and 0.110 (slug)
# with the lake ceiling kept between passes; the first two of the sixteen steps do not iterate, which
# is 0.125 of the run. With the ceiling rolled back every pass: 0.762 and 0.753. One pass: 0.903.
export HOLDS_MAX=0.2
# ROUTES_TOL: |budget_residual| / recharge at four passes with runoff_ratio 0.3. Measured 2.2e-10
# with the routed share handed over once per step, and -7.9e-01 with it handed over every pass.
export ROUTES_TOL=1e-6
# IMPULSE_TOL: |budget_residual| / recharge on the two impulse arms; the ledger uses LEDGER_TOL.
# Measured 3.3e-13 and 3.4e-13 with the table written through the solve's count; 5.5e-04 and 8.2e-04 without
# (where no ledger line is printed either).
export IMPULSE_TOL=1e-6
export SILL_DEPTH=4.0      # the pit floor is 92 m and the sill 96 m (make_inputs.py)
WORK="$WORK" "$PY" - <<'PY'
import os, re, sys
sys.path.insert(0, "..")
from wtm_log import RunLog
W = os.environ["WORK"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def text(stem):
    return open(f"{W}/{stem}.err", errors="replace").read()
def ledger(stem):
    """One dict per FillSpillMerge call: the FSMLEDGER fields, as floats."""
    return [dict((k, float(v)) for k, v in re.findall(r"(\w+)=(\S+)", line))
            for line in text(stem).splitlines() if line.startswith("FSMLEDGER")]
def max_depth(stem):
    return [float(x) for x in re.findall(r"FSMTRACE .*max_depth=(\S+)", text(stem))]

arms = ["fill_k1", "slug_k1", "fill_k4", "slug_k4", "fill_r_k4"]
sill = float(os.environ["SILL_DEPTH"])
depths = {a: max_depth(a) for a in arms}
check("LAKE (water ponds, and the lake is still below its sill at the end)",
      all(d and 1.0 < d[-1] < sill - 0.05 for d in depths.values()),
      ", ".join(f"{a}: {d[-1]:.4f} m" for a, d in depths.items()) + f" (sill at {sill} m)")

tol = float(os.environ["LEDGER_TOL"])
worst = {}
for a in arms:
    L = ledger(a)
    if not L:
        worst[a] = (float("inf"), 0)
        continue
    scale = max(r["runoff_in"] for r in L)
    worst[a] = (max(abs(r["open"]) for r in L) / scale, len(L))
check("LEDGER (the solve is handed what FillSpillMerge placed, every call)",
      all(n > 0 and w < tol for w, n in worst.values()),
      ", ".join(f"{a}: max|open|/runoff_in = {w:.3e} over {n} calls" for a, (w, n) in worst.items())
      + f" (tol LEDGER_TOL={tol})")
def open_fraction(stem):
    log = RunLog(f"{W}/{stem}.txt")
    return log.last("budget_residual") / log.last("total_recharge_added")
stores_tol = float(os.environ["STORES_TOL"])
f1 = open_fraction("fill_k1")
check("STORES (one pass: the budget closes while the lake fills)", abs(f1) < stores_tol,
      f"fill_k1: budget_residual / recharge = {f1:.3e} (tol STORES_TOL={stores_tol})")
closes_tol = float(os.environ["CLOSES_TOL"])
f4 = {a: open_fraction(a) for a in ("fill_k4", "slug_k4")}
check("CLOSES (four passes: every pass's ocean spill is booked)",
      all(abs(v) < closes_tol for v in f4.values()),
      ", ".join(f"{a}: budget_residual / recharge = {v:.3e}" for a, v in f4.items())
      + f" (tol CLOSES_TOL={closes_tol})")
def skim_fraction(stem):
    log = RunLog(f"{W}/{stem}.txt")
    return log.last("total_surface_removed") / log.last("total_recharge_added")
holds_max = float(os.environ["HOLDS_MAX"])
sk = {a: skim_fraction(a) for a in arms}
check("HOLDS (four passes: the accepted solve holds its own lake water)",
      sk["fill_k4"] < holds_max and sk["slug_k4"] < holds_max and sk["fill_k1"] > 2 * holds_max,
      ", ".join(f"{a}: skim / recharge = {v:.3f}" for a, v in sk.items())
      + f" (four passes must be below HOLDS_MAX={holds_max}; one pass, the lagged scheme, well above)")
routes_tol = float(os.environ["ROUTES_TOL"])
fr = open_fraction("fill_r_k4")
routed = RunLog(f"{W}/fill_r_k4.txt").last("runoff_to_surface")
check("ROUTES ONCE (four passes with a runoff share: the budget closes)",
      abs(fr) < routes_tol and routed > 0,
      f"fill_r_k4: budget_residual / recharge = {fr:.3e} (tol ROUTES_TOL={routes_tol}), "
      f"runoff_to_surface = {routed:.6e} m^3 (must be positive, or no share was routed)")
imp_tol = float(os.environ["IMPULSE_TOL"])
imp = {}
for a in ("slug_imp", "fill_r_imp"):
    L = ledger(a)
    lw = max(abs(r["open"]) for r in L) / max(r["runoff_in"] for r in L) if L else float("inf")
    imp[a] = (lw, len(L), open_fraction(a), max_depth(a)[-1])
check("IMPULSE (the table FillSpillMerge writes holds the water it placed)",
      all(n > 0 and lw < tol and abs(f) < imp_tol and 1.0 < d < sill - 0.05 for lw, n, f, d in imp.values()),
      ", ".join(f"{a}: max|open|/runoff_in = {lw:.3e} over {n} calls, budget_residual / recharge = {f:.3e}, "
                f"lake {d:.4f} m" for a, (lw, n, f, d) in imp.items())
      + f" (tols LEDGER_TOL={tol}, IMPULSE_TOL={imp_tol})")
print("PASS: the filling lake keeps its water" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE FILL TESTS PASSED"; exit 0; }
echo "LAKE FILL TESTS FAILED"; exit 1

#!/usr/bin/env bash
# ASSUMES: run-type-equivalence, conservation, adaptive-dt, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A TRANSIENT RUN WITH THE LAKES IN THE SOLVE: with routing: in_solve, is a transient run with fixed inputs the
# equilibrium run, and does a run whose topography moves rebuild its lakes and keep its budget?
#
# WHY THIS SUITE EXISTS. tests/transient_fixed_inputs asks this of the FillSpillMerge coupling. Under in_solve the
# per-report update of the inputs rebuilds the depression hierarchy and with it the lake network the solve walks
# (WTM.cpp), and no in_solve run in the tree was transient.
#
# The fixture and config are tests/transient_fixed_inputs' (tests/golden's transient fixture, a pit that moves from
# time ta to tb, adaptive steps, 8 yr), read and not changed, with four lines changed per run for in_solve: the
# routing, et_iterated off (in_solve takes evaporation inside the solve), and the two dev keys the lake method
# resolves (lake_owners: cells, scaled_residual: true). Arms:
#   trans_fixed   run.type transient, time_end = time_start: no input changes in time
#   equil         run.type equilibrium from the same starting table (named by its path)
#   trans_moving  run.type transient, the pit moving from ta to tb, adaptive steps (the config's)
#   moving_fx     the same at fixed 1-yr steps; again on 4 ranks (moving_fx4)
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   SAME    : trans_fixed and equil end on the same water table (stored water at every cell).
#   MOVES   : the guard. The network is built again at every report in both transient arms (the line "lakes in the
#             solve: N leaf depressions with M cells ..." is printed at each build); with the pit moving the
#             hierarchy it is built from is not the same at every build (the line differs), with the inputs fixed it
#             is; and the moving arm ends far from the fixed one. (1) the network built from the hierarchy; (2) the
#             line printed from it; (3) yes. The line counts leaves and cells, which this fixture's moving pit keeps,
#             so it is the whole line that is compared (it also counts the hierarchy's repeated entries).
#   CLOSES  : the budget closes on the transient arms, per report and at the end (with the pit moving to
#             tests/transient_fixed_inputs' bound, which is set for the moving pit); every step's ledger closes;
#             nothing DROPPED; no walk ran out.
#   RANKS   : the moving arm at fixed steps ends on the same table on 4 ranks as on 1.
#
# A KNOWN FAULT, CARRIED (found by this suite, 2026-12-24). With adaptive steps, the moving arm stops at its
# first report after the pit has moved (the network rebuilt): "adaptive dt: step REJECTED at the floor --
# dt = 315.36 s ... The step error 0.71429 exceeds solver.time_step.error_tol 0.5 and shrinking cannot fix it".
# tests/transient_fixed_inputs runs the same arm under the FillSpillMerge coupling. So that arm is held as an
# expected failure (KNOWN MOVING): the suite fails the day it runs through, so that it is promoted; REBUILT,
# CLOSES and RANKS are asserted on the fixed-step arms meanwhile.
#
# SHOWN TO BITE 2026-12-24, on Agate, by breaks put one at a time into a throwaway build of the same commit, never
# committed (each switched on by an environment variable, WTM_BITE_*). Without a break the build passes.
#   evaporation booked x(1 + 1e-5): CLOSES fails (1.6e-06 with the inputs fixed; every step's ledger 3.3e-06; the
#     moving arms' 3.3e-06 is under their bound of 1e-4), job 11057680.
#   NOT SHOWN TO BITE here: SAME and RANKS (no break that parts the run types or the ranks on this one-unit fixture
#   was built). MOVES is a guard: the arm with the inputs fixed builds 5 networks of 1 kind (job 11057668), so a
#   pit that did not move would fail it.
#
# Usage:  tests/lake_in_solve_transient/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
INPUTS=$(readlink -f ../golden/inputs); TF=$(readlink -f ../transient_fixed_inputs)
[[ -f "$INPUTS/transient_test_ta_topography.tif" ]] || (cd ../golden && python3 make_transient_inputs.py >/dev/null)
make_work lakeinsolvetrans
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
FIXED='s|^    mode: adaptive.*|    mode: fixed   # this arm: fixed 1-yr steps|'
run_arm() { # $1 stem, $2 run type, $3 initial water table, $4 time_end, $5 ranks, $6 adaptive|fixed
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@RUNTYPE@|$2|" -e "s|@IWT@|$3|" -e "s|@TEND@|$4|" \
      -e "s|^  routing: continuous.*|  routing: in_solve   # this suite's subject|" \
      -e "s|^  et_iterated: true.*|  et_iterated: false   # in_solve takes evaporation inside the solve|" \
      -e "s|^  under_relaxation: 1 .*|&\n  lake_owners: cells   # resolved by in_solve\n  scaled_residual: true   # resolved by in_solve|" \
      -e "s|^  rank_cut: equal.*|  rank_cut: work   # the default, as in every suite of the lakes in the solve (tests/CONFIG_BASELINE.md)|" \
      -e "s|^    budget: false|    budget: true   # the per-step ledger, read by CLOSES|" "$TF/config.yaml" > "$WORK/$1.yaml"
  if [ "$6" = fixed ]; then   # the controller's keys go with the controller
    sed -i -e "$FIXED" -e '/^    dt_min:/,/^                        # See benchmark/d' -e '/^    grow:/d' -e '/^    shrink:/d' \
           -e 's|^    error_tol: 0.5.*|    error_tol: 0.1   # the value resolved under mode: fixed; no controller branch runs|' \
           -e '/^    grow_if_niter_leq:/d' -e '/^    max_retries:/d' -e '/^    norm:/d' "$WORK/$1.yaml"
  fi
  grep -q "^  routing: in_solve" "$WORK/$1.yaml" && grep -q "^  lake_owners: cells" "$WORK/$1.yaml" && grep -q "^  rank_cut: work" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  if [ "$5" -gt 1 ]; then $MPIRUN -n "$5" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi
  echo $? > "$WORK/$1.rc"
}
must() { run_arm "$@"; [ "$(cat "$WORK/$1.rc")" = 0 ] || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }; }
echo "=== a transient run with the lakes in the solve: fixed inputs the equilibrium run; a moving pit rebuilt and conserved? ==="
must    trans_fixed  transient   supplied ta 1 adaptive
must    equil        equilibrium "'$INPUTS/transient_test_ta_wtd.tif'" ta 1 adaptive
run_arm trans_moving transient   supplied tb 1 adaptive   # KNOWN MOVING: may stop; checked below
must    moving_fx    transient   supplied tb 1 fixed
must    moving_fx4   transient   supplied tb 4 fixed
# trans_moving asks for what the run then cannot finish: it writes no resolved end state, so its config is set aside
# from the suite-wide check that a config states what its run resolved to (lib.sh, DECLARED), as tests/lake_in_solve does.
mv "$WORK/trans_moving.yaml" "$WORK/trans_moving.yaml.asked"

# TOLERANCES (proposals), measured 2026-12-24 (Agate, job 11057429). SAME_TOL: tests/transient_fixed_inputs' (measured
# 0.0). CLOSES_TOL: tests/lake_in_solve's, at the end and per report, inputs fixed (3.9e-10). MOVING_CLOSES_TOL:
# tests/transient_fixed_inputs' CLOSES_TOL, with the pit moving (2.4e-07; the coupling there measured 4.8e-08).
# RESID_TOL, STATE_EPS_MAX: tests/budget_step_ledger's (1.8e-09, 0 eps). RANKS_TOL: tests/lake_in_solve_ranks' (9.0e-10).
export SAME_TOL=1e-9 CLOSES_TOL=1e-8 MOVING_CLOSES_TOL=1e-4 RESID_TOL=1e-6 STATE_EPS_MAX=1048576 RANKS_TOL=1e-7
INPUTS="$INPUTS" WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
from wtm_log import RunLog
import wtm_volume as VOL
W, I = os.environ["WORK"], os.environ["INPUTS"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(path):
    with rasterio.open(path) as s: return s.read(1).astype(np.float64)
final = lambda stem: tif(VOL.latest_output(f"{W}/{stem}_"))
mask = tif(f"{I}/transient_test_ta_mask.tif") > 0
poro = tif(f"{I}/transient_test_porosity.tif")
apart = lambda a, b: float(np.abs(VOL.volume_diff(a, b, poro))[mask].max())
arms = ["trans_fixed", "equil", "moving_fx", "moving_fx4"]
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
d = apart(final("trans_fixed"), final("equil"))
st = float(os.environ["SAME_TOL"])
check("SAME (fixed inputs: transient and equilibrium end on the same water table)", d < st, f"{d:.2e} m of stored water (tol SAME_TOL={st})")
NET = re.compile(r"lakes in the solve: (\d+) leaf depressions with (\d+) cells, (\d+) depressions formed by merging")
LINE = re.compile(r"lakes in the solve: \d+ leaf depressions with .*")
builds = {a: LINE.findall(err[a]) for a in arms}
far = apart(final("moving_fx"), final("trans_fixed"))
check("MOVES (the network is built at every report; from another hierarchy each time only when the pit moves; the moving arm ends elsewhere)",
      len(builds["moving_fx"]) > 1 and len(set(builds["moving_fx"])) > 1 and len(set(builds["trans_fixed"])) == 1 and far > 1.0,
      f"builds: inputs fixed {len(builds['trans_fixed'])} ({len(set(builds['trans_fixed']))} different), pit moving {len(builds['moving_fx'])} "
      f"({len(set(builds['moving_fx']))} different); the moving arm ends {far:.2f} m of water from the fixed one")
ct, rs, se = float(os.environ["CLOSES_TOL"]), float(os.environ["RESID_TOL"]), float(os.environ["STATE_EPS_MAX"])
mct = float(os.environ["MOVING_CLOSES_TOL"])
EPS = sys.float_info.epsilon
cyc, res, sta = {}, 0.0, 0.0
for a in ("trans_fixed", "moving_fx", "moving_fx4"):
    L = RunLog(f"{W}/{a}.txt"); R, B = L.col("total_recharge_added"), L.col("budget_residual")
    cyc[a] = max([abs(B[-1]) / R[-1]] + [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))])
    for l in err[a].splitlines():
        if l.startswith("BUDGETTRACE"):
            x = {k: float(v) for k, v in (t.split("=") for t in l.split()[1:])}
            res = max(res, abs(x["d_resid"]) / abs(x["d_rech"])); sta = max(sta, abs(x["d_stor_acc"] - x["d_stor_state"]) / abs(x["d_rech"]) / EPS)
WALK = re.compile(r"walks that ran out of their event guard: (\d+)")
ran = [int(m) for a in arms for m in WALK.findall(err[a])]
check("CLOSES (both transient arms: every report and the end; every step's ledger; nothing DROPPED; no walk ran out)",
      cyc["trans_fixed"] < ct and cyc["moving_fx"] < mct and cyc["moving_fx4"] < mct and res < rs and sta < se and not any("DROPPED" in e for e in err.values()) and ran and max(ran) == 0
      and all("BUDGETTRACE" in err[a] for a in arms),
      ", ".join(f"{a}: {v:.1e}" for a, v in cyc.items()) + f" (tol CLOSES_TOL={ct} fixed, MOVING_CLOSES_TOL={mct} moving); steps: |d_resid|/d_rech {res:.1e} (tol {rs}), "
      f"|acc - state| {sta:.3g} eps (tol {se:.3g}); BUDGETTRACE lines read: {sum(e.count('BUDGETTRACE') for e in err.values())}")
rk = apart(final("moving_fx4"), final("moving_fx"))
rt = float(os.environ["RANKS_TOL"])
check("RANKS (the moving arm at fixed steps: 4 ranks end on the 1-rank table)", rk < rt, f"{rk:.1e} m (tol RANKS_TOL={rt})")
# ---- KNOWN MOVING (carried; see the header) ----
mv = open(f"{W}/trans_moving.err", errors="replace").read()
stopped = int(open(f"{W}/trans_moving.rc").read()) != 0 and "step REJECTED at the floor" in mv
ok = ok and stopped
m = re.search(r"The step error (\S+) exceeds solver.time_step.error_tol (\S+)", mv)
print(f"  {'xfail' if stopped else 'FAIL '} KNOWN MOVING (adaptive steps, the pit moving: the run stops, rejected at the floor): "
      + (f"step error {m.group(1)} against error_tol {m.group(2)}, after {len(NET.findall(mv))} builds of the network" if m else "it ran through")
      + ("" if stopped else "  <-- NOW RUNS: promote it to SAME, REBUILT, CLOSES and RANKS"))
print("PASS: a transient run with the lakes in the solve is the equilibrium run when nothing moves, and keeps its books when the pit moves" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE TRANSIENT TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE TRANSIENT TESTS FAILED"; exit 1

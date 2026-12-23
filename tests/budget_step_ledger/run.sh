#!/bin/bash
# ASSUMES: fixed-dt, conservation   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# PER-STEP WATER LEDGER, swept across the configuration matrix.
#
# WHY THIS EXISTS. The exact water identity is reported once per CYCLE (col 17), and a cycle is many
# steps. A defect confined to ONE step is diluted by every other step in the sum, and one that only
# appears at a coarse step vanishes under refinement before anyone sees it. Task #52 is exactly that
# shape: the ledger over-books removal by up to 2.8% of a step's recharge on the single step where
# surface water first appears, and the CYCLE-level number for the same run is 1.8e-05. Nothing in the
# suite looked at a single step, so it went unseen until a fixture was added that happened to cross the
# land surface at a coarse step. This test removes the luck.
#
# WHAT IT CHECKS, per accepted step, from output.trace: [budget]:
#
#   1. CROSSING EXISTS  the sweep must actually contain a step where surface water FIRST appears
#                       (d_surf transitions 0 -> nonzero). That is the condition the whole test exists
#                       for; if a fixture stops producing it, this test silently stops discriminating.
#   2. STATE == ACC     two INDEPENDENT computations of the step's storage change must agree:
#                         d_stor_acc    what the solver ACCUMULATED
#                         d_stor_state  recomputed from the STATE
#                       This is the sharpest available check that the model's story matches what it did.
#                       It is what established #52 as a FLUX-REPORTING defect and not a state error --
#                       the state is exact to 1.8e-14 across the very step where the ledger fails.
#   3. LEDGER CLOSES    |d_resid| / d_rech under tolerance, every step, every combination.
#
# NORMALISE BY THE STEP'S RECHARGE, never by either operand. Dividing by a quantity that can approach
# zero has produced a confident wrong reading TWICE in this codebase: tests/dt_invariance's `spread`
# (fixed in ad31b40) and my own analysis of this very sweep, which reported an absolute 0.078 against
# terms of 1e+13 as "7.8e-02" and invented a defect that was not there. d_rech is nonzero on every
# step of this sweep, but it is NOT stable, as this line used to say: it is the source the solve was
# given, and on five of the 63 runs one step's d_rech is 5 to 25 times smaller than the run's median
# (the runs and the reason are beside RESID_TOL below). It is kept as the denominator because the
# solves here are tight enough (config.yaml) that such a step still reads far under the bound.
#
# bdf2 IS EXCLUDED FROM CHECK 2, and this is not a fudge. transient_groundwater.cpp accumulates
#     storage = a_c*V(w^{n+1}) - b_c*V(w^n) + c_c*V(w^{n-1})
# a THREE-LEVEL difference, while the state comparison is the two-level V_after - V_before. They are
# different quantities and SHOULD differ -- measured 8.6e-02 to 1.9e+01 on every bdf2 run. Check 3 still
# applies to bdf2; only the storage cross-check does not. See task #53.
#
# Usage:  tests/budget_step_ledger/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }

LAKE=$(readlink -f ../fsm_consistency); MULTI=$(readlink -f ../multilake); CASC=$(readlink -f ../fsm_cascade)
for d in "$LAKE" "$MULTI" "$CASC"; do
    [[ -d "$d/inputs" ]] || ( cd "$d" && python3 make_inputs.py >/dev/null )
done
make_work bledger
PY="${PY:-python3}"
export OMP_NUM_THREADS=1

echo "=== per-step water ledger, swept across fixtures x collectors x integrators x couplings ==="
echo "WTM binary: $WTM"
echo

fail=0
for fx in "lake:$LAKE/inputs:fsm_test" "multilake:$MULTI/inputs:multilake" "cascade:$CASC/inputs:fsm_cascade"; do
IFS=: read -r fn inp reg <<<"$fx"
for coupling in impulse continuous; do
for coll in active_set off implicit explicit; do
for integ in tr-bdf2 backward-euler bdf2; do
    # continuous x explicit is REFUSED by the model (it does not converge, task #44). Skip rather than
    # expect a failure: the refusal has its own coverage, and running it here would only test the guard.
    [[ "$coupling" == "continuous" && "$coll" == "explicit" ]] && continue
    # SEPARATOR IS "__": collector names contain single underscores (active_set), so splitting
    # a single-underscore stem shreds the fields -- it silently defeated both the bdf2
    # exclusion and the xfail lookup when this test was first written.
    stem="${fn}__${coupling}__${coll}__${integ}"
    # THE CONFIG IS A FILE NOW (#83): tests/budget_step_ledger/config.yaml, rendered per sweep cell.
    # Every setting each run resolves to is stated there, and tests/config_identity.py enforces it
    # (this suite is on unconditional since #79 Phase 5). output.trace: [budget] and time_step.mode: fixed are
    # marked LOAD-BEARING in that file: the per-step identity IS the trace, and the sweep must compare
    # cells at a KNOWN step rather than one a controller resized per cell.
    sed -e "s|@INPUTS@|$inp|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$stem|g" \
        -e "s|@ROUTING@|$coupling|g" -e "s|@ITERS@|$(coupling_iters_for "$coupling")|g" -e "s|@COLLECTOR@|$coll|g" -e "s|@INTEG@|$integ|g" \
        -e "s|@REGION@|$reg|g" config.yaml > "$WORK/$stem.yaml"
    if ! "$WTM" "$WORK/$stem.yaml" > "$WORK/$stem.log" 2>&1; then
        echo "  FAIL  RUN FAILED: $stem"; tail -3 "$WORK/$stem.log" | sed 's/^/        /'; fail=1
    fi
done; done; done; done
[[ $fail -eq 0 ]] || { echo "BUDGET STEP LEDGER: FAILED (a run did not complete)"; exit 1; }

# PROMOTED 2026-09-22: was a Python local inside the heredoc, invisible to #121's sweep.
# SPREAD: 0   measured 2026-09-22 by repeat run after promotion.
# DERIVED, ONE-SIDED, RE-MEASURED 2026-12-23 (model at f0de9c2, config.yaml at
#   solver.convergence.water_volume_tol 1e-10): worst |resid|/rech 6.404e-08 over 504 step-checks, at
#   lake__impulse__active_set__bdf2 step 2 (d_resid -1.112598372e+02, d_rech 1.737321184e+09), so the
#   bound has 15.6x of headroom. Next: 5.095e-08, 4.663e-08, 4.299e-08, all on the lake fixture.
#   Per fixture: lake 6.404e-08, cascade 1.123e-08 (cascade__continuous__implicit__tr-bdf2 step 7),
#   multilake 4.617e-09. The bound itself is not moved by this.
# WHAT THE BOUND STOOD ON BEFORE, kept because it says why the tolerance is what it is. At the shipped
#   water_volume_tol 1e-08 the worst was 4.59e-07 when the bound was sized (2026-09-22, ~2.2x), and on
#   the cascade fixture as tests/fsm_cascade/make_inputs.py writes it today (0.1-degree cells, 45 S to
#   42 S) it was 1.515e-06, at cascade__continuous__active_set__bdf2 step 3, and this check FAILED,
#   alike on the laptop (PETSc 3.19.6, gcc 13) and on Agate (PETSc 3.24.5, gcc 11.3.0). That number was
#   not a booking error and not the cap on coupling passes:
#   - It was what the last solve of the step leaves when it stops on its step-size rule. With
#     water_volume_tol alone changed, step 3's d_resid reads -1.678034973e+03 (1e-08),
#     -1.678034973e+03 (1e-09), -4.577445984e-01 (1e-10), -3.762435913e-02 (1e-12) m^3, and step 4's
#     -1.560647040e+04, -5.827960968e+02, 1.475296021e-01, -1.640319824e-03. A booking error would
#     not move with the solve's tolerance. Hence 1e-10 in config.yaml: this suite is for the booking.
#   - The step that reaches the cap of 4 passes is step 1 (d_resid -6.185140991e+01, the same at
#     every tolerance above), not step 3; step 3 stops at pass 4 with the exchange changing by
#     1.788e-05 m, under the 0.01 m tolerance.
#   - Step 3 failed and step 4 did not because of the denominator: step 4 missed by 9.3 times as much
#     water and read 5.661e-07, its d_rech being 2.756659e+10 against step 3's 1.107739e+09.
# THE DENOMINATOR CAN DIP, AND STILL DOES. d_rech is the source the solve was given (the recharge less
#   what the coupling took off the surface), and the identity it closes has the SCHEME's storage on
#   the other side. Under bdf2 that is 1.5 dV(n) - 0.5 dV(n-1): on the run above step 2 stored
#   5.316277310e+10 and step 3 stored 6.174666183e+07, so step 3's storage term is -2.648876656e+10
#   and its source is what is left over the 2.76e+10 of outflow. Five of the 63 runs have a step whose
#   d_rech is under half the run's median d_rech, by these factors (median / smallest), the same at
#   1e-08 and at 1e-10:
#     24.91  cascade__continuous__active_set__bdf2
#     18.01  cascade__continuous__off__bdf2
#     12.03  lake__continuous__implicit__tr-bdf2
#      5.66  lake__continuous__implicit__backward-euler
#      5.32  lake__continuous__implicit__bdf2
#   So a ratio on those steps reads up to 25 times larger than the same miss on their neighbors. With
#   the solves tight that leaves the headroom above; it is the first thing to check if this fails
#   again. Measured and NOT adopted: dividing by abs d_stor_acc + abs d_ocean + abs d_surf +
#   abs d_evap, which cannot dip, gave a worst of 5.649e-07 at 1e-08 and 1.297e-08 at 1e-10.
# A PASS CAN MEAN THE OLD FIXTURE. A checkout whose tests/fsm_cascade/inputs predate eb2dfcf
#   (2026-08-22) still holds the fixture with 1-degree cells, and make_inputs.py is only run when
#   inputs/ is absent. On that fixture, at 1e-08, the three cascade x continuous x active_set runs
#   read at most 1.247e-08. Regenerate the inputs before reading a result.
# SHOWN TO BITE 2026-12-23, by two booking errors put into src/transient_groundwater.cpp one at a time
#   and taken out again, the suite run against each build:
#   - arp.total_solver_recharge accumulated at (1 + 1e-5) times its value: 504 of 504 step-checks
#     fail, every one at |resid|/rech 1.000e-05.
#   - arp.total_evap_removed (the single-stage schemes' line) accumulated at (1 + 1e-5) times its
#     value: 334 of 504 fail, worst 2.484e-04 at cascade__continuous__active_set__bdf2 step 3, the
#     step whose d_rech dips; step 4 of that run reads 9.984e-06. The tr-bdf2 runs book evaporation
#     on another line and are not reached by this one.
#   Without either, 0 of 504 fail and the worst is 6.404e-08.
RESID_TOL="${RESID_TOL:-1e-6}"
# SPREAD: 0   measured 2026-09-22 by repeat run after promotion.
# DERIVED, ONE-SIDED, in units of MACHINE EPSILON rather than metres -- see the note in the heredoc.
#   STATE == ACC compares two independent summations of the SAME quantity, equal in exact arithmetic,
#   so the only honest bound is accumulated rounding. A previous absolute 1e-12 was ~4500 eps and
#   failed at 10400 eps with nothing in the model changed; stating the budget in eps is what fixed it.
STATE_EPS_MAX="${STATE_EPS_MAX:-1048576}"   # 2**20 eps, written out: a shell default must parse as a float
RESID_TOL="$RESID_TOL" STATE_EPS_MAX="$STATE_EPS_MAX" WORK="$WORK" "$PY" - <<'PYX' || fail=1
import os, glob, sys, re
W = os.environ["WORK"]
TOL_RESID = float(os.environ["RESID_TOL"])   # derivation beside the shell default
# STATE == ACC IS A FLOATING-POINT IDENTITY, SO ITS BUDGET IS STATED IN UNITS OF MACHINE EPSILON (#84).
# It compares two independent summations of the SAME storage change: equal in exact arithmetic, so they
# differ only by summation order and the only honest bound is accumulated rounding.
#
# IT WAS `|acc - state| / recharge < 1e-12`, and the NORMALISER IS RIGHT -- recharge is the water moving
# through the step, so it is what makes a disagreement matter or not. What was wrong is 1e-12: that is
# ~4500 eps, which is what a few hundred differently-ordered sums drift by. It failed at 2.29e-12, about
# 10400 eps, and nothing in the model had changed.
#
# A FIRST ATTEMPT AT THIS NORMALISED BY THE SUMS THEMSELVES and was worse: where both sums are near zero
# their relative disagreement is meaningless, and the same steps reported 4.5e+15 ulps. Keeping recharge
# as the scale and moving only the threshold into eps units is the change that is actually justified.
#
# STATE_EPS_BUDGET is a count of eps, not a tolerance: how far two sums over this domain and this many
# steps may drift. Summation error over n terms grows as at worst n*eps, and these are sums over cells
# and steps, so ~1e4 eps is arithmetic. 2**20 leaves two orders of headroom for a larger domain, sits at
# 2.3e-10 of recharge, and is still FIVE orders below the booking error this arm exists to catch -- #52
# shows at 1e-5 of recharge, which is ~4.5e+10 eps.
STATE_EPS_BUDGET = float(os.environ["STATE_EPS_MAX"])   # derivation beside the shell default
EPS = sys.float_info.epsilon
# The ONE known defect (#52): active_set over-books removal on the step where surface water first
# appears. Held with a FLOOR so it keeps a regression test and this suite FAILS the day it closes --
# which means the defect is fixed and the arm must be promoted to a plain check.
# WAS {("multilake", "active_set"): 1e-5} -- #52's arm, held as an expected failure. IT CLOSES NOW.
# Measured 2026-09-11: worst |resid|/rech 3.135e-09 at multilake__continuous__active_set__backward-euler
# step 1, against the plain TOL_RESID of 1e-6 -- a margin of 319x, not a value scraping under a floor.
# The xfail guard is what reported it: it fails the suite on an UNEXPECTED PASS precisely so a defect
# closing cannot be absorbed in silence. Promoted to a plain check, which is what that guard asks for.
XFAIL_RESID = {}

runs = {}
for f in sorted(glob.glob(f"{W}/*.log")):
    stem = os.path.basename(f)[:-4]
    steps = []
    for l in open(f):
        if not l.startswith("BUDGETTRACE"): continue
        d = dict(kv.split("=") for kv in l.split()[1:])
        steps.append({k: float(v) for k, v in d.items()})
    if steps: runs[stem] = steps

fail = 0
if not runs:
    print("  FAIL  no BUDGETTRACE output -- output.trace: [budget] is not reaching the model"); sys.exit(1)

# 1. CROSSING EXISTS -- the condition this test is built around.
crossings = []
for stem, steps in runs.items():
    for k in range(1, len(steps)):
        if steps[k-1]["d_surf"] == 0.0 and steps[k]["d_surf"] > 0.0:
            crossings.append((stem, int(steps[k]["step"]))); break
ok = len(crossings) > 0
fail |= not ok
print(f"  {'PASS' if ok else 'FAIL'}  CROSSING EXISTS  {len(crossings)} runs contain a step where surface "
      f"water FIRST appears (d_surf 0 -> nonzero); this test exists for that step")

# 2 + 3, per run.
worst_state = worst_resid = 0.0
n_state = n_resid = 0
fail_state = fail_resid = 0   # one flag per check, so each summary line gives its OWN verdict
for stem, steps in sorted(runs.items()):
    fn, coupling, coll, integ = stem.split("__")
    xf = XFAIL_RESID.get((fn, coll))
    for s in steps:
        R = abs(s["d_rech"]) or 1.0
        # 2. STATE == ACC. Skipped for bdf2 -- three-level storage, see the header. Task #53.
        if integ != "bdf2":
            # disagreement as a multiple of eps, measured against the water moving through the step
            v = abs(s["d_stor_acc"] - s["d_stor_state"]) / R / EPS
            worst_state = max(worst_state, v); n_state += 1
            if v >= STATE_EPS_BUDGET:
                print(f"  FAIL  STATE==ACC   {stem} step {int(s['step'])}: two storage sums differ by "
                      f"{v:.3g} eps of recharge (budget {STATE_EPS_BUDGET:.3g})")
                fail_state = 1
        # 3. LEDGER CLOSES.
        v = abs(s["d_resid"]) / R
        if xf is None:
            worst_resid = max(worst_resid, v); n_resid += 1
            if v >= TOL_RESID:
                print(f"  FAIL  CLOSES      {stem} step {int(s['step'])}: |resid|/rech {v:.3e}")
                fail_resid = 1

fail |= fail_state | fail_resid
print(f"  {'PASS' if not fail_state else 'FAIL'}  STATE == ACC     two independent storage computations agree over "
      f"{n_state} step-checks; worst disagreement {worst_state:.3g} eps of recharge  (tol STATE_EPS_MAX={STATE_EPS_BUDGET:.3g})")
print(f"  {'PASS' if not fail_resid else 'FAIL'}  LEDGER CLOSES    over {n_resid} step-checks; worst |resid|/rech "
      f"{worst_resid:.2e}  (tol RESID_TOL={TOL_RESID:.0e})")

# The held defect, reported with its measured size so drift is visible rather than absorbed.
for (fn, coll), floor in XFAIL_RESID.items():
    worst = 0.0; where = ""
    for stem, steps in runs.items():
        p = stem.split("__")
        if p[0] != fn or p[2] != coll: continue
        for s in steps:
            v = abs(s["d_resid"]) / (abs(s["d_rech"]) or 1.0)
            if v > worst: worst, where = v, f"{stem} step {int(s['step'])}"
    still = worst > floor
    fail |= not still
    print(f"  {'xfail' if still else 'FAIL '}   KNOWN #52       {fn} x {coll}: worst |resid|/rech {worst:.3e} "
          f"at {where}" + ("" if still else f"  <-- NOW CLOSES (below {floor:.0e}): promote to a check"))

print()
print("BUDGET STEP LEDGER: " + ("ALL PASSED" if not fail else "FAILED"))
sys.exit(1 if fail else 0)
PYX
# `exit $?` stood here from the day this suite was written (24c8d45), and it always exited 0: after
# `python ... || fail=1` the status in $? is that of the assignment, not of the checks. The suite
# printed FAILED from ff4cf75 (2026-12-18) on while check.sh said `ok` and run_all.sh counted a pass.
exit "$fail"

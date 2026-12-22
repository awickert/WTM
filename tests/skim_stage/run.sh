#!/usr/bin/env bash
# ASSUMES: fixed-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SKIM IS HANDED BACK TO THE SOLVE THE WAY THE SOLVE SHED IT: per stage of the step.
#
# Each coupling pass takes what the last pass's solve skimmed at the surface off the cell's
# recharge, and solves the step again. The step is solved in two stages (TR-BDF2), and the skim is
# shed in each. Until 2026-12-19 the next pass took the step's one total off at an even rate. That
# is what the solve shed only where the seep was steady. Where it changed within the step the even
# debit took too little in one stage and too much in the other: on transient Corsica a cell that
# shed at 4.690 and then 4.575 m per step ended the next pass 0.038 m below the surface it had
# been held at, and its neighbor followed (benchmark/first_steps/results_skim_cause_stages.txt).
# Now the debit is kept per stage (trbdf2::SkimDebit, src/tr_bdf2_coefficients.hpp).
#
# THE CHECK IS AN IDENTITY. With the routing placing nothing and no evaporation, the only thing
# the second pass of a step sees that the first did not is the first pass's skim, taken off the
# recharge. Taken off as it was shed, the second pass solves the same two stage equations with the
# surface limit replaced by the debit, so it lands where the first pass landed and sheds nothing
# more. No expected value is derived: the second pass is compared with the first.
#
#   what the code touches : each stage's recharge at a debited cell (trbdf2::stage1_source, stage2_source)
#   what the test reads   : what the second pass shed that the first had not, at the worst cell
#                           (COUPLINGPASS max_cell_change at pass 2: the change of the recharge
#                           grid, and here nothing but the skim changes it)
#   the same object?      : yes. A stage that is debited other than what it shed sheds the
#                           difference again, or ends below the surface; both move that number.
#
# The fixture (make_inputs.py): a hill that drains from a full start, so the seeps at its foot
# weaken within every step; no pit; no evaporation. Fixed 2, 4 and 8-yr steps; every pass solved
# fully (surface_water.coupling.loose_passes: false), so that a pass differs from the one before
# by the coupling and not by the solver's early stop. Only the first step is read: with nothing
# placed by the routing, later steps take one pass.
#
# Asserts, per step length:
#   SHEDS    : the first pass leaves a debit of more than SHED_MIN at some cell. Without a skim
#              the identity holds trivially.
#   UNEVEN   : the largest amount moved between the two stages on a debit's account is above
#              UNEVEN_MIN. Where every seep is steady the old even debit was exact too, and the
#              suite would pass with the mechanism removed.
#   IDENTITY : the second pass sheds less than SAME_MAX more than the first, and the step stops
#              there (2 passes).
#              Measured 2026-12-19: 5.140e-11, 2.809e-10 and 3.302e-10 m at 2, 4 and 8-yr steps.
#              With the stage shift switched off (trbdf2::SkimDebit::shift returning 0, a
#              temporary edit): 3.957e-02, 1.029e-01 and 2.128e-01 m, and 12, 12 and 12 passes
#              were not needed to see it -- the second pass alone fails.
#   CONSERVES: the exact budget closes. The shift moves water between the stages only.
#
# Usage:  tests/skim_stage/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/skim_stage_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
make_work skimstage
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
YR=31536000
echo "=== skim per stage: a pass that takes the skim back off lands where the pass that shed it did ==="
for yr in 2 4 8; do
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|dt$yr|g" \
      -e "s|@DT@|$((YR * yr))|" -e "s|@REPORT@|1|" config.yaml > "$WORK/dt$yr.yaml"
  "$WTM" "$WORK/dt$yr.yaml" > "$WORK/dt$yr.log" 2>&1 || { echo "RUN FAILED: dt$yr"; tail -3 "$WORK/dt$yr.log"; exit 2; }
done
# SHED_MIN  : m. Measured 1.538, 3.077 and 6.153 m at 2, 4 and 8-yr steps. My choice of bar.
# UNEVEN_MIN: m. Measured 3.278e-02, 8.529e-02 and 1.763e-01 m. My choice of bar.
# SAME_MAX  : m. Measured at most 3.302e-10 with the mechanism and at least 3.957e-02 without, so
#             1e-7 sits more than two decades from either. My choice.
# CONS_TOL  : |exact budget residual| / recharge at the end; the bound the other coupling suites use.
export SHED_MIN="${SHED_MIN:-0.5}"
export UNEVEN_MIN="${UNEVEN_MIN:-1e-2}"
export SAME_MAX="${SAME_MAX:-1e-7}"
export CONS_TOL="${CONS_TOL:-1e-7}"
WORK="$WORK" TESTS="$(readlink -f ..)" "$PY" - <<'PY'
import os, re, sys
sys.path.insert(0, os.environ["TESTS"])
import wtm_log
W = os.environ["WORK"]; ok = True
shed_min, uneven_min, same_max, cons_tol = (float(os.environ[k]) for k in ("SHED_MIN", "UNEVEN_MIN", "SAME_MAX", "CONS_TOL"))
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and bool(cond)
def field(line, key): return float(re.search(r" " + key + r"=(\S+)", line).group(1))
for yr in (2, 4, 8):
    skim = [l for l in open(f"{W}/dt{yr}.log", errors="replace") if l.startswith("SKIMBACK step=1 ")]
    cp   = [l for l in open(f"{W}/dt{yr}.log", errors="replace") if l.startswith("COUPLINGPASS step=1 ")]
    if not skim or not cp:
        check(f"IDENTITY, {yr}-yr steps", False, "the first step ran no second pass, so there is nothing to compare"); continue
    debit, shift = field(skim[0], "debit"), field(skim[0], "shift")
    check(f"SHEDS, {yr}-yr steps", debit > shed_min, f"largest debit after the first pass {debit:.3e} m (must exceed SHED_MIN={shed_min})")
    check(f"UNEVEN, {yr}-yr steps", shift > uneven_min, f"largest amount moved between the stages {shift:.3e} m (must exceed UNEVEN_MIN={uneven_min})")
    again = field(cp[0], "max_cell_change")
    check(f"IDENTITY, {yr}-yr steps", again < same_max and len(skim) == 2,
          f"the second pass shed {again:.3e} m more than the first at the worst cell (tol SAME_MAX={same_max}); passes in the step: {len(skim)}")
    L = wtm_log.read_log(f"{W}/dt{yr}.txt")
    r = abs(L.last("exact_budget_residual") / L.last("total_recharge_added"))
    check(f"CONSERVES, {yr}-yr steps", r < cons_tol, f"|exact budget residual| / recharge = {r:.2e} (tol CONS_TOL={cons_tol})")
print("\nSKIM PER STAGE: " + ("ALL PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PY

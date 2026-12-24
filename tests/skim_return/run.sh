#!/usr/bin/env bash
# ASSUMES: fixed-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# SKIM TAKEN IN AN EARLY COUPLING PASS IS GIVEN BACK when the cell then stands below its ceiling.
#
# Each coupling pass of a step debits the recharge grid by what its solve skimmed at the surface.
# Until 2026-12-19 that went one way only. A cell skimmed too much in an early pass (its neighbors
# moved afterwards; tests/skim_stage has the other cause) ended the next pass BELOW its ceiling with the debit still
# on it, and nothing could return the water: the routing carries skim away downhill. On Corsica at
# 8 to 9.5-yr steps two seepage cells side by side fed on each other this way: the lower one fell
# 0.057, 0.116, 0.202 ... 6.0 m below the surface over seven passes while the upper one's skim grew
# from 0.025 to 2.2 m, and a cell beside them stood 0.58 m from the 1-yr answer for forty years
# (benchmark/first_steps). Now such a cell gets back as much of its debit as fills it.
#
# THE CHECK IS AN IDENTITY AT THE PLACE THE MECHANISM ACTS. A cell cannot both have shed water over
# the step and stand short of its ceiling at the end of it. The model's trace line SKIMBACK
# (output.trace: [budget]) prints `short`: how far below its ceiling the worst cell with a debit
# standing ended the pass, in m of water. On the last pass of every step it must be under
# surface_water.coupling.tolerance, the size below which the passes do not resolve the exchange.
#
# One fixture: tests/golden's continuous_eti_arid case (tests/et_eff's inputs), 16 yr at fixed 2-yr and
# 4-yr steps, cap 12.
#
# Asserts:
#   ACTS      : some pass gives skim back (SKIMBACK cells > 0). Without it the suite tests nothing.
#   SETTLED   : at 2-yr steps, on the last pass of every step `short` is under the tolerance, and
#               no step was accepted at the pass cap. Measured 2026-12-19: 8.931e-03 m; 8.615e-03 m
#               once the debit was kept per stage. With the give-back switched off (a probe, not a
#               config key): 4.288e-02 m, so the check fails without the mechanism.
#   SAID      : at 4-yr steps the passes of this fixture do not settle at all, with or without the
#               give-back: every step runs to the cap, exchanging 1.4 to 1.5 m per pass in a
#               two-pass cycle. `short` on the last pass was 9.802e-03 m with the give-back and
#               3.435e-01 m without, but under the tolerance only because the cap is even, so it
#               is printed and NOT asserted. What is asserted is that the run says so: the
#               end-of-run line counts the steps accepted at the cap. That was every step (4 of
#               4) while the depth ramp was the curve. On the line, the default since 2026-12-21,
#               three of the four steps run to the cap and the run reports two as accepted there
#               with the exchange still moving; so the assertion is that it reports at least one,
#               out of the right number of steps, and no more than ran to the cap by the trace's
#               own count of passes.
#   CONSERVES : the exact budget closes. What the accepted pass gives back no solve has delivered,
#               so it goes to the next step with the routing's owed water.
#
# Usage:  tests/skim_return/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../et_eff/inputs/et_eff_t0_topography.tif ]] || (cd ../et_eff && python3 make_inputs.py >/dev/null)
make_work skim
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
YR=31536000
echo "=== skim given back: no cell both sheds water and stands short of its ceiling ==="
for yr in 2 4; do
  sed -e "s|@INPUTS@|$(readlink -f ../et_eff/inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|dt$yr|g" \
      -e "s|@DT@|$((YR * yr))|" -e "s|@REPORT@|$((4 / yr))|" config.yaml > "$WORK/dt$yr.yaml"
  "$WTM" "$WORK/dt$yr.yaml" > "$WORK/dt$yr.log" 2>&1 || { echo "RUN FAILED: dt$yr"; tail -3 "$WORK/dt$yr.log"; exit 2; }
done
# CONS_TOL: |exact budget residual| / recharge at the end. Measured 8.98e-12 (2 yr) and 1.11e-09
#   (4 yr) on 2026-12-19. 1e-7 is the bound the other coupling suites use. My choice.
export CONS_TOL="${CONS_TOL:-1e-7}"
WORK="$WORK" TESTS="$(readlink -f ..)" "$PY" - <<'PY'
import os, re, sys
sys.path.insert(0, os.environ["TESTS"])
import wtm_log
W = os.environ["WORK"]; ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and bool(cond)
def field(line, key): return float(re.search(r" " + key + r"=(\S+)", line).group(1))
gave, worst = {}, {}
for yr in (2, 4):
    cfg = open(f"{W}/dt{yr}.yaml").read()
    tol = float(re.search(r"^\s+tolerance:\s*(\S+)", cfg, re.M).group(1))   # surface_water.coupling.tolerance
    cap = int(re.search(r"^\s+iterations:\s*(\d+)", cfg, re.M).group(1))    # surface_water.coupling.iterations
    last, n_gave, w, to_cap = None, 0, 0.0, 0
    for l in open(f"{W}/dt{yr}.log", errors="replace"):
        if l.startswith("SKIMBACK"):
            last = l; n_gave += field(l, "cells") > 0
        elif l.startswith("BUDGETTRACE") and last is not None:   # one per step, after its last pass
            w = max(w, field(last, "short")); to_cap += field(last, "pass") == cap; last = None
    gave[yr], worst[yr] = n_gave, w
    L = wtm_log.read_log(f"{W}/dt{yr}.txt")
    steps = L.last("solves_done"); r = abs(L.last("exact_budget_residual") / L.last("total_recharge_added"))
    said = [l for l in open(f"{W}/dt{yr}.log", errors="replace") if l.startswith("coupling passes:")]
    if yr == 2:
        check(f"SETTLED, {yr}-yr steps", w < tol and not said,
              f"largest shortfall on a step's last pass, over {steps:.0f} steps: {w:.3e} m of water (tol = surface_water.coupling.tolerance = {tol}); "
              f"steps accepted at the pass cap: {'none' if not said else said[0].split(':')[1].split('reached')[0].strip()}")
    else:
        m = re.search(r"coupling passes: (\d+) of (\d+) iterated", said[0]) if said else None
        check(f"SAID, {yr}-yr steps", m is not None and 1 <= int(m.group(1)) <= to_cap and int(m.group(2)) == steps,
              f"the run reports {m.group(1) if m else 'no'} of {m.group(2) if m else '?'} steps accepted at the pass cap "
              f"({steps:.0f} steps run, {to_cap} of them to the cap of {cap} passes by the trace); "
              f"shortfall on the last pass {w:.3e} m, not asserted")
    ct = float(os.environ["CONS_TOL"])
    check(f"CONSERVES, {yr}-yr steps", r < ct, f"|exact budget residual| / recharge = {r:.2e} (tol CONS_TOL={ct})")
check("ACTS", gave[2] > 0 and gave[4] > 0, f"passes that gave skim back: {gave[2]} at 2-yr steps, {gave[4]} at 4-yr steps (each must be > 0)")
print("\nSKIM RETURN: " + ("ALL PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PY

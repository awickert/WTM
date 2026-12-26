#!/usr/bin/env bash
# ASSUMES: adaptive-dt   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE GROWTH TRIAL NEVER STOPS THE SOLVE OF A STEP CUT TO THE END OF A REPORT.
#
# WHY THIS SUITE EXISTS (2026-12-26; benchmark/minneopa/results.txt, 94). Under adaptive steps a longer length is put
# on trial (growth by cost, src/WTM.cpp), and while a trial is under way a solve that spends twice what the same model
# time costs at the old length is stopped and its step rejected (VolumeStepConverged, src/transient_groundwater.cpp).
# The design (the comment at GROWTH BY COST) says a step cut to the end of a report is not one of the trial's steps:
# its length is the report's remainder. The stop did not know that. A short remainder's budget is under one
# iteration, so on Minneopa every such step under a trial was rejected after 1 to 5 iterations and retried. Now
# AppCtx::dtc_step_cut carries the cut into the stop, which passes over it.
#
# The fixture: tests/ghost_cell's strip from saturation with tests/saturated_start/config.yaml, the stop off (30 yr
# of 1-yr reports, so that many steps are cut), error_tol 0.01 and a 20-day first step. Probe of 2026-12-26 (Agate
# job 11246380, 1 rank): with the check, 12 cut steps taken while a trial was under way and no stop on one; without
# it, 3 cut steps stopped by the trial.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   REACHED : WHERE THE MECHANISM ACTS: at least one step cut to a report's end was attempted while a trial was under
#             way, so the stop had a cut step to pass over. (1) dtc_trial_left > 0 with dtc_step_cut; (2) DTCUT with
#             trial_left > 0 (an accepted cut step) or DTFAIL kind=trial cut=1 (a stopped one); (3) yes.
#   NEVER   : no solve of a cut step was stopped by the trial. (1) the stop in VolumeStepConverged; (2) DTFAIL
#             kind=trial cut=1, written from the same dtc_step_cut; (3) yes.
#   RUNS    : the run ends without an error.
# SHOWN TO BITE 2026-12-26 (Agate, a build with `!uc->dtc_step_cut` taken out of the stop): NEVER fails (see the
# CHANGELOG entry for the job).
#
# Usage:  tests/trial_cut_step/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../ghost_cell/inputs/ghost_cell_test_t0_topography.tif ]] || ( cd ../ghost_cell && python3 make_inputs.py >/dev/null )
IN=$(readlink -f ../ghost_cell/inputs)
make_work trialcut
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
sed -e "s|@INPUTS@|$IN|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|cut|g" -e "s|@MAXIT@|10000|" \
    -e "s|^    error_tol: 0.001 .*|    error_tol: 0.01   # this suite's: trials under way on many cut steps|" \
    -e "s|^    dt: 31536000 .*|    dt: 1728000   # this suite's: 20 days\n    crossing_rule: false   # default (stated: tests/lib.sh's DECLARED)|" \
    -e "s|^  total: .*|  total: \"30yr\"   # this suite's|" -e "s|^  report_interval: .*|  report_interval: \"1yr\"   # this suite's: many cut steps|" \
    -e "s|^    tol: 0.001 .*|    tol: 0   # this suite's: never stops; the steps, not the equilibrium, are the subject|" \
    ../saturated_start/config.yaml > "$WORK/cut.yaml"
for k in "    crossing_rule: false " "    error_tol: 0.01 " "    dt: 1728000 " "  total: \"30yr\"" "  report_interval: \"1yr\"" "    tol: 0 " "    dt: true"; do
    grep -q "^$k" "$WORK/cut.yaml" || { echo "SETUP FAILED: '$k' not in cut.yaml"; exit 2; }
done
echo "=== a step cut to a report's end while a trial of growth is under way: is its solve left alone? ==="
"$WTM" "$WORK/cut.yaml" > "$WORK/cut.err" 2>&1; rc=$?
WORK="$WORK" RC="$rc" "$PY" - <<'PY'
import os, re
W = os.environ["WORK"]; rc = int(os.environ["RC"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
text = open(f"{W}/cut.err", errors="replace").read()
lines = text.splitlines()
kv = lambda l: dict(t.split("=", 1) for t in l.split()[1:] if "=" in t)
cut_on_trial = [kv(l) for l in lines if l.startswith("DTCUT") and int(kv(l)["trial_left"]) > 0]
stopped_cut = [kv(l) for l in lines if l.startswith("DTFAIL") and kv(l).get("kind") == "trial" and kv(l).get("cut") == "1"]
stopped_full = [kv(l) for l in lines if l.startswith("DTFAIL") and kv(l).get("kind") == "trial" and kv(l).get("cut") == "0"]
check("REACHED", len(cut_on_trial) + len(stopped_cut) >= 1,
      f"{len(cut_on_trial)} cut step(s) taken under a trial, {len(stopped_cut)} stopped by it")
check("NEVER", not stopped_cut and all("cut" in kv(l) for l in lines if l.startswith("DTFAIL")),
      f"{len(stopped_cut)} cut step(s) stopped by the trial" + (f": dt {[f['dt'] for f in stopped_cut][:3]}" if stopped_cut else "")
      + f"; {len(stopped_full)} full step(s) stopped by it (allowed)")
err = re.findall(r"ERROR[^\n]*", text)
check("RUNS", rc == 0, f"exit {rc}" + (f"; {err[0][:160]}" if err else ""))
print("TRIAL CUT STEP: " + ("ALL PASSED" if ok else "FAILED"))
raise SystemExit(0 if ok else 1)
PY
exit $?   # make_work's EXIT trap keeps the work dir when this is not 0

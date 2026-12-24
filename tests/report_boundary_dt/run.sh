#!/usr/bin/env bash
# ASSUMES: adaptive-dt, dt-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# END OF A REPORT: does the adaptive controller keep its step size across it?
#
# WHY THIS SUITE EXISTS. The last step of a report is cut to the time remaining. The controller then
# proposed the next step from that SHORT step, so every report restarted small and spent steps
# growing back, and a run's cost and answer depended on how often it reported. It also amplified
# rounding: runs on different MPI rank counts drifted apart in step size at each report boundary
# (7e-10, 4.6e-08, 2.7e-06, 7.4e-04 relative over four reports on tests/xrank_adaptive). The size
# the controller asked for before the cut is now carried across. Record:
# benchmark/transient_ocean_elevation/README.md, "After the fix".
#
# One equilibrium case (tests/golden's transient fixture, held fixed in time), 32 yr, run twice:
#   one    a single 32 yr report
#   four   four 8 yr reports
# Reporting writes output and nothing else here, so the two runs differ only in where steps are cut.
#
# Asserts:
#   CUTS    : the four-report run cuts a step at a report end at least twice, and at least one cut
#             step is under half the size the controller asked for. Without that nothing is tested.
#   CARRIES : after every cut, the next step the run takes is the size the controller asked for
#             before the cut (or the next report's length, if that is shorter). Read from the
#             DTCARRY and DTTRACE trace lines, which print the values the loop itself uses.
#   STEPS   : the four-report run takes at most STEPS_PER_CUT more steps per extra report than the
#             one-report run.
#   CAP     : with solver.time_step.dt_max a quarter of solver.time_step.dt, no step is longer than dt_max, the
#             first included (it was not held to dt_max until 2026-12-24).
#
# Usage:  tests/report_boundary_dt/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
INPUTS=$(readlink -f ../golden/inputs)
[[ -f "$INPUTS/transient_test_ta_topography.tif" ]] || (cd ../golden && python3 make_transient_inputs.py >/dev/null)
make_work reportdt
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/report_boundary_dt/config.yaml.
run_arm() { # $1 stem, $2 report interval in nominal 8 yr steps
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@REPORT@|$2|" \
      config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1 (report_interval=$2)"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== end of a report: does the adaptive controller keep its step size? ==="
run_arm one  4
run_arm four 1
export DT_MAX=63072000   # 2 yr, a quarter of the config's dt
sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|cap|g" -e "s|@REPORT@|1|" \
    -e "s|^    dt_min: .*|&\n    dt_max: \"${DT_MAX}s\"|" config.yaml > "$WORK/cap.yaml"
"$WTM" "$WORK/cap.yaml" > "$WORK/cap.err" 2>&1 || { echo "RUN FAILED: cap"; tail -3 "$WORK/cap.err"; exit 2; }

# STEPS_PER_CUT: extra accepted steps per extra report. Measured: one report 13 steps, four reports
# 18 with the carry (5 extra over 3 extra reports) and 26 without it (13 extra). One extra step per
# report is the cut step itself. The value is my choice.
export STEPS_PER_CUT=2
export REPORT_SECONDS=252288000
WORK="$WORK" "$PY" - <<'PY'
import os, re, sys
W = os.environ["WORK"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def lines(stem):
    return open(f"{W}/{stem}.err", errors="replace").read().splitlines()
def steps(stem):
    return sum(int(n) for n in re.findall(r"adaptive dt: (\d+) steps", "\n".join(lines(stem))))
def reports(stem):
    return len(re.findall(r"adaptive dt: \d+ steps", "\n".join(lines(stem))))

# Each carry, with the first step size the run tries after it (None after the last step of the run).
carries = []
pending = None
for l in lines("four"):
    m = re.search(r"DTCARRY cut_dt=(\S+) controller_next=(\S+) carried=(\S+)", l)
    if m:
        pending = dict(cut=float(m[1]), ctl=float(m[2]), carried=float(m[3]), nxt=None)
        carries.append(pending)
        continue
    m = re.match(r"DTTRACE dt=(\S+)", l)
    if m and pending is not None:
        pending["nxt"] = float(m[1]); pending = None

check("CUTS (a step is cut at a report end, and by a lot)",
      len(carries) >= 2 and any(c["cut"] < 0.5 * c["carried"] for c in carries),
      f"{len(carries)} cuts in {reports('four')} reports; cut / asked-for = "
      + ", ".join(f"{c['cut'] / c['carried']:.3f}" for c in carries))

rep = float(os.environ["REPORT_SECONDS"])
followed = [c for c in carries if c["nxt"] is not None]
worst = max((abs(c["nxt"] - min(c["carried"], rep)) / c["carried"] for c in followed), default=float("inf"))
check("CARRIES (the step after a cut is the size asked for before it)",
      len(followed) >= 2 and worst < 1e-9,
      f"{len(followed)} cuts are followed by a step; max |next - asked-for| / asked-for = {worst:.3e}; "
      + "next / (grow x cut) = " + ", ".join(f"{c['nxt'] / c['ctl']:.2f}" for c in followed))

per = float(os.environ["STEPS_PER_CUT"])
s1, s4, r1, r4 = steps("one"), steps("four"), reports("one"), reports("four")
check("STEPS (reporting more often costs few extra steps)",
      r1 == 1 and r4 == 4 and s4 - s1 <= per * (r4 - r1),
      f"one report: {s1} steps; four reports: {s4} steps; {s4 - s1} extra over {r4 - r1} extra "
      f"reports (allowed STEPS_PER_CUT={per:g} each)")
cap = float(os.environ["DT_MAX"])
dts = [float(m[1]) for l in lines("cap") if (m := re.match(r"DTTRACE dt=(\S+)", l))]
check("CAP (no step is longer than dt_max, the first included)",
      bool(dts) and max(dts) <= cap * (1 + 1e-9),
      f"{len(dts)} steps, first {dts[0] if dts else float('nan'):.6e} s, longest "
      f"{max(dts, default=float('nan')):.6e} s, dt_max {cap:.6e} s")

print("PASS: the controller keeps its step size across a report" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "REPORT BOUNDARY DT TESTS PASSED"; exit 0; }
echo "REPORT BOUNDARY DT TESTS FAILED"; exit 1

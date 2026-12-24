#!/usr/bin/env bash
# ASSUMES: adaptive-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A SATURATED START UNDER THE SHIPPED DEFAULT: does the model take its first step?
#
# WHY THIS SUITE EXISTS (benchmark/minneopa/results.txt, 61). Until 2026-12-26 the adaptive estimate drew its line
# through the start of the step and TR-BDF2's first stage in HEAD and measured the deviation in stored WATER. The
# stored water bends at the surface over the smoothing width eps, so a table leaving the surface (every cell of a
# saturated start) was charged (1/gamma - 1)(1 - p) eps / 2 of water at ANY step length (2.652e-03 m at p = 0.25,
# eps = 0.01): a floor, not an error of the step. The default error_tol of an equilibrium run is 1e-03, under the
# floor's rms, so the first step was rejected until the retries ran out ("adaptive dt: step failed after max
# retries") on this strip (tests/golden's below_ground, left out of tests/golden_in_solve for it) and on Corsica.
# The line is now drawn in stored water (est_line_volume, src/update_effective_storativity.hpp).
#
# The fixture: tests/ghost_cell's inputs, ten flat land cells at 100 m in one row with ocean rows on both sides, a
# saturated start, and a config that states only what a user must (the case, dt, fdepth, the outputs) plus the
# step trace: everything else is the default, so adaptive steps at the resolved error_tol 1e-03.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   RUNS   : the run ends without an error and writes its last report. (1) the controller's verdicts; (2) the exit
#            status and the 6-yr raster; (3) yes, for what a user sees.
#   ORDER  : WHERE THE MECHANISM ACTS. Over the full solves of the first step's rejected attempts the estimate falls
#            with the step as an estimate of order 2 must: the median observed order between successive attempts is
#            at least ORDER_MIN. (1) the estimate's part that rejects (eint); (2) DTTRACE eint and dt, printed from
#            it; (3) yes. A floor shows as an order near 0 (head line: 0.0 to 0.3 here).
#   FIRST  : the first step is accepted within the controller's retries, and the count is printed. (1) the
#            reject loop; (2) DTTRACE accepted on the full solves before the first STEPTIME; (3) yes.
# ORDER_MIN = 1.0 is a PROPOSAL: the volume line measures 1.96, 1.97, 1.96 on this fixture (Agate job 11079887,
# under a trial switch), the head line 0.0 to 0.3.
#
# SHOWN TO BITE: TO BE RUN (Agate unreachable when this was written, 2026-12-26). The build of c2c13247 (the head
# line) must fail RUNS and ORDER; record the job here.
#
# Usage:  tests/saturated_start/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../ghost_cell/inputs/ghost_cell_test_t0_topography.tif ]] || ( cd ../ghost_cell && python3 make_inputs.py >/dev/null )
IN=$(readlink -f ../ghost_cell/inputs)
make_work saturatedstart
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
export ORDER_MIN=1.0
cat > "$WORK/strip.yaml" <<YML
run:
  type: equilibrium
  initial_water_table: saturated
time:
  total: "6yr"
  report_interval: "2"
  save_every_n_reports: 9999
transmissivity:
  fdepth:
    a: 200
    b: 150
    fmin: 2
solver:
  time_step:
    dt: 31536000
io:
  source: '$IN'
  region: 'ghost_cell_test'
  time_start: 't0'
  time_end: 't0'
output:
  outfile_prefix: '$WORK/strip_'
  run_log: '$WORK/strip.txt'
  directory: '$WORK/strip_prov'
  if_exists: overwrite
  trace:
    dt: true   # LOAD-BEARING: DTTRACE is what ORDER and FIRST read
YML
echo "=== a saturated start under the shipped default: does the first step go? ==="
"$WTM" "$WORK/strip.yaml" > "$WORK/strip.err" 2>&1; rc=$?
WORK="$WORK" RC="$rc" "$PY" - <<'PY'
import glob, os, re, statistics, math
W = os.environ["WORK"]; rc = int(os.environ["RC"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
text = open(f"{W}/strip.err", errors="replace").read()
last = sorted(glob.glob(f"{W}/strip_*6yr.tif"))
err = re.findall(r"ERROR[^\n]*", text)
check("RUNS", rc == 0 and len(last) == 1, f"exit {rc}, 6-yr raster {'written' if last else 'MISSING'}"
      + (f"; {err[0][:160]}" if err else ""))
head = text.split("STEPTIME", 1)[0] if "STEPTIME" in text else text
kv = lambda l: {k: float(v) for k, v in (t.split("=", 1) for t in l.split()[1:] if "=" in t)}
full = [kv(m.group(0)) for m in re.finditer(r"DTTRACE [^\n]*", head)]
full = [x for x in full if x["loose"] == 0]
rej = [x for x in full if x["accepted"] == 0]
p = [math.log(a["eint"] / b["eint"]) / math.log(a["dt"] / b["dt"])
     for a, b in zip(rej, rej[1:]) if a["dt"] != b["dt"] and a["eint"] > 0 and b["eint"] > 0]
pm = statistics.median(p) if p else float("nan")
check("ORDER", len(p) >= 1 and pm >= float(os.environ["ORDER_MIN"]),
      f"median observed order {pm:.2f} over {len(p)} pairs of rejected full solves (orders "
      + " ".join(f"{x:.2f}" for x in p) + f"; ORDER_MIN={os.environ['ORDER_MIN']})")
acc = [x for x in full if x["accepted"] == 1]
check("FIRST", len(acc) >= 1, f"first step accepted after {len(rej)} rejected full solve(s)"
      + (f" at dt {acc[0]['dt']:.4g} s, eint {acc[0]['eint']:.4g} against tol {acc[0]['tol']:.4g}" if acc else ""))
print("SATURATED START: " + ("ALL PASSED" if ok else "FAILED"))
raise SystemExit(0 if ok else 1)
PY
exit $?   # make_work's EXIT trap keeps the work dir when this is not 0

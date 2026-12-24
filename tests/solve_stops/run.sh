#!/usr/bin/env bash
# ASSUMES: adaptive-dt   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A SOLVE THAT ENDS WITHOUT CONVERGING SAYS SO, AND THE RUN COUNTS IT.
#
# WHY THIS SUITE EXISTS (Andy, 2026-12-26: "The silent first-step stall: make noisy at least"). Under adaptive
# steps a TR-BDF2 first stage that ran to the iteration cap returned its reject before any line was printed:
# no CONVERGED or DIVERGED line, no DTTRACE, and the step was retried at a quarter. On Esquibel's first step from
# saturation that was 182 of 307 s of a 16-rank run, unseen. Now (src/transient_groundwater.cpp,
# say_solve_stopped) such a solve prints "SOLVE NOT CONVERGED: <which solve>, step of <dt> ...: reached the
# iteration cap of <n> ... after <n> iterations, residual <r>; the step is rejected and retried at <dt'> s", a
# DTFAIL line under output.trace: dt, and the run closes with "solves not converged: N (C at the iteration cap
# ...". What the step DOES at the cap is unchanged.
#
# The fixture: tests/ghost_cell's strip from saturation (as tests/saturated_start), the shipped default but for
# solver.max_iterations: 2, so the first 1-yr step's solves reach the cap and shorter ones converge.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   REACHED  : at least one solve, a first stage among them, ended at the cap; otherwise nothing below is tested.
#              (1) the solve's stop; (2) DTFAIL kind=cap stage=stage1; (3) yes.
#   SPEAKS   : every DTFAIL has its ordinary line, one for one, and a solve at the cap reports the cap's iterations.
#              (1) say_solve_stopped's two prints; (2) both lines; (3) yes.
#   RETRIED  : WHERE THE MECHANISM ACTS: the step after each stop is attempted at the length the line says (the
#              stopped length times solver.time_step.shrink, or the length a trial of growth by cost grew from).
#              (1) the reject loop's next length; (2) the next DTTRACE or DTFAIL dt against the DTFAIL's next;
#              (3) yes.
#   COUNTED  : the closing line's total and cap count equal the lines. (1) AppCtx::solve_stops_*; (2) "solves not
#              converged: N (C at the iteration cap of 2"; (3) yes.
#   RUNS     : the run ends without an error.
# max_iterations 2 is the suite's choice, NOT YET RUN (Agate unreachable, 2026-12-26): if the run cannot finish at
# 2, raise it to the smallest value that both reaches the cap on the first step and finishes. SHOWN TO BITE: TO BE
# RUN on the build of c2c13247 (REACHED must fail there: no DTFAIL line exists).
#
# Usage:  tests/solve_stops/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../ghost_cell/inputs/ghost_cell_test_t0_topography.tif ]] || ( cd ../ghost_cell && python3 make_inputs.py >/dev/null )
IN=$(readlink -f ../ghost_cell/inputs)
make_work solvestops
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
export MAXIT=2 SHRINK=0.25
cat > "$WORK/cap.yaml" <<YML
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
  max_iterations: $MAXIT   # LOAD-BEARING: the cap this suite makes the solves reach
  time_step:
    dt: 31536000
io:
  source: '$IN'
  region: 'ghost_cell_test'
  time_start: 't0'
  time_end: 't0'
output:
  outfile_prefix: '$WORK/cap_'
  run_log: '$WORK/cap.txt'
  directory: '$WORK/cap_prov'
  if_exists: overwrite
  trace:
    dt: true   # LOAD-BEARING: DTFAIL and DTTRACE are what RETRIED reads
YML
echo "=== a solve that ends at the iteration cap: does it speak, and is it counted? ==="
"$WTM" "$WORK/cap.yaml" > "$WORK/cap.err" 2>&1; rc=$?
WORK="$WORK" RC="$rc" "$PY" - <<'PY'
import os, re
W = os.environ["WORK"]; rc = int(os.environ["RC"]); maxit = int(os.environ["MAXIT"]); shrink = float(os.environ["SHRINK"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
text = open(f"{W}/cap.err", errors="replace").read()
lines = text.splitlines()
kv = lambda l: dict(t.split("=", 1) for t in l.split()[1:] if "=" in t)
fails = [kv(l) for l in lines if l.startswith("DTFAIL")]
said = [l for l in lines if l.startswith("SOLVE NOT CONVERGED:")]
caps = [f for f in fails if f.get("kind") == "cap"]
check("REACHED", any(f.get("stage") == "stage1" for f in caps),
      f"{len(caps)} solve(s) at the cap, {sum(1 for f in caps if f.get('stage') == 'stage1')} of them TR-BDF2's first stage")
stage1 = sum(1 for l in said if "TR-BDF2 stage 1" in l)
check("SPEAKS", len(said) == len(fails) and len(fails) >= 1
      and all(f"after {maxit} iterations" in l for l in said if "iteration cap" in l),
      f"{len(said)} ordinary line(s) for {len(fails)} DTFAIL; {stage1} of them stage 1; first: {said[0][:200] if said else 'none'}")
# the attempt after each stop: the next DTTRACE or DTFAIL in the output
seq = [(l.split()[0], float(kv(l)["dt"]), kv(l)) for l in lines if l.startswith(("DTTRACE", "DTFAIL"))]
bad = []
for k, (tag, dt, d) in enumerate(seq):
    if tag != "DTFAIL": continue
    nxt = float(d["next"])
    after = next((x for x in seq[k + 1:]), None)
    if after is None or abs(after[1] - nxt) > 1e-9 * nxt:
        bad.append((dt, nxt, after[1] if after else None))
shrunk = sum(1 for f in fails if abs(float(f["next"]) - shrink * float(f["dt"])) <= 1e-9 * float(f["dt"]))
check("RETRIED", len(fails) >= 1 and not bad, f"{len(fails)} stop(s), each next attempt at the length its line said; "
      f"{shrunk} of them the stopped length x {shrink} (the others went back from a trial of growth by cost)"
      + (f"; MISMATCHED (dt, said, taken) {bad[:3]}" if bad else ""))
m = re.search(r"solves not converged: (\d+) \((\d+) at the iteration cap of (\d+)", text)
check("COUNTED", m is not None and int(m.group(1)) == len(said) and int(m.group(2)) == len(caps) and int(m.group(3)) == maxit,
      (f"closing line: {m.group(0)}" if m else "no closing line") + f"; lines {len(said)}, at the cap {len(caps)}")
err = re.findall(r"ERROR[^\n]*", text)
check("RUNS", rc == 0, f"exit {rc}" + (f"; {err[0][:160]}" if err else ""))
print("SOLVE STOPS: " + ("ALL PASSED" if ok else "FAILED"))
raise SystemExit(0 if ok else 1)
PY
exit $?   # make_work's EXIT trap keeps the work dir when this is not 0

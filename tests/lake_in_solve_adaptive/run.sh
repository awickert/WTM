#!/usr/bin/env bash
# ASSUMES: adaptive-dt, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE ADAPTIVE CONTROLLER WITH THE LAKES IN THE SOLVE: with routing: in_solve and adaptive steps (the default
# pair), does the controller take the same steps on 1 and 4 ranks, and keep its step size across a report?
#
# WHY THIS SUITE EXISTS. tests/xrank_adaptive and tests/report_boundary_dt ask these of the FillSpillMerge
# coupling. Under in_solve the error estimate no longer leaves out the cells FillSpillMerge changed, and the
# lakes' walk is inside every evaluation, so the step sequence across ranks is a fresh claim there.
#
# The fixture: tests/lake_in_solve_ranks' (a field of pits in chains filling and spilling, lake units and
# overflow links that cross ranks), its config, with adaptive steps as tests/lake_in_solve states them and
# the trace of every step (output.trace: dt). Arms, 12 yr each: 1 rank, 4 ranks by cells and 4 by catchment,
# one report per 2 yr; and 1 rank with a single report.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   TOOK     : the controller changed the step (accepted steps of more than one size), or nothing is tested.
#   SEQUENCE : the accepted steps are the same on 4 ranks as on 1: the same number, and each step's size within
#              SEQ_TOL. (1) the controller's dt; (2) the DTTRACE lines the loop prints from it; (3) yes.
#   AGREE    : and the final water table is the same, to RANKS_TOL (tests/lake_in_solve_ranks').
#   BOOKS    : and the budget's columns are the same at every report (tests/lake_in_solve_ranks' BOOKS): the table
#              alone does not show water lost on its way between ranks into a lake that is full.
#   CARRIES  : after a step cut short at a report end, the next step is the size the controller asked for
#              before the cut (or the report's length). (1) the carried size; (2) DTCARRY and DTTRACE; (3) yes.
#   STEPS    : six reports cost at most STEPS_PER_CUT more steps per extra report than one report.
#
# A KNOWN FAULT, CARRIED (found by this suite, 2026-12-24). tests/xrank_adaptive also holds each step's error
# ESTIMATE to SEQ_TOL across rank counts, because a different estimate is how two rank counts come to take
# different steps. Under in_solve it differs by up to 2.9e-02 (relative) between 1 and 4 ranks, mostly in its
# coupling part (DTTRACE ecpl; the count of cells it is taken over, ncpl, 145 against 144 on one step), on full
# and on loose passes alike; its integrator part, eint, differs by up to 6.7e-03. On this fixture the steps taken are the same
# all the same (why, where the estimates differ, has not been measured). Held as an expected failure (KNOWN
# ESTIMATE); the suite fails the day it closes.
#
# SHOWN TO BITE 2026-12-24, on Agate, by breaks put one at a time into a throwaway build of the same commit, never
# committed (each switched on by an environment variable, WTM_BITE_*). Without a break the build passes.
#   what a rank receives over an overflow link x0.9: BOOKS fails (3.2e-02 by cells, 8.7e-03 by catchment), job
#     11057726. SEQUENCE and AGREE do not: the lakes that receive across the links are full, and the steps and the
#     table come out the same (which is why BOOKS was added). The estimate moves further apart (KNOWN ESTIMATE,
#     1.9e-01).
#   NOT SHOWN TO BITE here: CARRIES and STEPS (no break of the carry was built; tests/report_boundary_dt bites the
#   same checks under the coupling), TOOK (a guard).
#
# Usage:  tests/lake_in_solve_adaptive/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
CH=$(readlink -f ../lake_in_solve_ranks)
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
make_work lakeadaptive
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|'
run_arm() { # $1 stem, $2 ranks, $3 dev.lake_owners, $4 report interval in nominal 1-yr steps
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|$3|" -e "s|@CUT@|equal|" \
      -e "s|^  report_interval: \"2\".*|  report_interval: \"$4\"|" -e "$ADAPT" \
      -e "s|^    dt: false|    dt: true   # LOAD-BEARING: DTTRACE and DTCARRY are what this suite reads|" "$CH/config.yaml" > "$WORK/$1.yaml"
  grep -q "^    dt: true" "$WORK/$1.yaml" && grep -q "^    mode: adaptive" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  if [ "$2" -gt 1 ]; then $MPIRUN -n "$2" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== the adaptive controller with the lakes in the solve: the same steps on every rank count, and carried across a report? ==="
run_arm a1   1 cells     2
run_arm a4   4 cells     2
run_arm a4c  4 catchment 2
run_arm one  1 cells     12

# TOLERANCES (proposals). SEQ_TOL: tests/xrank_adaptive's relative bound on each step's size and estimate. RANKS_TOL:
# tests/lake_in_solve_ranks'. STEPS_PER_CUT: tests/report_boundary_dt's. Measured 2026-12-24 (Agate, job 11057020): dt 0.0,
# AGREE 0.0 m, CARRIES 0.0, STEPS 4 extra over 5 extra reports; est 2.9e-02 (KNOWN ESTIMATE).
export SEQ_TOL=1e-4 RANKS_TOL=1e-7 STEPS_PER_CUT=2 REPORT_SECONDS=63072000 BOOKS_TOL=1e-9
WORK="$WORK" CH="$CH" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
import wtm_volume as VOL
W, CH = os.environ["WORK"], os.environ["CH"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def lines(a): return open(f"{W}/{a}.err", errors="replace").read().splitlines()
def kv(l): return {k: v for k, v in (t.split("=", 1) for t in l.split()[1:] if "=" in t)}
def accepted(a):
    return [{k: float(v) for k, v in kv(l).items()} for l in lines(a) if l.startswith("DTTRACE") and kv(l).get("accepted") == "1"]
seq = {a: accepted(a) for a in ("a1", "a4", "a4c", "one")}
sizes = sorted(set(round(s["dt"]) for s in seq["a1"]))
check("TOOK (the controller changed the step)", len(seq["a1"]) > 0 and len(sizes) > 1,
      f"{len(seq['a1'])} accepted steps on 1 rank, of {len(sizes)} sizes from {sizes[0] if sizes else 0} to {sizes[-1] if sizes else 0} s")
tol = float(os.environ["SEQ_TOL"])
def worst(a, k):
    return max((abs(x[k] - y[k]) / abs(y[k]) for x, y in zip(seq[a], seq["a1"]) if y[k] != 0), default=float("inf"))
same_n = {a: len(seq[a]) == len(seq["a1"]) for a in ("a4", "a4c")}
check("SEQUENCE (4 ranks by cells and by catchment take the 1-rank steps)",
      all(same_n.values()) and all(worst(a, "dt") < tol for a in ("a4", "a4c")),
      ", ".join(f"{a}: {len(seq[a])} steps against {len(seq['a1'])}, dt {worst(a, 'dt'):.1e}" for a in ("a4", "a4c"))
      + f" (tol SEQ_TOL={tol})")
# ---- KNOWN ESTIMATE (carried; see the header) ----
est = {a: (worst(a, "est"), worst(a, "eint")) for a in ("a4", "a4c")}
still = any(e > tol for e, _ in est.values())
ok = ok and still
print(f"  {'xfail' if still else 'FAIL '} KNOWN ESTIMATE (each step's error estimate on 4 ranks against 1 rank, relative): "
      + ", ".join(f"{a}: est {e:.1e} (of it eint {i:.1e})" for a, (e, i) in est.items())
      + ("" if still else f"  <-- NOW WITHIN SEQ_TOL={tol}: promote est into SEQUENCE"))
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
land = tif(f"{CH}/inputs/chains_t0_mask.tif") > 0; poro = tif(f"{CH}/inputs/chains_porosity.tif")
last = lambda a: tif(sorted(glob.glob(f"{W}/{a}_0*.tif"))[-1])
rt = float(os.environ["RANKS_TOL"])
agree = {a: float(np.abs(VOL.volume_diff(last(a), last("a1"), poro))[land].max()) for a in ("a4", "a4c")}
check("AGREE (the final table on 4 ranks is the 1-rank table)", all(v < rt for v in agree.values()),
      ", ".join(f"{a}: {v:.1e} m" for a, v in agree.items()) + f" (tol RANKS_TOL={rt})")
sys.path.insert(0, "..")
from wtm_log import RunLog
btol = float(os.environ["BOOKS_TOL"])
cols = ["total_recharge_added", "total_evap_removed", "total_loss_to_ocean", "total_ocean_outflow", "stored_volume"]
L1 = RunLog(f"{W}/a1.txt")
books = {a: max(abs(x - y) / max(abs(y), 1.0) for c in cols for x, y in zip(RunLog(f"{W}/{a}.txt").col(c), L1.col(c))) for a in ("a4", "a4c")}
check("BOOKS (the budget's columns are the same on 4 ranks as on 1, at every report)", all(v < btol for v in books.values()),
      ", ".join(f"{a}: {v:.1e}" for a, v in books.items()) + f" (tol BOOKS_TOL={btol})")
carries, pending = [], None
for l in lines("a1"):
    m = re.search(r"DTCARRY cut_dt=(\S+) controller_next=(\S+) carried=(\S+)", l)
    if m:
        pending = dict(cut=float(m[1]), carried=float(m[3]), nxt=None); carries.append(pending); continue
    m = re.match(r"DTTRACE dt=(\S+)", l)
    if m and pending is not None:
        pending["nxt"] = float(m[1]); pending = None
rep = float(os.environ["REPORT_SECONDS"])
followed = [c for c in carries if c["nxt"] is not None]
w = max((abs(c["nxt"] - min(c["carried"], rep)) / c["carried"] for c in followed), default=float("inf"))
check("CARRIES (the step after a cut at a report end is the size asked for before it)",
      len(followed) >= 2 and w < 1e-9,
      f"{len(carries)} cuts, {len(followed)} followed by a step; max |next - asked-for| / asked-for {w:.1e}")
per = float(os.environ["STEPS_PER_CUT"])
s1, s6 = len(seq["one"]), len(seq["a1"])
check("STEPS (six reports cost few extra steps against one)", s6 - s1 <= per * 5,
      f"one report: {s1} steps; six reports: {s6}; {s6 - s1} extra over 5 extra reports (allowed STEPS_PER_CUT={per:g} each)")
print("PASS: the controller takes the same steps on every rank count and carries its step across a report" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE ADAPTIVE TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE ADAPTIVE TESTS FAILED"; exit 1

#!/usr/bin/env bash
# ASSUMES: rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SECANT STEP BETWEEN PASSES LEAVES THE CELLS THE LAKE WALK ANSWERS FOR ALONE (routing: in_solve).
#
# WHY THIS SUITE EXISTS. The secant step (WTM.cpp, accelerate_placement) admits a cell when the slope of what
# FillSpillMerge still owes against what the cell kept lies in (-2, 0). At a cell the walk follows, FillSpillMerge
# places water in one pass and nothing in the next once the solve has leveled the lake, and the slope is then -2
# EXACTLY, the bound, so one unit in the last place of FillSpillMerge's answer decided whether the cell was given
# half its placement: on tests/lake_in_solve_adaptive's fixture before 2026-12-24, 18 cells on 1 rank and 13 on 4,
# and the next pass's full solves ended 0.396 m apart (benchmark/minneopa/results.txt, 59 and 69). Those cells
# now take the plain step.
#
# The fixture: tests/lake_in_solve_ranks' (pits in chains filling and spilling), with adaptive steps as
# tests/lake_in_solve_adaptive runs them and the step tolerance at 1e-3, so that the loose first pass asks for
# the next passes in full: the situation in which the ties were taken. 1 rank and 4.
# The run writes, per call of the secant step, its counts (WTM_SECANT_TRACE) and the placement the grid carries
# after it, every cell, with the walk's cells marked (WTM_SECANT_DUMP); both are diagnostics, off unless asked.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   TIES  (a guard): the walk cells' slopes do reach -2 (|slope + 2| <= 1e-9) on both rank counts, or the run did
#         not meet the situation and nothing below is tested. (1) the slope; (2) the trace's count of it; (3) yes.
#   WALK  : no cell the walk follows is admitted, at any call, on either rank count. (1) the cells given the
#           secant step; (2) the trace's count of the admitted cells the walk follows; (3) yes.
#   GRID  : the placement the grid carries after each call is the same on 1 and 4 ranks at every cell, to
#           GRID_TOL. (1) g_flow.P after the step; (2) its dump; (3) yes.
#
# SHOWN TO BITE 2026-12-25, on Agate, with the build of the same branch before the repair (45f3dae7): see BITES.
#
# Usage:  tests/secant_walk_cells/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
CH=$(readlink -f ../lake_in_solve_ranks)
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
make_work secantwalk
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|'
run_arm() { # $1 stem, $2 ranks
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|work|" \
      -e "$ADAPT" -e "s|^    error_tol: .*|    error_tol: 0.001   # LOAD-BEARING: the loose first pass then asks for full passes|" \
      "$CH/config.yaml" > "$WORK/$1.yaml"
  grep -q "^    mode: adaptive" "$WORK/$1.yaml" && grep -q "^    error_tol: 0.001" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  if [ "$2" -gt 1 ]; then
    WTM_SECANT_TRACE="$WORK/$1.trace" WTM_SECANT_DUMP="$WORK/$1.dump" $MPIRUN -n "$2" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else
    WTM_SECANT_TRACE="$WORK/$1.trace" WTM_SECANT_DUMP="$WORK/$1.dump" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== the secant step between passes leaves the walk's cells alone, and does the same on 1 and 4 ranks? ==="
run_arm s1 1
run_arm s4 4
# GRID_TOL (a proposal): measured 2026-12-25 (Agate, job 11081590, the repaired build) 8.924e-10 m at most over 46
# calls; before the repair 4.971e-05 (job 11081321). 1e-8 sits between, ten times above the first.
export GRID_TOL=1e-8
WORK="$WORK" "$PY" - <<'PY'
import os, sys
import numpy as np
W = os.environ["WORK"]; tol = float(os.environ["GRID_TOL"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def trace(a):
    rows = []
    for line in open(f"{W}/{a}.trace"):
        rows.append({k: float(v) for k, v in (t.split("=") for t in line.split()[1:])})
    return rows
def dump(a):
    P = {}
    for line in open(f"{W}/{a}.dump"):
        t = line.split()
        if t[0] == "P": P[int(t[1])] = np.array(t[2:], dtype=float)
    return P
T = {a: trace(a) for a in ("s1", "s4")}
tot = lambda a, k: int(sum(r[k] for r in T[a]))
check("TIES (the walk cells' slopes reach the bound -2; a guard)", all(tot(a, "ties2_walk") > 0 for a in T),
      ", ".join(f"{a}: {tot(a, 'ties2_walk')} walk cells within 1e-9 of -2 over {len(T[a])} calls" for a in T))
check("WALK (no cell the walk follows is admitted)", all(tot(a, "admitted_walk") == 0 for a in T),
      ", ".join(f"{a}: {tot(a, 'admitted_walk')} admitted walk cells, {tot(a, 'admitted')} admitted in all" for a in T))
P1, P4 = dump("s1"), dump("s4")
calls = sorted(set(P1) & set(P4))
worst = max((float(np.abs(P1[c] - P4[c]).max()) for c in calls), default=float("inf"))
check("GRID (the placement after each call is the same on 1 and 4 ranks)", len(P1) == len(P4) and worst <= tol,
      f"{len(P1)} and {len(P4)} calls; largest |difference| {worst:.3e} m (tol GRID_TOL={tol})")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "SECANT WALK CELLS TESTS PASSED"; exit 0; }
echo "SECANT WALK CELLS TESTS FAILED"; exit 1

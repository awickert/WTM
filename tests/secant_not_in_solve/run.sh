#!/usr/bin/env bash
# ASSUMES: rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SECANT STEP BETWEEN PASSES IS NOT TAKEN UNDER model: integrated, AND STILL IS UNDER model: separate.
#
# WHY THIS SUITE EXISTS. The secant step (WTM.cpp, accelerate_placement) was built for the separate model's leaky lakes.
# Under integrated the solve levels a lake itself, so FillSpillMerge places water in one pass and nothing in the next,
# and the step's slope is then its own bound of -2 EXACTLY: one unit in the last place decided whether a cell was
# given half its placement, and 1 and 4 ranks parted (benchmark/minneopa/results.txt, 59, 69 and 70). Andy,
# 2026-12-24: the step is deprecated there, so the passes do not call it.
#
# The fixture: tests/lake_in_solve_ranks' (pits in chains filling and spilling), with adaptive steps as
# tests/lake_in_solve_adaptive runs them. 1 rank and 4 under integrated, and 1 rank under
# separate (routing: continuous).
# WTM_SECANT_TRACE writes one line per call of the step; WTM_PLACEMENT_DUMP writes the placement every pass hands
# the next one, every cell. Both are diagnostics, off unless asked.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   MET   (a guard): both integrated runs have steps of three passes or more, where the step would have been taken.
#         (1) the passes; (2) the dump's (step, pass) of every pass that another follows; (3) yes.
#   OLD   (a guard): under separate the trace does record calls, and they admit cells, so its silence below
#         means something. (1) the calls; (2) the trace's lines; (3) yes.
#   NONE  : under integrated no call is made, on either rank count. (1), (2), (3) as OLD.
#   GRID  : the placement each pass hands the next is the same on 1 and 4 ranks at every cell, to GRID_TOL.
#         (1) g_flow.P as the next solve is given it; (2) its dump; (3) yes.
#
# SHOWN TO BITE 2026-12-24, on the laptop (PETSc 3.19), with master's code before the repair: see section 70.
# WHERE GRID BITES DEPENDS ON THE STEP TOLERANCE, because rounding decides: of eight tried from 0.0003 to 0.1, the
# old code admitted different cells on 1 and 4 ranks at 0.002 only. That is the one used. At 0.005 and above the
# rank counts part with or without the secant step, by the jump in the residual's scale at the surface (69, part 2).
#
# Usage:  tests/secant_not_in_solve/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
CH=$(readlink -f ../lake_in_solve_ranks)
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
make_work secantnot
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    max_retries: 15\n    norm: rms|'
run_arm() { # $1 stem, $2 ranks, $3 model
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|work|" \
      -e "$ADAPT" -e "s|^    error_tol: .*|    error_tol: 0.002   # LOAD-BEARING: where rounding parted the rank counts before the repair|" \
      -e "s|^    tolerance_share: .*|    tolerance_share: 5e-4   # x error_tol (0.002 m) = 1e-6 m of water, as the fixture asks for|" \
      "$CH/config.yaml" > "$WORK/$1.integrated"
  local own=(); [ "$3" = separate ] && own=("${SEPARATE_FOR_LAKES[@]}" "surface_water.routing=continuous" "solver.time_step.grow_if_niter_leq=8   # baseline (tests/CONFIG_BASELINE.md)" "evaporation.et_iterated=false   # as measured when this suite was written")
  python3 ../to_model.py "$3" "${own[@]}" < "$WORK/$1.integrated" > "$WORK/$1.yaml" || exit 2
  grep -q "^    mode: adaptive" "$WORK/$1.yaml" && grep -q "^    error_tol: 0.002" "$WORK/$1.yaml" \
    && grep -q "^model: $3\$" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  local go=("$WTM"); [ "$2" -gt 1 ] && go=($MPIRUN -n "$2" "$WTM")
  WTM_SECANT_TRACE="$WORK/$1.trace" WTM_PLACEMENT_DUMP="$WORK/$1.placed" "${go[@]}" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== no secant step between passes under integrated, and the same placement on 1 and 4 ranks? ==="
run_arm s1 1 integrated
run_arm s4 4 integrated
run_arm old 1 separate
# GRID_TOL: a test bound. Measured 2026-12-24 (laptop): 1.24e-10 m at most; before the repair 3.17e-03.
export GRID_TOL=1e-8
WORK="$WORK" "$PY" - <<'PY'
import os, re, sys
import numpy as np
W = os.environ["WORK"]; tol = float(os.environ["GRID_TOL"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def admitted(a):   # per call of the secant step, the cells it admitted; no file: no call
    p = f"{W}/{a}.trace"
    return [int(re.search(r" admitted=(\d+)", l)[1]) for l in open(p)] if os.path.exists(p) else []
def placed(a):     # [(step, pass, placement)] of every pass that another follows
    out = []
    for line in open(f"{W}/{a}.placed"):
        t = line.split()
        out.append((int(t[1]), int(t[2]), np.array(t[3:], dtype=float)))
    return out
P1, P4 = placed("s1"), placed("s4")
third = {a: sum(1 for s, p, _ in P if p >= 2) for a, P in (("s1", P1), ("s4", P4))}
check("MET (passes past the second, where the step would have been taken; a guard)", all(v > 0 for v in third.values()),
      ", ".join(f"{a}: {v}" for a, v in third.items()))
old = admitted("old")
check("OLD (the trace sees the step under the separate model; a guard)", sum(old) > 0, f"{len(old)} calls, {sum(old)} cells admitted")
n1, n4 = admitted("s1"), admitted("s4")
check("NONE (no secant step under integrated)", not n1 and not n4,
      f"s1: {len(n1)} calls, {sum(n1)} cells admitted; s4: {len(n4)} calls, {sum(n4)} cells admitted")
same = [x[:2] for x in P1] == [x[:2] for x in P4]
worst = max((float(np.abs(x[2] - y[2]).max()) for x, y in zip(P1, P4)), default=float("inf"))
moved = max((float(np.abs(x[2]).max()) for x in P1), default=0.0)
check("GRID (the placement each pass hands the next is the same on 1 and 4 ranks)", same and moved > 0 and worst <= tol,
      f"{len(P1)} and {len(P4)} handed on, {'the same' if same else 'DIFFERENT'} passes; largest placement {moved:.3e} m, "
      f"largest |difference| {worst:.3e} m (tol GRID_TOL={tol})")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "SECANT NOT IN SOLVE TESTS PASSED"; exit 0; }
echo "SECANT NOT IN SOLVE TESTS FAILED"; exit 1

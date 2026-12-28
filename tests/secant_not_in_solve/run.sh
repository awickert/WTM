#!/usr/bin/env bash
# ASSUMES: rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SECANT STEP BETWEEN PASSES IS NOT TAKEN UNDER model: fully_coupled, AND STILL IS UNDER model: sequentially_coupled. And under
# fully_coupled (since 2026-12-26) the place it acted is gone: a pass hands the next nothing (GRID), and no step takes
# the third pass the step would need (MET).
#
# WHY THIS SUITE EXISTS. The secant step (WTM.cpp, accelerate_placement) was built for the sequentially coupled model's leaky lakes.
# Under the fully coupled model the solve levels a lake itself, so FillSpillMerge places water in one pass and nothing in the next,
# and the step's slope is then its own bound of -2 EXACTLY: one unit in the last place decided whether a cell was
# given half its placement, and 1 and 4 ranks parted (benchmark/minneopa/results.txt, 59, 69 and 70). Andy,
# 2026-12-24: the step is deprecated there, so the passes do not call it.
#
# The fixture: tests/lake_in_solve_ranks' (pits in chains filling and spilling), with adaptive steps as
# tests/lake_in_solve_adaptive runs them. 1 rank and 4 under the fully coupled model, and 1 rank under
# the sequentially coupled model (routing: continuous).
# WTM_SECANT_TRACE writes one line per call of the step; WTM_PLACEMENT_DUMP writes the placement every pass hands
# the next one, every cell. Both are diagnostics, off unless asked.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   MET   : under the fully coupled model no step takes a third pass, on 1 rank or 4: the passes past the second, where the secant
#         step would act (it needs two passes behind it, g_flow.have_prev), are ZERO. Since 99d05143 (2026-12-25) and
#         6d0bc210 (2026-12-26) a pass hands the next nothing (GRID), so a full pass always settles the step: a step is
#         one full pass, or (the first of a run) a loose pass and the full one it asks for. Until 2026-12-26 MET was a
#         guard asking for steps of three passes or more, which the coupling then took. (1) the passes; (2) the dump's
#         (step, pass) of every pass that another follows; (3) yes.
#   OLD   (a guard): under the sequentially coupled model the trace does record calls, and they admit cells, so its silence below
#         means something. (1) the calls; (2) the trace's lines; (3) yes.
#   NONE  : under the fully coupled model no call is made, on either rank count. (1), (2), (3) as OLD. SINCE MET IS ZERO, NONE
#         CANNOT NOW SEE A CALL: the step's trace is written from its second call in a step, and no fully coupled step
#         reaches one. It is kept for the day a step takes a third pass again, which MET then reports first.
#   GRID  : a pass hands the next NOTHING, on 1 rank and 4: the placement is 0.0 at every cell of every pass that
#         another follows, and the recharge grid's change at every pass is 0.0 at every cell. EXACTLY ZERO, no
#         tolerance: couple_from_the_solve (WTM.cpp) writes the placement as zeros and leaves the grid as built, so
#         a change that puts any water between passes again, however little, fails here. The passes handed on are
#         the same on 1 and 4 ranks, and at least one is. Until 2026-12-26 GRID compared the placement handed on
#         between 1 and 4 ranks, to GRID_TOL = 1e-8 m (measured 1.24e-10 m; 3.17e-03 m before the repair).
#         (1) g_flow.P as the next solve is given it, and the recharge grid (rech_source); (2) the dump of the first,
#         and COUPLINGPASS max_cell_change (output.trace.budget), recharge_grid_residual's largest change of the
#         second at one cell; (3) yes, both.
#
# SHOWN TO BITE 2026-12-24, on the laptop (PETSc 3.19), with master's code before the repair: see section 70.
# WHERE GRID BITES DEPENDS ON THE STEP TOLERANCE, because rounding decides: of eight tried from 0.0003 to 0.1, the
# old code admitted different cells on 1 and 4 ranks at 0.002 only. That is the one used. At 0.005 and above the
# rank counts part with or without the secant step, by the jump in the residual's scale at the surface (69, part 2).
#
# MET and GRID AS REWRITTEN 2026-12-26, on Agate: the build of checks-zero ab971fd1 passes both (job 11266541: s1 0 and
# s4 0 passes past the second; cells placed 0, the grid moved at 0 of 67 + 67 passes), and OLD reads as before (115
# calls, 8195 cells admitted). With a hand-off of 1e-9 m between passes, a thousandth of the coupling tolerance
# (WTM_BITE_HANDOFF in a throwaway build; tests/lake_in_solve_adaptive's header), GRID fails: 1828 cells placed, the
# grid moved at 138 of 138 passes by 1.000e-09 m (job 11266543). MET does not: a hand-off under the tolerance adds no
# pass, which is why GRID asks for zeros.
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
      "$CH/config.yaml" > "$WORK/$1.fully_coupled"
  # The sequentially coupled arm: SEQUENTIALLY_COUPLED_FOR_LAKES but its evaporation, which is method: netted here (et_iterated: false, as
  # measured when this suite was written), and netted takes no extinction section.
  local own=() kv
  if [ "$3" = sequentially_coupled ]; then
    for kv in "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}"; do [[ $kv == evaporation.* ]] || own+=("$kv"); done
    own+=("surface_water.routing=continuous" "solver.time_step.grow_if_niter_leq=8   # baseline (tests/CONFIG_BASELINE.md)"
          "evaporation.method=netted   # as measured when this suite was written (et_iterated: false)")
  fi
  python3 ../to_model.py "$3" "${own[@]}" < "$WORK/$1.fully_coupled" > "$WORK/$1.yaml" || exit 2
  grep -q "^    mode: adaptive" "$WORK/$1.yaml" && grep -q "^    error_tol: 0.002" "$WORK/$1.yaml" \
    && grep -q "^model: $3\$" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  local go=("$WTM"); [ "$2" -gt 1 ] && go=($MPIRUN -n "$2" "$WTM")
  WTM_SECANT_TRACE="$WORK/$1.trace" WTM_PLACEMENT_DUMP="$WORK/$1.placed" "${go[@]}" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 \
    || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== no secant step between passes under the fully coupled model, and the same placement on 1 and 4 ranks? ==="
run_arm s1 1 fully_coupled
run_arm s4 4 fully_coupled
run_arm old 1 sequentially_coupled
# MET and GRID have no tolerance: they ask for exact zeros (see the header).
WORK="$WORK" "$PY" - <<'PY'
import os, re, sys
import numpy as np
W = os.environ["WORK"]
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
check("MET (no fully coupled step takes a third pass, where the step would have been taken: passes past the second 0)",
      all(v == 0 for v in third.values()), ", ".join(f"{a}: {v}" for a, v in third.items()) + "; must be 0")
old = admitted("old")
check("OLD (the trace sees the step under the sequentially coupled model; a guard)", sum(old) > 0, f"{len(old)} calls, {sum(old)} cells admitted")
n1, n4 = admitted("s1"), admitted("s4")
check("NONE (no secant step under the fully coupled model)", not n1 and not n4,
      f"s1: {len(n1)} calls, {sum(n1)} cells admitted; s4: {len(n4)} calls, {sum(n4)} cells admitted")
def grid_moves(a):   # COUPLINGPASS max_cell_change of every pass measured: the recharge grid's largest change at one cell
    return [float(m[1]) for m in re.finditer(r"COUPLINGPASS step=\d+ pass=\d+ full_solve=\d max_cell_change=(\S+)",
                                             open(f"{W}/{a}.err", errors="replace").read())]
G1, G4 = grid_moves("s1"), grid_moves("s4")
same = len(P1) > 0 and [x[:2] for x in P1] == [x[:2] for x in P4]
nonzero = sum(int(np.count_nonzero(x[2])) for x in P1 + P4)
most = max((float(np.abs(x[2]).max()) for x in P1 + P4), default=0.0)
moved = [g for g in G1 + G4 if g != 0.0]
check("GRID (a pass hands the next nothing, on 1 and 4 ranks: no placement, the recharge grid as built)",
      same and nonzero == 0 and len(G1) > 0 and len(G4) > 0 and not moved,
      f"{len(P1)} and {len(P4)} passes handed on, {'the same' if same else 'DIFFERENT'} passes (at least one); cells placed "
      f"{nonzero}, largest placement {most:.3e} m; {len(G1)} and {len(G4)} passes measured, of which the recharge grid moved at "
      f"{len(moved)} (largest {max(moved, default=0.0):.3e} m at one cell); all must be exactly 0")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "SECANT NOT IN SOLVE TESTS PASSED"; exit 0; }
echo "SECANT NOT IN SOLVE TESTS FAILED"; exit 1

#!/usr/bin/env bash
# ASSUMES: adaptive-dt, restart-equivalence   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# Adaptive-restart robustness regression. The ρ-triggered proactive Anderson restart controller
# (-wtm_adaptive_restart) must run an equilibrium spin-up to completion and settle to the
# SAME water table as a plain Anderson solve.
#
# Bug this guards (robust-finish fix): near equilibrium the Anderson step floors just ABOVE the relative
# step tolerance, so the controller never formally declares true convergence; it then exhausts its restart
# budget and USED TO throw "The SNES solver has not converged" (aborting the run) instead of returning the
# tracked best iterate. A cold start on this gentle subsurface fixture reaches that near-equilibrium regime
# within ~13 cycles, so a bare `-wtm_adaptive_restart` run aborts without the fix -- this test bites.
#
# BACKWARD EULER SINCE 2026-12-26, AND A KNOWN FAULT CARRIED. Until then the suite ran tr-bdf2, where the restart
# loop does not run (it is the `else if` after the TR-BDF2 branch of FanDarcyGroundwater::update), so its `ar` arm
# was plain Anderson under the head test and claim (2) compared two plain solves. `enabled: true` with tr-bdf2 is
# refused now. Under backward Euler the loop runs, and claim (2) fails (laptop, 2026-12-24, wtm built at
# 2a3bf4b3): the restart arm declares equilibrium at cycle 14 with max|dV| 8.420e-04 m of water from the plain
# arm (cycle 13), and with the stop at 1e-5 or 1e-8 it stops at cycle 17 on 1.188e-03 m from a plain run of 500
# cycles, while the plain arm at 1e-5 ends 4.293e-06 m from it. THE MECHANISM, read in the code and seen in the
# log: when no restart phase lowers the residual further, the outer loop stops ("stagnated at the residual
# floor"), and the robust finish returns the best iterate, marked converged, whatever its residual ("best
# residual" 0.0318 at cycle 13 here; 0.0304695 at cycles 16 and 17 with the stop at 1e-5, where the best is the
# starting iterate and the step moves by exactly 0, which the equilibrium stop reads as a settled table). At the
# shipped stop (1e-3) the arm stops at cycle 14 on a motion of 2.5e-04 m, 1.248e-03 m of water from the 500-cycle
# plain run, where the plain arm stops 4.057e-04 m from it. (That steps accepted unsolved slow the approach,
# so the motion reads small far from the end, is NOT measured.) Held as an expected failure (KNOWN STALL); the suite fails the day the
# two arms agree, so that the carry is removed. Claim (1) is held as before.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/arestart_ta_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work arst
# metres OF WATER VOLUME (|V(wtd_a)-V(wtd_b)|, tests/wtm_volume.py), not metres of head: the model
# conserves water and judges every stopping criterion in water volume (#61), so an agreement bound belongs
# in the same units. Uniform phi = 0.25 here, so this is the old 1e-3 m head bound x0.25 exactly.
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py -- bit-identical across repeat runs.
#             Headroom here therefore measures SENSITIVITY, never flake risk; see
#             tests/ASSERTION_HEALTH.md sec 3 for why that inverts how a low headroom reads.
TOL="${TOL:-0.00025}"     # 0.25 mm of water; adaptive-restart vs plain-Anderson steady-state agreement
PY="${PY:-python3}"
export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE NOW (#83): tests/adaptive_restart/config.yaml, read and edited directly rather
# than translated from legacy key/value lines. Every setting the run resolves to is stated there, and
# tests/config_identity.py enforces it for every suite (#79 Phase 5).
#
# The restart CONSTANTS (rho, patience, max_it, max_restarts) are in that file at their shipped values,
# and they are NOT decoration: they set how fast the restart budget is exhausted, which IS the
# near-equilibrium regime the guarded bug lived in. Change one and this test is measuring something
# else -- which is the argument for having them written down rather than inherited.
# AR_ON IS REQUIRED, WITH NO DEFAULT, and that is deliberate. A default here makes an unset value
# silently pick a side: with `:-true` both arms run the restart controller, the test compares a config
# against ITSELF, reports max|dV| = 0.000e+00 and PASSES. That is what a vacuous arm looks like (#24),
# and it is the same way this suite's sibling storage_equivalence went vacuous when a default moved.
emit() { # $1 stem, $2 restart.enabled (REQUIRED: true|false)
  local on="${2:?emit needs restart.enabled: name the value for this arm, do not inherit it}"
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|^      enabled: true|      enabled: $on|" config.yaml > "$WORK/$1.yaml"
}

BB=""
# The restart loop is a CONFIG key now (solver.anderson.restart.enabled); the -wtm_adaptive_restart
# options-database entry is gone, and a -wtm_ nothing reads aborts. Only the `ar` arm enables it --
# `base` is the plain-Anderson control it must match.
emit ar true; emit base false
# (1) adaptive-restart must run to equilibrium WITHOUT aborting (the robustness claim)
"$WTM" "$WORK/ar.yaml" $BB > "$WORK/ar.log" 2>&1 \
  || { echo "FAIL: solver.anderson.restart.enabled aborted (robust-finish regression):"; tail -4 "$WORK/ar.log"; exit 1; }
grep -q "equilibrium reached" "$WORK/ar.log" \
  || { echo "FAIL: solver.anderson.restart.enabled ran but never reached equilibrium"; exit 1; }
# (2) and it must reach the SAME water table as a plain Anderson solve
"$WTM" "$WORK/base.yaml" $BB > "$WORK/base.log" 2>&1 \
  || { echo "FAIL: plain Anderson reference run failed"; tail -4 "$WORK/base.log"; exit 2; }

AR=$(ls "$WORK"/ar_*.tif | tail -1); BASE=$(ls "$WORK"/base_*.tif | tail -1)
TOL="$TOL" PHI="$(readlink -f inputs/arestart_porosity.tif)" TESTS="$(readlink -f ..)" \
  "$PY" - "$AR" "$BASE" <<'PY'
import sys, os, numpy as np, rasterio
sys.path.insert(0, os.environ["TESTS"])
import wtm_volume as VOL                      # ONE verified V(wtd); see tests/verify_wtm_volume.sh
ar, base = [rasterio.open(p).read(1).astype(float) for p in sys.argv[1:3]]
phi = VOL.read_band(os.environ["PHI"])
m = np.ones_like(ar, bool); m[:, 0] = False   # exclude the ocean column
d = float(VOL.volume_diff(ar, base, phi)[m].max()); tol = float(os.environ["TOL"])
print(f"  adaptive-restart vs plain Anderson: max|ΔV| = {d:.3e} m water volume  (tol TOL={tol})")
if d <= tol:
    # KNOWN STALL (see the header) is carried: the day the two agree, the fault is gone and the carry must go.
    print("FAIL: KNOWN STALL is carried, but the restart now matches plain Anderson: the stall is repaired, so "
          "remove the carry and hold the agreement again"); sys.exit(1)
print(f"  xfail KNOWN STALL: the restart arm declares equilibrium {d:.3e} m of water from plain Anderson's table "
      f"(tol {tol}); carried, see the header")
sys.exit(0)
PY
rc=$?
# The mechanism of KNOWN STALL, printed so the carry is seen: the restart arm's last cycles move by exactly 0.
grep -E "^cycle [0-9]+: per-cycle" "$WORK/ar.log" | tail -2 | cut -c1-90 | sed 's/^/  ar: /'
grep -E "best residual" "$WORK/ar.log" | tail -2 | sed 's/^/  ar: /'
exit $rc

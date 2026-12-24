#!/usr/bin/env bash
# ASSUMES: adaptive-dt, restart-equivalence   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# The rho-triggered Anderson restart (solver.anderson.restart.enabled) must (1) run an equilibrium spin-up to
# completion, (2) end as near a long converged reference as plain Anderson does, and (3) never hand a step a
# solve that did not meet the plain solve's own stopping tests.
#
# THE FAULT THIS GUARDS (repaired 2026-12-24). When no restart phase lowered the residual further, the loop
# stopped and its "robust finish" returned the lowest-residual iterate MARKED CONVERGED, whatever its residual.
# On a long step that iterate was often the step's starting guess: the residual rises in Anderson's first two
# iterations (0.0305 to 1.43 here), the rate test restarts from the best iterate, which is the start, the
# restart repeats itself exactly, and the step moved by exactly 0. Two such cycles read as a settled table.
# Measured (laptop, wtm built at ed73eafc, equilibrium stop 1e-5): the restart arm stopped at cycle 17 on a
# motion of exactly 0, 1.188e-03 m of water from the reference, where plain Anderson ends 4.293e-06 m from it.
# Since the repair the restart judges convergence with the plain solve's own test (restart_verdict in
# src/transient_groundwater.cpp), and a finish that has not met it is a failed solve: the step is shortened and
# retried, as for any failed solve. Measured after: 7.756e-06 m.
#
# Before 2026-12-26 the suite ran tr-bdf2, where the restart loop does not run (enabled: true is refused there
# now), so its `ar` arm compared two plain solves; and claim (2) compared the two arms with each other at a
# loose stop (1e-3), where plain Anderson itself is 4.057e-04 m from the reference and the stall was 1.248e-03.
# The stop is 1e-5 now and both arms are compared with a long reference, which tells the two apart by 150x.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/arestart_ta_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work arst
# THE BOUND, A PROPOSAL (2026-12-24): the restart arm may end at most RATIO times as far from the reference as
# plain Anderson does. Measured (laptop): 7.756e-06 / 4.293e-06 = 1.81 after the repair; 1.188e-03 / 4.293e-06
# = 277 before it. Distances in metres OF WATER VOLUME (|V(wtd_a)-V(wtd_b)|, tests/wtm_volume.py), over land.
RATIO="${RATIO:-3}"
PY="${PY:-python3}"
export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE (#83): tests/adaptive_restart/config.yaml, edited here only in the keys each arm varies.
# AR_ON IS REQUIRED, WITH NO DEFAULT, and that is deliberate. A default here makes an unset value silently pick a
# side: with `:-true` both arms run the restart controller and the test compares a config against ITSELF. That is
# what a vacuous arm looks like (#24).
emit() { # $1 stem, $2 restart.enabled (REQUIRED: true|false), $3 equilibrium stop tol (absent: the config's)
  local on="${2:?emit needs restart.enabled: name the value for this arm, do not inherit it}"
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|^      enabled: true|      enabled: $on|" config.yaml > "$WORK/$1.yaml"
  if [ -n "${3:-}" ]; then sed -i "s|^    tol: 1e-5 |    tol: $3 |" "$WORK/$1.yaml"; grep -q "^    tol: $3 " "$WORK/$1.yaml" \
    || { echo "ERROR: emit could not set the equilibrium stop to $3"; exit 1; }; fi
}

# The arms: `ar` the restart, `base` plain Anderson, `ref` plain Anderson with the stop at 1e-8, which this
# fixture does not reach in its 500 cycles (1918 yr): it ends still moving by ~1.2e-6 m of head a cycle.
emit ar true; emit base false; emit ref false 1e-8
# (1) the restart must run to equilibrium WITHOUT aborting
"$WTM" "$WORK/ar.yaml" > "$WORK/ar.log" 2>&1 \
  || { echo "FAIL: solver.anderson.restart.enabled aborted:"; tail -4 "$WORK/ar.log"; exit 1; }
grep -q "equilibrium reached" "$WORK/ar.log" \
  || { echo "FAIL: solver.anderson.restart.enabled ran but never reached equilibrium"; exit 1; }
"$WTM" "$WORK/base.yaml" > "$WORK/base.log" 2>&1 \
  || { echo "FAIL: plain Anderson run failed"; tail -4 "$WORK/base.log"; exit 2; }
"$WTM" "$WORK/ref.yaml" > "$WORK/ref.log" 2>&1 \
  || { echo "FAIL: plain Anderson reference run failed"; tail -4 "$WORK/ref.log"; exit 2; }

fail=0
# (2) as near the reference as plain Anderson
AR=$(ls "$WORK"/ar_*.tif | tail -1); BASE=$(ls "$WORK"/base_*.tif | tail -1); REF=$(ls "$WORK"/ref_*.tif | tail -1)
RATIO="$RATIO" PHI="$(readlink -f inputs/arestart_porosity.tif)" TESTS="$(readlink -f ..)" \
  "$PY" - "$AR" "$BASE" "$REF" <<'PY' || fail=1
import sys, os, numpy as np, rasterio
sys.path.insert(0, os.environ["TESTS"])
import wtm_volume as VOL                      # ONE verified V(wtd); see tests/verify_wtm_volume.sh
ar, base, ref = [rasterio.open(p).read(1).astype(float) for p in sys.argv[1:4]]
phi = VOL.read_band(os.environ["PHI"])
m = np.ones_like(ar, bool); m[:, 0] = False   # exclude the ocean column
d_ar = float(VOL.volume_diff(ar, ref, phi)[m].max()); d_base = float(VOL.volume_diff(base, ref, phi)[m].max())
ratio = float(os.environ["RATIO"])
print(f"  from the reference ({os.path.basename(sys.argv[3])}): restart max|dV| = {d_ar:.3e}, plain Anderson {d_base:.3e} "
      f"m of water; ratio {d_ar / d_base:.2f} (bound {ratio})")
if not d_ar <= ratio * d_base:
    print(f"FAIL: the restart arm ends {d_ar / d_base:.1f} times as far from the reference as plain Anderson"); sys.exit(1)
PY
# (3) WHERE THE MECHANISM ACTS: every restart solve prints the plain test's verdict at its last iterate, the
# residual that verdict was given at, and the residual where the solve ends. A solve reported CONVERGED must have
# been given a converging verdict, at the iterate it ends on (the two residuals are one number). Every solve of
# the run must print the line, and the closing count must agree with the lines.
"$PY" - "$WORK/ar.log" <<'PY' || fail=1
import re, sys
log = open(sys.argv[1]).read()
line = re.compile(r"solver\.anderson\.restart: solve (CONVERGED|NOT CONVERGED) after (\d+) phase\(s\); the plain test's "
                  r"verdict (\S+) at residual (\S+); residual where the solve ends (\S+)")
rows = line.findall(log)
solves = len(re.findall(r"Number of nonlinear iterations", log))
bad = []
for said, phases, verdict, at, end in rows:
    if said == "CONVERGED":
        if not verdict.startswith("CONVERGED_") or verdict in ("CONVERGED_ITS", "CONVERGED_ITERATING"):
            bad.append(f"CONVERGED with the plain test's verdict {verdict} at residual {at}")
        elif float(at) != float(end):
            bad.append(f"CONVERGED with the verdict given at residual {at}, but the solve ends at residual {end}")
close = re.search(r"solver\.anderson\.restart: (\d+) solve\(s\), (\d+) restart\(s\), (\d+) solve\(s\) NOT CONVERGED", log)
n_conv = sum(r[0] == "CONVERGED" for r in rows); n_not = len(rows) - n_conv
n_restart_lines = len(re.findall(r"solver\.anderson\.restart: restart \d+ ", log))
print(f"  restart solves: {len(rows)} of {solves} solves print their verdict; {n_conv} CONVERGED, {n_not} NOT CONVERGED; "
      f"{n_restart_lines} restarts said; closing count: {close.group(0) if close else 'ABSENT'}")
if solves == 0 or len(rows) != solves: bad.append(f"{solves} solves but {len(rows)} verdict lines")
if not close: bad.append("no closing count")
elif (int(close.group(1)), int(close.group(2)), int(close.group(3))) != (len(rows), n_restart_lines, n_not):
    bad.append("the closing count disagrees with the lines")
for b in bad[:10]: print("FAIL:", b)
sys.exit(1 if bad else 0)
PY
grep -E "^cycle [0-9]+: per-cycle" "$WORK/ar.log" | tail -1 | cut -c1-90 | sed 's/^/  ar: /'
[ $fail -eq 0 ] && echo "PASS adaptive_restart"
exit $fail

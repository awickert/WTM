#!/usr/bin/env bash
# ASSUMES: solver-invariance   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# SECANT ≡ VOLUME backward-Euler storage equivalence (unit/regression test).
#
# WTM's default backward Euler forms the storage term as S·Δh with the EXACT secant effective storativity
# S = (V(wⁿ⁺¹) − V(wⁿ))/(wⁿ⁺¹ − wⁿ); -wtm_volume_storage uses the stored-volume change ΔV directly. Since S
# is the exact secant, S·Δh ≡ ΔV identically (even across the surface where dV/dh jumps porosity→~1). So on
# two runs that take THE SAME STEPS the two must agree to the solver's precision.
#
# FIXED STEPS, SINCE 2026-12-24, AND THAT IS WHAT MAKES THIS A TEST OF THE STORAGE TERM. The collector
# here is `explicit` (active_set refuses `secant` by name), and under it the table flickers at the
# surface. With mode: adaptive each arm chose its own steps, the flicker amplified their rounding
# differences until the two chose differently, and the suite then measured two step patterns. Measured,
# max|dV| in m of water at the end of report cycles 1, 2, 3:
#     adaptive    6.178e-09   3.612e-07   1.659e-05     385 against 386 steps in cycle 3
#     fixed       8.029e-10   3.343e-09   1.652e-09     200 steps a cycle in both arms
# with 56 of 88 cells at the surface in both. A change to the step controller (cd8789ab) is what turned
# the adaptive form red; no change to the controller can reach this one.
#
# IT ASKS ITS QUESTION WHERE S != Sy: a cell at the surface at the start of a step is carried above it by
# the solve and clamped back after it, so its secant spans the jump in the specific yield. The guard
# below fails the suite if no cell is at the surface at the end of a cycle.
#
# HISTORY. Until 2026-09-11 the fixture carried the placeholder geotransform (~111 km cells) and both
# fields were identically zero: a pass with nothing in it (#34). At a live cell size, with adaptive steps,
# the arms then differed by 2.386e-03 m, whatever the solver tolerance (2.39e-03, 4.46e-03, 2.47e-03 at
# 1e-8, 1e-10, 1e-12), and the suite reported the identity as NOT ASKED (#102). Andy, 2026-09-11: "For the
# #102 tests: note that they are allowed to fail." That was said of the adaptive form, whose reds were
# about the flicker. The flicker itself is the explicit collector's (#103): active_set does not have it.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
# .tif inputs are gitignored -> generate them if absent (needs rasterio, like the other suites)
[[ -f inputs/storeq_ta_topography.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work storeq
# metres OF WATER VOLUME (|V(wtd_a)-V(wtd_b)|, tests/wtm_volume.py), not head: the model conserves water
# and judges every stopping criterion in water volume (#61/#65). Uniform phi = 0.25 on this fixture, so this
# is the old 1e-6 head bound x0.25 exactly -- the same strictness, correctly labelled.
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py, on the adaptive form -- bit-identical across repeat runs.
#             Headroom here therefore measures SENSITIVITY, never flake risk; see
#             tests/ASSERTION_HEALTH.md sec 3 for why that inverts how a low headroom reads.
TOL="${TOL:-2.5e-7}"      # 75 times the largest of the three cycles above (3.343e-09)
PY="${PY:-python3}"
export OMP_NUM_THREADS=1

# Both pins below are load-bearing, and neither was here before 26ad949 -- which made this test VACUOUS.
#   time_integration: with auto now resolving anderson -> tr-bdf2, the storage branch of the residual is
#     never reached at all (tr_stage and bdf2v both take precedence), so neither arm would exercise the
#     thing under test.
#   runoff_collector: the default is active_set, which REQUIRES the b=0 volume path, so
#     dev.storage_form: secant with it now aborts by name. explicit is the collector this identity can
#     be measured under.
# THE CONFIG IS A FILE NOW (#83): tests/storage_equivalence/config.yaml, read and edited directly
# rather than translated from legacy key/value lines. Every setting the run resolves to is stated
# there, and tests/config_identity.py enforces it for every suite (#79 Phase 5).
#
# The two pins described above are now WRITTEN DOWN in that file rather than passed each run --
# solver.time_integration: backward-euler and surface_water.collection.method: explicit -- which is
# what stops either of them going missing again and taking the test's subject with it.
emit() { # $1 stem  [env: STORAGE=volume|secant]
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|^  storage_form: secant|  storage_form: ${STORAGE:-secant}|" config.yaml > "$WORK/$1.yaml"
}

# mask-aware ghost boundary (now the default) so edge land cells are not forced against a
# hard-draining topo-0 ocean pad. Under the old padding, boundary-adjacent SURFACE cells drain so hard that
# the ÷S (secant) vs ÷Sy (tangent) residual scaling leaves a ~1e-4 convergence-region difference there --
# a scaling/conditioning artifact, NOT the identity failing. The ghost boundary removes that edge stress so
# the S·Δh ≡ ΔV identity shows at machine precision (observed ~1e-15) and the test is a clean invariant check.
# STORAGE=secant is now EXPLICIT. It used to be left unset, relying on secant being the default -- and
# when dev.storage_form's default became volume (879a188), that made this test compare volume against
# volume, i.e. a config against ITSELF. It still reported max|dwtd| = 0.000e+00 and still PASSED, which
# is exactly what a vacuous arm looks like.
STORAGE=secant emit secant; STORAGE=volume emit volume
"$WTM" "$WORK/secant.yaml"                     > "$WORK/secant.log" 2>&1 \
  || { echo "RUN FAILED: secant"; tail -3 "$WORK/secant.log"; exit 2; }
"$WTM" "$WORK/volume.yaml" > "$WORK/volume.log" 2>&1 \
  || { echo "RUN FAILED: volume"; tail -3 "$WORK/volume.log"; exit 2; }

# NON-VACUITY GATE. This test compares two runs and asserts they AGREE, so it passes trivially if the
# two arms are the same run -- and that is exactly what happened when dev.storage_form's default became
# volume (879a188) while the secant arm relied on the default: it compared volume against volume,
# reported max|dwtd| = 0.000e+00, and PASSED. An agreement test must prove its arms differ before its
# agreement means anything. Checked on the emitted CONFIGS, which is where the failure actually was.
SEC_FORM=$(grep -oE "storage_form: [a-z]+" "$WORK/secant.yaml" | head -1)
VOL_FORM=$(grep -oE "storage_form: [a-z]+" "$WORK/volume.yaml" | head -1)
echo "  arms: secant -> ${SEC_FORM:-<unset, i.e. the DEFAULT>}   volume -> ${VOL_FORM:-<unset, i.e. the DEFAULT>}"
if [ "$SEC_FORM" != "storage_form: secant" ] || [ "$VOL_FORM" != "storage_form: volume" ]; then
    echo "FAIL: the two arms are not the two forms -- this test would be VACUOUS." >&2
    echo "      Each arm must set dev.storage_form EXPLICITLY; relying on the default is what made it" >&2
    echo "      compare a configuration against itself once that default changed." >&2
    exit 1
fi

TOL="$TOL" PHI="$INP/storeq_porosity.tif" TESTS="$(readlink -f ..)" "$PY" - "$WORK" <<'PY'
import sys, os, glob, numpy as np, rasterio
sys.path.insert(0, os.environ["TESTS"])
import wtm_volume as VOL                      # ONE verified V(wtd); see tests/verify_wtm_volume.sh

# EVERY REPORT CYCLE, not only the last: a difference must not pass because the last one happened to be small.
# Report 0 is the supplied table, the same file in both arms, and is left out.
def reports(arm):
    return {os.path.basename(p).split("_")[1]: p for p in glob.glob(f"{sys.argv[1]}/{arm}_0*.tif")}
sec, vol = reports("secant"), reports("volume")
cycles = sorted(k for k in sec if int(k) > 0)
if len(cycles) != 3 or sorted(vol) != sorted(sec):
    print(f"FAIL: expected the same three report cycles from both arms, got {sorted(sec)} and {sorted(vol)}")
    sys.exit(1)
phi = VOL.read_band(os.environ["PHI"])
tol = float(os.environ["TOL"])
worst, at_surface = 0.0, []
for k in cycles:
    a, b = (rasterio.open(x[k]).read(1).astype(float) for x in (sec, vol))
    land = np.ones_like(a, bool); land[:, 0] = False   # interior + land edges (exclude ocean column)
    d = float(VOL.volume_diff(a, b, phi)[land].max())
    worst = max(worst, d)
    at_surface.append(int((a[land] == 0.0).sum()))
    print(f"  cycle {int(k)}: max|ΔV| = {d:.3e} m water, wtd {a[land].min():.4f} .. {a[land].max():.4f} m, "
          f"{at_surface[-1]}/{land.sum()} cells at the surface")

# NON-VACUITY, in the field: away from the surface S == Sy and nothing here is in doubt.
if min(at_surface) == 0:
    print("FAIL: no cell is at the surface at the end of some cycle, so the secant never spans the jump in")
    print("      the specific yield and an agreement would say nothing. The fixture has moved.")
    sys.exit(1)
if not worst <= tol:
    print(f"FAIL: the two storage forms differ by {worst:.3e} m of water (tol TOL={tol}) on identical steps.")
    print("      The code's S is no longer the secant of its V, or one form has moved without the other.")
    sys.exit(1)
print(f"  PASS  secant and volume storage agree with cells at the surface: max|ΔV| = {worst:.3e} m (tol TOL={tol})")
sys.exit(0)
PY

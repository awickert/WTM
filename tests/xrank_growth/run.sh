#!/usr/bin/env bash
# ASSUMES: fixed-dt, rank-invariance   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# CROSS-RANK DRIFT: does it stay put, or compound?
#
# IT RUNS AT FIXED STEPS SINCE 2026-12-29 (config.yaml, time_step.mode: fixed; six steps of one year on every arm).
# Under adaptive steps a third thing differed between rank counts besides the solve and the routing: the STEP. The
# controller sizes a step from its error estimate, and the estimate depends on the MPI rank count in its seventh digit
# (on master 30094f78, impulse, step 2: est 4.954260861e-05 on 1 rank, 4.954259026e-05 on 6). While every step of this
# fixture's run sat at a round length (one year; the grow limit of 1.5; the cut to a report's end) no step inherited
# that, and the suite passed. When the depression hierarchy's rule for ties changed (the pits of the fixture's two
# 22-cell depressions moved from row 12 col 5 and row 5 col 12 to row 11 col 4 and row 4 col 11, and the water gathers
# at other cells) the run reached another state, and its fifth step was one the controller sized freely:
# 3.500301477e+07 s on 1 rank and 3.500301208e+07 s on 6. All the water FillSpillMerge moved in that step differed by
# the same 7.7e-08, the tables by 9.872e-08 m at the last report, and "impulse drift is FLAT" read last/first =
# 7993.82. With fixed steps and nothing else changed the same build gives 1.235e-11, 2.210e-11 and 5.773e-11 m
# (impulse; last/first 4.67) and 1.400e-12, 9.579e-10 and 6.462e-10 m (continuous) (Agate jobs 11566266, 11566268).
# FillSpillMerge's reading of the hierarchy's filling order is not called in this suite at all (0 of 124 fills).
# That the adaptive step lengths depend on the MPI rank count is a property of the model, on master as much as here,
# and is recorded in a GitHub issue of its own; this suite does not test it.
#
# Every other MPI check in this suite compares the FINAL state at n=1 against n=N and asserts a
# threshold. That answers "how far apart did they end up" and cannot distinguish two very different
# situations: a fixed offset injected once, and an error that compounds every step. Over a short
# fixture both look like a small number. Over a production run they do not.
#
# WHAT THIS PINS. surface_water.fsm_coupling changes which of the two you get, and the reason is a
# single line (WTM.cpp, the `impulse` branch of couple_surface_and_recharge):
#
#     user_context.layout->from_zero(arp.wtd.data(), user_context.starting_wtd);
#
# It overwrites EVERY rank's starting_wtd from RANK 0's array, for EVERY cell -- not only the ones
# FSM touched. So `impulse` resets cross-rank drift once per step. `continuous` never runs that line,
# so its drift compounds. Measured on this fixture, max|dwtd| between n=1 and n=6 per report:
#
#     continuous   8.212e-10 -> 1.284e-09 -> 7.137e-09      grows
#     impulse      8.981e-12 -> 8.995e-12 -> 1.576e-11      flat
#
# It does NOT track snes_stol -- it floors at 2.243e-08 for both 1e-10 and 1e-12 -- which is the
# signature of accumulation punctuated by a reset, not of round-off that a tighter solve resolves away.
# The excess lands in a few DEEP cells (wtd -14.5 m, -24.7 m) where low storativity turns a small
# volume difference into a large head difference; the MEDIAN land cell is ~2e-12 under both.
#
# WHY IT IS WORTH A TEST OF ITS OWN. The corollary is the uncomfortable part: `impulse`'s excellent
# cross-rank agreement is partly an ARTEFACT of that broadcast rather than evidence that the parallel
# solve agrees. Every cross-rank tolerance in this suite was calibrated under `impulse`, i.e. on a
# resynchronised system. This test measures the drift's BEHAVIOUR instead of its size, so it keeps
# working when the size changes and it says which regime we are in. See task #39.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../golden/inputs_runoff/runoff_test_t0_topography.tif ]] || ( cd ../golden && python3 make_runoff_inputs.py >/dev/null )
INP=$(readlink -f ../golden/inputs_runoff)
make_work xrg
NRANK="${NRANK:-6}"; PY="${PY:-python3}"
# PROMOTED FROM LITERALS (#121). The shell form is what makes them reachable: assertion_probe
# reads run.sh for `NAME="${NAME:-VALUE}"`, so an os.environ.get default inside the python block
# would be invisible to it -- the bound would exist and still be unprobeable.
# The last two are BITE GUARDS: without them "impulse drift is flat" would pass just as well if
# BOTH regimes were flat, i.e. if the test had stopped distinguishing anything.
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py -- bit-identical across repeat runs.
#             Headroom here therefore measures SENSITIVITY, never flake risk; see
#             tests/ASSERTION_HEALTH.md sec 3 for why that inverts how a low headroom reads.
# DERIVED 2026-09-22, SEPARATING: impulse drift measures last/first = 2.05 while continuous drift,
#   the arm right below, measures 103.23. The ceiling at 10 sits inside that measured gap -- 4.9x
#   above flat, 10x below compounding -- so the pair of bounds cannot both pass if the two regimes
#   ever collapse into one.
FLAT_MAX="${FLAT_MAX:-10.0}"          # impulse drift must stay flat: last/first below this
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py; see the note at this file's first bound.
# DERIVED 2026-09-22, SEPARATING, the same measured pair from the other side: continuous drift
#   compounds to 103.23 where impulse stays at 2.05. The floor at 3.0 sits just above the flat
#   value, 34x below the compounding one.
COMPOUND_MIN="${COMPOUND_MIN:-3.0}"   # BITE GUARD: continuous drift must actually compound
# SPREAD: 0   measured 2026-09-22 by assertion_probe.py; see the note at this file's first bound.
# DERIVED 2026-09-22, ONE-SIDED bite guard, BLUNT at 2747x: measured continuous/impulse = 27474.6
#   at the final report. Like the other collapse guards in this tree it asks a yes/no question --
#   have the two regimes become the same run -- and the degenerate value is 1.0, not something
#   near the bound.
DISTINCT_MIN="${DISTINCT_MIN:-10.0}"  # RETIRED 2026-12-19 with COMPOUND_MIN: see the note at the assertion
DRIFT_MAX="${DRIFT_MAX:-1e-9}"        # m: both routings must stay below this across rank counts
export OMP_NUM_THREADS=1

for coup in continuous impulse; do for n in 1 "$NRANK"; do
  t="${coup}_n$n"
  # THE CONFIG IS A FILE NOW (#83): tests/xrank_growth/config.yaml. Every setting the run resolves to
  # is stated there, and tests/config_identity.py enforces it for every suite (#79 Phase 5).
  # surface_water.routing is THE SUBJECT and the only thing that varies between arms; the rank count
  # is not a config setting.
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$t|g" \
      -e "s|^  routing: continuous|  routing: $coup|" \
      -e "s|^    iterations: 4|    iterations: $(coupling_iters_for "$coup")|" config.yaml > "$WORK/$t.yaml"
  mpirun -n "$n" "$WTM" "$WORK/$t.yaml" > "$WORK/$t.log" 2>&1 \
    || { echo "RUN FAILED: $t"; tail -5 "$WORK/$t.log"; exit 2; }
done; done

NRANK="$NRANK" FLAT_MAX="$FLAT_MAX" COMPOUND_MIN="$COMPOUND_MIN" DISTINCT_MIN="$DISTINCT_MIN" DRIFT_MAX="$DRIFT_MAX" \
  "$PY" - "$WORK" <<'PY'
import sys, os, glob, numpy as np, rasterio
work = sys.argv[1]; N = os.environ["NRANK"]
def series(t):
    return [rasterio.open(f).read(1).astype(np.float64) for f in sorted(glob.glob(f"{work}/{t}_0*.tif"))]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

# UNITS: NOT CONVERTED TO WATER VOLUME (#65). This suite asserts a RATIO -- last/first drift, and
# continuous/impulse at the final report -- and a ratio of two quantities in the same unit is
# unit-agnostic: multiplying both by porosity cancels. The subject is the drift's BEHAVIOUR (flat vs
# compounding), not its size, which is the whole reason this test exists. The printed values stay in
# metres of head so they can be read against the numbers recorded in #39.
drift = {}
for c in ("continuous", "impulse"):
    a, b = series(f"{c}_n1"), series(f"{c}_n{N}")
    d = [float(np.abs(y - x).max()) for x, y in zip(a, b)]
    drift[c] = [v for v in d if v > 0.0]        # report 0 is the identical initial condition
    print(f"  {c:>11}: " + "  ".join(f"{v:.3e}" for v in drift[c]))

check("PRECONDITION both couplings ran and drifted", all(len(v) >= 2 for v in drift.values()),
      f"continuous {len(drift['continuous'])} reports, impulse {len(drift['impulse'])}")

# THRESHOLDS ARE CHOICES, so they are named. Measured: impulse grows 1.8x over the run, continuous
# 8.7x, and continuous ends 453x above impulse. The bounds below sit well clear of all three, so they
# assert the REGIME (flat vs compounding) rather than pinning any measured value.
flat_max = float(os.environ["FLAT_MAX"]); compound_min = float(os.environ["COMPOUND_MIN"])
distinct_min = float(os.environ["DISTINCT_MIN"])
gi = drift["impulse"][-1] / drift["impulse"][0]
gc = drift["continuous"][-1] / drift["continuous"][0]
check("impulse drift is FLAT (reset each step from rank 0)", gi < flat_max,
      f"last/first = {gi:.2f} (tol FLAT_MAX={flat_max})")
# CONTINUOUS NO LONGER COMPOUNDS ON THIS FIXTURE, AND THAT IS NOW WHAT IS ASSERTED (2026-12-19).
# Until then this suite required it to compound (last/first above COMPOUND_MIN = 3.0; measured
# 103.23) and to end far above impulse (above DISTINCT_MIN = 10; measured 27474.6). Since the first
# step iterates and a supplied table is leveled before it, continuous drifts no more than impulse:
# measured 3.956e-11, 2.589e-10, 1.902e-10 m against 2.709e-10, 1.775e-11, 2.248e-10 m. Which of the
# two changes removed the compounding was not separated; it was already gone with the first-step
# iteration alone (last/first 1.72, continuous/impulse 0.4). The rank-0 rescatter described at the
# top is still the only reset there is, so a longer run or another fixture may still compound.
# What is asserted is what was measured: both stay at rounding.
# DRIFT_MAX: m, the largest cross-rank difference at any report under either routing. Measured
#   2.709e-10 m (impulse; continuous 4.592e-13, 1.116e-12, 2.140e-11 m once the skim was debited
#   per stage). The bar was 1e-8 for one day, which sat ABOVE the compounding drift this suite was
#   written to catch (8.212e-10 -> 1.284e-09 -> 7.137e-09 m, at the top), so that run would have
#   passed. 1e-9 is 3.7 times the measured worst and 7 times under that run's last report. My
#   choice. Continuous still grows in ratio (last/first is printed); at 2e-11 m that is rounding
#   accumulating over three reports and is not asserted.
drift_max = float(os.environ["DRIFT_MAX"])
worst = max(max(drift["continuous"]), max(drift["impulse"]))
check("BOTH routings stay at rounding across rank counts", worst < drift_max,
      f"largest difference at any report {worst:.3e} m (tol DRIFT_MAX={drift_max}); continuous last/first = {gc:.2f},"
      f" continuous/impulse at the final report = {drift['continuous'][-1] / drift['impulse'][-1]:.1f} (neither asserted)")

print("PASS: cross-rank drift stays at rounding under both routings" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

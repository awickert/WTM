#!/usr/bin/env bash
# THE REQUIRED SET: every suite that compares two CONFIGURATIONS, not one run against a reference.
#
# Most suites check a run against a pinned field. A few check that two different ways of running the
# model AGREE -- one coupling pass against many, one rank against four, one step size against
# another, one solver against another, a restart against an uninterrupted run, one collector against
# another. Those are the only suites that can catch a STRUCTURAL change, and there are few of them.
#
# Run this on every commit that touches the model. Run the rest when you have time.
#
# WHY IT EXISTS (2026-10-03): a change to how the recharge grid is built per step was verified
# against six suites and declared safe. It broke coupling_iteration -- the only suite that checks
# whether iterating the coupling changes the answer. Finding that out afterwards cost more than the
# change did. This set is derived from the ASSUMES declarations, so it stays correct as they are
# added rather than going stale as a hand-written list would.
#
#   required.sh            run the set
#   required.sh --list     show which suites are in it, and why
set -uo pipefail
cd "$(dirname "$0")"

# The tags that mean "this suite compares two configurations".
# row-geometry is not a comparison of two configurations either: like log-contract it pins something
# every other answer rests on, against a value computed from the INPUT rather than captured from the
# model. Added 2026-12-10 after the row geometry was found mirrored for five years, invisible to every
# identity because the reflected domain is self-consistent (benchmark/GRID_ROW_ORIENTATION.md).
# run-type-equivalence (2026-12-18) compares the transient and equilibrium run types on the same
# inputs: transient runs had put the ocean cells back at raster elevation since before v2.0.1 and no
# suite compared the two (benchmark/transient_ocean_elevation/README.md).
# model-equivalence (2026-12-29, when the BVP became model: bvp) compares two MODELS on the same inputs: the BVP and
# the fully coupled model's equilibrium, each held to the other. With it, and with solver-invariance on the BVP's
# three solvers, the BVP's suites are in this set by its own rule, and `check.sh --model bvp required` runs them.
CROSS="pass-invariance rank-invariance dt-invariance solver-invariance restart-equivalence collector-equivalence golden-reference log-contract row-geometry run-type-equivalence model-equivalence"

in_set() {
    # strip any trailing "(note)" BEFORE splitting, or the last tag is glued to it and never matches
    local tags; tags=$(sed -n 's/^# *ASSUMES: *//p' "$1/run.sh" 2>/dev/null | head -1 | sed 's/[(].*//' | tr -d ' ')
    for t in $CROSS; do case ",$tags," in *",$t,"*) echo "$t"; return 0;; esac; done
    return 1
}

SUITES=(); WHY=()
for d in */; do s=${d%/}; [ -f "$s/run.sh" ] || continue
    if w=$(in_set "$s"); then SUITES+=("$s"); WHY+=("$w"); fi
done

if [ "${1:-}" = "--list" ]; then
    for i in "${!SUITES[@]}"; do printf "  %-24s %s\n" "${SUITES[$i]}" "${WHY[$i]}"; done
    echo "${#SUITES[@]} suites in the required set."
    echo "NOTE: suites with no ASSUMES line cannot be in it -- see assumes.sh --undeclared."
    exit 0
fi

fail=0; ran=0
for s in "${SUITES[@]}"; do
    printf "  %-24s " "$s"
    if ./"$s"/run.sh > "/tmp/required_$s.log" 2>&1; then echo "ok"
    else echo "FAIL  (/tmp/required_$s.log)"; fail=1; fi
    ran=$((ran+1))
done
echo
if [ $fail -eq 0 ]; then echo "REQUIRED SET PASSED ($ran suites)"
else echo "REQUIRED SET FAILED -- a structural change has moved a cross-configuration answer"; fi
exit $fail

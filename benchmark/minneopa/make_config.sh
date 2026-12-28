#!/usr/bin/env bash
# make_config.sh <cells per degree> <work dir> <stem> <total, e.g. 5000yr> <report, e.g. 50yr> [regions [owner map]]
#   -> <work>/<stem>.yaml
# The Minneopa Creek HUC-10 to equilibrium from a saturated start, at the defaults of model: fully_coupled,
# adaptive steps. From benchmark/red_lakes/config.yaml, with what differs stated here. The step path is the one
# section 95 of results.txt measured for equilibrium runs (2026-12-26): grow 2, a first step of 60 days, and
# solver.time_step.error_tol left out (0.5 m). Until then: grow 1.5, a 1-yr first step, error_tol 0.01 (and in the
# Agate jobs, which edit this file's output, 20 days and 1.0). The Agate jobs still in use set either path with
# step_path.sh (STEP=new or old) and print which.
# `regions`: on a list of the watershed's cells, its edge a catchment boundary (inputs_<cells per degree>_basin, from
# make_inputs.py ... basin). More than one rank needs the owner map.
HERE=$(cd "$(dirname "$0")" && pwd); CPD=$1; WORK=$2; STEM=$3; TOTAL=$4; REPORT=$5; LAYOUT=${6:-rectangles}; OWNERS=${7:-}
INPUTS=$HERE/inputs_$CPD; EDGE=(); LINES="  layout: $LAYOUT"
if [ "$LAYOUT" = regions ]; then INPUTS=${INPUTS}_basin; EDGE=(-e "s|^  land: neumann_toposlope|  land: catchment_boundary|"); fi
[ -z "$OWNERS" ] || LINES="$LINES\\n  owner_map: '$OWNERS'"
mkdir -p "$WORK"
sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$STEM|g" -e "s|@TOTAL@|$TOTAL|" -e "s|@REPORT@|$REPORT|" \
    -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|^    dt: @DT@ .*|    dt: 5184000   # 60 days: the first step, with grow 2 (results.txt, section 95)|" -e "s|  region: 'redlakes'|  region: 'minneopa'|" \
    -e "s|^    tol: 0$|    tol: 0.001   # the run ends when a report interval moves less than 1 mm of water at all but frac of the cells|" \
    -e "s|   # INERT: equilibrium_stop.tol is 0, so nothing reads this||" \
    -e 's|^    mode: fixed.*|    mode: adaptive   # the default\n    dt_min: "315s"\n    grow: 2\n    shrink: 0.25\n    max_retries: 15\n    norm: rms|' \
    -e "s|^    residual_water_share: .*|    residual_water_share: 0.001   # the model's default (the template states 0: its own results stand on that)|" \
    -e "/^    error_tol: 0.1/d" -e "s|^    dt: false|    dt: true|" -e "s|^    timing: false|    timing: true|" \
    -e "s|^    iterations: 4 .*|    iterations: unlimited   # the default: no cap on the coupling passes|" \
    -e "s|^parallel:|parallel:\n$LINES|" "${EDGE[@]}" \
    "$HERE/../red_lakes/config.yaml" | sed -e '1,13d' > "$WORK/$STEM.yaml"

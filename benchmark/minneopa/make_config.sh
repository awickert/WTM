#!/usr/bin/env bash
# make_config.sh <cells per degree> <work dir> <stem> <total, e.g. 5000yr> <report, e.g. 50yr>  -> <work>/<stem>.yaml
# The Minneopa Creek HUC-10 to equilibrium from a saturated start, at the model's defaults: routing: in_solve,
# adaptive steps. From benchmark/red_lakes/config.yaml, with what differs stated here.
HERE=$(cd "$(dirname "$0")" && pwd); CPD=$1; WORK=$2; STEM=$3; TOTAL=$4; REPORT=$5
mkdir -p "$WORK"
sed -e "s|@INPUTS@|$HERE/inputs_$CPD|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$STEM|g" -e "s|@TOTAL@|$TOTAL|" -e "s|@REPORT@|$REPORT|" \
    -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|@DT@|31536000|" -e "s|  region: 'redlakes'|  region: 'minneopa'|" \
    -e "s|^    tol: 0$|    tol: 0.001   # the run ends when a report interval moves less than 1 mm of water at all but frac of the cells|" \
    -e "s|   # INERT: equilibrium_stop.tol is 0, so nothing reads this||" \
    -e 's|^    mode: fixed.*|    mode: adaptive   # the default\n    dt_min: "315s"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' \
    -e "s|^    residual_water_share: .*|    residual_water_share: 0.001   # the model's default (the template states 0: its own results stand on that)|" \
    -e "s|^    error_tol: 0.1.*|    error_tol: 0.01|" -e "s|^    dt: false|    dt: true|" -e "s|^    timing: false|    timing: true|" \
    -e "s|^    iterations: 4 .*|    iterations: unlimited   # the default: no cap on the coupling passes|" \
    "$HERE/../red_lakes/config.yaml" | sed -e '1,13d' > "$WORK/$STEM.yaml"

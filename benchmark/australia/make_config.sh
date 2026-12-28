#!/usr/bin/env bash
# make_config.sh <inputs folder> <work dir> <stem> [total, default 10000yr] [report interval, default 100yr]
#   -> <work>/<stem>.yaml
# An Australia run to equilibrium from a saturated start, on the inputs make_inputs.py writes (io.region australia,
# io.time_start t0), at the defaults of model: fully_coupled (config_fully_coupled.yaml, which this edits) except:
#   transmissivity.fdepth  a = 100, b = 150, fmin = 2.5: the e-folding constants of Callaghan et al. (2025, E13),
#       after Fan et al. (2013); Andy chose Callaghan et al.'s inputs on 2026-12-26. The model's defaults are
#       a = 200, b = 150, fmin = 2. They reach the model only through these keys (src/parameters.cpp), which set
#       the e-folding depth f = max(a / (1 + b S), fmin), S the slope layer, shortened where the winter
#       temperature is below -5 C (src/irf.cpp, setup_fdepth).
#   surface_water.runoff_ratio: raster  the runoff-ratio layer (Callaghan et al., E10).
#   solver.time_step.dt 5184000 (60 days) and grow 2: the step path benchmark/minneopa/results.txt (section 95)
#       measured for equilibrium runs; the template's are 1 yr and 1.5.
#   time.total and report_interval as given.
HERE=$(cd "$(dirname "$0")" && pwd)
INPUTS=$(cd "$1" && pwd); WORK=$2; STEM=$3; TOTAL=${4:-10000yr}; REPORT=${5:-100yr}
mkdir -p "$WORK"
sed -e "s|^  source: surfdata/ .*|  source: $INPUTS|" \
    -e "s|^  region: Australia_ .*|  region: australia|" \
    -e "s|^  time_start: \"021000\" .*|  time_start: t0|" \
    -e "s|^  time_end: \"021000\" .*|  time_end: t0|" \
    -e "s|^  directory: results/ .*|  directory: $WORK/|" \
    -e "s|^  total: 1000yr .*|  total: $TOTAL|" \
    -e "s|^  report_interval: 100 .*|  report_interval: $REPORT|" \
    -e "s|^    a: 200$|    a: 100                     # Callaghan et al. (2025, E13), after Fan et al. (2013)|" \
    -e "s|^    fmin: 2$|    fmin: 2.5|" \
    -e "s|^    dt: 31536000 .*|    dt: 5184000                # 60 days: the first step of an equilibrium run, with grow 2|" \
    -e "s|^    grow: 1.5 .*|    grow: 2                    # for an equilibrium run (results.txt of benchmark/minneopa, 94)|" \
    -e "s|^  # runoff_ratio: 0.0 .*|  runoff_ratio: raster         # australia_t0_runoff_ratio.tif (Callaghan et al., E10)\n  runoff_ratio_of: precipitation   # required with a ratio (2026-12-26)|" \
    "$HERE/../../config_fully_coupled.yaml" > "$WORK/$STEM.yaml"
for k in "  source: $INPUTS" "  region: australia" "  time_start: t0" "    a: 100" "    b: 150" "    fmin: 2.5" "  runoff_ratio: raster" "    dt: 5184000" "    grow: 2"; do
    grep -q "^$k" "$WORK/$STEM.yaml" || { echo "make_config.sh: '$k' not in $WORK/$STEM.yaml"; exit 1; }
done
echo "wrote $WORK/$STEM.yaml"

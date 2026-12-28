#!/usr/bin/env bash
# make_config.sh <work dir> <stem> <eq | tr> <total, e.g. 10000yr> <report, e.g. 50yr> [<start>]   -> <work>/<stem>.yaml
#
# CORSICA UNDER THE MODEL'S DEFAULTS, as a user gets them: the repository's own config_fully_coupled.yaml, with only
# the lines that say what to run and where changed. So model: fully_coupled, the rank cut `work`, evaporation as shipped,
# adaptive steps from 1 yr with the floor 315.36 s, no cap on the coupling passes, residual_water_share 0.001,
# no runoff split (the key is commented out there, which is off), and error_tol not stated, so that it
# resolves as the model resolves it (src/CreateSNES.cpp): on an equilibrium run it tracks
# run.equilibrium_stop.tol (0.001 m of water); on a transient run it is 0.1 m.
#
# What is changed, all of it:
#   run.type                  equilibrium (eq) or transient (tr)
#   run.initial_water_table   saturated, or <start> (a path: a snapshot to continue, or a table alone)
#   time.total, time.report_interval
#   io.*                      the Corsica inputs (below), region corsica, slice `wet` at both ends
#   output.*                  into <work>, prefix <stem>_, run log <stem>.txt, if_exists overwrite
#   output.trace.dt, .budget, .timing   true (answer-neutral: they print, they change nothing computed)
#
# THE INPUTS: ../corsica_transient/inputs, slice `wet` (in git). They are the equilibrium inputs that
# examples/island_equilibrium/demo.py writes for region corsica (make_corsica): a 240 by 156 window of GEBCO_08
# (examples/island_equilibrium/corsica_gebco.tif, 30 arc-seconds, 120 cells a degree, southern edge 41.2 N, so
# about 927 m north-south by 697 m east-west), land where GEBCO is above 0 m with the outer ring forced to ocean,
# uniform P 0.22, ET 0.10, open-water evaporation 0.30 m/yr, ksat 1e-4 m/s, porosity 0.25, a runoff-ratio layer
# of 0.5 (read only if a config asks for it) and the slope from the DEM. 37,440 cells, 14,064 land, 23,376
# ocean. benchmark/corsica_transient/make_inputs.py copied them as the `wet` slice; the same rasters made again
# from demo.py on 2026-12-24 agree with them in every value (results.txt, section 1).
HERE=$(cd "$(dirname "$0")" && pwd); WORK=$1; STEM=$2; KIND=$3; TOTAL=$4; REPORT=$5; START=${6:-saturated}
case "$KIND" in eq) TYPE=equilibrium ;; tr) TYPE=transient ;; *) echo "make_config.sh: kind must be eq or tr" >&2; exit 1 ;; esac
INPUTS=$(cd "$HERE/../corsica_transient/inputs" && pwd)
[ "$START" = saturated ] || START="'$START'"
mkdir -p "$WORK"
sed -e "s|^  type: equilibrium .*|  type: $TYPE|" \
    -e "s|^  initial_water_table: saturated .*|  initial_water_table: $START|" \
    -e "s|^  total: 1000yr .*|  total: \"$TOTAL\"|" \
    -e "s|^  report_interval: 100 .*|  report_interval: \"$REPORT\"|" \
    -e "s|^  source: surfdata/ .*|  source: '$INPUTS'|" \
    -e "s|^  region: Australia_ .*|  region: 'corsica'|" \
    -e "s|^  time_start: \"021000\" .*|  time_start: 'wet'|" \
    -e "s|^  time_end: \"021000\" .*|  time_end: 'wet'|" \
    -e "s|^  directory: results/ .*|  directory: '$WORK/${STEM}_prov'|" \
    -e "s|^  outfile_prefix: wtd_ .*|  outfile_prefix: '$WORK/${STEM}_'|" \
    -e "s|^  run_log: run.log .*|  run_log: '$WORK/$STEM.txt'|" \
    -e "s|^  if_exists: increment .*|  if_exists: overwrite|" \
    -e "s|^    dt: false .*|    dt: true|" -e "s|^    budget: false .*|    budget: true|" -e "s|^    timing: false .*|    timing: true|" \
    "$HERE/../../config_fully_coupled.yaml" > "$WORK/$STEM.yaml"
# every line meant to change must have changed: a config_fully_coupled.yaml edited upstream must stop this, not pass through it
for want in "  type: $TYPE" "  initial_water_table: $START" "  total: \"$TOTAL\"" "  report_interval: \"$REPORT\"" \
            "  source: '$INPUTS'" "  region: 'corsica'" "  time_start: 'wet'" "  time_end: 'wet'" "  if_exists: overwrite" \
            "    dt: true" "    budget: true" "    timing: true"; do
  grep -qxF "$want" "$WORK/$STEM.yaml" || { echo "make_config.sh: the line '$want' was not written" >&2; exit 1; }
done

#!/usr/bin/env bash
# make_config.sh <inputs dir> <work dir> <stem> <total, e.g. 5000yr> <report, e.g. 50yr> [key=value ...]
#     -> <work>/<stem>.yaml
#
# THE ESQUIBEL PATCH (SE Alaska; the colleague's case of benchmark/esquibel) UNDER THE MODEL AS A USER GETS IT:
# the repository's own config.yaml, which states every key at its default (routing: in_solve, rank_cut: work,
# evaporation by the path in the solve, adaptive steps from 1 yr with dt_min 315.36 s, error_tol left out so
# that it tracks run.equilibrium_stop.tol, a saturated start), with ONLY these changed:
#   io           the inputs (<inputs dir>, region Esquibel, slice 010000), as staged by stage_inputs.sh
#   time         total and report interval (arguments)
#   output       every file in <work dir> under <stem>; if_exists: overwrite
#   output.trace dt, budget and timing on (all three are answer-neutral: they print, they change nothing)
#   transmissivity.fdepth  a 100, b 150, fmin 2.5: THE CASE'S OWN, from benchmark/esquibel/eq_awickert.cfg
#                (fdepth_a 100, fdepth_b 150, fdepth_fmin 2.5), as benchmark/island/v201_vs_in_solve and
#                benchmark/esquibel/divides ran it. config.yaml's 200 / 150 / 2 are Minneopa's.
#   surface_water.runoff_ratio  raster: THE CASE'S OWN (runoff_ratio_on 1 in eq_awickert.cfg), as the island's
#                in_solve comparison ran it. The model's default is no split.
# Those two are properties of the landscape as the colleague set it up, not of the model (PROPOSAL: Andy may
# prefer the model's own fdepth and no split; then pass fdepth=default and ratio=off).
#
# Optional key=value (each one a stated departure, written into the config with a comment):
#   eq_tol=<m>         run.equilibrium_stop.tol (0 runs the clock out: the transient stretch)
#   error_tol=<m>      solver.time_step.error_tol (left out by default, so the model derives it)
#   rank_cut=<word>    parallel.rank_cut (equal | land | work; work is the default)
#   lake_owners=<word> dev.lake_owners (cells is the default; catchment)
#   start=<path>       run.initial_water_table (a saved snapshot: a continued run)
#   ratio=off          no runoff split (the model's default)
#   fdepth=default     config.yaml's fdepth (200 / 150 / 2)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
INPUTS=$1; WORK=$2; STEM=$3; TOTAL=$4; REPORT=$5; shift 5
mkdir -p "$WORK"
OUT="$WORK/$STEM.yaml"
sed -e "s|^  total: 1000yr .*|  total: \"$TOTAL\"|" \
    -e "s|^  report_interval: 100 .*|  report_interval: \"$REPORT\"|" \
    -e "s|^  source: surfdata/ .*|  source: '$INPUTS'   # stage_inputs.sh|" \
    -e "s|^  region: Australia_ .*|  region: 'Esquibel'|" \
    -e "s|^  time_start: \"021000\" .*|  time_start: '010000'|" \
    -e "s|^  time_end: \"021000\" .*|  time_end: '010000'|" \
    -e "s|^  directory: results/ .*|  directory: '$WORK/${STEM}_prov'|" \
    -e "s|^  outfile_prefix: wtd_ .*|  outfile_prefix: '$WORK/${STEM}_'|" \
    -e "s|^  run_log: run.log .*|  run_log: '$WORK/$STEM.txt'|" \
    -e "s|^  if_exists: increment .*|  if_exists: overwrite|" \
    -e "s|^    dt: false .*|    dt: true   # answer-neutral|" \
    -e "s|^    budget: false .*|    budget: true   # answer-neutral|" \
    -e "s|^    timing: false .*|    timing: true   # answer-neutral|" \
    -e "s|^    a: 200$|    a: 100   # the case's own (eq_awickert.cfg fdepth_a)|" \
    -e "s|^    fmin: 2$|    fmin: 2.5   # the case's own (eq_awickert.cfg fdepth_fmin)|" \
    -e "s|^  # runoff_ratio: 0.0 .*|  runoff_ratio: raster   # the case's own (eq_awickert.cfg runoff_ratio_on 1)|" \
    "$HERE/../../config.yaml" > "$OUT"
for kv in "$@"; do
  k=${kv%%=*}; v=${kv#*=}
  case "$k" in
    eq_tol)      sed -i "s|^    tol: 0.001 .*|    tol: $v   # make_config.sh eq_tol=$v|" "$OUT" ;;
    error_tol)   sed -i "s|^#   error_tol: .*|    error_tol: $v   # make_config.sh error_tol=$v|" "$OUT" ;;
    rank_cut)    sed -i "s|^  rank_cut: work .*|  rank_cut: $v   # make_config.sh rank_cut=$v|" "$OUT" ;;
    lake_owners) printf 'dev:\n  lake_owners: %s   # make_config.sh lake_owners=%s\n' "$v" "$v" >> "$OUT" ;;
    start)       sed -i "s|^  initial_water_table: saturated .*|  initial_water_table: '$v'   # make_config.sh start=: a continued run|" "$OUT" ;;
    ratio)       [ "$v" = off ] && sed -i "s|^  runoff_ratio: raster .*|  # runoff_ratio: omitted (make_config.sh ratio=off)|" "$OUT" ;;
    fdepth)      [ "$v" = default ] && sed -i -e "s|^    a: 100 .*|    a: 200|" -e "s|^    fmin: 2.5 .*|    fmin: 2|" "$OUT" ;;
    *) echo "make_config.sh: unknown key '$k'" >&2; exit 2 ;;
  esac
  grep -q "make_config.sh $k=\|^    a: 200$\|runoff_ratio: omitted" "$OUT" || { echo "make_config.sh: $k=$v was not written" >&2; exit 2; }
done
# every substitution above must have landed: a config.yaml that has moved under this script fails here, loudly
for want in "total: \"$TOTAL\"" "region: 'Esquibel'" "time_start: '010000'" "time_end: '010000'" "if_exists: overwrite" \
            "dt: true " "budget: true " "timing: true " "runoff_ratio: \|# runoff_ratio: omitted" "  source: '$INPUTS'" "outfile_prefix: '$WORK"; do
  grep -q "$want" "$OUT" || { echo "make_config.sh: '$want' is not in $OUT (config.yaml changed?)" >&2; exit 2; }
done

#!/bin/bash -l
#SBATCH --job-name=wtm-inert-keys
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=1:00:00
#SBATCH --output=inert-keys-%j.out
# A RECORD, NOT TO BE RUN AGAIN AS IT IS (since the model: line, 2026-12-24): it needs a build and a tree of before then.
# The fully coupled model now refuses the keys this asked about, and names the model they belong to.
#
#
# WHAT THE MODEL SAYS AT STARTUP ABOUT EVAPORATION KEYS THAT DO NOTHING, AND WHETHER THE COUNT OF CELLS BELOW EVERY
# NEIGHBOR IS MADE (2026-12-24). Minneopa 30 m on 16 ranks, the residual test off, as make_config.sh writes it
# with one or two lines changed:
#   two 1-yr fixed steps from a saturated start under routing: in_solve (results.txt, 29b and 30: 82 cells
#   below every neighbor after the first step, 54 after the second), with tapers.depth_extinction true and
#   false: the key changes nothing there, so the count must be the same, and false must be told so;
#   two 1-day fixed steps under routing: continuous, for the startup lines alone: without et_iterated and
#   without the surface_transition taper (extinction_depth does nothing: one line of its own), with
#   et_iterated, and with the taper (in both the depth ramp is applied: no such line).
# BEFORE (optional): the worktree of a build to run the first pair with as well.
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-followups,BEFORE=$HOME/models/WTM-series4 benchmark/minneopa/agate_inert_keys.sbatch
# Each run prints one line that begins with INERT: how often each message appears, and the count's lines.
# Since 5542e5f4 the dt edit below matches nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree of the build}"
BEFORE="${BEFORE:-}"
OUT="${OUT:-$HOME/models/WTM-data/minneopa/runs_inert_keys}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
echo "INERT node $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc --all) cores; build $(git -C "$ROOT" rev-parse --short HEAD)${BEFORE:+, before $(git -C "$BEFORE" rev-parse --short HEAD)}"
# run <label> <worktree> <total> <report> <dt, s> [<sed expression> ...]
run() {
  local label=$1 root=$2 total=$3 report=$4 dt=$5; shift 5
  local stem=inert_$label
  "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$OUT" "$stem" "$total" "$report"
  sed -i -e "s|^    mode: adaptive.*|    mode: fixed|" -e "s|^    dt: 31536000.*|    dt: $dt|" -e "s|^    residual_water_share: .*|    residual_water_share: 0|" "$OUT/$stem.yaml"
  cp "$OUT/$stem.yaml" "$OUT/$stem.unchanged"
  for e in "$@"; do sed -i -e "$e" "$OUT/$stem.yaml"; done
  echo "INERT $label, lines changed: $(diff "$OUT/$stem.unchanged" "$OUT/$stem.yaml" | grep '^>' | cut -c1-70 | tr '\n' ';')"
  ( cd "$OUT" && srun --mpi=pmi2 -n 16 "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  echo "INERT $label exit $rc at $(grep -a -m1 'c WTM git commit' "$OUT/$stem.out" | sed 's/.*= //' | cut -c1-8); steps $(grep -a -c '^STEPTIME' "$OUT/$stem.out"); messages:" \
       "[depth_extinction + in_solve] $(cat "$OUT/$stem.out" "$OUT/$stem.err" | grep -a -c 'WARNING \[evaporation.tapers.depth_extinction + surface_water.routing: in_solve\]');" \
       "[extinction_depth] $(cat "$OUT/$stem.out" "$OUT/$stem.err" | grep -a -c 'WARNING \[evaporation.extinction_depth\]');" \
       "'taken out of precipitation' $(cat "$OUT/$stem.out" "$OUT/$stem.err" | grep -a -c 'Evaporation is then taken out of precipitation');" \
       "'depth_extinction: false has no effect under evaporation.et_iterated' $(cat "$OUT/$stem.out" "$OUT/$stem.err" | grep -a -c 'depth_extinction: false has no effect under');" \
       "steps with cells below every neighbor $(grep -a -c '^WARNING step .* stand under' "$OUT/$stem.out")"
  grep -a '^WARNING step .* stand under\|^cells below every neighbor\|WARNING \[evaporation' "$OUT/$stem.out" "$OUT/$stem.err" | sed "s|^$OUT/||" | cut -c1-330 | sed "s/^/INERT $label | /"
  grep -a -m1 'ERROR\|config:' "$OUT/$stem.out" "$OUT/$stem.err" | sed "s|^$OUT/||" | cut -c1-240 | sed "s/^/INERT $label | /"
}
FALSE="s|^    depth_extinction: true.*|    depth_extinction: false|"
CONT="s|^  routing: in_solve.*|  routing: continuous|"
if [ -n "$BEFORE" ]; then
  run before_true  "$BEFORE" 2yr 1yr 31536000
  run before_false "$BEFORE" 2yr 1yr 31536000 "$FALSE"
fi
run in_solve_true  "$ROOT" 2yr 1yr 31536000
run in_solve_false "$ROOT" 2yr 1yr 31536000 "$FALSE"
run continuous_no_ramp       "$ROOT" 172800s 86400s 86400 "$CONT"
run continuous_no_ramp_false "$ROOT" 172800s 86400s 86400 "$CONT" "$FALSE"
run continuous_et_iterated   "$ROOT" 172800s 86400s 86400 "$CONT" "s|^  et_iterated: false.*|  et_iterated: true|"
run continuous_et_iterated_false "$ROOT" 172800s 86400s 86400 "$CONT" "s|^  et_iterated: false.*|  et_iterated: true|" "$FALSE"
run continuous_taper         "$ROOT" 172800s 86400s 86400 "$CONT" "s|^    surface_transition: false.*|    surface_transition: true|" "s|^evaporation:|evaporation:\n  depth_ramp: curve|"
# the two outputs that must not differ: the key false against true under in_solve
( source "$ROOT/scripts/msi_env.sh" test > /dev/null; rm -rf "$OUT/cmp_true" "$OUT/cmp_false"; mkdir -p "$OUT/cmp_true" "$OUT/cmp_false"; cp "$OUT"/inert_in_solve_true_*.tif "$OUT/cmp_true/" 2>/dev/null; cp "$OUT"/inert_in_solve_false_*.tif "$OUT/cmp_false/" 2>/dev/null
  for f in "$OUT"/cmp_true/*.tif; do g="$OUT/cmp_false/$(basename "$f" | sed 's/inert_in_solve_true_/inert_in_solve_false_/')"; mv "$g" "$OUT/cmp_false/$(basename "$f")" 2>/dev/null; done
  python3 "$ROOT/benchmark/minneopa/compare_rasters.py" "$OUT/cmp_true" "$OUT/cmp_false" | tail -1 ) | sed "s/^/INERT in_solve, depth_extinction true against false, rasters: /"

#!/bin/bash -l
#SBATCH --job-name=wtm-margin-trial
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=3:00:00
#SBATCH --output=margin-trial-%j.out
#
# THE MARGIN TRIAL (step C0 of the margin walk's design; branch margin-walk-trial, trial_margin_parts.patch):
# the Minneopa 30 m run to equilibrium from a saturated start, as agate_chain_ab.sbatch sets it up, with the
# build that prints MARGINTRIAL (TRIAL_ROOT) and, once, with a build of the same lake walk without the trial
# (REF_ROOT, never built here), on one node, one run after the other:
#     ref        REF_ROOT, for the rasters and the count of evaluations
#     plain1, 2  the trial as it is: the times to read
#     barrier1,2 WTM_MARGINTRIAL_BARRIER=1: a timed MPI_Barrier before the lake fields come in and before the
#                answers go out, so that the gathers and scatters after it are work and the barrier is the wait
#     values     WTM_MARGINTRIAL_VALUES=1: every cell's state held against the state when the standing water
#                was settled, and the prefix looked at at every merge and split. Counts only: read no time.
# The node's load is printed before each run (a shared node: above its cores a time is not a reading; a count
# is exact whatever the load). Every run's rasters are held against ref's, value by value (compare_rasters.py).
#     sbatch --export=ALL,OWNERS=cells benchmark/minneopa/agate_margin_trial.sbatch
#     sbatch --ntasks=64 --mem=100gb --export=ALL,OWNERS=cells,RANKS=64 benchmark/minneopa/agate_margin_trial.sbatch
# MODE=build: build TRIAL_ROOT (it must not have a job running from it) and run its lake unit cases; no runs.
set -uo pipefail
TRIAL_ROOT="${TRIAL_ROOT:-$HOME/models/WTM-margin-trial}"
REF_ROOT="${REF_ROOT:-$HOME/models/WTM-series4}"
RANKS="${RANKS:-16}"
OWNERS="${OWNERS:-cells}"
MODE="${MODE:-run}"
WHICH="${WHICH:-plain1 ref plain2 barrier1 barrier2 values}"   # the runs to make, in this order (ref must be among them for the rasters)
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_margin_trial/${OWNERS}_n${RANKS}_${SLURM_JOB_ID}}"
source "$TRIAL_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
if [ "$MODE" = build ]; then
  for lib in fmt richdem yaml-cpp; do   # a worktree's vendored libraries are empty directories: use the main checkout's
    if [ -d "$TRIAL_ROOT/common/$lib" ] && [ ! -L "$TRIAL_ROOT/common/$lib" ] && [ -z "$(ls -A "$TRIAL_ROOT/common/$lib")" ]; then
      rmdir "$TRIAL_ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$TRIAL_ROOT/common/$lib"
    fi
  done
  echo "MARGINJOB node $(hostname), load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores; building $(git -C "$TRIAL_ROOT" rev-parse --short HEAD)"
  "$TRIAL_ROOT/scripts/build_msi.sh" -j "$RANKS" > "$TRIAL_ROOT/build_msi.log" 2>&1
  echo "MARGINJOB built: exit $? ; $(ls -l --time-style=+%F_%T "$TRIAL_ROOT/build/wtm.x" 2>&1 | awk '{print $6, $7}')"
  grep -a "error\|warning: unused" "$TRIAL_ROOT/build_msi.log" | head -40
  ( cd "$TRIAL_ROOT" && build/test_dmda.x -tc="lake*" 2>&1 | grep -a "^LAKE \|test cases\|assertions" ) | cut -c1-260 | sed 's/^/MARGINJOB unit /'
  exit 0
fi
mkdir -p "$RUNS"
echo "MARGINJOB node $(hostname), $(nproc) cores of $(nproc --all); trial $(git -C "$TRIAL_ROOT" rev-parse --short HEAD) built $(ls -l --time-style=+%F_%T "$TRIAL_ROOT/build/wtm.x" | awk '{print $6}'), ref $(git -C "$REF_ROOT" rev-parse --short HEAD); ranks $RANKS, owners $OWNERS; runs in $RUNS"
stem=chain
for which in $WHICH; do
  root="$TRIAL_ROOT"; [ "$which" = ref ] && root="$REF_ROOT"
  here="$RUNS/$which"; rm -rf "$here"; mkdir -p "$here"
  "$TRIAL_ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
         -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
  if [ "$OWNERS" != cells ]; then   # (cells is the model's default: no key is written for it)
    sed -i -e "s|^dev:|dev:\n  lake_owners: $OWNERS|" "$here/$stem.yaml"
    grep -q "lake_owners: $OWNERS" "$here/$stem.yaml" || echo "MARGINJOB the owners key was not written"
  fi
  unset WTM_MARGINTRIAL_BARRIER WTM_MARGINTRIAL_VALUES
  case "$which" in barrier*) export WTM_MARGINTRIAL_BARRIER=1 ;; values) export WTM_MARGINTRIAL_VALUES=1 ;; esac
  load="load $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "MARGINJOB $which ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); $(grep -a 'lake cells are walked on the rank' "$here/$stem.out" | head -1 | sed 's/.*; //')"
  grep -a "^MARGINTRIAL\|^RANKTIME\|^WALKTIME\|^LAKEREACH" "$here/$stem.out" | sed "s/^/$which /"
done
unset WTM_MARGINTRIAL_BARRIER WTM_MARGINTRIAL_VALUES
for which in $WHICH; do
  [ "$which" = ref ] && continue
  ( source "$TRIAL_ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$TRIAL_ROOT/benchmark/minneopa/compare_rasters.py" "$RUNS/ref" "$RUNS/$which" | tail -1 ) | sed "s/^/MARGINJOB rasters, ref against $which: /"
done

#!/bin/bash -l
#SBATCH --job-name=wtm-solvetime
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=120gb
#SBATCH --time=3:00:00
#SBATCH --output=solvetime-%j.out
#
# Where the time of the groundwater update goes OUTSIDE the evaluations of the residual (SOLVETIME,
# src/solve_timing.hpp): the Minneopa 30 m run to equilibrium from a saturated start, as agate_scaling.sbatch
# sets it up, at each rank count, with solver.convergence.residual_water_share at 0 (what agate_scaling runs:
# the config it starts from switches the share off) and at the model's default. With LOGVIEW=1 each run is made
# a second time with PETSc's own log (-log_view), kept as <stem>_log.petsc: an independent split of the same
# run, on the same node. A shared node: other users' jobs are in every number.
#     sbatch benchmark/minneopa/agate_solvetime.sbatch                                         (64 ranks)
#     sbatch --ntasks=16 --mem=40gb --export=ALL,RANKS=16 benchmark/minneopa/agate_solvetime.sbatch
#     sbatch --ntasks=1  --mem=16gb --export=ALL,RANKS=1  benchmark/minneopa/agate_solvetime.sbatch
# Each run writes <runs>/solvetime_n<ranks>_share<share>[_log].* ; the summary lines begin with SOLVETIMING.
# Read them with benchmark/minneopa/solvetime_summary.py <runs>/solvetime_n*.out
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_solvetime}"
RANKS="${RANKS:-64}"
SHARES="${SHARES:-0 0.001}"
LOGVIEW="${LOGVIEW:-0}"
# OWNERS: which rank runs the extended FSM on each lake unit (dev.lake_owners: cells, the default, or catchment), one run for each
# word; the stem then carries the word. Unset: the key is not written and the stems are as before.
OWNERS="${OWNERS:-default}"
# ROUNDS: the whole set of runs is made this many times, one round after the other (round 2 on: _r<round> in the
# stem), and each SOLVETIMING line carries the node's load average and its cores in use just before the run. On
# 2026-12-23 a first run on a node with a load of twice its cores took 8 times the next one (results.txt, 40).
ROUNDS="${ROUNDS:-1}"
LOGS="0"; [ "$LOGVIEW" != 1 ] || LOGS="0 1"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "SOLVETIMING node $(hostname), $(nproc) cores, commit $(git rev-parse --short HEAD), binary $(ls -l --time-style=+%F_%T build/wtm.x | awk '{print $6}')"
for round in $(seq 1 "$ROUNDS"); do
for n in $RANKS; do
  for s in $SHARES; do
   for o in $OWNERS; do
    for log in $LOGS; do
      stem=solvetime_n${n}_share$s
      [ "$o" = default ] || stem=solvetime_${o}_n${n}_share$s
      extra=""
      [ "$round" = 1 ] || stem=${stem}_r$round
      if [ "$log" = 1 ]; then stem=${stem}_log; extra="-log_view :$stem.petsc"; fi
      benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
      sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
             -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
             -e "s|^    residual_water_share: .*|    residual_water_share: $s|" "$RUNS/$stem.yaml"
      grep -q "^    residual_water_share: $s\$" "$RUNS/$stem.yaml"
      grep -q "^    timing: true" "$RUNS/$stem.yaml"
      [ "$o" = default ] || { sed -i "s|^dev:|dev:\n  lake_owners: $o|" "$RUNS/$stem.yaml"; grep -q "lake_owners: $o" "$RUNS/$stem.yaml"; }
      load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
      t0=$(date +%s.%N)
      # shellcheck disable=SC2086
      ( cd "$RUNS" && srun --mpi=pmi2 -n "$n" "$WTM_ROOT/build/wtm.x" "$stem.yaml" $extra > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
      t1=$(date +%s.%N)
      echo "SOLVETIMING round $round ($load before) owners $o ranks $n share $s log $log exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1); GW time $(grep -a -o 't GW time (report) = [0-9.e+-]*' "$RUNS/$stem.err" | head -1 | awk '{print $NF}') s in the first report"
    done
   done
  done
done
done

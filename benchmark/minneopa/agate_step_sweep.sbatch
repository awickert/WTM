#!/bin/bash -l
#SBATCH --job-name=wtm-step-sweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=4:00:00
#SBATCH --output=minneopa-step-%j.out
#
# The Minneopa 30 m case for 12 yr from a saturated start at one FIXED step length, with dev.water_moved_stop at
# one depth D (meters of water; 0 = off): what the step length costs in the answer, beside what the stop costs.
#     sbatch --export=ALL,DT=3153600,D=1e-5 benchmark/minneopa/agate_step_sweep.sbatch     (one job a run)
# DT is in seconds: 788400 (0.025 yr, the reference), 3153600 (0.1), 7884000 (0.25), 15768000 (0.5), 31536000 (1).
# Each run writes <runs>/step_dt<DT>_D<D>.* ; the summary line begins with STEPSWEEP.
# A RECORD: ran at 746e4ca (ungated) and b0d32e7 (gated). dev.water_moved_stop was a trial and was taken out at
# 8159f15, when solver.convergence.residual_water_share came in; with D=0 it still runs.
# Since 5542e5f4 the dt edit below matches nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_step}"
DT="${DT:?give the step in seconds}"
D="${D:?give the depth, e.g. D=1e-5, or D=0 for the solves as they are}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
stem=step_dt${DT}_D$D
echo "STEPSWEEP node $(hostname), commit $(git rev-parse --short HEAD), DT=$DT s, D=$D"
benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 12yr 2yr
sed -i -e "s|^    mode: adaptive.*|    mode: fixed|" -e "s|^    dt: 31536000.*|    dt: $DT|" "$RUNS/$stem.yaml"
grep -q "^    mode: fixed" "$RUNS/$stem.yaml"; grep -q "^    dt: $DT\$" "$RUNS/$stem.yaml"
if [ "$D" != 0 ]; then
  sed -i "s|^dev:|dev:\n  water_moved_stop: $D|" "$RUNS/$stem.yaml"
  grep -q "water_moved_stop: $D" "$RUNS/$stem.yaml"
fi
t0=$(date +%s.%N)
( cd "$RUNS" && srun --mpi=pmi2 -n 16 "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
t1=$(date +%s.%N)
echo "STEPSWEEP DT=$DT D=$D exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); passes $(grep -a '^STEPTIME' "$RUNS/$stem.out" | sed 's/.*passes=\([0-9]*\).*/\1/' | paste -sd+ | bc); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a 'water_moved_stop:' "$RUNS/$stem.out" | cut -c1-70)"

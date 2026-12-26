#!/bin/bash -l
#SBATCH --job-name=wtm-stop-sweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=1:30:00
#SBATCH --output=minneopa-stop-%j.out
#
# dev.water_moved_stop at one depth D (meters of water; 0 = off, the solves as they are), on the Minneopa 30 m
# case from a saturated start, twice: to equilibrium (reports every 50 yr), and for 12 yr with a report every
# 2 yr, so that the states on the way can be compared between depths at the same times.
#     sbatch --export=ALL,D=1e-4 benchmark/minneopa/agate_stop_sweep.sbatch      (one job a depth, side by side)
# Each run writes <runs>/stop_<kind>_D<D>.* ; the summary lines begin with STOPSWEEP.
# A RECORD: ran at 746e4ca (ungated) and b0d32e7 (gated). dev.water_moved_stop was a trial and was taken out at
# 8159f15, when solver.convergence.residual_water_share came in; this script does not run on a later model.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_stop}"
D="${D:?give the depth, e.g. D=1e-4, or D=0 for the solves as they are}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "STOPSWEEP node $(hostname), commit $(git rev-parse --short HEAD), D=$D"
for kind in eq tr; do
  stem=stop_${kind}_D$D
  if [ $kind = eq ]; then benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
  else benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 12yr 2yr; fi
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose, as in the scaling runs|" "$RUNS/$stem.yaml"
  if [ "$D" != 0 ]; then
    sed -i "s|^dev:|dev:\n  water_moved_stop: $D|" "$RUNS/$stem.yaml"
    grep -q "water_moved_stop: $D" "$RUNS/$stem.yaml"
  fi
  t0=$(date +%s.%N)
  ( cd "$RUNS" && srun --mpi=pmi2 -n 16 "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "STOPSWEEP D=$D kind=$kind exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); passes $(grep -a '^STEPTIME' "$RUNS/$stem.out" | sed 's/.*passes=\([0-9]*\).*/\1/' | paste -sd+ | bc); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a 'water_moved_stop:' "$RUNS/$stem.out" | cut -c1-70); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1)"
done

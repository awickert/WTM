#!/bin/bash -l
#SBATCH --job-name=wtm-decades
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=3:00:00
#SBATCH --output=decades-%j.out
#
# The current model on Minneopa at 30 m from a saturated start for 50 yr, a water table every 10 yr, at its
# defaults (adaptive steps; the equilibrium stop off so that it runs the 50 yr): to set beside the v2.0.1 run's
# tables at the same times (agate_v201.sbatch writes one every 522 weekly cycles, which is 10 yr).
#     sbatch benchmark/minneopa/agate_decades.sbatch
# Writes <runs>/decades.* ; the summary line begins with DECADES.
# Since 5542e5f4 the dt edit below matches nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_decades}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
benchmark/minneopa/make_config.sh 3600 "$RUNS" decades 50yr 10yr
sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" -e "s|^    tol: 0.001 .*|    tol: 0|" "$RUNS/decades.yaml"
grep -q "^    tol: 0\$" "$RUNS/decades.yaml"
t0=$(date +%s.%N)
( cd "$RUNS" && srun --mpi=pmi2 -n 16 "$WTM_ROOT/build/wtm.x" decades.yaml > decades.out 2> decades.err ) && rc=0 || rc=$?
t1=$(date +%s.%N)
echo "DECADES commit $(git rev-parse --short HEAD) exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/decades.out"); $(grep -a '^residual evaluations' "$RUNS/decades.out" | cut -c1-34)"

#!/bin/bash -l
#SBATCH --job-name=wtm-default-timing
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=120gb
#SBATCH --time=4:00:00
#SBATCH --output=default-timing-%j.out
#
# What solver.convergence.residual_water_share is worth in wall time: the Minneopa 30 m run to equilibrium from a
# saturated start (as agate_scaling.sbatch), at each rank count, with the share at 0 (off) and at the default,
# one after the other ON THE SAME NODE so that the two can be compared. A shared node: the pairs are the reading,
# not the seconds from one job to the next.
#     sbatch benchmark/minneopa/agate_default_timing.sbatch
# Each run writes <runs>/timing_n<ranks>_share<share>.* ; the summary lines begin with DEFAULTTIMING.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_default_timing}"
RANKS="${RANKS:-64 32 16 8 4 2 1}"
SHARES="${SHARES:-0 0.001}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "DEFAULTTIMING node $(hostname), $(nproc) cores, commit $(git rev-parse --short HEAD)"
for n in $RANKS; do
  for s in $SHARES; do
    stem=timing_n${n}_share$s
    benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: $s|" "$RUNS/$stem.yaml"
    grep -q "^    residual_water_share: $s\$" "$RUNS/$stem.yaml"
    t0=$(date +%s.%N)
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$n" "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    echo "DEFAULTTIMING ranks $n share $s exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1); $(grep -a -c '^WARNING step' "$RUNS/$stem.out") step warning(s)"
  done
done

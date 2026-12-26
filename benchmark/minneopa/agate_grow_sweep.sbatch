#!/bin/bash -l
#SBATCH --job-name=wtm-grow-sweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=2:00:00
#SBATCH --output=grow-sweep-%j.out
#
# How fast the adaptive step may grow on the way to equilibrium (solver.time_step.grow, default 1.5): the
# Minneopa 30 m run to equilibrium from a saturated start (as agate_default_timing.sbatch, share at the model's
# default), at 16 ranks, at each value of grow. Why: under the default share 94 % of that run's wall time is its
# first 37 steps (0 to 50 yr), the step's error estimate never passes a third of its tolerance, and the solver's
# work per step is about the same from 20-day steps to 1.4-yr ones (results.txt, 41), so what sets the number of
# steps is the growth rule and not the error. ROUNDS rounds, each value in turn, on one node; the node's load is
# printed before each run (a shared node: see results.txt, 40).
#     sbatch benchmark/minneopa/agate_grow_sweep.sbatch
# Each run writes <runs>/grow<g>_r<round>.* ; the summary lines begin with GROWSWEEP.
# Read the settled states with benchmark/minneopa/grow_sweep_compare.py <runs>
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_grow}"
RANKS="${RANKS:-16}"
GROWS="${GROWS:-1.5 2 3 5}"
ROUNDS="${ROUNDS:-2}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "GROWSWEEP node $(hostname), $(nproc) cores, commit $(git rev-parse --short HEAD)"
for round in $(seq 1 "$ROUNDS"); do
  for g in $GROWS; do
    stem=grow${g}_r$round
    benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    grow: .*|    grow: $g|" "$RUNS/$stem.yaml"
    grep -q "^    grow: $g\$" "$RUNS/$stem.yaml"
    grep -q "^    residual_water_share: 0.001" "$RUNS/$stem.yaml"
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$RANKS" "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    echo "GROWSWEEP round $round ($load before) grow $g ranks $RANKS exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); rejected $(grep -a -c 'accepted=0' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a 'equilibrium reached' "$RUNS/$stem.out" | grep -o 'stopping at cycle [0-9]*' | head -1); cells below all neighbors: $(grep -a -c '^WARNING step' "$RUNS/$stem.out") step(s) warned"
  done
done

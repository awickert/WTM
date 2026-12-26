#!/bin/bash -l
#SBATCH --job-name=wtm-norule
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=0:40:00
#SBATCH --output=norule-%j.out
#
# MINNEOPA CREEK AT 30 m ON ITS OWN CELLS, WITHOUT THE RULE THAT REFUSES A STEP WHEN A CELL CROSSES ITS NEIGHBORS: without,
# with, without, on one node; the config is the `list` arm of agate_beside.sbatch in all three.
#     sbatch --export=ALL,ROOT=<tree with the rule>,NORULE=<tree without>,OWNERS=<owner map> benchmark/minneopa/agate_norule.sbatch
# NORULE is ROOT's commit with one line of src/neighbor_heads.hpp changed, in that tree only and never committed:
#     constexpr double CROSSING_MARGIN = std::numeric_limits<double>::infinity();
# The cells are still looked at, so the cost of looking is in both; no step is refused for them.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the build}"; NORULE="${NORULE:?the worktree built without the rule}"
OWNERS="${OWNERS:?the owner map of the regions}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_norule}/$SLURM_JOB_ID"
source "$ROOT/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "NORULE job $SLURM_JOB_ID, $(git -C "$ROOT" rev-parse --short HEAD) and $(git -C "$NORULE" rev-parse --short HEAD), $(hostname), $SLURM_NTASKS ranks"
grep -H "double CROSSING_MARGIN" "$ROOT/src/neighbor_heads.hpp" "$NORULE/src/neighbor_heads.hpp"
for stem in without_r1 with_r1 without_r2; do
    tree=$ROOT; case $stem in without*) tree=$NORULE;; esac
    "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" $stem 5000yr 50yr regions "$OWNERS"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$SLURM_NTASKS" "$tree/build/wtm.x" $stem.yaml > $stem.out 2> $stem.err ); code=$?
    echo "NORULE $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (run|stepping|couple|snes|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
done

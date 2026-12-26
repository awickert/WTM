#!/bin/bash -l
#SBATCH --job-name=wtm-beside
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=1:00:00
#SBATCH --output=beside-%j.out
#
# MINNEOPA CREEK AT 30 m, THE FULL RECTANGLE BESIDE THE LIST OF ITS OWN CELLS: one binary, one node, in turn, twice. Each
# at its own defaults; what differs is the layout, the land edge (neumann_toposlope, catchment_boundary) and the mask
# outside the watershed. Steps as in agate_basin.sbatch.
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-<tree>,OWNERS=<owner map> benchmark/minneopa/agate_beside.sbatch
# OWNERS: the map agate_basin.sbatch made for the same number of ranks. The node is shared: read the counts first.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the build}"; OWNERS="${OWNERS:?the owner map of the regions}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_beside}/$SLURM_JOB_ID"
source "$ROOT/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "BESIDE job $SLURM_JOB_ID, $(git -C "$ROOT" rev-parse --short HEAD), $(hostname), $SLURM_NTASKS ranks"
for round in 1 2; do for arm in rectangle list; do
    stem=${arm}_r$round
    if [ $arm = list ]; then layout=(regions "$OWNERS"); else layout=(); fi
    "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" $stem 5000yr 50yr "${layout[@]}"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$SLURM_NTASKS" "$ROOT/build/wtm.x" $stem.yaml > $stem.out 2> $stem.err ); code=$?
    echo "BESIDE $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (run|stepping|couple|snes|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
done; done

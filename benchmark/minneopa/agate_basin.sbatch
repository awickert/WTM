#!/bin/bash -l
#SBATCH --job-name=wtm-basin
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=1:00:00
#SBATCH --output=basin-%j.out
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS, to equilibrium from a saturated start: the watershed's edge a
# catchment boundary, and each rank a region along the drainage (parallel.layout: regions). Makes the owner map first
# (hierarchy_export.x and partition.py), then runs. Steps from 20 days with a loose error_tol: only the settled state is
# wanted, as in agate_rank_cut.sbatch.
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-<tree> benchmark/minneopa/agate_basin.sbatch
# ROOT needs build/wtm.x, build-region/hierarchy_export.x, and inputs_3600_basin (make_inputs.py 3600 basin).
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the build}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_basin}/$SLURM_JOB_ID"
RANKS="${RANKS:-$SLURM_NTASKS}"
source "$ROOT/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$ROOT/benchmark/minneopa/inputs_3600_basin
echo "BASIN job $SLURM_JOB_ID, $(git -C "$ROOT" rev-parse --short HEAD), $RANKS ranks"
"$ROOT/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" || exit 1
python3 "$ROOT/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks "$RANKS" --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
"$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" basin 5000yr 50yr regions "$RUNS/minneopa_owner_$RANKS.tif"
sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
       -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/basin.yaml"
t0=$SECONDS
( cd "$RUNS" && srun --mpi=pmi2 -n "$RANKS" "$ROOT/build/wtm.x" basin.yaml > basin.out 2> basin.err ); echo "BASIN exit $? wall $((SECONDS - t0)) s"
grep -aE '^(surface water|lakes in the solve|residual evaluations)' "$RUNS/basin.out"
tail -5 "$RUNS/basin.out"; tail -5 "$RUNS/basin.err"; tail -1 "$RUNS/basin.txt"

#!/bin/bash -l
#SBATCH --job-name=wtm-outlet
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=1:00:00
#SBATCH --output=outlet-%j.out
#
# MINNEOPA CREEK AT 30 m WITH AN OUTLET (mask 2; src/study_area.hpp), to equilibrium from a saturated start, as
# agate_basin.sbatch: once on a list of the watershed's cells, each rank a region along the drainage (parallel.layout:
# regions), and once on the rectangle (parallel.layout: rectangles, boundaries.land: catchment_boundary). The outlet is
# the cell just beyond the lowest land cell at the outline; the rest of the outline is closed. The step path is STEP's
# (until 2026-12-26 it was 20 days with a loose error_tol, 1.0: only the settled state is wanted).
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-<tree> benchmark/minneopa/agate_outlet.sbatch
# ROOT needs build/wtm.x, build-region/hierarchy_export.x, and inputs_3600_basin_outlet (make_inputs.py 3600 outlet), or
# with INPUTS=inputs_3600_dem_outlet the watershed taken from the DEM (make_inputs.py 3600 dem).
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0, for
# comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
# BIND: srun --cpu-bind for every run (default cores: each rank held on one core; none for srun's own default).
# Pinned, 16 ranks of the DEM watershed took 62 s against 99 s (Agate job 11222823, results section 92).
BIND=${BIND:-cores}
ROOT="${ROOT:?the worktree with the build}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_outlet}/$SLURM_JOB_ID"
RANKS="${RANKS:-$SLURM_NTASKS}"
source "$ROOT/scripts/msi_env.sh" test
TOOLS="${TOOLS:-$ROOT}"   # a tree holding benchmark/minneopa/step_path.sh (2026-12-26 on), if ROOT is older
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
INPUTS="${INPUTS:-inputs_3600_basin_outlet}"
IN=$ROOT/benchmark/minneopa/$INPUTS
echo "OUTLET job $SLURM_JOB_ID, $(git -C "$ROOT" rev-parse --short HEAD), $RANKS ranks, $INPUTS; $STEP_SAYS"
"$ROOT/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" || exit 1
python3 "$ROOT/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks "$RANKS" --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
"$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" list 5000yr 50yr regions "$RUNS/minneopa_owner_$RANKS.tif"
"$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" rectangle 5000yr 50yr
for stem in list rectangle; do
    step_path "$RUNS/$stem.yaml" || exit 1
    sed -i -e "s|/inputs_3600_basin'|/$INPUTS'|" -e "s|/inputs_3600'|/$INPUTS'|" \
           -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" "$RUNS/$stem.yaml"
    t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$RANKS" "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "OUTLET $stem exit $code wall $((SECONDS - t0)) s;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^(p .*outlet|outlets:|closed outline:|surface water|lakes in the solve: [0-9]+ leaf|residual evaluations|solves not converged)" "$RUNS/$stem.out"
    grep -aiE "ocean_outflow|outflow" "$RUNS/$stem.out" | tail -3
    [ $code = 0 ] || { tail -5 "$RUNS/$stem.out"; tail -5 "$RUNS/$stem.err"; }
    tail -2 "$RUNS/$stem.txt"
done

#!/bin/bash -l
#SBATCH --job-name=wtm-list-scaling
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=4:00:00
#SBATCH --output=listscaling-%j.out
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS: how the time to equilibrium goes with the number of ranks, on one node.
# Each rank count with the cells given out by drainage regions (benchmark/region_partition/partition.py) and in vertical strips of
# equal land. Section 79's config, the crossing rule on. ROUNDS rounds (2) of 64, 32 and 16 ranks, then 4 and 1 once.
# With RANKS set, ROUNDS rounds of those rank counts only, in both layouts, 1 as the whole list (sbatch -n to the largest).
#     sbatch --export=ALL,TREE=<worktree with the builds> benchmark/minneopa/agate_list_scaling.sbatch
#     sbatch -n 4 --export=ALL,TREE=<worktree>,RANKS=4 benchmark/minneopa/agate_list_scaling.sbatch
# The node is shared, so the load before each run is printed; the counts do not depend on it.
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0, for
# comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
# BIND: srun --cpu-bind for every run (default cores: each rank held on one core; none for srun's own default).
# Pinned, 16 ranks of the DEM watershed took 62 s against 99 s (Agate job 11222823, results section 92).
BIND=${BIND:-cores}
TREE="${TREE:?the worktree with the build}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_list_scaling}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test
TOOLS="${TOOLS:-$TREE}"   # a tree holding benchmark/minneopa/step_path.sh (2026-12-26 on), if TREE is older
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$TREE/benchmark/minneopa/inputs_3600_basin
echo "SCALE job $SLURM_JOB_ID, $(git -C "$TREE" rev-parse --short HEAD), $(hostname); $STEP_SAYS"
"$TREE/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$TREE/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 4 16 32 64 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
python3 - "$RUNS" <<'PY' || exit 1
import sys
import numpy as np, rasterio
runs = sys.argv[1]
for n in (4, 16, 32, 64):
    with rasterio.open(f"{runs}/minneopa_owner_{n}.tif") as s:
        a, profile = s.read(1), s.profile
    land = a >= 0
    per = land.sum(0)
    owner = np.minimum(n - 1, ((np.cumsum(per) - per / 2) * n / per.sum()).astype(int))
    a[land] = np.broadcast_to(owner, a.shape)[land]
    cells = np.bincount(a[land], minlength=n)
    assert cells.min() > 0
    print(f"SCALE strips {n}: most / mean land cells {cells.max() / cells.mean():.3f}")
    with rasterio.open(f"{runs}/minneopa_strips_{n}.tif", "w", **profile) as d:
        d.write(a, 1)
PY
run() {   # run <ranks> <regions|strips|whole> <round>
    local n=$1 stem=$2_n$1_r$3 map="" load t0 code
    [ "$2" = regions ] && map=$RUNS/minneopa_owner_$n.tif
    [ "$2" = strips ] && map=$RUNS/minneopa_strips_$n.tif
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions $map
    step_path "$RUNS/$stem.yaml" || exit 1
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$n" "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "SCALE $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|attempts|rejected|evals)=[0-9.]+' | tr -d '\n')"
    grep -aoE "land cells in a rank: .*most / mean [0-9.]+|[0-9]+ lie on more than one rank|^solves not converged: [0-9]+" "$RUNS/$stem.out" | head -3 | sed 's/^/    /'
}
for round in $(seq 1 "${ROUNDS:-2}"); do for n in ${RANKS:-64 32 16}; do
    if [ "$n" = 1 ]; then run 1 whole "$round"; else run "$n" regions "$round"; run "$n" strips "$round"; fi
done; done
[ -n "${RANKS:-}" ] || { run 4 regions 1; run 4 strips 1; run 1 whole 1; }

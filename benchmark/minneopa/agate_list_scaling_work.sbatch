#!/bin/bash -l
#SBATCH --job-name=wtm-list-work
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=2:00:00
#SBATCH --output=listwork-%j.out
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS, REGIONS CUT ON MEASURED WORK: agate_list_scaling.sbatch with the
# partition given each unit's seconds from a one-rank run (partition.py --unitwork UNITWORK, default job 11190978's
# whole_n1_r1.out) and the network built on the cell list as the model builds it. Regions only, ROUNDS rounds (1) of
# RANKS (64 32 16). The partition's PATH lines (the predicted time of an evaluation) are in partition.out.
#     sbatch --export=ALL,TREE=<worktree with the builds> benchmark/minneopa/agate_list_scaling_work.sbatch
# The node is shared, so the load before each run is printed; the counts do not depend on it.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
TREE="${TREE:?the worktree with the build}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_list_scaling}/$SLURM_JOB_ID"
UNITWORK="${UNITWORK:-$HOME/models/WTM-data/minneopa/runs_list_scaling/11190978/whole_n1_r1.out}"
source "$TREE/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$TREE/benchmark/minneopa/inputs_3600_basin
echo "SCALE job $SLURM_JOB_ID, $(git -C "$TREE" rev-parse --short HEAD), $(hostname)"
"$TREE/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
grep -a "lakes in the solve" "$RUNS/export.out"
python3 "$TREE/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --unitwork "$UNITWORK" --ranks ${RANKS:-64 32 16} --rectangles --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
grep -a "^lake work\|^PATH" "$RUNS/partition.out"
run() {   # run <ranks> regions <round>
    local n=$1 stem=$2_n$1_r$3 map="" load t0 code
    [ "$2" = regions ] && map=$RUNS/minneopa_owner_$n.tif
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions $map
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$n" "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "SCALE $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|eval_wait|attempts|rejected|evals)=[0-9.]+' | tr -d '\n')"
    grep -a '^SOLVETIME rank=' "$RUNS/$stem.out" | grep -oE ' resid=[0-9.]+' | cut -d= -f2 | sort -g |
        awk '{v[NR]=$1} END {if (NR) printf "    resid over %d ranks: fastest %s, median %s, slowest %s\n", NR, v[1], (NR%2 ? v[(NR+1)/2] : (v[NR/2]+v[NR/2+1])/2), v[NR]}'
    grep -a '^SOLVETIME rank=' "$RUNS/$stem.out" | grep -oE ' eval_wait=[0-9.]+' | cut -d= -f2 | sort -g |
        awk '{v[NR]=$1} END {if (NR) printf "    eval_wait over %d ranks: least %s, most %s\n", NR, v[1], v[NR]}'
    grep -aoE "land cells in a rank: .*most / mean [0-9.]+|[0-9]+ lie on more than one rank|^solves not converged: [0-9]+" "$RUNS/$stem.out" | head -3 | sed 's/^/    /'
}
for round in $(seq 1 "${ROUNDS:-1}"); do for n in ${RANKS:-64 32 16}; do run $n regions $round; done; done

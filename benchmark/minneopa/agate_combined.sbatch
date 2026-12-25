#!/bin/bash -l
#SBATCH --job-name=wtm-combined
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=2:00:00
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS: WHAT THE DAY'S CHANGES DO TOGETHER, on one node, against the build
# before them. OLD: a tree at 2025acdd (the walk level by level, FillSpillMerge in the coupling). NEW: a tree with the lake
# walk as a pipe (section 87), with FillSpillMerge in its coupling (dev.fill_spill_merge true, the default) and without it
# (false, section 86). The same owner maps for all, made by NEW's partition tool. Section 79's config, rule on, saturated
# start to equilibrium. At 64 and then 16 ranks, in the order old, new_with, new_without, new_with, old; the final water
# tables of each arm are compared with old's on land.
#     sbatch --export=ALL,OLD=<old tree>,NEW=<new tree>,RUNS=<folder> benchmark/minneopa/agate_combined.sbatch
set -uo pipefail
OLD="${OLD:?the tree at 2025acdd, built}"
NEW="${NEW:?the tree to measure, built}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$NEW/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$NEW/benchmark/minneopa/inputs_3600_basin
echo "COMBINED job $SLURM_JOB_ID, old $(git -C "$OLD" rev-parse --short HEAD), new $(git -C "$NEW" rev-parse --short HEAD), $(hostname)"
"$NEW/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$NEW/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 16 64 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <tree> <ranks> <stem> <fill_spill_merge true|false|-, - for a tree without the key>
    local tree=$1 n=$2 stem=$3 load t0 code
    "$NEW/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$RUNS/minneopa_owner_$n.tif"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    [ "$4" = - ] || sed -i -e "s|^dev:|dev:\n  fill_spill_merge: $4   # THE SUBJECT|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$n" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "COMBINED $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged" "$RUNS/$stem.out" | head -1 | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
for n in 64 16; do
    run "$OLD" $n old_n${n}_r1 -
    run "$NEW" $n with_n${n}_r1 true
    run "$NEW" $n without_n${n}_r1 false
    run "$NEW" $n with_n${n}_r2 true
    run "$OLD" $n old_n${n}_r2 -
done
python3 - "$RUNS" <<'PY'
import glob, sys
import numpy as np, rasterio
runs = sys.argv[1]
def last(stem):
    path = sorted(glob.glob(f"{runs}/{stem}_*.tif"))[-1]
    with rasterio.open(path) as s:
        return s.read(1).astype(float), s.nodata
for n in (64, 16):
    ref, nd = last(f"old_n{n}_r1")
    land = ref != nd
    for stem in (f"old_n{n}_r2", f"with_n{n}_r1", f"without_n{n}_r1", f"with_n{n}_r2"):
        d = np.abs(last(stem)[0] - ref)[land]
        print(f"COMBINED {stem} against old_n{n}_r1 on {land.sum()} land cells: median {np.median(d):.3e} m, "
              f"max {d.max():.3e} m, over 1 mm {(d > 1e-3).sum()}")
PY

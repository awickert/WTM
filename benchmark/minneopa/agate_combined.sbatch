#!/bin/bash -l
#SBATCH --job-name=wtm-combined
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=2:00:00
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS: WHAT THE DAY'S CHANGES DO TOGETHER, on one node, against the build
# before them. OLD: a tree at 2025acdd (the extended FSM level by level, FillSpillMerge in the coupling). NEW: a tree
# with the extended FSM as a pipe (section 87), with FillSpillMerge in its coupling (dev.fill_spill_merge true, the default) and without it
# (false, section 86). NEW must be a tree before 2026-12-26, when the key was removed (a later tree refuses it by name). The same owner maps for all, made by NEW's partition tool. Section 79's config, rule on, saturated
# start to equilibrium. At 64 and then 16 ranks, in the order old, new_with, new_without, new_with, old; the final water
# tables of each arm are compared with old's on land.
#     sbatch --export=ALL,OLD=<old tree>,NEW=<new tree>,TOOLS=<tree with step_path.sh>,RUNS=<folder> \
#         benchmark/minneopa/agate_combined.sbatch
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0, for
# comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
# BIND: srun --cpu-bind for every run (default cores: each rank held on one core; none for srun's own default).
# Pinned, 16 ranks of the DEM watershed took 62 s against 99 s (Agate job 11222823, results section 92).
BIND=${BIND:-cores}
OLD="${OLD:?the tree at 2025acdd, built}"
NEW="${NEW:?the tree to measure, built}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$NEW/scripts/msi_env.sh" test
TOOLS="${TOOLS:-$NEW}"   # a tree holding benchmark/minneopa/step_path.sh (2026-12-26 on); NEW, from before the key went, has none
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$NEW/benchmark/minneopa/inputs_3600_basin
echo "COMBINED job $SLURM_JOB_ID, old $(git -C "$OLD" rev-parse --short HEAD), new $(git -C "$NEW" rev-parse --short HEAD), $(hostname); $STEP_SAYS"
"$NEW/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$NEW/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 16 64 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <tree> <ranks> <stem> <fill_spill_merge true|false|-, - for a tree without the key>
    local tree=$1 n=$2 stem=$3 load t0 code
    "$NEW/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$RUNS/minneopa_owner_$n.tif"
    step_path "$RUNS/$stem.yaml" || exit 1
    [ "$4" = - ] || sed -i -e "s|^dev:|dev:\n  fill_spill_merge: $4   # THE SUBJECT|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$n" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "COMBINED $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged" "$RUNS/$stem.out" | head -1 | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
# ARMS: the order of the runs at each rank count, from old, with and without (default old with without with old); RANKS: the
# rank counts (default 64 16). A run's stem counts its arm's repeats: old_n64_r1, old_n64_r2, ...
for n in ${RANKS:-64 16}; do
    declare -A seen=()
    for arm in ${ARMS:-old with without with old}; do
        seen[$arm]=$(( ${seen[$arm]:-0} + 1 ))
        case $arm in
            old)     run "$OLD" "$n" "old_n${n}_r${seen[$arm]}" - ;;
            with)    run "$NEW" "$n" "with_n${n}_r${seen[$arm]}" true ;;
            without) run "$NEW" "$n" "without_n${n}_r${seen[$arm]}" false ;;
        esac
    done
    unset seen
done
python3 - "$RUNS" <<'PY'
import glob, sys
import numpy as np, rasterio
runs = sys.argv[1]
def last(stem):
    path = sorted(glob.glob(f"{runs}/{stem}_*.tif"))[-1]
    with rasterio.open(path) as s:
        return s.read(1).astype(float), s.nodata
for n in sorted({int(p.split("_n")[1].split("_")[0]) for p in glob.glob(f"{runs}/old_n*_r1_*.tif")}, reverse=True):
    ref, nd = last(f"old_n{n}_r1")
    land = ref != nd
    for stem in sorted({p.split("/")[-1].rsplit("_", 2)[0] for p in glob.glob(f"{runs}/*_n{n}_r*_*.tif")} - {f"old_n{n}_r1"}):
        d = np.abs(last(stem)[0] - ref)[land]
        print(f"COMBINED {stem} against old_n{n}_r1 on {land.sum()} land cells: median {np.median(d):.3e} m, "
              f"max {d.max():.3e} m, over 1 mm {(d > 1e-3).sum()}")
PY

#!/bin/bash -l
#SBATCH --job-name=wtm-two-states
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=1:00:00
#SBATCH --output=twostates-%j.out
#
# MINNEOPA CREEK AT 30 m: WHAT KEEPS THE RASTER AND THE LIST APART in the patch of 468 cells (results.txt 79, 80).
#     raster_nodata      the full rectangle with NO DATA outside the watershed instead of ocean: the list's edge
#     list_from_raster   the list, started from the settled table of raster_strips, whose pool at (370, 877) is full
# Compared with the settled tables of raster_strips and list_strips of an agate_compare.sbatch job, whose configs these are.
#     sbatch --export=ALL,TREE=<the tree both ran from>,BEFORE=<that job's runs> benchmark/minneopa/agate_two_states.sbatch
set -uo pipefail
TREE="${TREE:?the worktree with the build}"; BEFORE="${BEFORE:?the runs of the comparison job}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_two_states}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
START=$(ls "$BEFORE"/raster_strips_with_r1_0*yr.tif | tail -1)
echo "TWO job $SLURM_JOB_ID, $(git -C "$TREE" rev-parse --short HEAD), $(hostname), start of list_from_raster: $START"
sed -e "s|$BEFORE/raster_strips_with_r1|$RUNS/raster_nodata|g" -e "s|/inputs_3600'|/inputs_3600_basin'|" \
    -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" "$BEFORE/raster_strips_with_r1.yaml" > "$RUNS/raster_nodata.yaml"
sed -e "s|$BEFORE/list_strips_with_r1|$RUNS/list_from_raster|g" -e "s|^  initial_water_table: saturated.*|  initial_water_table: '$START'|" \
    "$BEFORE/list_strips_with_r1.yaml" > "$RUNS/list_from_raster.yaml"
for stem in raster_nodata list_from_raster; do
    echo "TWO $stem, its config against the run it is made from:"
    diff "$BEFORE/$([ $stem = raster_nodata ] && echo raster || echo list)_strips_with_r1.yaml" "$RUNS/$stem.yaml"
    t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$SLURM_NTASKS" "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "TWO $stem exit $code wall $((SECONDS - t0)) s;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^lakes in the solve: [0-9]+ leaf|^surface water:|^solves not converged" "$RUNS/$stem.out"
    [ $code = 0 ] || tail -5 "$RUNS/$stem.err"
done
python3 - "$RUNS" "$BEFORE" "$TREE/benchmark/minneopa/inputs_3600_basin/minneopa_t0_mask.tif" <<'PY'
import glob, sys
import numpy as np, rasterio
runs, before, mask = sys.argv[1:]
read = lambda f: rasterio.open(f).read(1).astype(float)
land = read(mask) == 1
last = lambda stem: sorted(glob.glob(stem + "_0*yr.tif"))[-1]
h = {n: read(last(p)) for n, p in (("raster_ocean", before + "/raster_strips_with_r1"), ("list", before + "/list_strips_with_r1"),
                                   ("raster_nodata", runs + "/raster_nodata"), ("list_from_raster", runs + "/list_from_raster"))}
box = np.zeros_like(land); box[356:378, 866:899] = True
print("TWO final water tables: largest difference (m), cells over 1 mm; the same in the box of the 468 cells")
for a, b in (("raster_ocean", "list"), ("raster_nodata", "list"), ("raster_nodata", "raster_ocean"), ("list_from_raster", "list"), ("list_from_raster", "raster_ocean")):
    d = np.where(land, abs(h[a] - h[b]), 0)
    print(f"TWO   {a} against {b}: {d.max():.2e} {(d > 1e-3).sum()}; {d[box].max():.2e} {(d[box] > 1e-3).sum()}")
for n, x in h.items(): print(f"TWO   the pool at (370, 877), {n}: {x[370, 877]:+.5f} m")
PY

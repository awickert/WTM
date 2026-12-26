#!/bin/bash -l
#SBATCH --job-name=wtm-coarsesp
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32gb
#SBATCH --time=3:00:00
#
# A COARSE SPIN-UP FOR THE DEM WATERSHED AT 30 m (2026-12-26; the hand-down is a PROPOSAL, handdown.py).
# A run from a saturated start spends most of its evaluations in its first steps, every depression full and spilling
# (results sections 90, 91). Here each coarse grid of GRIDS (default 600 1200 1800 cells per degree, about 180, 90 and
# 60 m; inputs from agate_coarse_inputs.sbatch, CIN below) goes to equilibrium from saturated, its settled
# table is handed down to the 30 m grid (inputs_3600_dem_outlet_1m), and the 30 m run goes on from it to equilibrium.
# References on the same inputs and build: the 30 m run from saturated (first and last, the two compared for the node's
# noise) and from 2 m below ground. Every run: section 90's config (agate_critpath.sbatch's regions arm: make_config.sh
# with the grid's cells per degree, then dt 20 days, error_tol 1.0, dev.fill_spill_merge false), 8 hierarchy ranks
# (partition.py on the grid's own network), srun --cpu-bind=cores.
# A coarse grid's land is CIN (default shed3600: inputs_<cpd>_shed3600_1m, the 30 m watershed's outline on that grid,
# coarse_watershed_from_fine.py; ownshed for the grid's own DEM watershed where it closes).
#     sbatch --output=<dir>/coarsesp-%j.out --export=ALL,TOOLS=<clone>,RUNS=<folder> benchmark/minneopa/agate_coarse_spinup.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
BUILD=${BUILD:-$G/WTM-962871db}
TOOLS=${TOOLS:?the clone with the scripts and the inputs}
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
GRIDS=${GRIDS:-600 1200 1800}
N=8
CIN=${CIN:-shed3600}
inputs() { [ "$1" = 3600 ] && echo "inputs_3600_dem_outlet_1m" || echo "inputs_$1_${CIN}_1m"; }
BIND=${BIND:-cores}
M=$TOOLS/benchmark/minneopa
source "$TOOLS/scripts/msi_env.sh" test >/dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "COARSE job $SLURM_JOB_ID, build $(git -C "$BUILD" rev-parse --short HEAD), tools $(git -C "$TOOLS" rev-parse --short HEAD), $(hostname), $N ranks, cpu-bind $BIND, grids $GRIDS"
for c in 3600 $GRIDS; do
    IN=$M/$(inputs $c)
    mkdir -p "$RUNS/g$c/network"
    "$BUILD/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/g$c/network" > "$RUNS/g$c/export.out" || exit 1
    python3 "$TOOLS/benchmark/region_partition/partition.py" --network "$RUNS/g$c/network" --mask "$IN/minneopa_t0_mask.tif" \
        --ranks $N --name minneopa --out "$RUNS/g$c" > "$RUNS/g$c/partition.out" || { tail "$RUNS/g$c/partition.out"; exit 1; }
    echo "COARSE grid $c: $(python3 -c "import rasterio; m = rasterio.open('$IN/minneopa_t0_mask.tif').read(1); print((m == 1).sum(), 'land cells')")"
done
run() {   # run <cpd> <stem> <start: saturated or a raster>
    local c=$1 stem=$2 start=$3 load t0 code
    "$M/make_config.sh" "$c" "$RUNS" "$stem" 5000yr 50yr regions "$RUNS/g$c/minneopa_owner_$N.tif"
    sed -i -e "s|/inputs_${c}_basin'|/$(inputs $c)'|" \
           -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^dev:|dev:\n  fill_spill_merge: false   # as runs will go|" "$RUNS/$stem.yaml"
    [ "$start" = saturated ] || sed -i -e "s|^  initial_water_table: saturated.*|  initial_water_table: '$start'   # the start of this arm|" "$RUNS/$stem.yaml"
    grep -q "/$(inputs $c)'" "$RUNS/$stem.yaml" || { echo "COARSE $stem: the inputs are not set"; exit 1; }
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$N" "$BUILD/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "COARSE $stem exit $code wall $((SECONDS - t0)) s, load before $load, start $start;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (run|stepping|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged" "$RUNS/$stem.out" | head -1 | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
last() { ls "$RUNS/$1"_0*yr.tif | sort | tail -1; }
run 3600 fine_sat_r1 saturated
for c in $GRIDS; do
    run "$c" "coarse_$c" saturated
    python3 "$M/handdown.py" "$(last coarse_$c)" "$M/$(inputs $c)" "$M/inputs_3600_dem_outlet_1m" "$RUNS/start_from_$c.tif" || exit 1
done
python3 "$M/handdown.py" --below=2 "$M/inputs_3600_dem_outlet_1m" "$RUNS/start_below2.tif"
for c in $GRIDS; do run 3600 "fine_from_$c" "$RUNS/start_from_$c.tif"; done
run 3600 fine_below2 "$RUNS/start_below2.tif"
run 3600 fine_sat_r2 saturated
echo "COARSE settle times, each run's own change:"
python3 "$M/settle_time.py" "$RUNS"/coarse_*.out "$RUNS"/fine_*.out
echo "COARSE settle times, shares of fine_sat_r1's whole change:"
python3 "$M/settle_time.py" --scale="$RUNS/fine_sat_r1.out" "$RUNS"/fine_*.out
python3 - "$RUNS" "$M/inputs_3600_dem_outlet_1m/minneopa_t0_mask.tif" <<'PY'
import glob, sys
import numpy as np, rasterio
runs, maskf = sys.argv[1:]
with rasterio.open(maskf) as s:
    land, t = s.read(1) == 1, s.transform
last = lambda stem: sorted(glob.glob(f"{runs}/{stem}_0*yr.tif"))[-1]
read = lambda p: rasterio.open(p).read(1).astype(np.float64)
ref = read(last("fine_sat_r1"))
for stem in sorted({p.split("/")[-1].rsplit("_", 2)[0] for p in glob.glob(f"{runs}/fine_*_0*yr.tif")} - {"fine_sat_r1"}):
    d = np.where(land, read(last(stem)) - ref, 0.0)
    a = np.abs(d[land])
    print(f"COARSE TABLE {stem} against fine_sat_r1 on {land.sum()} land cells: median {np.median(a):.3e} m, max {a.max():.3e} m, "
          f"over 1 mm {(a > 1e-3).sum()}, over 1 cm {(a > 1e-2).sum()}, over 10 cm {(a > 0.1).sum()}; ({last(stem).rsplit('/', 1)[1]})")
    if (a > 1e-3).any():
        ys, xs = np.nonzero(np.abs(d) > 1e-3)
        for k in np.argsort(-np.abs(d[ys, xs]))[:5]:
            y, x = ys[k], xs[k]
            print(f"    row {y} column {x} ({t.c + (x + 0.5) * t.a:.5f} E {t.f + (y + 0.5) * t.e:.5f} N): {stem} minus ref {d[y, x]:+.4f} m, "
                  f"ref wtd {ref[y, x]:+.4f}")
        print(f"    rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()}")
PY

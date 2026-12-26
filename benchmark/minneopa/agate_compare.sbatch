#!/bin/bash -l
#SBATCH --job-name=wtm-compare
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=24gb
#SBATCH --time=2:00:00
#SBATCH --output=compare-%j.out
#
# MINNEOPA CREEK AT 30 m, THREE LAYOUTS ON EQUAL FOOTING, on one node, in turn, ROUNDS times (1 unless set):
#     raster_strips   the full rectangle, cut in vertical strips by the model (parallel.rank_cut)
#     list_strips     the watershed's own cells, given to ranks by the SAME strips
#     list_regions    the watershed's own cells, given to ranks by drainage regions (OWNERS)
# raster_strips against list_strips: the grid (and the solver's order of the cells). list_strips against list_regions: the
# shape of the ranks. Each `with` and `without` the rule that refuses a step when a cell crosses its neighbors.
#     sbatch --export=ALL,ROOT=<tree with the rule>,NORULE=<tree without>,OWNERS=<owner map> benchmark/minneopa/agate_compare.sbatch
# NORULE: see agate_norule.sbatch. The node is shared: read the counts first, the seconds after.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the build}"; NORULE="${NORULE:?the worktree built without the rule}"
OWNERS="${OWNERS:?the owner map of the regions}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_compare}/$SLURM_JOB_ID"
source "$ROOT/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "COMPARE job $SLURM_JOB_ID, $(git -C "$ROOT" rev-parse --short HEAD) and $(git -C "$NORULE" rev-parse --short HEAD), $(hostname), $SLURM_NTASKS ranks"
grep -H "double CROSSING_MARGIN" "$ROOT/src/neighbor_heads.hpp" "$NORULE/src/neighbor_heads.hpp"

run() {   # run <stem> <tree> [regions <owner map>]
    local stem=$1 tree=$2 load t0 code; shift 2
    "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr "$@"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$SLURM_NTASKS" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "COMPARE $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (run|stepping|couple|snes|solver|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aoE "land cells in a rank: .*most / mean [0-9.]+|[0-9]+ lie on more than one rank|^solves not converged: [0-9]+" "$RUNS/$stem.out" | head -3 | sed 's/^/    /'
}

STRIPS=$RUNS/minneopa_owner_strips.tif
for round in $(seq 1 "${ROUNDS:-1}"); do for rule in without with; do
    tree=$ROOT; [ $rule = with ] || tree=$NORULE
    run raster_strips_${rule}_r$round "$tree"
    if [ ! -e "$STRIPS" ]; then   # the strips the model has just cut, as an owner map in the form of OWNERS
        python3 - "$OWNERS" "$RUNS/raster_strips_${rule}_r$round.out" "$STRIPS" <<'PY' || exit 1
import re, sys
import numpy as np, rasterio
owners, log, out = sys.argv[1:]
widths = [int(w) for w in re.search(r"rank cut: work \(.*widths ([\d ]+);", open(log, errors="replace").read()).group(1).split()]
with rasterio.open(owners) as s:
    regions, profile = s.read(1), s.profile
assert sum(widths) == regions.shape[1], (sum(widths), regions.shape)
land = regions != profile["nodata"] if profile["nodata"] is not None else regions >= 0
first = regions[land].min()
strips = regions.copy()
strips[land] = (np.repeat(np.arange(len(widths)), widths)[None, :] + first).repeat(regions.shape[0], 0)[land].astype(regions.dtype)
assert len(np.unique(strips[land])) == len(np.unique(regions[land])), "a strip has no land cell"
with rasterio.open(out, "w", **profile) as d:
    d.write(strips, 1)
print("COMPARE strips of", widths, "columns; land cells", int(land.sum()))
PY
    fi
    run list_strips_${rule}_r$round "$tree" regions "$STRIPS"
    run list_regions_${rule}_r$round "$tree" regions "$OWNERS"
done; done

python3 - "$RUNS" "$OWNERS" <<'PY'
import glob, os, sys
import numpy as np, rasterio
runs, owners = sys.argv[1:]
with rasterio.open(owners) as s:
    a = s.read(1); land = a != s.nodata if s.nodata is not None else a >= 0
def last(stem):
    f = sorted(glob.glob(os.path.join(runs, stem + "_0*yr.tif")))[-1]
    return os.path.basename(f), rasterio.open(f).read(1)[land].astype(float)
stems = [f"{g}_{r}_r1" for r in ("with", "without") for g in ("list_regions", "list_strips", "raster_strips")]
name0, ref = last(stems[0])
print("COMPARE final water tables against", name0, "over", int(land.sum()), "land cells: median, largest (m), cells over 1 mm, 1 cm")
for s in stems[1:]:
    n, h = last(s); d = abs(h - ref)
    print(f"COMPARE   {n}: {np.median(d):.2e} {d.max():.2e} {(d > 1e-3).sum()} {(d > 1e-2).sum()}")
PY

#!/bin/bash
#SBATCH --job-name=wtm-gridfix
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# MAKE_INPUTS.PY'S GRID FIX REBUILDS THE OLD INPUTS TO THE BYTE (2026-12-26). make_inputs.py now takes its box and grid
# from minneopa_box.grid(cpd), which keeps the old edges wherever the box is whole cells. This makes, from the tiles,
# in a fresh data folder (so every warp runs again), with the GDAL of agate_dem_true_average.sbatch (the module's, in
# its own environment, PROJ_NETWORK off):
#   1. make_inputs.py <cpd> outlet at CPDS (default 3600 1800 1200 600): the warp dem_<cpd>_1m.tif and every file of
#      inputs_<cpd>_basin_outlet_1m against the old ones (3600: the commit; coarser: job 11227832's, in REF and RD)
#   2. make_inputs.py 3600 dem on the 30 m cut box, against the committed inputs_3600_dem_outlet_1m; and make_inputs.py
#      <cpd> dem on job 11227832's coarse cut boxes (coarse_watershed_from_fine.py), against inputs_<cpd>_shed3600_1m
#   3. test_make_inputs_grid.py and its bite, with the module's gdalwarp
# Every comparison is cmp, byte for byte; a line SAME or DIFFERS for each file.
#     sbatch --output=<dir>/gridfix-%j.out --export=ALL,ROOT=<clone> benchmark/minneopa/agate_grid_rebuild.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:?the clone holding these scripts}
OUT=${OUT:-$G/housekeeping/grid}
CPDS=${CPDS:-3600 1800 1200 600}
REF=${REF:-$G/WTM-coarse/benchmark/minneopa}   # job 11227832's coarse inputs
RD=${RD:-$G/coarse_spinup/data}                # job 11227832's warps and coarse cut boxes
D=$G/dem_watershed
M=benchmark/minneopa
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalwarp --version)"
B=$(dirname "$(command -v gdalwarp)")
export GDALBIN=$OUT/gdal-module
mkdir -p "$GDALBIN"
for t in gdalwarp gdalbuildvrt gdaltransform; do
    printf '#!/bin/bash\nexec env -u PROJ_DATA PROJ_NETWORK=OFF PROJ_LIB=%q GDAL_DATA=%q LD_LIBRARY_PATH=%q %q "$@"\n' \
        "${PROJ_LIB:-}" "${GDAL_DATA:-}" "${LD_LIBRARY_PATH:-}" "$B/$t" > "$GDALBIN/$t"
    chmod +x "$GDALBIN/$t"
done
source scripts/msi_env.sh test >/dev/null
export PROJ_NETWORK=OFF
A=$OUT/data_1m
S=$OUT/data_shed3600
[ -e "$A" ] || [ -e "$S" ] && { echo "$A or $S exists: this job wants fresh folders"; exit 1; }
mkdir -p "$A" "$S"
ln -sfn "$D/tiles" "$A/3DEP_1m_MN_RiverEast_B23"
cp "$D/huc10_0702000709.geojson" "$A/"
cp "$D/huc10_0702000709.geojson" "$S/"
cp -r "$D/data_1m_mod/dem_watershed_1m" "$A/dem_watershed_1m"
cp -r "$RD/data_shed3600/dem_watershed_1m" "$S/dem_watershed_1m"
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
same() { cmp -s "$1" "$2" && echo "SAME   $1 = $2" || echo "DIFFERS $1 against $2"; }
same_dir() { for f in "$1"/*.tif; do same "$f" "$2/$(basename "$f")"; done; echo "files: $(ls "$1" | wc -l) new, $(ls "$2" | wc -l) old"; }
committed() { local d; d=$(mktemp -d); for f in $(git ls-tree --name-only HEAD "$1/"); do git show "HEAD:$f" > "$d/$(basename "$f")"; done; echo "$d"; }
for c in $CPDS; do
    echo "######## $c cells per degree"
    MINNEOPA_DATA=$A step python3 $M/make_inputs.py $c outlet || exit 1
    if [ "$c" = 3600 ]; then
        same "$A/dem_3600_1m.tif" "$D/data_1m_mod/dem_3600_1m.tif"
        same_dir "$M/inputs_3600_basin_outlet_1m" "$(committed $M/inputs_3600_basin_outlet_1m)"
        MINNEOPA_DATA=$A step python3 $M/make_inputs.py 3600 dem || exit 1
        same_dir "$M/inputs_3600_dem_outlet_1m" "$(committed $M/inputs_3600_dem_outlet_1m)"
    else
        same "$A/dem_${c}_1m.tif" "$RD/data_1m/dem_${c}_1m.tif"
        same_dir "$M/inputs_${c}_basin_outlet_1m" "$REF/inputs_${c}_basin_outlet_1m"
        MINNEOPA_DATA=$S step python3 $M/make_inputs.py $c dem || exit 1
        same_dir "$M/inputs_${c}_dem_outlet_1m" "$REF/inputs_${c}_shed3600_1m"
    fi
done
echo "git status of $M (the committed inputs must not be listed):"
git status --porcelain $M
PATH=$GDALBIN:$PATH step python3 $M/test_make_inputs_grid.py
PATH=$GDALBIN:$PATH step python3 $M/test_make_inputs_grid.py --bites

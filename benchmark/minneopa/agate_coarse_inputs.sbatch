#!/bin/bash
#SBATCH --job-name=wtm-coarsein
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# THE DEM WATERSHED'S INPUTS ON COARSER GRIDS, for a coarse spin-up (agate_coarse_spinup.sbatch), made as
# agate_dem_true_average.sbatch made inputs_3600_dem_outlet_1m, at each grid of CPDS (cells per degree; default
# 3600 1800 1200 600, about 30, 60, 90 and 180 m):
#   1. make_inputs.py <cpd> outlet: the 1 m average on the HUC-10 box, its outlet (inputs_<cpd>_basin_outlet_1m)
#   2. dem_watershed_widen.py --cpd=<cpd> on the box of job 11197841 (W1980 E648 S450 N504 cells at 3600, the same box in
#      whole cells of every grid here), tiles, tiles_more and tiles_w2
#   3. dem_watershed_crop.py, margin MARGIN cells of that grid (default 20, as at 3600)
#   4. make_inputs.py <cpd> dem: inputs_3600_dem_outlet_1m at 3600; at a coarser grid inputs_<cpd>_ownshed_1m, the grid's own
#      DEM watershed, made only where the widened box closes it (at 60 m it does not: job 11227322)
#   5. coarser grids: the 30 m watershed's outline on the grid (coarse_watershed_from_fine.py) and make_inputs.py <cpd> dem
#      on it: inputs_<cpd>_shed3600_1m, the land of the coarse spin-up
# 3600 is the check that the generalized scripts make the known case: its widened box, cut box and inputs must be the
# bytes of $D/w2_1m_mod, $D/data_1m_mod/dem_watershed_1m and the committed inputs_3600_*_1m.
# GDAL is the module's, in the module's own environment (the wrapper of agate_dem_true_average.sbatch); python is
# wtmtest's with PROJ_NETWORK=OFF. Everything is written under OUT (default $G/coarse_spinup/data), nothing under $D.
#     sbatch --output=<dir>/coarsein-%j.out --export=ALL,ROOT=<clone> benchmark/minneopa/agate_coarse_inputs.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:?the clone holding these scripts}
OUT=${OUT:-$G/coarse_spinup/data}
CPDS=${CPDS:-3600 1800 1200 600}
MARGIN=${MARGIN:-20}
TOOL=${TOOL:-$G/WTM-dem1m-mod/build-region/watershed_of_outlet.x}   # the tool that made the 3600 watershed
D=$G/dem_watershed
M=benchmark/minneopa
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalwarp --version); tool $TOOL"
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
echo "gdaltransform (the module's, through the wrapper) of 400000.5 E 4875000.5 N: $(echo 400000.5 4875000.5 | $GDALBIN/gdaltransform -s_srs EPSG:26915 -t_srs EPSG:4326)"
A=$OUT/data_1m
mkdir -p "$A"
ln -sfn "$D/tiles" "$A/3DEP_1m_MN_RiverEast_B23"
cp -n "$D/huc10_0702000709.geojson" "$A/"
mvdir() { [ -e "$2" ] && { echo "$2 exists already"; exit 1; }; mv "$1" "$2" || exit 1; }   # a folder to its name by content
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
for c in $CPDS; do
    echo "######## $c cells per degree"
    MINNEOPA_DATA=$A step python3 $M/make_inputs.py $c outlet || exit 1
    W=$OUT/w2_$c
    step python3 $M/dem_watershed_widen.py --cpd=$c "$TOOL" "$W" $((1980 * c / 3600)) $((648 * c / 3600)) $((450 * c / 3600)) \
        $((504 * c / 3600)) "$D/tiles" "$D/tiles_more" "$D/tiles_w2" | tee "$W.log"
    if grep -q "; CLOSED$" "$W.log"; then
        step python3 $M/dem_watershed_crop.py "$TOOL" "$W" "$MARGIN" "$A/dem_watershed_1m" || exit 1
        MINNEOPA_DATA=$A step python3 $M/make_inputs.py $c dem || exit 1
        [ "$c" = 3600 ] || mvdir "$M/inputs_${c}_dem_outlet_1m" "$M/inputs_${c}_ownshed_1m"   # the coarse grid's own watershed
    else
        echo "ROUTING the widened box does not close the outlet's own watershed at $c: no inputs_${c}_dem_outlet_1m"
    fi
    if [ "$c" != 3600 ]; then   # the 30 m watershed's outline on this grid (coarse_watershed_from_fine.py), the spin-up's land
        S=$OUT/data_shed3600
        mkdir -p "$S"
        cp -n "$D/huc10_0702000709.geojson" "$S/"
        step python3 $M/coarse_watershed_from_fine.py "$W" "$D/w2_1m_mod" "$D/data_1m_mod/dem_watershed_1m/watershed_dem_3600.tif" \
            "$S/dem_watershed_1m" || exit 1
        MINNEOPA_DATA=$S step python3 $M/make_inputs.py $c dem || exit 1
        mvdir "$M/inputs_${c}_dem_outlet_1m" "$M/inputs_${c}_shed3600_1m"
    fi
    if [ "$c" = 3600 ]; then
        for f in topography.tif watershed.tif; do
            cmp "$W/$f" "$D/w2_1m_mod/$f" && echo "CHECK 3600 widened $f: the same bytes as $D/w2_1m_mod/$f"
        done
        for f in topography_dem_3600.tif watershed_dem_3600.tif; do
            cmp "$A/dem_watershed_1m/$f" "$D/data_1m_mod/dem_watershed_1m/$f" && echo "CHECK 3600 cut $f: the same bytes as the true-average job's"
        done
        echo "CHECK 3600: files of inputs_3600_basin_outlet_1m and inputs_3600_dem_outlet_1m that differ from the commit: $(git status --porcelain $M/inputs_3600_basin_outlet_1m $M/inputs_3600_dem_outlet_1m | wc -l)"
        git status --porcelain $M/inputs_3600_basin_outlet_1m $M/inputs_3600_dem_outlet_1m
    fi
done
for c in $CPDS; do
    [ "$c" = 3600 ] && continue
    for f in ownshed shed3600; do
        [ -d "$M/inputs_${c}_${f}_1m" ] && python3 $M/coarse_outline.py $M/inputs_3600_dem_outlet_1m $M/inputs_${c}_${f}_1m
    done
done

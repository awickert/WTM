#!/bin/bash
#SBATCH --job-name=wtm-dem1m
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# THE 30 m INPUTS FROM THE AVERAGE OF THE 1 m CELLS (make_inputs.py's header), from the tiles, in the tree at ROOT:
#   1. the old warp again (--overview=3), into inputs_3600 and inputs_3600_basin_outlet: every file must be the
#      committed one to the byte (git status lists none)
#   2. make_inputs.py 3600 outlet: the 1 m average on the HUC-10 box (inputs_3600_basin_outlet_1m), against the committed
#      topography, and check_true_average.py, the warp against the plain mean of the 1 m cells by center
#   3. dem_watershed_widen.py on the box of job 11197250 (W1116 E216 S144 N198, 18 tiles) and of job 11197841 (W1980
#      E648 S450 N504, 45 tiles); 4. dem_watershed_crop.py, margin 20 cells, from the wider of the two if it closes
#      (job 11223802: on the narrower box a patch of 76 cells at 94.1203 W 44.1351 N, far from its border, drained to
#      the outlet; on the wider box and on the box cut from the narrower one, on ground equal to 3.1e-05 m, it did not)
#   5. make_inputs.py 3600 dem (inputs_3600_dem_outlet_1m); 6. the least and greatest 1 m cell in each cell of the old
#      dem box (gdalwarp -r min, -r max); 7. compare_dem_inputs.py, the new dem inputs against inputs_3600_dem_outlet
# GDAL is the module's (3.12.1), run in the module's own environment, with its own PROJ data and PROJ_NETWORK off: under
# wtmtest's environment (PROJ_NETWORK=ON, its own PROJ_DATA) the same gdalwarp moves UTM 15N to EPSG:4326 by another
# operation, 0.09 m east and 0.19 m north of the module's at 400000.5 E 4875000.5 N, and -ovr 3 no longer gives the old
# inputs (job 11223389). Python is wtmtest's, with PROJ_NETWORK=OFF. Rasters go to folders ending in SUF (default _mod).
# FROM=<n> starts at step n, on what the earlier steps left in the same folders.
#     sbatch --output=<dir>/dem1m-%j.out benchmark/minneopa/agate_dem_true_average.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$G/WTM-dem1m}
SUF=${SUF:-_mod}
FROM=${FROM:-1}
D=$G/dem_watershed
M=benchmark/minneopa
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalwarp --version); folders ending $SUF"
B=$(dirname "$(command -v gdalwarp)")
export GDALBIN=$ROOT/gdal-module   # the module's tools, each in the module's environment
mkdir -p "$GDALBIN"
for t in gdalwarp gdalbuildvrt gdaltransform; do
    printf '#!/bin/bash\nexec env -u PROJ_DATA PROJ_NETWORK=OFF PROJ_LIB=%q GDAL_DATA=%q LD_LIBRARY_PATH=%q %q "$@"\n' \
        "${PROJ_LIB:-}" "${GDAL_DATA:-}" "${LD_LIBRARY_PATH:-}" "$B/$t" > "$GDALBIN/$t"
    chmod +x "$GDALBIN/$t"
done
echo "gdaltransform (module environment) of 400000.5 E 4875000.5 N: $(echo 400000.5 4875000.5 | $GDALBIN/gdaltransform -s_srs EPSG:26915 -t_srs EPSG:4326)"
cmake -S benchmark/region_partition -B build-region -DCMAKE_BUILD_TYPE=Release >build-region.log 2>&1 || { tail -30 build-region.log; exit 1; }
cmake --build build-region -j 8 --target watershed_of_outlet.x hierarchy_export.x >>build-region.log 2>&1 || { tail -40 build-region.log; exit 1; }
source scripts/msi_env.sh test >/dev/null
export PROJ_NETWORK=OFF
echo "gdaltransform (the module's, from wtmtest's environment through the wrapper): $(echo 400000.5 4875000.5 | $GDALBIN/gdaltransform -s_srs EPSG:26915 -t_srs EPSG:4326)"
for d in data_legacy data_1m; do
    mkdir -p "$D/$d$SUF"
    ln -sfn "$D/tiles" "$D/$d$SUF/3DEP_1m_MN_RiverEast_B23"
    cp -n "$D/huc10_0702000709.geojson" "$D/$d$SUF/"
done
L=$D/data_legacy$SUF
A=$D/data_1m$SUF
W1=$D/w1_1m$SUF
W2=$D/w2_1m$SUF
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }

if [ "$FROM" -le 1 ]; then
echo "STEP 1: the old warp again"
MINNEOPA_DATA=$L step python3 $M/make_inputs.py 3600 --overview=3 || exit 1
MINNEOPA_DATA=$L step python3 $M/make_inputs.py 3600 --overview=3 outlet || exit 1
echo "LEGACY files of inputs_3600 and inputs_3600_basin_outlet that differ from the commit: $(git status --porcelain $M/inputs_3600 $M/inputs_3600_basin_outlet | wc -l)"
git status --porcelain $M/inputs_3600 $M/inputs_3600_basin_outlet
for f in inputs_3600 inputs_3600_basin_outlet; do
    cmp "$M/$f/minneopa_t0_topography.tif" <(git show "HEAD:$M/$f/minneopa_t0_topography.tif") && echo "LEGACY $f/minneopa_t0_topography.tif: the same bytes as the commit"
done

fi
if [ "$FROM" -le 2 ]; then
echo "STEP 2: the 1 m average on the HUC-10 box"
MINNEOPA_DATA=$A step python3 $M/make_inputs.py 3600 outlet || exit 1
python3 - "$M/inputs_3600_basin_outlet/minneopa_t0_topography.tif" "$A/dem_3600_1m.tif" <<'PY'
import sys, numpy as np, rasterio
a, b = (rasterio.open(p).read(1).astype(np.float64) for p in sys.argv[1:])
d = b - a
print(f"WARPS 1 m average minus the committed topography on the HUC-10 box ({d.size} cells): |d| median {np.median(abs(d)):.4f} m, 99th "
      f"percentile {np.percentile(abs(d), 99):.4f} m, largest {abs(d).max():.3f} m; signed median {np.median(d):+.4f}, mean {d.mean():+.4f} m")
PY
step python3 $M/check_true_average.py "$A/dem_3600_1m.tif" "$D/tiles"

fi
if [ "$FROM" -le 3 ]; then
echo "STEP 3: the widened boxes"
step python3 $M/dem_watershed_widen.py "$ROOT/build-region/watershed_of_outlet.x" "$W1" 1116 216 144 198 "$D/tiles" "$D/tiles_more" | tee "$W1.log"
step python3 $M/dem_watershed_widen.py "$ROOT/build-region/watershed_of_outlet.x" "$W2" 1980 648 450 504 "$D/tiles" "$D/tiles_more" "$D/tiles_w2" | tee "$W2.log"
fi
WIDE=$W2
grep -q "; CLOSED$" "$W2.log" || WIDE=$W1
grep -q "; CLOSED$" "$WIDE.log" || { echo "neither widened box closes the watershed"; exit 1; }
echo "STEP 4: crop $WIDE, margin 20"
step python3 $M/dem_watershed_crop.py "$ROOT/build-region/watershed_of_outlet.x" "$WIDE" 20 "$A/dem_watershed_1m" || exit 1
echo "STEP 5: the dem inputs"
MINNEOPA_DATA=$A step python3 $M/make_inputs.py 3600 dem || exit 1
echo "STEP 6: the 1 m range inside the cells of the old dem box"
read -r BW BS BE BN BX BY < <(python3 -c "
import rasterio; s = rasterio.open('$M/inputs_3600_dem_outlet/minneopa_t0_topography.tif'); t = s.transform
print(f'{t.c:.10f} {t.f - s.height * 3600**-1:.10f} {t.c + s.width / 3600:.10f} {t.f:.10f} {s.width} {s.height}')")
for r in min max; do
    $GDALBIN/gdalwarp -q -overwrite -ovr NONE -et 0 -t_srs EPSG:4326 -te $BW $BS $BE $BN -ts $BX $BY -r $r -ot Float32 -dstnodata -9999 \
        -multi -wo NUM_THREADS=8 -co COMPRESS=DEFLATE -co TILED=YES "$W1/mosaic_1m.vrt" "$A/olddembox_$r.tif" || exit 1
done
echo "STEP 7: new against old"
step python3 $M/compare_dem_inputs.py $M/inputs_3600_dem_outlet $M/inputs_3600_dem_outlet_1m --range "$A/olddembox_min.tif" "$A/olddembox_max.tif"
python3 $M/compare_dem_inputs.py $M/inputs_3600_basin_outlet $M/inputs_3600_dem_outlet_1m | head -3 | sed 's/^/AGAINST THE HUC-10: /'
git status --porcelain $M

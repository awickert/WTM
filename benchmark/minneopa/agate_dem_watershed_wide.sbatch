#!/bin/bash
#SBATCH --job-name=wtm-demwide
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# IS THE BOX BIG ENOUGH FOR THE DEM WATERSHED? The 3600 topography of make_inputs.py covers -94.43 to -94.07 E,
# 44.02 to 44.18 N, and the outlet's watershed comes within a few cells of its edge. This warps the same 1 m tiles, the
# same way (gdalwarp, average, EPSG:4326), onto a box larger by whole cells (216 west and east, 144 south, 198 north),
# checks that the overlap is the same raster to the bit, and finds the watershed of the same outlet on it with
# watershed_of_outlet.x (built by agate_dem_watershed.sbatch). sbatch --output=<dir>/demwide-%j.out.
set -uo pipefail
GROUP=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$GROUP/WTM-demshed}
OUT=${OUT:-$GROUP/dem_watershed}
TILES=$OUT/tiles
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
W=$OUT/wide
mkdir -p "$W/tool"
gdalbuildvrt -q "$W/mosaic_1m.vrt" "$TILES"/*.tif
t0=$(date +%s.%N)
gdalwarp -q -overwrite -t_srs EPSG:4326 -te -94.49 43.98 -94.01 44.235 -ts 1728 918 -r average -ot Float32 -dstnodata -9999 \
  -multi -wo NUM_THREADS=4 -co COMPRESS=DEFLATE -co TILED=YES "$W/mosaic_1m.vrt" "$W/dem_3600_wide.tif"
echo "gdalwarp: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
t0=$(date +%s.%N)
gdalwarp -q -overwrite -t_srs EPSG:4326 -te -94.43 44.02 -94.07 44.18 -ts 1296 576 -r average -ot Float32 -dstnodata -9999 \
  -multi -wo NUM_THREADS=4 -co COMPRESS=DEFLATE -co TILED=YES "$W/mosaic_1m.vrt" "$W/dem_3600_again.tif"
echo "gdalwarp of make_inputs.py's own box, again: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
source scripts/msi_env.sh test >/dev/null
python3 - "$W" <<'EOF'
import sys, numpy as np, rasterio
W = sys.argv[1]
wide = rasterio.open(f"{W}/dem_3600_wide.tif").read(1)
again = rasterio.open(f"{W}/dem_3600_again.tif").read(1)
inputs = rasterio.open("benchmark/minneopa/inputs_3600_basin_outlet/minneopa_t0_topography.tif").read(1)
R0, C0 = 198, 216
over = wide[R0:R0 + 576, C0:C0 + 1296]
print(f"the same box warped again against the inputs' topography: {int((again != inputs).sum())} cells differ")
print(f"the wide raster's overlap against the inputs' topography: {int((over != inputs).sum())} cells differ, largest "
      f"{float(np.abs(over.astype(np.float64) - inputs).max()):.3e} m")
miss = wide == -9999
print(f"wide raster {wide.shape}: {int(miss.sum())} cells without ground", end="")
if miss.any():
    ys, xs = np.nonzero(miss)
    print(f", rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()}; within the old box: {int(miss[R0:R0+576, C0:C0+1296].sum())}")
else:
    print()
# the topography for the program: the overlap is the inputs' own; a cell without ground on the edge is left at 0 m,
# a sink like the coast beside it (the program refuses none; their count and place are printed above)
topo = wide.copy()
topo[R0:R0 + 576, C0:C0 + 1296] = inputs
topo[miss] = 0.0
p = rasterio.open(f"{W}/dem_3600_wide.tif").profile
p.update(nodata=None)
with rasterio.open(f"{W}/topography_wide.tif", "w", **p) as d:
    d.write(topo, 1)
EOF
read -r ROW COL < <(python3 -c "
import rasterio, numpy as np
m = rasterio.open('benchmark/minneopa/inputs_3600_basin_outlet/minneopa_t0_mask.tif').read(1); (r,), (c,) = np.nonzero(m == 2); print(r + 198, c + 216)")
./build-region/watershed_of_outlet.x "$W/topography_wide.tif" "$ROW" "$COL" "$W/tool"
echo "watershed_of_outlet.x on the wide box: exit $?"
python3 - "$W" "$OUT" <<'EOF'
import sys, numpy as np
W, OUT = sys.argv[1:]
wide = np.fromfile(f"{W}/tool/leaves_by.u8", dtype=np.uint8).reshape(918, 1728) == 3
small = np.fromfile(f"{OUT}/tool/leaves_by.u8", dtype=np.uint8).reshape(576, 1296) == 3
R0, C0 = 198, 216
inside = np.zeros_like(wide); inside[R0:R0 + 576, C0:C0 + 1296] = True
crop = wide[R0:R0 + 576, C0:C0 + 1296]
print(f"watershed on the wide box {int(wide.sum())} cells, {int((wide & ~inside).sum())} of them outside the old box; "
      f"inside it, against the old box's watershed {int(small.sum())}: {int((crop & ~small).sum())} cells only on the wide box, "
      f"{int((small & ~crop).sum())} only on the old box")
if (wide & ~inside).any():
    ys, xs = np.nonzero(wide & ~inside)
    print(f"  outside the old box: rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()} of the wide raster")
print(f"  within one cell of the wide raster's border: {int(wide[:2].sum() + wide[-2:].sum() + wide[:, :2].sum() + wide[:, -2:].sum())}")
# with no depression filled
dw = wide & (np.fromfile(f"{W}/tool/direct.u8", dtype=np.uint8).reshape(918, 1728) > 0)
ds = small & (np.fromfile(f"{OUT}/tool/direct.u8", dtype=np.uint8).reshape(576, 1296) > 0)
dc = dw[R0:R0 + 576, C0:C0 + 1296]
print(f"with no depression filled: on the wide box {int(dw.sum())} cells, {int((dw & ~inside).sum())} outside the old box; inside "
      f"it, against the old box's {int(ds.sum())}: {int((dc & ~ds).sum())} only on the wide box, {int((ds & ~dc).sum())} only on the old")
EOF

#!/bin/bash
#SBATCH --job-name=wtm-demshed
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# The Minneopa outlet's watershed from the 3600 topography by the model's routing (watershed_of_outlet.x), its check
# against a plain flood, and its comparison with the HUC-10 (dem_watershed.py). Builds in build-region/ of the tree
# at ROOT (default: Andy's group directory; home is at its quota). sbatch --output=<dir>/demshed-%j.out.
set -uo pipefail
GROUP=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$GROUP/WTM-demshed}
OUT=${OUT:-$GROUP/dem_watershed}
cd "$ROOT"
source scripts/msi_env.sh >/dev/null   # the build without conda's GDAL (msi_env.sh's note)
echo "node $(hostname); source $(git rev-parse --short HEAD)"
cmake -S benchmark/region_partition -B build-region -DCMAKE_BUILD_TYPE=Release >build-region.log 2>&1 || { tail -30 build-region.log; exit 1; }
cmake --build build-region -j 2 --target watershed_of_outlet.x >>build-region.log 2>&1 || { tail -40 build-region.log; exit 1; }
mkdir -p "$OUT/tool"
source scripts/msi_env.sh test >/dev/null   # rasterio, numpy
IN=benchmark/minneopa/inputs_3600_basin_outlet
read -r ROW COL < <(python3 -c "
import rasterio, numpy as np
m = rasterio.open('$IN/minneopa_t0_mask.tif').read(1); (r,), (c,) = np.nonzero(m == 2); print(r, c)")
t0=$(date +%s.%N)
./build-region/watershed_of_outlet.x $IN/minneopa_t0_topography.tif "$ROW" "$COL" "$OUT/tool"
echo "watershed_of_outlet.x: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
t0=$(date +%s.%N)
python3 benchmark/minneopa/dem_watershed.py 3600 "$OUT/tool" "$OUT"
echo "dem_watershed.py: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"

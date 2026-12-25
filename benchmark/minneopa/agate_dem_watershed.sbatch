#!/bin/bash
#SBATCH --job-name=wtm-demshed
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=demshed-%j.out
# The Minneopa outlet's watershed from the 3600 topography by the model's routing (watershed_of_outlet.x), its check
# against a plain flood, and its comparison with the HUC-10 (dem_watershed.py). Builds in build-region/ of this worktree.
set -uo pipefail
cd "$HOME/models/WTM-demshed"
source scripts/msi_env.sh test >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
python -c "import richdem; print('richdem python', richdem.__version__)" 2>&1 | tail -1
cmake -S benchmark/region_partition -B build-region -DCMAKE_BUILD_TYPE=Release >build-region.log 2>&1 || { tail -30 build-region.log; exit 1; }
cmake --build build-region -j 2 --target watershed_of_outlet.x >>build-region.log 2>&1 || { tail -40 build-region.log; exit 1; }
OUT=$HOME/models/WTM-data/minneopa/dem_watershed
mkdir -p "$OUT/tool"
IN=benchmark/minneopa/inputs_3600_basin_outlet
read -r ROW COL < <(python -c "
import rasterio, numpy as np
m = rasterio.open('$IN/minneopa_t0_mask.tif').read(1); (r,), (c,) = np.nonzero(m == 2); print(r, c)")
t0=$(date +%s.%N)
./build-region/watershed_of_outlet.x $IN/minneopa_t0_topography.tif "$ROW" "$COL" "$OUT/tool"
echo "watershed_of_outlet.x: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
t0=$(date +%s.%N)
python benchmark/minneopa/dem_watershed.py 3600 "$OUT/tool" "$OUT" "$OUT/dem_watershed_3600.png"
echo "dem_watershed.py: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"

#!/bin/bash
#SBATCH --job-name=wtm-regtile
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=region-tile-%j.out
# The continental tile (make_gebco_tile.py, run on the laptop; its two rasters copied to ~/models/WTM-data/regions/pnw/):
# its hierarchy and lake network (hierarchy_export.x, built by agate_export.sbatch), then the partition tool on it.
set -uo pipefail
cd "$HOME/models/WTM-regions"
source scripts/msi_env.sh test >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$HOME/models/WTM-data/regions/pnw
t0=$(date +%s.%N)
./build-region/hierarchy_export.x "$D/pnw_topography.tif" "$D/pnw_mask.tif" "$D" | sed "s/^/EXPORT pnw: /"
echo "EXPORT pnw: exit ${PIPESTATUS[0]}; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
python3 benchmark/region_partition/partition.py --network "$D" --mask "$D/pnw_mask.tif" --ranks 4 16 64 256 --whole \
  --per-rank --name pnw --out "$D/out"

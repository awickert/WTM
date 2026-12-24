#!/bin/bash
#SBATCH --job-name=wtm-regexp
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=region-export-%j.out
# Builds hierarchy_export.x in this worktree (build-region/, its own build directory) and writes the hierarchy and the
# lake network of each landscape into ~/models/WTM-data/regions/<name>/. One core of compute; the build uses two.
set -uo pipefail
cd "$HOME/models/WTM-regions"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
cmake -S benchmark/region_partition -B build-region -DCMAKE_BUILD_TYPE=Release >build-region.log 2>&1 || { tail -30 build-region.log; exit 1; }
cmake --build build-region -j 2 >>build-region.log 2>&1 || { tail -40 build-region.log; exit 1; }
ls -la --time-style=+%F_%T build-region/hierarchy_export.x
OUT=$HOME/models/WTM-data/regions
export OMP_NUM_THREADS=1
run() {   # name topography mask
  mkdir -p "$OUT/$1"
  local t0=$(date +%s.%N)
  ./build-region/hierarchy_export.x "$2" "$3" "$OUT/$1" | sed "s/^/EXPORT $1: /"
  echo "EXPORT $1: exit ${PIPESTATUS[0]}; wall $(echo "$(date +%s.%N) - $t0" | bc) s"
}
run minneopa benchmark/minneopa/inputs_3600/minneopa_t0_topography.tif benchmark/minneopa/inputs_3600/minneopa_t0_mask.tif
run corsica  benchmark/corsica_transient/inputs/corsica_wet_topography.tif benchmark/corsica_transient/inputs/corsica_wet_mask.tif
run esquibel "$HOME/models/WTM-data/esquibel_default/inputs/Esquibel_010000_topography.tif" "$HOME/models/WTM-data/esquibel_default/inputs/Esquibel_010000_mask.tif"

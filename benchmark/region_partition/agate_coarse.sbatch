#!/bin/bash
#SBATCH --job-name=wtm-coarse
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=coarse-%j.out
# Coarse Minneopa and Corsica (coarsen.py), their hierarchies (hierarchy_export.x, built by agate_export.sbatch), and
# their regions for 2, 4 and 16 ranks (partition.py). HERE: the folder that holds coarsen.py and partition.py.
set -uo pipefail
W=$HOME/models/WTM-regions
OUT=$HOME/models/WTM-data/regions/coarse
cd "$W"
source scripts/msi_env.sh test >/dev/null
X=$W/build-region/hierarchy_export.x
echo "node $(hostname); exporter's source $(git rev-parse --short HEAD)"
one() {   # name topography mask factor
  mkdir -p "$OUT/$1"
  python3 "$HERE/coarsen.py" --topography "$2" --mask "$3" --factor "$4" --name "$1" --out "$OUT/$1" || return
  "$X" "$OUT/$1/$1_topography.tif" "$OUT/$1/$1_mask.tif" "$OUT/$1" | sed "s/^/EXPORT $1: /"
  echo "EXPORT $1: exit ${PIPESTATUS[0]}"
  python3 "$HERE/partition.py" --network "$OUT/$1" --mask "$OUT/$1/$1_mask.tif" --ranks 2 4 16 --whole --out "$OUT/$1"
  echo "PARTITION $1: exit $?"
}
M=benchmark/minneopa/inputs_3600/minneopa_t0 C=benchmark/corsica_transient/inputs/corsica_wet
one minneopa8  ${M}_topography.tif ${M}_mask.tif 8
one minneopa16 ${M}_topography.tif ${M}_mask.tif 16
one corsica4   ${C}_topography.tif ${C}_mask.tif 4

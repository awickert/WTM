#!/bin/bash
#SBATCH --job-name=wtm-landscapes
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=landscapes-%j.out
# The model's hierarchy of every landscape here (hierarchy_export.x), its counts against EXPECT, and the owner maps for
# 2, 4 and 16 regions. HERE: a copy of this folder with partition.py in it; W: a tree with build-region/ built
# (benchmark/region_partition/agate_export.sbatch).
set -uo pipefail
cd "$W" && source scripts/msi_env.sh test >/dev/null
bad=0
for f in "$HERE"/*.asc; do
  n=$(basename "$f" .asc); case $n in *.owner_*) continue;; esac
  D=$HERE/work/$n; mkdir -p "$D"
  python3 "$HERE/landscapes.py" to_tif "$f" "$D/t.tif" "$D/m.tif"
  build-region/hierarchy_export.x "$D/t.tif" "$D/m.tif" "$D" >"$D/export.log" 2>&1 || { echo "FAIL $n: export"; bad=1; continue; }
  python3 "$HERE/landscapes.py" check "$n" "$D/nodes.tsv" || bad=1
  python3 "$HERE/partition.py" --network "$D" --mask "$D/m.tif" --ranks 2 4 16 --name "$n" --out "$D" >"$D/partition.log" 2>&1 \
    || { echo "FAIL $n: partition"; tail -3 "$D/partition.log"; bad=1; continue; }
  for K in 2 4 16; do python3 "$HERE/landscapes.py" owner_from_tif "$D/${n}_owner_$K.tif" "$HERE/$n.owner_$K.asc"; done
done
echo "LANDSCAPES exit $bad"

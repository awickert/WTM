#!/bin/bash
#SBATCH --job-name=fdepth-30s
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# fdepth_30s_study.py (Callaghan's 30" calibration, a 100 b 150 fmin 2.5) on:
#   1. Minneopa: the 1" average of the 3DEP 1 m cells on the widest DEM-watershed box ($G/dem_watershed/w2_1m/
#      dem_3600_box.tif, 3924 x 1530, read only): down to 15", 10", 5", 3", 1"; up to 60", 120", 300"
#   2. Australia: GEBCO_2026 15" (derived/gebco_2026_australia_240.tif of WTM-australia-data, copied unchanged),
#      land = inputs_240's mask: down to 15"; up to 60", 120", 300", 600"
#     sbatch --output=$G/fdepth_scale/study30-%j.out benchmark/fdepth_scale/agate_30s_study.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale
cd "$ROOT"
source scripts/msi_env.sh test >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
step python3 benchmark/fdepth_scale/fdepth_30s_study.py "$G/dem_watershed/w2_1m/dem_3600_box.tif" 30 2,3,6,10,30 2,4,10
step python3 benchmark/fdepth_scale/fdepth_30s_study.py "$O/data/australia/gebco_2026_australia_240.tif" 2 2 2,4,10,20 \
    --land "$O/data/australia/australia_t0_mask.tif"

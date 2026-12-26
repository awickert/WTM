#!/bin/bash
#SBATCH --job-name=fdepth-scale
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# SLOPE, f AND T AT EACH GRID SIZE (slope_scaling.py), on two terrains:
#   1. Minneopa Creek, the 12 USGS 3DEP 1 m tiles (UTM 15N), the 40 x 30 km box of the tiles: 1, 2, 3, 5 m streamed;
#      10 m kept; 30, 90, 270 m and 1 km from it. The VRT is built by the GDAL module (3.12.1); no reprojection.
#   2. Salta, NW Argentina (Eastern Cordillera), TanDEM-X 0.4" (about 12 m), 66-65 W, 24-25 S, cropped on the
#      laptop with gdal_translate -projwin (no resampling): 0.4", 1.2", 3.6", 10", 10.8", 30" (Fan's grid), 32.4".
#     sbatch --output=$G/fdepth_scale/scaling-%j.out benchmark/fdepth_scale/agate_slope_scaling.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalbuildvrt --version)"
gdalbuildvrt -q -overwrite "$O/data/minneopa_1m.vrt" $G/dem_watershed/tiles/*.tif
source scripts/msi_env.sh test >/dev/null
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
step python3 benchmark/fdepth_scale/slope_scaling.py utm "$O/data/minneopa_1m.vrt" 380000 4870000 420000 4900000 \
    "$O/minneopa" 1,2,3,5 10 1,3,9,27,100
step python3 benchmark/fdepth_scale/slope_scaling.py lonlat "$O/data/tdx_salta.tif" \
    -66.0000556 -25.0000556 -65.0000556 -24.0000556 "$O/salta" "" 1 1,3,9,25,27,75,81

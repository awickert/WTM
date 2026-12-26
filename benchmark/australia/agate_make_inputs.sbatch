#!/bin/bash
#SBATCH --job-name=wtm-aus-inputs
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# THE AUSTRALIA INPUTS (make_inputs.py's header) at the cells-per-degree in CPDS (default 60 120 240), and a config for
# each (make_config.sh, in <DATA>/runs/australia_<cpd>.yaml), from the data
# folder DATA, which holds raw/ as download.sh leaves it, raw/gebco_2026/unzipped/ (GEBCO_2026.nc and GEBCO_2026_TID.nc,
# unzipped from the two zips) and derived/gebco_2026_tid_australia_240.tif. On the laptop the full set at 60 cpd took
# 105 s and 1.1 GB; 240 cpd has 16 times the cells.
# Python is wtmtest's, which needs scipy and netCDF4 beside rasterio and numpy (and fiona and shapely for
# check_mask.py, with the Natural Earth countries in COUNTRIES); the job says what is missing and stops.
#     sbatch --output=<dir>/aus-inputs-%j.out benchmark/australia/agate_make_inputs.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$G/WTM-australia}
export AUSTRALIA_DATA=${DATA:-$G/WTM-australia-data}
CPDS=${CPDS:-60 120 240}
COUNTRIES=${COUNTRIES:-$AUSTRALIA_DATA/raw/natural_earth/ne_50m_admin_0_countries_lakes.shp}
A=benchmark/australia
cd "$ROOT"
source scripts/msi_env.sh test >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); data $AUSTRALIA_DATA; cells per degree $CPDS"
python3 -c "import scipy, netCDF4, rasterio, numpy" || { echo "wtmtest lacks scipy or netCDF4"; exit 1; }
cd "$AUSTRALIA_DATA/raw/gebco_2026" && mkdir -p unzipped && for z in GEBCO_2026.zip:GEBCO_2026.nc gebco_2026_tid.zip:GEBCO_2026_TID.nc; do
    [ -s "unzipped/${z#*:}" ] || unzip -o -q "${z%%:*}" "${z#*:}" -d unzipped
done
cd "$ROOT"
T=$AUSTRALIA_DATA/derived/gebco_2026_tid_australia_240.tif
[ -s "$T" ] || gdal_translate -q -projwin 112 -10 154 -44 -co COMPRESS=DEFLATE -co TILED=YES \
    NETCDF:"$AUSTRALIA_DATA/raw/gebco_2026/unzipped/GEBCO_2026_TID.nc":tid "$T"
S=$AUSTRALIA_DATA/derived/soiltype_top_30s_extracted
[ -s "$AUSTRALIA_DATA/derived/soiltype_top_30s_australia.tif" ] || {
    mkdir -p "$S" && tar -xjf "$AUSTRALIA_DATA/raw/wrf_soiltype/soiltype_top_30s.tar.bz2" -C "$S" &&
    python3 $A/soil_texture.py "$S/soiltype_top_30s"; }
for c in $CPDS; do
    /usr/bin/time -f "make_inputs.py $c: wall %e s, max RSS %M kB" python3 $A/make_inputs.py "$c" || exit 1
    if python3 -c "import fiona, shapely" 2>/dev/null && [ -s "$COUNTRIES" ]; then
        python3 $A/check_mask.py "$c" --countries "$COUNTRIES"
    else
        echo "check_mask.py $c not run: no fiona/shapely in wtmtest or no $COUNTRIES"
    fi
    $A/make_config.sh "$AUSTRALIA_DATA/derived/inputs_$c" "$AUSTRALIA_DATA/runs" "australia_$c" || exit 1
done

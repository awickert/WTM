#!/bin/bash
# THE RAW DATA FOR THE AUSTRALIA RUN, downloaded as published and never changed after.
# Each file goes under $DATA/raw/<source>/; every file fetched is listed with its size, sha256, URL and the
# UTC time of the download in $DATA/raw/DOWNLOADS.tsv. A file already there is not fetched again, so the
# script picks up where it stopped. Light on the CPU: it only moves bytes. Run it on the laptop or on Agate.
#
#   GEBCO_2026, 15 arc-seconds, ice-surface elevation (global netCDF, 4.25 GB zipped) and its type
#     identifier grid (TID): the topography and the land/ocean mask. Australia has no ice sheet, so the
#     ice-surface and sub-ice grids are the same there; the ice-surface one is GEBCO's standard grid.
#   TerraClimate v1.1 (1/30 degree, monthly, 1950-2025): precipitation (ppt) and actual evapotranspiration
#     (aet), subset to the Australia box by the THREDDS NetCDF subset service, one file per variable and year.
#   ERA5 monthly means of 2 m temperature (0.25 degree, NCAR RDA d633001), global, one file per year, and
#     the ERA5 surface geopotential (d633000 invariant): the winter temperature.
#   The WRF/Noah hybrid STATSGO/FAO top-layer soil texture, 30 arc-seconds (WPS geog soiltype_top_30s):
#     conductivity and porosity, as Callaghan et al. (2025) made them.
#   The open-water evaporation of Callaghan et al. (2025) is a file on Andy's Dropbox, copied in as it is.
#
# Usage: download.sh [data directory]    (default /media/awickert/wakpa/WTM-australia-data)
# SKIP_GEBCO=1 leaves out the 4.25 GB elevation grid (while another download of it is under way).
set -u
DATA=${1:-/media/awickert/wakpa/WTM-australia-data}
RAW=$DATA/raw
LOG=$RAW/DOWNLOADS.tsv
mkdir -p "$RAW"
[ -s "$LOG" ] || printf "file\tbytes\tsha256\turl\tdownloaded_utc\n" > "$LOG"

# fetch <directory under raw> <file name> <url>: download unless present, then record it once
fetch() {
  local dir=$RAW/$1 name=$2 url=$3
  mkdir -p "$dir"
  if [ ! -s "$dir/$name" ]; then
    curl -sfL --retry 5 -C - -o "$dir/$name.part" "$url" && mv "$dir/$name.part" "$dir/$name" || { echo "FAILED $url"; return 1; }
  fi
  if ! grep -q "^$1/$name	" "$LOG"; then
    printf "%s\t%s\t%s\t%s\t%s\n" "$1/$name" "$(stat -c %s "$dir/$name")" "$(sha256sum "$dir/$name" | cut -d' ' -f1)" \
      "$url" "$(date -u +%Y-%m-%dT%H:%MZ)" >> "$LOG"
  fi
  echo "ok $1/$name"
}

# GEBCO_2026
G=https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2026
for f in 00README_catalogue_and_licence.txt 00readme.txt GEBCO_Grid_docmentation.pdf GEBCO_Grid_terms_of_use.pdf metadata_GEBCO_2026.csv; do
  fetch gebco_2026 $f "$G/$f?download=1"
done
fetch gebco_2026 gebco_2026_tid.zip "$G/type_identifier_grid/netcdf/gebco_2026_tid.zip?download=1"
[ -n "${SKIP_GEBCO:-}" ] || fetch gebco_2026 GEBCO_2026.zip "$G/ice_surface_elevation/netcdf/GEBCO_2026.zip?download=1"

# TerraClimate v1.1, the Australia box with a degree to spare: 111-155 E, 45-9 S
TC=https://tds-proxy.nkn.uidaho.edu/thredds/ncss/grid
BOX="north=-9&west=111&east=155&south=-45"
for v in ppt aet; do
  for y in $(seq 1981 2020); do
    fetch terraclimate_v1.1 TerraClimate_${v}_${y}_australia.nc \
      "$TC/agg_terraclimate_${v}_1950_CurrentYear_GLOBE.nc?var=$v&$BOX&time_start=${y}-01-01T00:00:00Z&time_end=${y}-12-31T23:59:59Z&accept=netcdf"
  done
done

# ERA5 monthly 2 m temperature and surface geopotential (NCAR RDA)
E=https://thredds.rda.ucar.edu/thredds/fileServer/files/g
for y in $(seq 1979 2020); do
  fetch era5_monthly e5.moda.an.sfc.128_167_2t.ll025sc.${y}010100_${y}120100.nc \
    "$E/d633001/e5.moda.an.sfc/$y/e5.moda.an.sfc.128_167_2t.ll025sc.${y}010100_${y}120100.nc"
done
fetch era5_monthly e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc \
  "$E/d633000/e5.oper.invariant/197901/e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc"

# WRF/Noah hybrid STATSGO/FAO soil texture (WPS geographical data)
W=https://www2.mmm.ucar.edu/wrf/src/wps_files
fetch wrf_soiltype soiltype_top_30s.tar.bz2 "$W/soiltype_top_30s.tar.bz2"

# The open-water evaporation of Callaghan et al. (2025): Penman (1948) with Hersbach's (2011) wave roughness,
# from TerraClimate (v1.0) 1958-1970, 2.5 arc-minutes, in m/s. Made by the code of Wickert (2020),
# doi:10.5281/zenodo.4391500, which is fetched beside it.
OWE=/home/awickert/Dropbox/Papers/Completed/WTM/TerraClimate-potential-open-water-evaporation/evaporation_002p5_arcmin.nc
if [ -s "$OWE" ] && [ ! -s "$RAW/open_water_evaporation/evaporation_002p5_arcmin.nc" ]; then
  mkdir -p "$RAW/open_water_evaporation" && cp -p "$OWE" "$RAW/open_water_evaporation/"
fi
fetch open_water_evaporation TerraClimate-potential-open-water-evaporation-v0.0.0.zip \
  "https://zenodo.org/api/records/4391500/files/umn-earth-surface/TerraClimate-potential-open-water-evaporation-v0.0.0.zip/content"
f=open_water_evaporation/evaporation_002p5_arcmin.nc
if [ -s "$RAW/$f" ] && ! grep -q "^$f	" "$LOG"; then
  printf "%s\t%s\t%s\t%s\t%s\n" "$f" "$(stat -c %s "$RAW/$f")" "$(sha256sum "$RAW/$f" | cut -d' ' -f1)" "file://$OWE" "$(date -u +%Y-%m-%dT%H:%MZ)" >> "$LOG"
fi

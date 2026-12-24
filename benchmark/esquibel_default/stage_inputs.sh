#!/usr/bin/env bash
# stage_inputs.sh [<source dir>] [<inputs dir>]: copy the ten Esquibel input rasters into <inputs dir> and check
# each against inputs.md5 (beside this script). Seconds of one core: a copy and a checksum, nothing computed.
#
# PROVENANCE. The rasters are the colleague's Esquibel case as downloaded on the laptop to
# ~/Downloads/Esquibel_Data-20260801T205621Z-1-001/Esquibel_Data/ (files dated June 2023), the same ten that
# benchmark/esquibel/make_esquibel.py stages into benchmark/esquibel/domain/ (gitignored, 16 MB). On Agate they
# are in ~/models/WTM/benchmark/esquibel/domain/; inputs.md5 was written from the laptop's download and the
# Agate copy matched it file for file on 2026-12-24. The inputs are NOT committed, as benchmark/esquibel does not
# commit them. Default source: the Agate copy if it exists, else the laptop's download.
# Grid: 451 rows by 853 columns (384,703 cells) at 1/900 degree (4 arc-seconds), EPSG:4326, from 133.90 W and
# 55.84 N; land (mask 1) 166,054 cells, the other 218,649 are ocean. These are the PADDED inputs: a ring of
# masked cells at elevation 0 lies along the grid edge, and the model says so at startup (DEPRECATION WARNING,
# src/WTM.cpp warn_if_padded_inputs; benchmark/esquibel/divides has the same data cut along drainage divides).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${1:-}
if [ -z "$SRC" ]; then
  for d in "$HOME/models/WTM/benchmark/esquibel/domain" "$HOME/Downloads/Esquibel_Data-20260801T205621Z-1-001/Esquibel_Data"; do
    [ -f "$d/Esquibel_010000_topography.tif" ] && { SRC=$d; break; }
  done
fi
[ -n "$SRC" ] || { echo "stage_inputs.sh: no source of the Esquibel rasters found; pass its directory" >&2; exit 1; }
DST=${2:-$HOME/models/WTM-data/esquibel_default/inputs}
mkdir -p "$DST"
# Under a lock, and only when a checksum does not match: two jobs that started together once staged over each
# other, and one of them checked a file the other was writing (job 11079179, "evaporation.tif: FAILED"; the
# files matched once both had finished). A file is never rewritten while it matches.
exec 9> "$DST/.stage.lock"
flock 9
if ( cd "$DST" && md5sum -c --quiet "$HERE/inputs.md5" > /dev/null 2>&1 ); then
  echo "stage_inputs.sh: the 10 rasters in $DST already match inputs.md5; nothing copied"
  exit 0
fi
while read -r sum name; do
  cp -p "$SRC/$name" "$DST/$name"
done < "$HERE/inputs.md5"
( cd "$DST" && md5sum -c --quiet "$HERE/inputs.md5" ) && echo "stage_inputs.sh: 10 rasters from $SRC to $DST, every checksum as inputs.md5"

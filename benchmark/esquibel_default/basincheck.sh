#!/usr/bin/env bash
# basincheck.sh <runs dir> <inputs dir>: the checks (basincheck.py) and the timing tables (timing.py) over what is
# in <runs dir>. Needs python with rasterio: source scripts/msi_env.sh test first (agate_basin.sbatch does).
HERE=$(cd "$(dirname "$0")" && pwd)
python3 "$HERE/basincheck.py" "$1" "$2"
[ -f "$HERE/timing.py" ] && python3 "$HERE/timing.py" "$1" "$2"
exit 0

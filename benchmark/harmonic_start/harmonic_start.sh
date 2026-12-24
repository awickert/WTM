#!/bin/bash
# harmonic_start.sh <mask.tif> <topo.tif> <ksat.tif | number> <out.tif>: the harmonic starting table
# (make_harmonic_start.py), its three steps in the two Agate Python environments. Source scripts/msi_env.sh first.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W="${4%.tif}.npz"
( source "$HERE/../../scripts/msi_env.sh" test > /dev/null; python3 "$HERE/make_harmonic_start.py" prep "$1" "$2" "$3" "$W" )
( module load python/3.10.9_anaconda2023.03_libmamba; python3 "$HERE/make_harmonic_start.py" solve "$W" )
( source "$HERE/../../scripts/msi_env.sh" test > /dev/null; python3 "$HERE/make_harmonic_start.py" write "$W" "$1" "$4" )

#!/bin/bash
# harmonic_start.sh <out.tif> <prep.npz> <mask> <topo> <ksat tif|number> <slope> <winter temp> <precip> <evap> <form...>:
# a starting table (make_harmonic_start.py) in the two Agate Python environments. <prep.npz> is made once a landscape
# and reused; <form...> is what `solve` takes: laplace | poisson <pit|full> | picard <pit|full> <n>.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1; PREP=$2; shift 2
MASK=$1; INS=("$@"); FORM=("${@:8}")
W="${OUT%.tif}.npz"
if [ ! -f "$PREP" ]; then
  ( source "$HERE/../../scripts/msi_env.sh" test > /dev/null; python3 "$HERE/make_harmonic_start.py" prep "${INS[@]:0:7}" "$PREP" )
fi
cp "$PREP" "$W"
( module load python/3.10.9_anaconda2023.03_libmamba; python3 "$HERE/make_harmonic_start.py" solve "$W" "${FORM[@]}" )
( source "$HERE/../../scripts/msi_env.sh" test > /dev/null; python3 "$HERE/make_harmonic_start.py" write "$W" "$MASK" "$OUT" )

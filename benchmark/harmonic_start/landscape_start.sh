#!/bin/bash
# landscape_start.sh <minneopa | corsica> <start> <dir>: make (once) the starting table <dir>/<landscape>_start_<start>.tif
# and print its path on stdout (the solver's lines go to stderr). <start>:
#   harm      (a) Laplace, pits' bottoms fixed            pois_pit, pois_full   (b) one Poisson solve, T frozen at the surface
#   pic_pit, pic_full   (c) the Poisson solve re-made with T and evaporation from the last table, at most 20 solves
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(cd "$HERE/../.." && pwd)
L=$1; S=$2; DIR=$3
case $L in
  minneopa) I=$R/benchmark/minneopa/inputs_3600; P=$I/minneopa
            IN=("$P"_t0_mask.tif "$P"_t0_topography.tif "$P"_horizontal_ksat.tif "$P"_t0_slope.tif "$P"_t0_winter_temperature.tif "$P"_t0_precipitation.tif "$P"_t0_evaporation.tif) ;;
  corsica)  I=$R/benchmark/corsica_transient/inputs; P=$I/corsica_wet
            IN=("$P"_mask.tif "$P"_topography.tif 1e-4 "$P"_slope.tif "$P"_winter_temperature.tif "$P"_precipitation.tif "$P"_evaporation.tif) ;;
  *) echo "landscape_start.sh: unknown landscape $L" >&2; exit 1 ;;
esac
case $S in
  harm) F=(laplace) ;; pois_pit) F=(poisson pit) ;; pois_full) F=(poisson full) ;;
  pic_pit) F=(picard pit 20) ;; pic_full) F=(picard full 20) ;;
  *) echo "landscape_start.sh: unknown start $S" >&2; exit 1 ;;
esac
OUT=$DIR/${L}_start_$S.tif
mkdir -p "$DIR"
[ -f "$OUT" ] || "$HERE/harmonic_start.sh" "$OUT" "$DIR/${L}_start_prep.npz" "${IN[@]}" "${F[@]}" >&2
echo "$OUT"

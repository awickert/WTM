#!/usr/bin/env bash
# benchmark/red_lakes: one run. Usage: run.sh <work dir> <stem> <lake|shipped|shipped_line> <ranks> <dt s> <total> <report interval in steps>
set -uo pipefail
cd "$(dirname "$0")"
WORK="$1"; STEM="$2"; METHOD="$3"; RANKS="$4"; DT="$5"; TOTAL="$6"; REPORT="$7"
WTM="${WTM:-$(readlink -f ../../build/wtm.x)}"
[[ -f inputs/redlakes_t0_topography.tif ]] || python3 make_inputs.py >/dev/null
mkdir -p "$WORK"
sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$STEM|g" -e "s|@DT@|$DT|" -e "s|@REPORT@|$REPORT|" \
    -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|@TOTAL@|$TOTAL|" config.yaml > "$WORK/$STEM.yaml"
if [ "$METHOD" = shipped ] || [ "$METHOD" = shipped_line ]; then
  sed -i -e "s|^  routing: in_solve.*|  routing: continuous   # the FillSpillMerge coupling|" -e "s|et_iterated: false|et_iterated: true|" "$WORK/$STEM.yaml"
fi
# shipped_line: the shipped method with the lake method's depth ramp (evaporation.depth_ramp: line), like for like
if [ "$METHOD" = shipped_line ]; then sed -i -e '/^  extinction_depth:/a\  depth_ramp: line' "$WORK/$STEM.yaml"; fi
export OMP_NUM_THREADS=1
/usr/bin/time -f "%e" -o "$WORK/$STEM.wall" mpirun -n "$RANKS" "$WTM" "$WORK/$STEM.yaml" > "$WORK/$STEM.out" 2> "$WORK/$STEM.err"
echo "exit $? wall $(tail -1 "$WORK/$STEM.wall") s"

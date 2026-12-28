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
# shipped: the sequentially coupled model, FillSpillMerge between the groundwater solves.
# shipped_line: the same with the fully coupled model's depth ramp (evaporation.extinction.shape: line), like for like
if [ "$METHOD" = shipped ] || [ "$METHOD" = shipped_line ]; then
  LINE=(); [ "$METHOD" = shipped_line ] && LINE=(evaporation.extinction.shape=line)
  python3 ../../tests/to_model.py sequentially_coupled surface_water.routing=continuous evaporation.method=iterated \
      surface_water.remove_after_step=false \
      surface_water.infiltration_during_flow=false surface_water.collection.method=active_set \
      surface_water.coupling.tolerance=0.01 solver.method=anderson solver.time_integration=tr-bdf2 \
      dev.storage_form=volume "${LINE[@]}" < "$WORK/$STEM.yaml" > "$WORK/$STEM.sequentially_coupled" \
    && mv "$WORK/$STEM.sequentially_coupled" "$WORK/$STEM.yaml" || { echo "red_lakes: the sequentially coupled model's config was not written"; exit 1; }
fi
export OMP_NUM_THREADS=1
/usr/bin/time -f "%e" -o "$WORK/$STEM.wall" mpirun -n "$RANKS" "$WTM" "$WORK/$STEM.yaml" > "$WORK/$STEM.out" 2> "$WORK/$STEM.err"
echo "exit $? wall $(tail -1 "$WORK/$STEM.wall") s"

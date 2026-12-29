#!/usr/bin/env bash
# ONE ARM OF tests/sequential_outlet ON sopond, WITH ANY KEY RESTATED (branch sopond-sill-trace, 2026-12-29).
#
#   arm.sh <tree> <out dir> <stem> <fully_coupled|sequentially_coupled> <steps per year> <total> <report, steps> [section.key=value ...]
#
# The config is the suite's own (tests/sequential_outlet/config.yaml), turned over for the sequentially coupled model as
# the suite's run.sh does it (tests/to_model.py with tests/lib.sh's SEQUENTIALLY_COUPLED_FOR_LAKES); the keys given
# after that are restated last, so an arm differs from the suite's int_pond or sep_pond by those keys alone. The
# fully coupled arm runs with WTM_TRACE_GIVE (the last extended-FSM call's give, <stem>.give). Inputs: the suite's
# make_inputs.py, run once into <tree>/tests/sequential_outlet/inputs (INPUTS=<dir> names another set of inputs,
# REGION=<name> another region of it).
set -uo pipefail
TREE=${1:?tree}; OUT=${2:?out}; STEM=${3:?stem}; MODEL=${4:?model}; PER_YEAR=${5:?steps per year}; TOTAL=${6:?total}; REPORT=${7:?report}
shift 7
S="$TREE/tests/sequential_outlet"
INPUTS=${INPUTS:-$S/inputs}
[ -f "$INPUTS/sopond_t1_topography.tif" ] || (cd "$S" && python3 make_inputs.py > /dev/null)
. "$TREE/tests/lib.sh"
mkdir -p "$OUT"
YR=31536000
sed -e "s|@INPUTS@|$(readlink -f "$INPUTS")|g" -e "s|@WORK@|$OUT|g" -e "s|@STEM@|$STEM|g" -e "s|@REGION@|${REGION:-sopond}|" \
    -e "s|@TYPE@|equilibrium|" -e "s|@END@|t0|" -e "s|@TOTAL@|$TOTAL|" -e "s|@DT@|$((YR / PER_YEAR))|" -e "s|@REPORT@|$REPORT|" \
    "$S/config.yaml" > "$OUT/$STEM.base"
if [ "$MODEL" = sequentially_coupled ]; then
  python3 "$TREE/tests/to_model.py" sequentially_coupled "surface_water.routing=continuous" "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}" "$@" \
    < "$OUT/$STEM.base" > "$OUT/$STEM.yaml" || exit 2
else
  python3 "$TREE/tests/to_model.py" fully_coupled "$@" < "$OUT/$STEM.base" > "$OUT/$STEM.yaml" || exit 2
  export WTM_TRACE_GIVE="$OUT/$STEM.give"
fi
t0=$(date +%s)
"$TREE/build/wtm.x" "$OUT/$STEM.yaml" > "$OUT/$STEM.err" 2>&1; rc=$?
echo "ARM $STEM model=$MODEL steps/yr=$PER_YEAR total=$TOTAL keys=[$*] rc=$rc wall=$(( $(date +%s) - t0 ))s"

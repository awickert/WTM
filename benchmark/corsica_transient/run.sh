#!/bin/bash
# Corsica, transient: precipitation falls from 0.22 to 0.176 m/yr over 300 yr (leg 1, wet -> dry) and
# returns over the next 300 yr (leg 2, dry -> wet, started from leg 1's restart file). The forcing
# is re-interpolated once per report, every 10 yr; a table is saved at every report.
# Three arms side by side, 4 ranks each: fixed 1-yr steps, fixed 5-yr steps, adaptive.
# EVERY START IS FROM A RESTART FILE (src/restart.hpp; since 2026-12-19). Leg 1 starts from the
# restart file of `settle`: 100 yr at the wet forcing, adaptive, from the committed settled table.
# Before, every start was from a saved table alone, and the first ten years after it jumped by up
# to 9 m at 5-yr steps (results_before_restart.txt).
# Usage: run.sh <work dir> [path/to/wtm.x]
set -u
HERE=$(cd "$(dirname "$0")" && pwd); WORK=$(readlink -f "$1"); WTM=${2:-$(readlink -f "$HERE/../../build/wtm.x")}
mkdir -p "$WORK"
cfg() { # $1 stem, $2 total, $3 report steps, $4 inputs, $5 start, $6 end, $7 mode, $8 dt
  sed -e "s|@TOTAL@|$2|" -e "s|@REPORT@|$3|" -e "s|@INPUTS@|$4|" -e "s|@START@|$5|" -e "s|@END@|$6|" \
      -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@MODE@|$7|" -e "s|@DT@|$8|" "$HERE/config.yaml" > "$WORK/$1.yaml"
}
mkdir -p "$WORK/inputs_settle"; for f in "$HERE"/inputs/*.tif; do ln -sf "$f" "$WORK/inputs_settle/"; done
cfg settle 100yr 10 "$WORK/inputs_settle" wet wet adaptive 31536000
mpirun -n 4 "$WTM" "$WORK/settle.yaml" > "$WORK/settle.stdout" 2> "$WORK/settle.time" || { echo "RUN FAILED: settle"; exit 1; }
SETTLED=$(ls "$WORK"/settle/e_restart_*.tif)
arm() { # $1 name, $2 mode, $3 dt in s, $4 report interval in steps (10 yr)
  local n=$1 inp="$WORK/inputs_$1"
  mkdir -p "$inp"; for f in "$HERE"/inputs/*.tif; do ln -sf "$f" "$inp/"; done
  rm "$inp/corsica_wet_wtd.tif"; cp "$SETTLED" "$inp/corsica_wet_wtd.tif"
  for leg in 1:wet:dry 2:dry:wet; do
    local k=${leg%%:*} r=${leg#*:}; local a=${r%%:*} b=${r##*:} stem=${n}_leg$k
    cfg $stem 300yr $4 "$inp" $a $b $2 $3
    /usr/bin/time -f "WALL %e s" mpirun -n 4 "$WTM" "$WORK/$stem.yaml" > "$WORK/$stem.stdout" 2> "$WORK/$stem.time" || { echo "RUN FAILED: $stem"; tail -c 400 "$WORK/$stem.time"; return 1; }
    # leg 2 starts from leg 1's restart file
    [ $k = 1 ] && cp "$WORK/$stem"/e_restart_*.tif "$inp/corsica_dry_wtd.tif"
  done
}
arm fix1 fixed 31536000 10 &
arm fix5 fixed 157680000 2 &
arm adapt adaptive 31536000 10 &
wait
echo done

#!/bin/bash
# Corsica, transient: precipitation falls from 0.22 to 0.176 m/yr over 300 yr (leg 1, wet -> dry) and
# returns over the next 300 yr (leg 2, dry -> wet, started from leg 1's last table). The forcing is
# re-interpolated once per report, every 10 yr; a table is saved at every report.
# Three arms side by side, 4 ranks each: fixed 1-yr steps, fixed 5-yr steps, adaptive.
# Usage: run.sh <work dir> [path/to/wtm.x]
set -u
HERE=$(cd "$(dirname "$0")" && pwd); WORK=$(readlink -f "$1"); WTM=${2:-$(readlink -f "$HERE/../../build/wtm.x")}
mkdir -p "$WORK"
arm() { # $1 name, $2 mode, $3 dt in s, $4 report interval in steps (10 yr)
  local n=$1 inp="$WORK/inputs_$1"
  mkdir -p "$inp"; for f in "$HERE"/inputs/*.tif; do ln -sf "$f" "$inp/"; done
  for leg in 1:wet:dry 2:dry:wet; do
    local k=${leg%%:*} r=${leg#*:}; local a=${r%%:*} b=${r##*:} stem=${n}_leg$k
    sed -e "s|@TOTAL@|300yr|" -e "s|@REPORT@|$4|" -e "s|@INPUTS@|$inp|" -e "s|@START@|$a|" -e "s|@END@|$b|" \
        -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$stem|g" -e "s|@MODE@|$2|" -e "s|@DT@|$3|" "$HERE/config.yaml" > "$WORK/$stem.yaml"
    /usr/bin/time -f "WALL %e s" mpirun -n 4 "$WTM" "$WORK/$stem.yaml" > "$WORK/$stem.stdout" 2> "$WORK/$stem.time" || { echo "RUN FAILED: $stem"; tail -c 400 "$WORK/$stem.time"; return 1; }
    # leg 2 starts from leg 1's last table
    [ $k = 1 ] && cp "$(ls "$WORK/$stem"/e_*.tif | sort | tail -1)" "$inp/corsica_dry_wtd.tif"
  done
}
arm fix1 fixed 31536000 10 &
arm fix5 fixed 157680000 2 &
arm adapt adaptive 31536000 10 &
wait
echo done

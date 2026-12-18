#!/usr/bin/env bash
# run_sweep.sh : Corsica with open-water evaporation scaled by 1, 1.5, 2, 3, 4 (precipitation 0.22 and land
# evaporation 0.1 m/yr held). Per scale: (A) cold start, adaptive, 2000 yr; (B) from A's end, 300 yr at fixed
# steps of 1 yr and 5 yr. The settled tables of the two B runs are compared by sweep/report_sweep.py.
V=$(cd "$(dirname "$0")/.." && pwd); S=$V/sweep; X=/home/awickert/models/WTM/build/wtm.x; YR=31536000
SRC=$V/../_work_corsica
one() {
  x=$1; tag=x${x/./p}; IN=$S/in_$tag; mkdir -p $IN
  for f in $SRC/corsica_*.tif; do b=$(basename $f); [ $b = corsica_t0_open_water_evaporation.tif ] || ln -sf $f $IN/$b; done
  python3 - "$SRC/corsica_t0_open_water_evaporation.tif" "$IN/corsica_t0_open_water_evaporation.tif" "$x" <<'PY'
import sys, rasterio
src, dst, x = sys.argv[1], sys.argv[2], float(sys.argv[3])
with rasterio.open(src) as r:
    a = r.read(1); prof = r.profile
with rasterio.open(dst, "w", **prof) as w: w.write((a * x).astype(a.dtype), 1)
PY
  mk() {  # mk <stem> <mode> <years> [dt] [initial]
    $V/mkcfg.sh sweep/$1 $2 $3
    [ -n "$4" ] && sed -i "s|^    dt: $YR\$|    dt: $4|" $V/sweep/$1.yaml
    [ -n "$5" ] && sed -i "s|initial_water_table: saturated|initial_water_table: '$5'|" $V/sweep/$1.yaml
    sed -i "s|source: '.*'|source: '$IN'|; s|budget: false|budget: true|" $V/sweep/$1.yaml
  }
  mk ${tag}_A adaptive 2000
  t0=$(date +%s); OMP_NUM_THREADS=1 $X $S/${tag}_A.yaml > $S/${tag}_A.stdout 2>&1 || echo "${tag}_A FAILED" >> $S/STATUS
  echo "${tag}_A done $(( $(date +%s) - t0 )) s" >> $S/STATUS
  end=$(ls $S/${tag}_A/e_*.tif | sort | tail -1)
  mk ${tag}_B1 fixed 300 "" "$end"; mk ${tag}_B5 fixed 300 $((5*YR)) "$end"
  for b in B1 B5; do ( t0=$(date +%s); OMP_NUM_THREADS=1 $X $S/${tag}_$b.yaml > $S/${tag}_$b.stdout 2>&1 || echo "${tag}_$b FAILED" >> $S/STATUS; echo "${tag}_$b done $(( $(date +%s) - t0 )) s" >> $S/STATUS ) & done; wait
}
: > $S/STATUS
for x in 1 1.5 2 3 4; do one $x & done; wait; echo ALL DONE >> $S/STATUS

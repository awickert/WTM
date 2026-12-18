#!/usr/bin/env bash
# run_sweep_p.sh : Corsica with PRECIPITATION set to 0.16, 0.13, 0.115, 0.105 m/yr (land evaporation 0.1 held) and
# open-water evaporation 1.2 m/yr, the top of sweep/. Per level: (A) cold start, adaptive, 2000 yr; (B) from A's end, 300 yr at fixed
# steps of 1 yr and 5 yr. The settled tables of the two B runs are compared by sweep/report_sweep.py.
V=$(cd "$(dirname "$0")/.." && pwd); S=$V/sweep_p; X=/home/awickert/models/WTM/build/wtm.x; YR=31536000
SRC=$V/../_work_corsica
one() {
  x=$1; tag=x${x/./p}; IN=$S/in_$tag; mkdir -p $IN
  for f in $SRC/corsica_*.tif; do b=$(basename $f); case $b in corsica_t0_open_water_evaporation.tif|corsica_t0_precipitation.tif) ;; *) ln -sf $f $IN/$b;; esac; done
  python3 - "$SRC" "$IN" "$x" <<'PY'
import sys, rasterio, numpy as np
src, dst, p = sys.argv[1], sys.argv[2], float(sys.argv[3])
for name, val in (("corsica_t0_precipitation.tif", p), ("corsica_t0_open_water_evaporation.tif", 1.2)):
    with rasterio.open(f"{src}/{name}") as r:
        a = r.read(1); prof = r.profile
    with rasterio.open(f"{dst}/{name}", "w", **prof) as w: w.write(np.full_like(a, val), 1)
PY
  mk() {  # mk <stem> <mode> <years> [dt] [initial]
    $V/mkcfg.sh sweep_p/$1 $2 $3
    [ -n "$4" ] && sed -i "s|^    dt: $YR\$|    dt: $4|" $V/sweep_p/$1.yaml
    [ -n "$5" ] && sed -i "s|initial_water_table: saturated|initial_water_table: '$5'|" $V/sweep_p/$1.yaml
    sed -i "s|source: '.*'|source: '$IN'|; s|budget: false|budget: true|" $V/sweep_p/$1.yaml
  }
  mk ${tag}_A adaptive 2000
  t0=$(date +%s); OMP_NUM_THREADS=1 $X $S/${tag}_A.yaml > $S/${tag}_A.stdout 2>&1 || echo "${tag}_A FAILED" >> $S/STATUS
  echo "${tag}_A done $(( $(date +%s) - t0 )) s" >> $S/STATUS
  end=$(ls $S/${tag}_A/e_*.tif | sort | tail -1)
  mk ${tag}_B1 fixed 300 "" "$end"; mk ${tag}_B5 fixed 300 $((5*YR)) "$end"
  for b in B1 B5; do ( t0=$(date +%s); OMP_NUM_THREADS=1 $X $S/${tag}_$b.yaml > $S/${tag}_$b.stdout 2>&1 || echo "${tag}_$b FAILED" >> $S/STATUS; echo "${tag}_$b done $(( $(date +%s) - t0 )) s" >> $S/STATUS ) & done; wait
}
: > $S/STATUS
for x in 0.16 0.13 0.115 0.105; do one $x & done; wait; echo ALL DONE >> $S/STATUS

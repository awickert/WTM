#!/bin/bash
# laptop_corsica_starts.sh <runs dir> [<starts...>]: IS THE SIMPLE LAPLACE TABLE A GOOD START ON STEEP TERRAIN? Corsica on
# one rank, today's default path (no trial switch), run.equilibrium_stop.metric: max (so a still-falling cell cannot pass
# as settled), from each start: sat (saturation, with the one-day first step the default model needs there today), m20
# (20 m below ground, make_start.py), and the elliptic starts of make_harmonic_start.py (harm, pois_pit, pois_full,
# pic_pit, pic_full). Made for the laptop during the Agate outage of 2026-12-26 (Andy: gently, 2 cores for this agent):
# everything under nice 19, one run at a time, each bounded by timeout 300; the load is printed before each run.
# Each start is compared with the settled state of the `sat` run (compare_final.py) before any stepping, and each run's
# end state with the `sat` run's. Lines begin LAPTOP.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(cd "$HERE/../.." && pwd)
RUNS=$1; shift
STARTS="${*:-sat m20 harm pois_pit pois_full pic_pit pic_full}"
WTM="${WTM:-$R/build/wtm.x}"
D=$R/benchmark/corsica_default
I=$R/benchmark/corsica_transient/inputs; P=$I/corsica_wet
MASK=${P}_mask.tif
mkdir -p "$RUNS/starts"
export OMP_NUM_THREADS=1
echo "LAPTOP corsica: $(hostname), model $WTM built $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}'), tree $(git -C "$R" rev-parse --short HEAD)"
prep=$RUNS/starts/corsica_start_prep.npz
for s in $STARTS; do
  here=$RUNS/$s; rm -rf "$here"; mkdir -p "$here"
  case $s in
    sat) "$D/make_config.sh" "$here" run eq 10000yr 50yr
         sed -i "s|^    dt: 31536000 .*|    dt: 86400   # the one-day first step: the default model refuses Corsica from saturation at 1 yr (a known fault)|" "$here/run.yaml" ;;
    m20) t=$RUNS/starts/corsica_start_m20.tif; [ -f "$t" ] || nice -n 19 python3 "$D/make_start.py" "$t"
         "$D/make_config.sh" "$here" run eq 10000yr 50yr "$t" ;;
    *) case $s in harm) F=(laplace) ;; pois_pit) F=(poisson pit) ;; pois_full) F=(poisson full) ;;
                  pic_pit) F=(picard pit 20) ;; pic_full) F=(picard full 20) ;; *) echo "LAPTOP unknown start $s"; continue ;; esac
       t=$RUNS/starts/corsica_start_$s.tif
       if [ ! -f "$t" ]; then
         [ -f "$prep" ] || nice -n 19 python3 "$HERE/make_harmonic_start.py" prep "$MASK" "${P}_topography.tif" 1e-4 "${P}_slope.tif" "${P}_winter_temperature.tif" "${P}_precipitation.tif" "${P}_evaporation.tif" "$prep" | sed "s/^/LAPTOP $s /"
         cp "$prep" "${t%.tif}.npz"
         t0=$(date +%s.%N)
         nice -n 19 python3 "$HERE/make_harmonic_start.py" solve "${t%.tif}.npz" "${F[@]}" | sed "s/^/LAPTOP $s /"
         nice -n 19 python3 "$HERE/make_harmonic_start.py" write "${t%.tif}.npz" "$MASK" "$t" | sed "s/^/LAPTOP $s /"
         echo "LAPTOP $s: start made in $(echo "$(date +%s.%N) - $t0" | bc) s"
       fi
       "$D/make_config.sh" "$here" run eq 10000yr 50yr "$t" ;;
  esac
  sed -i "s|^    metric: frac .*|    metric: max   # every cell: a still-falling cell cannot pass as settled|" "$here/run.yaml"
  grep -q "^    metric: max" "$here/run.yaml" || { echo "LAPTOP $s: metric not written"; continue; }
  echo "LAPTOP $s: $(uptime)"
  t0=$(date +%s.%N)
  ( cd "$here" && nice -n 19 timeout 300 "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "LAPTOP $s: exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$here/run.out"); rejected attempts $(grep -a -c 'accepted=0' "$here/run.out"); $(grep -a '^residual evaluations' "$here/run.out" | cut -c1-34); $(grep -a -o 'equilibrium reached[^;]*' "$here/run.out" | head -1)"
  grep -a "^WARNING step\|^cells below every neighbor\|DROPPED\|ERROR" "$here/run.out" "$here/run.err" | head -4 | cut -c1-260 | sed "s/^/LAPTOP $s: /"
done
ref=$(ls "$RUNS"/sat/run_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
[ -n "$ref" ] || { echo "LAPTOP no settled reference (sat)"; exit 0; }
echo "LAPTOP reference (the settled state from saturation): $ref"
for s in $STARTS; do
  [ "$s" = sat ] && continue
  t=$RUNS/starts/corsica_start_$s.tif
  [ -f "$t" ] && nice -n 19 python3 "$R/benchmark/minneopa/compare_final.py" "$t" "$ref" "$MASK" 0.25 | sed "s/^/LAPTOP start $s against the settled state: /"
  e=$(ls "$RUNS/$s"/run_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
  [ -n "$e" ] && nice -n 19 python3 "$R/benchmark/minneopa/compare_final.py" "$e" "$ref" "$MASK" 0.25 | sed "s/^/LAPTOP end $s against the end from saturation: /"
done

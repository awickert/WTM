#!/bin/bash
# laptop_fixture_starts.sh <runs dir> [<starts...>]: the start ladder on tests/lake_in_solve_ranks' fixture (34 x 34, a field
# of pits in chains that fill and spill, an ocean ring and bay), its config with what makes it a run to a settled state:
# run.equilibrium_stop.tol 0.001 with metric max, adaptive steps from 1 yr, 50-yr reports to at most 5000 yr. Starts: sat,
# m3 (the fixture's own 3 m below ground), harm, pois_pit, pois_full, pic_pit, pic_full (make_harmonic_start.py). As
# laptop_corsica_starts.sh: nice 19, one run at a time, timeout 300; lines begin LAPTOP.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(cd "$HERE/../.." && pwd)
RUNS=$1; shift
STARTS="${*:-sat m3 harm pois_pit pois_full pic_pit pic_full}"
WTM="${WTM:-$R/build/wtm.x}"
CH=$R/tests/lake_in_solve_ranks; I=$CH/inputs; P=$I/chains_t0
[ -f "$I/chains_start_3m_below.tif" ] || ( cd "$CH" && nice -n 19 python3 make_inputs.py )
# PRECIP=<m/yr>: a DRIER copy of the fixture's inputs (its own 0.4 m/yr against 0.1 of evaporation settles saturated
# everywhere, which cannot tell a start from below from one from above), made in <runs dir>/inputs
if [ -n "${PRECIP:-}" ]; then
  mkdir -p "$RUNS/inputs"; cp "$I"/chains_* "$RUNS/inputs/"
  nice -n 19 python3 -c "import rasterio,numpy as np,sys; f=sys.argv[1]; r=rasterio.open(f); a=r.read(1); p=r.profile; r.close(); w=rasterio.open(f,'w',**p); w.write(np.full_like(a,float(sys.argv[2])),1); w.close()" "$RUNS/inputs/chains_t0_precipitation.tif" "$PRECIP"
  I=$RUNS/inputs; P=$I/chains_t0
  echo "LAPTOP fixture: precipitation set to $PRECIP m/yr in $I"
fi
MASK=${P}_mask.tif
mkdir -p "$RUNS/starts"
export OMP_NUM_THREADS=1
echo "LAPTOP fixture lake_in_solve_ranks: model $WTM built $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}'), tree $(git -C "$R" rev-parse --short HEAD)"
prep=$RUNS/starts/chains_start_prep.npz
for s in $STARTS; do
  here=$RUNS/$s; rm -rf "$here"; mkdir -p "$here"
  case $s in
    sat) start=saturated ;;
    m3) start="'$I/chains_start_3m_below.tif'" ;;
    *) case $s in harm) F=(laplace) ;; pois_pit) F=(poisson pit) ;; pois_full) F=(poisson full) ;;
                  pic_pit) F=(picard pit 20) ;; pic_full) F=(picard full 20) ;; *) echo "LAPTOP unknown start $s"; continue ;; esac
       t=$RUNS/starts/chains_start_$s.tif
       if [ ! -f "$t" ]; then
         [ -f "$prep" ] || nice -n 19 python3 "$HERE/make_harmonic_start.py" prep "$MASK" "${P}_topography.tif" "$I/chains_horizontal_ksat.tif" "${P}_slope.tif" "${P}_winter_temperature.tif" "${P}_precipitation.tif" "${P}_evaporation.tif" "$prep" | sed "s/^/LAPTOP $s /"
         cp "$prep" "${t%.tif}.npz"
         nice -n 19 python3 "$HERE/make_harmonic_start.py" solve "${t%.tif}.npz" "${F[@]}" | sed "s/^/LAPTOP $s /"
         nice -n 19 python3 "$HERE/make_harmonic_start.py" write "${t%.tif}.npz" "$MASK" "$t" | sed "s/^/LAPTOP $s /"
       fi
       start="'$t'" ;;
  esac
  sed -e "s|@INPUTS@|$I|g" -e "s|@WORK@|$here|g" -e "s|@STEM@|run|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|work|" \
      -e "s|^  initial_water_table: .*|  initial_water_table: $start|" \
      -e "s|^    tol: 0$|    tol: 0.001|" -e "s|^    metric: frac .*|    metric: max|" \
      -e "s|^  total: .*|  total: \"5000yr\"|" -e "s|^  report_interval: .*|  report_interval: \"50yr\"|" \
      -e "s|^    mode: fixed .*|    mode: adaptive\n    dt_min: \"315s\"|" "$CH/config.yaml" > "$here/run.yaml"
  for want in "    tol: 0.001" "    metric: max" "    mode: adaptive" "  report_interval: \"50yr\""; do
    grep -qxF "$want" "$here/run.yaml" || { echo "LAPTOP $s: '$want' not written"; continue 2; }
  done
  echo "LAPTOP $s: $(uptime)"
  t0=$(date +%s.%N)
  ( cd "$here" && nice -n 19 timeout 300 "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "LAPTOP $s: exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME\|^BUDGETTRACE' "$here/run.out") (BUDGETTRACE lines); rejected attempts $(grep -a -c 'accepted=0' "$here/run.out"); $(grep -a '^residual evaluations' "$here/run.out" | cut -c1-34); $(grep -a -o 'equilibrium reached[^;]*' "$here/run.out" | head -1)"
  grep -a "^WARNING step\|^cells below every neighbor\|DROPPED\|ERROR" "$here/run.out" "$here/run.err" | head -4 | cut -c1-260 | sed "s/^/LAPTOP $s: /"
done
ref=$(ls "$RUNS"/sat/run_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
[ -n "$ref" ] || { echo "LAPTOP no settled reference (sat)"; exit 0; }
echo "LAPTOP reference (the settled state from saturation): $ref"
for s in $STARTS; do
  [ "$s" = sat ] && continue
  t=$RUNS/starts/chains_start_$s.tif; [ "$s" = m3 ] && t=$I/chains_start_3m_below.tif
  [ -f "$t" ] && nice -n 19 python3 "$R/benchmark/minneopa/compare_final.py" "$t" "$ref" "$MASK" "$I/chains_porosity.tif" | sed "s/^/LAPTOP start $s against the settled state: /"
  e=$(ls "$RUNS/$s"/run_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
  [ -n "$e" ] && nice -n 19 python3 "$R/benchmark/minneopa/compare_final.py" "$e" "$ref" "$MASK" "$I/chains_porosity.tif" | sed "s/^/LAPTOP end $s against the end from saturation: /"
done

#!/usr/bin/env bash
# one.sh <stem> <in_solve|continuous: model integrated, or separate with that routing> <fixed|adaptive> <dt seconds> <error_tol> <ratio> <start: dry|sat> [report steps]
W=$(dirname $(readlink -f $0)); T=$(readlink -f $W/../../tests/lake_in_solve)
stem=$1; routing=$2; mode=$3; dt=$4; tol=$5; ratio=$6; start=saturated; [ "$7" = dry ] && start="'$T/inputs/twobasin_start_3m_below.tif'"
rep=${8:-$(python3 -c "print(max(1,int(round(4*31536000/$dt))))")}
sed -e "s|@INPUTS@|$T/inputs|g" -e "s|@WORK@|$W|g" -e "s|@STEM@|$stem|g" -e "s|@DT@|$dt|" -e "s|@REPORT@|$rep|" -e "s|@RATIO@|$ratio|" -e "s|@START@|$start|" \
    -e "s|    error_tol: 0.1.*|    error_tol: $tol|" \
    -e "s|^    tolerance_share: .*|    tolerance_share: $(python3 -c "print(f'{1e-6/$tol:g}')")   # 1e-6 m of water at every error_tol|" $T/config.yaml > $W/$stem.yaml
[ "$mode" = adaptive ] && sed -i 's|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' $W/$stem.yaml
[ "$routing" = continuous ] && {
  python3 $T/../to_model.py separate surface_water.routing=continuous surface_water.remove_after_step=false \
      surface_water.infiltration_during_flow=false surface_water.collection.method=active_set surface_water.coupling.tolerance=1e-6 \
      evaporation.et_iterated=true evaporation.depth_ramp=line evaporation.tapers.surface_transition=false \
      solver.method=anderson solver.time_integration=tr-bdf2 dev.storage_form=volume < $W/$stem.yaml > $W/$stem.separate \
    && mv $W/$stem.separate $W/$stem.yaml || exit 1; }
OMP_NUM_THREADS=1 ${WTM:-/home/awickert/models/WTM/build/wtm.x} $W/$stem.yaml > $W/$stem.err 2>&1 || echo "RUN FAILED $stem: $(grep -a ERROR $W/$stem.err | head -1 | cut -c1-160)"

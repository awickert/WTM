#!/usr/bin/env bash
# one.sh <stem> <in_solve|continuous> <fixed|adaptive> <dt seconds> <error_tol> <ratio> <start: dry|sat> [report steps]
T=/home/awickert/models/WTM/tests/lake_in_solve; W=$(dirname $(readlink -f $0))
stem=$1; routing=$2; mode=$3; dt=$4; tol=$5; ratio=$6; start=saturated; [ "$7" = dry ] && start="'$T/inputs/twobasin_start_3m_below.tif'"
rep=${8:-$(python3 -c "print(max(1,int(round(4*31536000/$dt))))")}
sed -e "s|@INPUTS@|$T/inputs|g" -e "s|@WORK@|$W|g" -e "s|@STEM@|$stem|g" -e "s|@DT@|$dt|" -e "s|@REPORT@|$rep|" -e "s|@RATIO@|$ratio|" -e "s|@START@|$start|" \
    -e "s|    error_tol: 0.1.*|    error_tol: $tol|" $T/config.yaml > $W/$stem.yaml
[ "$mode" = adaptive ] && sed -i 's|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' $W/$stem.yaml
[ "$routing" = continuous ] && sed -i -e "s|^  routing: in_solve.*|  routing: continuous|" -e "/scaled_residual: true/d" -e "s|et_iterated: false|et_iterated: true|" $W/$stem.yaml
OMP_NUM_THREADS=1 ${WTM:-/home/awickert/models/WTM/build/wtm.x} $W/$stem.yaml > $W/$stem.err 2>&1 || echo "RUN FAILED $stem: $(grep -a ERROR $W/$stem.err | head -1 | cut -c1-160)"

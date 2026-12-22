#!/usr/bin/env bash
# The slug fixture (2 m of water on 60 rim cells at the start), 0.5 yr, fixed dt, one pass.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
BASE=../scale/out/fill_fx4_bt.yaml
: > walls_slug.txt
run() { stem=$1; fx=$2; routing=$3; k=$4; n=$5; shift 5
  dt=$(python3 -c "print(31536000/$n)"); ri=$(( n / 8 ))
  sed -e "s|scale/out/fill_fx4_bt|probe/outs/$stem|g" -e "s|inputs_fill|inputs_$fx|" -e "s|^  routing: continuous|  routing: $routing|" \
      -e "s|^    iterations: 4|    iterations: $k|" -e "s|^    dt: 985500|    dt: $dt|" -e 's|^  total: "1yr"|  total: "0.5yr"|' \
      -e "s|^  report_interval: \"4\"|  report_interval: \"$ri\"|" $BASE > outs/$stem.yaml
  t0=$(date +%s.%N); env "$@" ./tree/build/wtm.x outs/$stem.yaml > outs/$stem.log 2>&1; rc=$?; t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" >> walls_slug.txt; }
F=WTM_TRIAL_HANDOFF_FSM_ONLY=1; N=WTM_NOOP=1
for fx in slug fill; do for n in 8 32 128 1024; do
  run ${fx}_imp_n$n $fx impulse 1 $n $N
  run ${fx}_head_n$n $fx continuous 1 $n $N
  run ${fx}_fonly_n$n $fx continuous 1 $n $F
done; done

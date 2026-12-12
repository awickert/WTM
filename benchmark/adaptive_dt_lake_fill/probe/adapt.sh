#!/usr/bin/env bash
# Adaptive dt against fixed dt on a FILLING lake (0.5 yr: the lake is still below its sill), with and
# without the four trial switches (FSM-only handoff, ceiling kept across passes, ocean spill kept booked,
# FSM delta in depth measure). Configs derive from ../scale/<fixture>_<arm>.yaml.
#   ref = fixed 1/1024 yr one pass; f1 = fixed 1/32 yr one pass; a1 / a4 = adaptive, one / four passes
#   impref = ref with routing: impulse (the routing that closes the budget)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
: > walls_adapt.txt
run() { stem=$1; src=$2; routing=$3; shift 3
  sed -e "s|scale/out/${src}|probe/outa/$stem|g" -e "s|^  routing: continuous|  routing: $routing|" \
      -e 's|^  total: "1yr"|  total: "0.5yr"|' ../scale/$src.yaml > outa/$stem.yaml
  t0=$(date +%s.%N); env "$@" ./tree/build/wtm.x outa/$stem.yaml > outa/$stem.log 2>&1; rc=$?; t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" | tee -a walls_adapt.txt; }
ALL="WTM_TRIAL_KEEP_STAGE=1 WTM_TRIAL_HANDOFF_FSM_ONLY=1 WTM_TRIAL_KEEP_OCEAN=1 WTM_TRIAL_F_DEPTH=1"
for fx in fill slug; do
  run ${fx}_impref ${fx}_ref impulse WTM_NOOP=1
  for arm in ref ref4 f1 a1 a4; do
    run ${fx}_${arm}_head ${fx}_${arm} continuous WTM_NOOP=1
    run ${fx}_${arm}_all  ${fx}_${arm} continuous $ALL
  done
done

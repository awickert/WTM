#!/usr/bin/env bash
# Probe of the lost-water mechanism under routing: continuous. One trial binary, switches by environment.
#   WTM_TRIAL_KEEP_STAGE=1        do not roll the lake ceiling (lake_stage) back between coupling passes
#   WTM_TRIAL_KEEP_OCEAN=1        keep each pass's FSM spill to the ocean booked across the per-pass rollback
#   WTM_TRIAL_F_DEPTH=1           FSM delta in depth of water where the cell is at or above the surface before and after
#   WTM_TRIAL_HANDOFF_FSM_ONLY=1  hand the FSM leg to the next step without the skim debit
# arm = stem routing passes steps_per_year env...
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
BASE=../scale/out/fill_fx4_bt.yaml
: > walls.txt
run() { stem=$1; routing=$2; k=$3; n=$4; shift 4
  case $n in 8) dt=3942000; ri=1;; 32) dt=985500; ri=4;; 128) dt=246375; ri=16;; esac
  sed -e "s|scale/out/fill_fx4_bt|probe/out/$stem|g" -e "s|^  routing: continuous|  routing: $routing|" \
      -e "s|^    iterations: 4|    iterations: $k|" -e "s|^    dt: 985500|    dt: $dt|" \
      -e "s|^  report_interval: \"4\"|  report_interval: \"$ri\"|" $BASE > out/$stem.yaml
  t0=$(date +%s.%N); env "$@" ./tree/build/wtm.x out/$stem.yaml > out/$stem.log 2>&1; rc=$?; t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" | tee -a walls.txt; }
K=WTM_TRIAL_KEEP_STAGE=1; F=WTM_TRIAL_HANDOFF_FSM_ONLY=1; N=WTM_NOOP=1; O=WTM_TRIAL_KEEP_OCEAN=1; D=WTM_TRIAL_F_DEPTH=1
for n in 8 32 128; do
  run imp_k1_n$n      impulse    1 $n $N
  run con_k1_base_n$n continuous 1 $n $N
  run con_k1_fonly_n$n continuous 1 $n $F
  run con_k2_base_n$n continuous 2 $n $N
  run con_k2_keep_n$n continuous 2 $n $K
  run con_k2_both_n$n continuous 2 $n $K $F
  run con_k4_base_n$n continuous 4 $n $N
  run con_k4_keep_n$n continuous 4 $n $K
  run con_k4_fonly_n$n continuous 4 $n $F
  run con_k4_both_n$n continuous 4 $n $K $F
  run con_k2_all_n$n continuous 2 $n $K $F $O
  run con_k4_all_n$n continuous 4 $n $K $F $O
  run con_k4_fo_n$n continuous 4 $n $F $O
  run con_k1_fd_n$n continuous 1 $n $F $D
  run con_k2_four_n$n continuous 2 $n $K $F $O $D
  run con_k4_four_n$n continuous 4 $n $K $F $O $D
done

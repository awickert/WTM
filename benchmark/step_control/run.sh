#!/bin/bash
# Accuracy of adaptive stepping on cold-start golden cases (6 yr). One rank. Arms: name binary gate norm tol
#   binary: main = committed code (6fe3883); cost = branch dt-cost-rule-v2 (3452b8a)
#   gate  : solver.time_step.grow_if_niter_leq (8 = the default; 100000 = never holds)
# truth = fixed step of 1/256 yr, committed code.
O=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/acc
MAIN=/home/awickert/models/WTM/build/wtm.x
COST=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/wt_cost2/build/wtm.x
W=/tmp/wtm_golden_6fe3883_231901_Ow20
cd $W
one() { case=$1; n=$2; bin=$3; gate=$4; norm=$5; tol=$6
  [ -s $O/${case}_$n.txt ] && return 0
  sed -e "s#$W/${case}_n1#$O/${case}_$n#g" -e "s/    grow_if_niter_leq: 8 /    grow_if_niter_leq: $gate /" -e "s/    norm: rms /    norm: $norm /" -e "s/    error_tol: 0.5 /    error_tol: $tol /" -e "s/    dt: false/    dt: true/" $O/base_$case.yaml > $O/${case}_$n.yaml
  [ $bin = main ] && B=$MAIN || B=$COST
  OMP_NUM_THREADS=1 mpirun -n 1 $B $O/${case}_$n.yaml > $O/${case}_$n.log 2>&1; }
truth() { case=$1; [ -s $O/${case}_truth.txt ] && return 0
  sed -e "s#$W/${case}_n1#$O/${case}_truth#g" -e "s/    mode: adaptive /    mode: fixed /" -e "s/    dt: 31536000/    dt: 123187.5/" -e 's/  report_interval: "2"/  report_interval: "512"/' $O/base_$case.yaml > $O/${case}_truth.yaml
  OMP_NUM_THREADS=1 mpirun -n 1 $MAIN $O/${case}_truth.yaml > $O/${case}_truth.log 2>&1; }
for case in "$@"; do
  truth $case &
  while read n bin gate norm tol; do one $case $n $bin $gate $norm $tol & done < $O/arms.txt
  wait
done

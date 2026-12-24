#!/usr/bin/env bash
S=$(cd "$(dirname "$0")" && pwd); R=/home/awickert/models/WTM-surface-blend-trial; export OMP_NUM_THREADS=1
for n in 4 1; do for t in off 0.01 0.02; do
  while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 12 ]; do sleep 20; done
  a=c_t${t}_n$n; bash $R/benchmark/corsica_default/make_config.sh $S/cor $a eq 10000yr 50yr
  if [ $t = off ]; then unset WTM_SURFACE_TAPER; else export WTM_SURFACE_TAPER=$t; fi
  s=$(date +%s); nice -n 19 mpirun -n $n $R/build/wtm.x $S/cor/$a.yaml > $S/cor/$a.err 2>&1; echo "$a exit $? wall $(( $(date +%s)-s )) s"
done; done

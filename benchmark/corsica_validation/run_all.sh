#!/usr/bin/env bash
# Three Corsica runs, shipped defaults, cold start, 2000 yr. Each writes its wall time to walls.txt when it ends.
V=$(cd "$(dirname "$0")" && pwd); cd $V; W=/home/awickert/models/WTM/build/wtm.x; export OMP_NUM_THREADS=1
echo "started $(date -Is) binary $($W -wtm_version 2>/dev/null | awk '/^wtm_git_commit/{c=$2} /^wtm_git_state/{s=$2} END{print c, s}')" > walls.txt
one() { # stem mode ranks
  ./mkcfg.sh $1 $2 2000
  t0=$(date +%s.%N)
  if [ $3 = 1 ]; then $W $1.yaml > $1.stdout 2>&1; else mpirun -n $3 $W $1.yaml > $1.stdout 2>&1; fi
  rc=$?; echo "$1 mode=$2 ranks=$3 exit=$rc wall_s=$(echo "$(date +%s.%N) - $t0" | bc)" >> walls.txt
}
one adaptive_n1 adaptive 1 &
one fixed_n1 fixed 1 &
one adaptive_n4 adaptive 4 &
wait
echo "finished $(date -Is)" >> walls.txt

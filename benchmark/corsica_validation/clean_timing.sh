#!/usr/bin/env bash
# CLEAN TIMING: Corsica, shipped defaults, cold start, 2000 yr, adaptive. One run at a time, nothing else of mine running.
# old = the routing before 1f2fcc7 (binary built at 4ae2f0b); new = the pushed code (7632297). Each row is appended as it finishes.
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate; NEW=/home/awickert/models/WTM/build/wtm.x; OLD=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/wt_dtcarry/build/wtm_carry.x; export OMP_NUM_THREADS=1
echo "started $(date -Is)" > clean_timing.txt
one() { # stem binary ranks
  ./mkcfg.sh $1 adaptive 2000
  l=$(cut -d' ' -f1 /proc/loadavg); t0=$(date +%s.%N)
  if [ $3 = 1 ]; then $2 $1.yaml > $1.stdout 2>&1; else mpirun -n $3 $2 $1.yaml > $1.stdout 2>&1; fi
  rc=$?; echo "$1 ranks=$3 exit=$rc wall_s=$(echo "$(date +%s.%N) - $t0" | bc) load_before=$l" >> clean_timing.txt
}
one ct_old_n1 $OLD 1
one ct_new_n1 $NEW 1
one ct_old_n4 $OLD 4
one ct_new_n4 $NEW 4
echo "finished $(date -Is)" >> clean_timing.txt

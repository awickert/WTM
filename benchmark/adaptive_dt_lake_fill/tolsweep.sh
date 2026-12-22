#!/usr/bin/env bash
# Adaptive arms at tightening error_tol, both builds, both fixtures. Stems: <fx>_<a1|a4>_<s|u>_tol<tol>
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
: > tolsweep_walls.txt
for fx in fill slug; do for arm in a1 a4; do for b in s u; do for tol in 0.5 0.1 0.02 0.004; do
  bin=./wtm_scaled.x; [ $b = u ] && bin=./wtm_unscaled.x
  stem=${fx}_${arm}_${b}_tol$tol
  sed -e "s|out/${fx}_${arm}_|out/${stem}_|g" -e "s|out/${fx}_${arm}\.txt|out/${stem}.txt|" \
      -e "s|^    error_tol: 0.5|    error_tol: $tol|" ${fx}_${arm}.yaml > out/$stem.yaml
  t0=$(date +%s.%N); $bin out/$stem.yaml > out/$stem.log 2>&1; rc=$?; t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" >> tolsweep_walls.txt
done; done; done; done
grep -c "rc=0" tolsweep_walls.txt; grep -v "rc=0" tolsweep_walls.txt

#!/usr/bin/env bash
# Runs every arm with both binaries. Output stems get a _s (scaled) or _u (unscaled) suffix.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
: > walls.txt
for fx in fill slug; do for arm in ref ref4 f1 a1 a4; do for b in s u; do
  bin=./wtm_scaled.x; [ $b = u ] && bin=./wtm_unscaled.x
  # the fine references are fixed dt (ratio exactly 1): run them once, scaled binary
  if [ $b = u ] && { [ $arm = ref ] || [ $arm = ref4 ]; }; then continue; fi
  stem=${fx}_${arm}_$b
  sed -e "s|out/${fx}_${arm}_|out/${stem}_|g" -e "s|out/${fx}_${arm}\.txt|out/${stem}.txt|" ${fx}_${arm}.yaml > out/$stem.yaml
  t0=$(date +%s.%N)
  $bin out/$stem.yaml > out/$stem.log 2>&1; rc=$?
  t1=$(date +%s.%N)
  echo "$stem rc=$rc wall_s=$(echo "$t1 - $t0" | bc)" | tee -a walls.txt
done; done; done

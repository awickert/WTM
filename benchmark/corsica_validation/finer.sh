#!/usr/bin/env bash
# 300 yr at fixed steps of 0.5 and 0.25 yr from the settled 1-yr table. Wall times appended to walls_finer.txt.
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate; W=/home/awickert/models/WTM/build/wtm.x; export OMP_NUM_THREADS=1
one() { ./mkcfg.sh $1 fixed 300; sed -i -e "s|initial_water_table: saturated|initial_water_table: '/home/awickert/models/WTM/examples/island_equilibrium/_work_validate/fixed_n1/e_000000200_2000yr.tif'|" -e "s|    dt: 31536000|    dt: $2|" -e "s|report_interval: 10|report_interval: $3|" $1.yaml
  t0=$(date +%s.%N); $W $1.yaml > $1.stdout 2>&1; echo "$1 exit=$? wall_s=$(echo "$(date +%s.%N) - $t0" | bc)" >> walls_finer.txt; }
one c_dt0p5 15768000 20 &
one c_dt0p25 7884000 40 &
wait

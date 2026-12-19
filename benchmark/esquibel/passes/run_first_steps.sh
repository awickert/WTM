#!/bin/bash
# 2026-12-19: the pass rule after the first-steps work (leveled supplied table, first step iterates,
# secant step, growing passes reject). Same arms as run_main_build.sh, written beside them as fs12/fs4.
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate/esq
B=/home/awickert/models/WTM/build/wtm.x
r() { d=$1; base=$2; n=$3; cap=$4
  sed -e "s#esq/pass/p4#esq/$d/$n#g" -e "s/    iterations: 4/    iterations: $cap/" $base > $d/$n.yaml
  /usr/bin/time -f "WALL %e s" mpirun -n 4 $B $d/$n.yaml > $d/$n.stdout 2> $d/$n.time; }
r mix6 pass/p4.yaml fs12 12 & r mix6 pass/p4.yaml fs4 4 & r mixS6 mixS/base.yaml fs12 12 & r mixS6 mixS/base.yaml fs4 4 & wait
echo done

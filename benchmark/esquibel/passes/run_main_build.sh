#!/bin/bash
# The pass rule as built in the main source: cap 12 and cap 4, both regimes, 4 ranks, four runs at once.
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate/esq
B=/home/awickert/models/WTM/build/wtm.x
r() { d=$1; base=$2; n=$3; cap=$4
  sed -e "s#esq/pass/p4#esq/$d/$n#g" -e "s/    iterations: 4/    iterations: $cap/" $base > $d/$n.yaml
  /usr/bin/time -f "WALL %e s" mpirun -n 4 $B $d/$n.yaml > $d/$n.stdout 2> $d/$n.time; }
r mix6 pass/p4.yaml main12 12 & r mix6 pass/p4.yaml main4 4 & r mixS6 mixS/base.yaml main12 12 & r mixS6 mixS/base.yaml main4 4 & wait

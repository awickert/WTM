#!/bin/sh
# Pass-count study: divides domain, 2 yr from the padded 100-yr table, fixed 18-day step, 4 ranks.
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate/esq
r() { /usr/bin/time -f "WALL %e s" mpirun -n 4 /home/awickert/models/WTM/build/wtm.x pass/p$1.yaml > pass/p$1.stdout 2> pass/p$1.time; }
r 1 & r 2 & wait
r 3 & r 4 & wait
r 8
echo done

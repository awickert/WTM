#!/bin/bash
# one arm: name cap env...   (regime directory and base config from $MIXDIR, $MIXBASE)
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate/esq
n=$1; cap=$2; shift 2
B=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/wt_pass/build/wtm.x
[ -s $MIXDIR/$n.time ] && grep -q WALL $MIXDIR/$n.time && exit 0     # done already: skip on a restart
sed -e "s#esq/pass/p4#esq/$MIXDIR/$n#g" -e "s/    iterations: 4/    iterations: $cap/" $MIXBASE > $MIXDIR/$n.yaml
env "$@" /usr/bin/time -f "WALL %e s" mpirun -n 4 $B $MIXDIR/$n.yaml > $MIXDIR/$n.stdout 2> $MIXDIR/$n.time

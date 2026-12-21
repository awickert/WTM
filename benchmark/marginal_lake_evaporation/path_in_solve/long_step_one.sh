#!/usr/bin/env bash
# One run of N steps of <dt yr> on Corsica. Usage: one.sh <name> <ship|lake> <dt yr> <steps> <saturated|settled> [petsc options...]
C=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/cors_lake
n=$1; m=$2; dty=$3; steps=$4; start=$5; shift 5
dts=$(python3 -c "print(int(round($dty*31536000)))"); tot=$(python3 -c "print(int(round($dty*31536000*$steps)))")
S=saturated; [ "$start" = settled ] && S="'$(ls $C/${m}q/e_*_100yr.tif | tail -1)'"
sed -e "s|cors_lake/${m}1'|cors_lake/diag/$n'|" -e "s|cors_lake/${m}1.txt|cors_lake/diag/$n.txt|" -e "s|    dt: 31536000|    dt: $dts|" \
    -e "s|  report_interval: 2|  report_interval: $steps|" -e "s|  total: \"100yr\"|  total: \"${tot}s\"|" -e "s|initial_water_table: saturated|initial_water_table: $S|" -e "${SEDX:-s|zzzz||}" $C/${m}1.yaml > $C/diag/$n.yaml
mkdir -p $C/diag/$n; cd /home/awickert/models/WTM/benchmark/corsica_transient; export OMP_NUM_THREADS=1
/usr/bin/time -f "%e" -o $C/diag/$n.wall timeout ${TMO:-300} mpirun -n 4 ${WTM:-../../build/wtm.x} $C/diag/$n.yaml "$@" > $C/diag/$n.out 2> $C/diag/$n.err
echo "$n: $m, $dty-yr x $steps from $start $*: exit $? wall $(tail -1 $C/diag/$n.wall) s; steps done $(grep -a -c '^BUDGETTRACE' $C/diag/$n.out); SNES its by solve: $(grep -a -o 'iterations = [0-9]*' $C/diag/$n.out | awk '{printf "%s ", $3}' | cut -c1-90) $(grep -a -h '^ERROR' $C/diag/$n.err | head -1 | cut -c1-60)"

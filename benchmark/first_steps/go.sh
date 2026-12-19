#!/bin/bash
# go.sh <stem> <mode> <dt> <report steps>   (env passed through)
HERE=/home/awickert/models/WTM/benchmark/corsica_transient; W=$(pwd)
mkdir -p in; for f in $HERE/inputs/*.tif; do ln -sf $f in/; done
sed -e "s|@TOTAL@|40yr|" -e "s|@REPORT@|$4|" -e "s|@INPUTS@|$W/in|" -e "s|@START@|wet|" -e "s|@END@|wet|" -e "s|@WORK@|$W|g" -e "s|@STEM@|$1|g" -e "s|@MODE@|$2|" -e "s|@DT@|$3|" -e "s|budget: false|budget: true|" $HERE/config.yaml > $1.yaml
mpirun -n 4 /home/awickert/models/WTM/build/wtm.x $1.yaml > $1.out 2> $1.err || echo "FAILED $1"

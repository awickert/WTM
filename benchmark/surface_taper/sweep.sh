#!/usr/bin/env bash
# fixture of tests/lake_in_solve_ranks, adaptive steps, error_tol swept, taper off / 1 cm / 2 cm, 1 and 4 ranks
S=$(cd "$(dirname "$0")" && pwd); R=/home/awickert/models/WTM-surface-blend-trial; export OMP_NUM_THREADS=1
mkdir -p $S/fix; cd $R/tests/lake_in_solve_ranks
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|'
for tol in 0.0003 0.001 0.002 0.003 0.005 0.01 0.03 0.1; do for t in off 0.01 0.02; do for n in 1 4; do
  a=e${tol}_t${t}_n$n
  sed -e "s|@INPUTS@|$PWD/inputs|g" -e "s|@WORK@|$S/fix|g" -e "s|@STEM@|$a|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|work|" \
      -e "$ADAPT" -e "s|^    error_tol: 0.1 .*|    error_tol: $tol|" \
      -e "s|^    dt: false|    dt: true|" -e "s|^    timing: false|    timing: true|" config.yaml > $S/fix/$a.yaml
  if [ $t = off ]; then unset WTM_SURFACE_TAPER; else export WTM_SURFACE_TAPER=$t; fi
  WTM_PLACEMENT_DUMP=$S/fix/$a.place nice -n 19 mpirun -n $n $R/build/wtm.x $S/fix/$a.yaml > $S/fix/$a.err 2>&1; echo "$a exit $?"
done; done; done

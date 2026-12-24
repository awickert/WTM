#!/bin/bash -l
#SBATCH --job-name=wtm-newton-trial
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=6:00:00
#SBATCH --output=newton-trial-%j.out
#
# THE NEWTON TRIAL (branch newton-trial; results.txt, section 66). Runs the default model with the environment
# variable WTM_TRIAL_SNES, which the branch reads in src/CreateSNES.cpp:
#   MODE=off      the default model as it is (the reference for the identity check)
#   MODE=shadow   every solve is solved first by the trial solver from the same start (TRIAL lines), then as shipped
#   MODE=replace  the run's own solver is the trial solver
# POPTS: PETSc options for the trial solver (prefix trial_ under shadow), passed as PETSC_OPTIONS.
# CASES, from:
#   fix_dt4 fix_dt1    tests/lake_in_solve's fixture, fixed steps of 4 and 1 yr, saturated start (fill, merge, sill)
#   fix_dryrr4         the same, 4-yr steps, from 3 m below with a runoff ratio of 0.3
#   fix_adaptdry       the same, adaptive steps, from 3 m below with a runoff ratio of 0.3
#   minn_eq            Minneopa 30 m to equilibrium from saturated, as agate_solvetime.sbatch sets it up
#   minn_short         minn_eq's first 60 days, for runs with monitors
#   minn_tr10          Minneopa 30 m, the first 10 yr as a transient at the transient default step error (0.1 m)
# Every case runs at the model's default stopping test, solver.convergence.residual_water_share: 0.001.
#     sbatch --export=ALL,MODE=shadow,CASES="fix_dt4 fix_dt1",RANKS=1 benchmark/minneopa/agate_newton_trial.sbatch
# Each run writes <runs>/<case>_<label>.{yaml,out,err} and one NEWTONTRIAL summary line to the slurm output.
set -uo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM-newton}}"
RUNS="${RUNS:-$HOME/models/WTM-data/newton/runs}"
RANKS="${RANKS:-16}"
MODE="${MODE:-shadow}"
POPTS="${POPTS:-}"
LABEL="${LABEL:-$MODE}"
CASES="${CASES:-fix_dt4}"
WTM_BIN="${WTM_BIN:-$WTM_ROOT/build/wtm.x}"   # another build directory of the same worktree, for a build made while runs go on
source "$WTM_ROOT/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "NEWTONTRIAL node $(hostname), $(nproc) cores, commit $(git -C "$WTM_ROOT" rev-parse --short HEAD), binary $WTM_BIN $(ls -l --time-style=+%F_%T "$WTM_BIN" | awk '{print $6}'), mode $MODE, label $LABEL, ranks $RANKS, popts '$POPTS'"
FIX="$WTM_ROOT/tests/lake_in_solve"
[ -f "$FIX/inputs/twobasin_start_3m_below.tif" ] || ( cd "$FIX" && python3 make_inputs.py > /dev/null )
fix_config() { # $1 stem, $2 dt (s), $3 report interval in steps, $4 runoff ratio, $5 start
  sed -e "s|@INPUTS@|$FIX/inputs|g" -e "s|@WORK@|$RUNS|g" -e "s|@STEM@|$1|g" -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" \
      -e "s|@RATIO@|$4|" -e "s|@START@|$5|" -e "s|^    residual_water_share: .*|    residual_water_share: 0.001   # the model's default|" \
      "$FIX/config.yaml" > "$RUNS/$1.yaml"
}
DRY="'$FIX/inputs/twobasin_start_3m_below.tif'"
for c in $CASES; do
  stem=${c}_$LABEL
  case $c in
    fix_dt4)     fix_config "$stem" 126144000 1 0 saturated ;;
    fix_dt1)     fix_config "$stem" 31536000 4 0 saturated ;;
    fix_dryrr4)  fix_config "$stem" 126144000 1 0.3 "$DRY" ;;
    fix_adaptdry)
      fix_config "$stem" 31536000 4 0.3 "$DRY"
      sed -i 's|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' "$RUNS/$stem.yaml" ;;
    minn_eq)
      "$WTM_ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr
      sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
             -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml" ;;
    minn_short)   # minn_eq's first 60 days (its first steps), for runs with monitors
      "$WTM_ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5184000s 5184000s
      sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
             -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml" ;;
    minn_tr10)
      "$WTM_ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 10yr 10yr
      sed -i -e "s|^  type: equilibrium|  type: transient|" -e "s|^    tol: 0.001 .*|    tol: 0|" \
             -e "s|^    error_tol: 0.01|    error_tol: 0.1   # the transient default|" "$RUNS/$stem.yaml"
      grep -q "^  type: transient" "$RUNS/$stem.yaml" || { echo "NEWTONTRIAL $c: transient edit failed"; continue; } ;;
    *) echo "NEWTONTRIAL unknown case $c"; continue ;;
  esac
  grep -q "residual_water_share: 0.001" "$RUNS/$stem.yaml" || { echo "NEWTONTRIAL $c: share not 0.001"; continue; }
  rm -f "$RUNS/${stem}"_0*.tif
  envs=()
  [ "$MODE" = off ] || envs+=(WTM_TRIAL_SNES="$MODE")
  [ -z "$POPTS" ] || envs+=(PETSC_OPTIONS="$POPTS")
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$RUNS" && env "${envs[@]}" srun --mpi=pmi2 -n "$RANKS" "$WTM_BIN" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  last=$(grep -a '^TRIAL ' "$RUNS/$stem.out" | tail -1 | grep -a -o 'tot .*')
  echo "NEWTONTRIAL case $c label $LABEL mode $MODE ranks $RANKS ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; solves $(grep -a -c '^TRIAL ' "$RUNS/$stem.out"); last: $last; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-60); $(grep -a -o 'equilibrium reached[^.]*' "$RUNS/$stem.out" | head -1)"
  [ $rc = 0 ] || tail -5 "$RUNS/$stem.err" | cut -c1-300 | sed "s/^/NEWTONTRIAL $c err: /"
done

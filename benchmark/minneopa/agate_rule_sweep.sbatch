#!/bin/bash -l
#SBATCH --job-name=wtm-rule-sweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=3:00:00
#SBATCH --output=rule-sweep-%j.out
#
# One trial stopping rule (dev.solve_stop) at one tolerance (dev.solve_stop_tol, m of water), on three runs:
#   eq   Minneopa 30 m, saturated start, adaptive steps, to equilibrium (reports every 50 yr)
#   tr   Minneopa 30 m, saturated start, 12 yr at fixed steps of 0.1 yr (reports every 2 yr)
#   red  benchmark/red_lakes, saturated start, 20 yr at fixed steps of 0.25 yr (reports every 4 yr)
#     sbatch --export=ALL,RULE=resid_rms,T=1e-5 benchmark/minneopa/agate_rule_sweep.sbatch
# RULE=off (T ignored) is the reference; TRACE=1 adds output.trace.water_step (ITERTRACE) to the eq run only.
# Each run writes <runs>/<kind>_<RULE>_<T>.* ; the summary lines begin with RULESWEEP.
# A RECORD: ran at 1dcf7ea. dev.solve_stop and dev.solve_stop_tol were trials and were taken out at 8159f15, when
# the rule resid_max became solver.convergence.residual_water_share; with RULE=off it still runs.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_rule}"
RULE="${RULE:?give the rule: off, step_max, step_rate, resid_rms, resid_max or both}"
T="${T:-0}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "RULESWEEP node $(hostname), commit $(git rev-parse --short HEAD), RULE=$RULE T=$T"
for kind in eq tr red; do
  stem=${kind}_${RULE}_$T
  case $kind in
    eq) benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
        sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
               -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose, as in the scaling runs|" "$RUNS/$stem.yaml"
        if [ "${TRACE:-0}" = 1 ]; then sed -i "s|^    water_step: false|    water_step: true|" "$RUNS/$stem.yaml"; grep -q "water_step: true" "$RUNS/$stem.yaml"; fi ;;
    tr) benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 12yr 2yr
        sed -i -e "s|^    mode: adaptive.*|    mode: fixed|" -e "s|^    dt: 31536000.*|    dt: 3153600|" "$RUNS/$stem.yaml"
        grep -q "^    mode: fixed" "$RUNS/$stem.yaml"; grep -q "^    dt: 3153600\$" "$RUNS/$stem.yaml" ;;
    red) sed -e "s|@INPUTS@|$WTM_ROOT/benchmark/red_lakes/inputs|g" -e "s|@WORK@|$RUNS|g" -e "s|@STEM@|$stem|g" -e "s|@DT@|7884000|" \
             -e "s|@REPORT@|4yr|" -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|@TOTAL@|20yr|" \
             benchmark/red_lakes/config.yaml > "$RUNS/$stem.yaml"
         if grep -q "@[A-Z_]*@" "$RUNS/$stem.yaml"; then echo "unfilled slot in $stem.yaml"; exit 1; fi ;;
  esac
  if [ "$RULE" != off ]; then
    sed -i "s|^dev:|dev:\n  solve_stop: $RULE\n  solve_stop_tol: $T|" "$RUNS/$stem.yaml"
    grep -q "solve_stop: $RULE" "$RUNS/$stem.yaml"
  fi
  t0=$(date +%s.%N)
  ( cd "$RUNS" && srun --mpi=pmi2 -n 16 "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "RULESWEEP RULE=$RULE T=$T kind=$kind exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^BUDGETTRACE\|^STEPTIME' "$RUNS/$stem.out" || true); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a '^dev.solve_stop:' "$RUNS/$stem.out" | cut -c1-70); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1)"
done

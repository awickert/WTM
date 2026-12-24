#!/bin/bash -l
#SBATCH --job-name=wtm-stepgrowth
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16gb
#SBATCH --time=6:00:00
#SBATCH --output=stepgrowth-%j.out
#
# HOW THE ADAPTIVE STEP GROWS (branch step-growth; results.txt, section 61): the Minneopa 30 m case from a
# saturated start, one run per ARM, each arm a trial switch of the one binary (src/CreateSNES.hpp,
# AppCtx::dtc_growth_error) and/or a config value. KIND:
#   eq  to equilibrium, reports every 50 yr, first step 20 days, error_tol 1.0 (as agate_solvetime.sbatch)
#   tr  10 yr, run.type: transient, a report every year, first step 20 days, error_tol $TOL
#   hz  the hazard of results.txt 29/30 under adaptive steps: 2 yr, one report, FIRST STEP $DT (default 1 yr),
#       error_tol $TOL; with DUMP=1 every term of the estimate is written cell by cell (WTM_ESTDUMP) and what
#       is kept of it is the steep cell of section 29 (row 86, col 1249) at every solve, and per solve the cells
#       of largest deviation with their part (second=1: the coupling part, which cannot reject a step)
# ARMS (each one run, in order):
#   base       the model as it is
#   err<g>     WTM_GROWTH=error, solver.time_step.grow: <g> (the error estimate alone, capped at <g> a step)
#   trial<n>   WTM_TRIAL_STEPS=<n> (the cost rule's trial, n steps)
#   probe      WTM_FIRST_STEP=estimate (the first step a probe; the next from the estimate alone)
#   probe_err<g>  both
#   probe_trial<n>  probe and trial<n>
#   estv       WTM_EST_LINE=volume (the estimate's line drawn in stored water)
#     sbatch --export=ALL,KIND=eq,ARMS="base err5 err10 trial1 probe" benchmark/minneopa/step_growth/agate_arms.sbatch
#     sbatch --ntasks=16 --mem=40gb --export=ALL,RANKS=16,KIND=eq,ARMS=... benchmark/minneopa/step_growth/agate_arms.sbatch
# Each run writes <runs>/<kind>_<arm>_n<ranks>[_tol<tol>].* ; the summary lines begin with STEPGROWTH, with the
# node's load just before the run (a shared node: other users' jobs are in every wall time).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM-stepgrowth}}"
BIN="${BIN:-$WTM_ROOT/build/wtm.x}"
FINAL="${FINAL:-$HOME/models/WTM-final}"     # make_config.sh and the inputs, read only
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_stepgrowth}"
KIND="${KIND:?eq, tr or hz}"
ARMS="${ARMS:?give the arms, e.g. ARMS=\"base err5\"}"
RANKS="${RANKS:-1}"
TOL="${TOL:-}"
DT="${DT:-}"
DUMP="${DUMP:-0}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "STEPGROWTH node $(hostname), $(nproc) cores, source $(git rev-parse --short HEAD), binary $BIN $(ls -l --time-style=+%F_%T "$BIN" | awk '{print $6}'), kind $KIND, ranks $RANKS"
for arm in $ARMS; do
  case $KIND in
    eq) total=5000yr; report=50yr; tol=${TOL:-1.0};  dt=${DT:-1728000} ;;
    tr) total=10yr;   report=1yr;  tol=${TOL:-0.1};  dt=${DT:-1728000} ;;
    hz) total=2yr;    report=2yr;  tol=${TOL:-1.0};  dt=${DT:-31536000} ;;
    *) echo "unknown KIND $KIND"; exit 1 ;;
  esac
  stem=${KIND}_${arm}_n${RANKS}
  [ -z "$TOL" ] || stem=${stem}_tol$TOL
  [ -z "$DT" ] || stem=${stem}_dt$DT
  "$FINAL/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" $total $report
  y="$RUNS/$stem.yaml"
  sed -i -e "s|^    dt: 31536000.*|    dt: $dt   # the first step|" \
         -e "s|^    error_tol: 0.01|    error_tol: $tol|" "$y"
  grep -q "^    error_tol: $tol\$" "$y"; grep -q "^    dt: $dt " "$y"
  if [ "$KIND" = tr ]; then
    sed -i -e "s|^  type: equilibrium|  type: transient|" -e "s|^    tol: 0.001 .*|    tol: 0   # no equilibrium stop: the run plays out|" "$y"
    grep -q "^  type: transient" "$y"; grep -q "^    tol: 0 " "$y"
  fi
  envs=()
  case $arm in
    base) ;;
    err*) g=${arm#err}; envs+=(WTM_GROWTH=error); sed -i "s|^    grow: 1.5|    grow: $g|" "$y"; grep -q "^    grow: $g\$" "$y" ;;
    trial*) envs+=(WTM_TRIAL_STEPS=${arm#trial}) ;;
    probe) envs+=(WTM_FIRST_STEP=estimate) ;;
    probe_trial*) envs+=(WTM_FIRST_STEP=estimate WTM_TRIAL_STEPS=${arm#probe_trial}) ;;
    estv) envs+=(WTM_EST_LINE=volume) ;;   # the estimate's line in stored water (needs a build of b779add4 or later)
    probe_err*) g=${arm#probe_err}; envs+=(WTM_FIRST_STEP=estimate WTM_GROWTH=error); sed -i "s|^    grow: 1.5|    grow: $g|" "$y"; grep -q "^    grow: $g\$" "$y" ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  [ "$DUMP" != 1 ] || envs+=(WTM_ESTDUMP="$RUNS/$stem.est")
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$RUNS" && env ${envs[@]+"${envs[@]}"} srun --mpi=pmi2 -n "$RANKS" "$BIN" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "STEPGROWTH $stem ($load before) env [${envs[*]+${envs[*]}}] exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); rejected $(grep -a -c 'accepted=0 .*loose=0' "$RUNS/$stem.out"); passes $(grep -a '^STEPTIME' "$RUNS/$stem.out" | sed 's/.*passes=\([0-9]*\).*/\1/' | paste -sd+ | bc); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); warned steps $(grep -a -c '^WARNING step' "$RUNS/$stem.out"); $(grep -a -o 'equilibrium reached.*stopping at cycle [0-9]*' "$RUNS/$stem.out" | head -1)"
  grep -a "^WARNING step" "$RUNS/$stem.out" | head -5 | cut -c1-200 | sed "s/^/STEPGROWTH $stem: /" || true
  if [ "$DUMP" = 1 ]; then
    # columns: E call deltat loose i j starting_wtd yg x topo h_pred poro fsm_delta stage dev second walk_target
    cat "$RUNS/$stem.est".r* > "$RUNS/$stem.est.all"
    awk '$5==1249 && $6==86' "$RUNS/$stem.est.all" > "$RUNS/$stem.cell"
    "$WTM_ROOT/benchmark/minneopa/step_growth/est_parts.sh" "$RUNS/$stem.est.all" > "$RUNS/$stem.top"
    rm -f "$RUNS/$stem.est".r* "$RUNS/$stem.est.all"
    sed "s/^/STEPGROWTH $stem cell: /" "$RUNS/$stem.cell" | cut -c1-400
  fi
done
echo "STEPGROWTH done; load $(cut -d' ' -f1 /proc/loadavg)"

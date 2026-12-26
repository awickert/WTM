#!/bin/bash -l
#SBATCH --job-name=wtm-step4
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=24gb
#SBATCH --time=4:00:00
#SBATCH --output=step4-%j.out
#
# THE STEP OF THE MINNEOPA RUN THAT THE STOPPED SOLVES DO NOT ACCOUNT FOR (results.txt, 57 and 75), ON ONE RANK, with
# the extended FSM's ledgers printed (WTM_TRACE_EFSM_LEDGER; WTM_TRACE_WALK_LEDGER in builds before 2026-12-26, so both are set) beside the solves' (WTM_LEDGER_TRACE). The config is that of
# agate_ledger.sbatch's arm base. ARMS: names of the form <label>:<total>, for example "short:0.4yr full:5000yr".
#     sbatch --export=ALL,ROOT=<worktree>,RUNS=<directory>,BUILD=1,ARMS="short:0.4yr" benchmark/minneopa/agate_step4.sbatch
# SHARE: surface_water.coupling.tolerance_share; 10 of the 0.001 m the run asks for is the 0.01 m of section 57's runs.
# UNIT: a doctest name filter; with it the unit cases of that name run first, on one rank.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree to build and run}"; RUNS="${RUNS:?where the runs go}"; ARMS="${ARMS-short:0.4yr}"; BUILD="${BUILD:-0}"; SHARE="${SHARE:-10}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
if [ "$BUILD" = 1 ]; then
  for lib in fmt richdem yaml-cpp; do
    if [ -d "$ROOT/common/$lib" ] && [ -z "$(ls -A "$ROOT/common/$lib")" ]; then rmdir "$ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$ROOT/common/$lib"; fi
  done
  "$ROOT/scripts/build_msi.sh" -j 4 > "$ROOT/build_msi.log" 2>&1; brc=$?
  echo "STEP4 build $ROOT at $(git -C "$ROOT" rev-parse --short HEAD): exit $brc"
  [ $brc = 0 ] || { grep -a -n "error" "$ROOT/build_msi.log" | head -20 | cut -c1-300; exit 1; }
fi
if [ -n "${UNIT:-}" ]; then srun --mpi=pmi2 -n 1 "$ROOT/build/test_dmda.x" -tc="$UNIT" 2>&1 | tail -60; fi
echo "STEP4 job ${SLURM_JOB_ID:-} node $(hostname); build $(git -C "$ROOT" rev-parse --short HEAD)"
for a in $ARMS; do
  label=${a%%:*}; total=${a##*:}; here="$RUNS/$label"; mkdir -p "$here"
  report=50yr; [ "$total" = 5000yr ] || report=$total
  "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" chain "$total" "$report"
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000|" -e "s|^    error_tol: 0.01|    error_tol: 1.0|" -e "s|^    tolerance_share: 0.1 |    tolerance_share: $SHARE |" "$here/chain.yaml"
  t0=$(date +%s)
  ( cd "$here" && WTM_LEDGER_TRACE=1 WTM_TRACE_EFSM_LEDGER=1 WTM_TRACE_WALK_LEDGER=1 srun --mpi=pmi2 -n 1 "$ROOT/build/wtm.x" chain.yaml > chain.out 2> chain.err ); rc=$?
  echo "STEP4 $label exit $rc wall $(( $(date +%s) - t0 )) s; BUDGETTRACE $(grep -a -c '^BUDGETTRACE' "$here/chain.out"); EFSMLEDGER $(grep -a -c -E '^(EFSMLEDGER|WALKLEDGER) ' "$here/chain.out"); EFSMHELD $(grep -a -c -E '^(EFSMHELD|WALKHELD) ' "$here/chain.out")"
  grep -a -E "^[0-9]+ " "$here/chain.txt" | awk -v a="$label" '{print "STEP4 " a " report " $1 " budget_residual " $16 " exact_budget_residual " $17 " solves " $22}'
  [ $rc = 0 ] || tail -5 "$here/chain.err"
done

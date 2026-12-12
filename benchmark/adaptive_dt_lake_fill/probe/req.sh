#!/usr/bin/env bash
# The 22 required suites, run with the trial binary and all four trial switches. Cost estimate for the fix.
P=/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/i139/probe
cd /home/awickert/models/WTM/tests
export WTM_TRIAL_HANDOFF_FSM_ONLY=1 WTM_TRIAL_KEEP_STAGE=1 WTM_TRIAL_KEEP_OCEAN=1 WTM_TRIAL_F_DEPTH=1
: > $P/req/result.txt; t0=$(date +%s)
for s in adaptive_restart boundary_consistency budget_closure coupling_iteration dt_invariance dt_sensitivity estimator_order et_eff golden log_schema mpi_consistency recharge_consistency route_equality row_geometry runoff_collector serial_recharge snapshot_restart solver_consistency storage_equivalence tolerance_independence xrank_adaptive xrank_growth; do
  if ./$s/run.sh $P/tree/build/wtm.x > $P/req/$s.log 2>&1; then echo "$s ok" >> $P/req/result.txt; else echo "$s FAIL" >> $P/req/result.txt; fi
done
echo "wall_s $(( $(date +%s) - t0 ))" >> $P/req/result.txt

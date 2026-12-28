#!/usr/bin/env bash
# ASSUMES: log-contract, adaptive-dt   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# PIN THE RUN-LOG HEADER, and prove the trace parser cannot be fooled by a substring.
#
# WHY. The run log's column names are emitted once, in src/WTM.cpp. Four budget suites read that log,
# and until tests/wtm_log.py they read it POSITIONALLY -- r[8], r[16]. Nothing asserted the mapping,
# so inserting a column would silently reindex every budget assertion in the suite, and several would
# still report PASS: a residual column read as a recharge column is still a number. The failure would
# not announce itself. This arm makes a column change fail LOUDLY, in ONE place, and say so.
#
# The pin is deliberately the FULL ORDERED LIST, not a subset. A subset pin would let a column be
# inserted in the middle without complaint, which is the exact case that breaks positional readers.
# When you DO add a column: append it at the END (positional readers survive), then update the list
# here in the same commit. The diff is then the record that the change was intended.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
PY="${PY:-python3}"
GHOST=$(readlink -f ../ghost_cell/inputs)
[[ -f "$GHOST/ghost_cell_test_t0_topography.tif" ]] || ( cd ../ghost_cell && python3 make_inputs.py >/dev/null )
make_work logschema
export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE NOW (#83): tests/log_schema/config.yaml, read and edited directly rather than
# translated from legacy key/value lines. Every setting the run resolves to is stated there, and
# tests/config_identity.py enforces it for every suite (#79 Phase 5).
#
# Two of those settings are LOAD-BEARING for what this suite asserts, and were previously implicit:
# solver.time_step.mode: adaptive (no adaptive controller, no DTTRACE lines, and the substring-proof
# check below has nothing to parse) and output.trace: [dt] (the trace itself).
sed -e "s|@INPUTS@|$GHOST|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|pin|g" config.yaml > "$WORK/pin.yaml"
"$WTM" "$WORK/pin.yaml" > "$WORK/pin.log" 2>&1 \
  || { echo "FAIL: the pin run did not complete"; tail -5 "$WORK/pin.log"; exit 2; }

TESTS="$(readlink -f ..)" "$PY" - "$WORK/pin.txt" "$WORK/pin.log" <<'PYEOF'
import os, sys
sys.path.insert(0, os.environ["TESTS"])
import wtm_log as L

EXPECTED = [
    "Cycles_done", "Total_wtd_change", "Change_in_GW_only", "Change_in_SW_only",
    "absolute_value_total_wtd_change", "abs_change_in_GW", "abs_change_in_SW",
    "change_in_infiltration", "total_recharge_added", "total_loss_to_ocean",
    "sum_of_water_tables", "total_surface_removed", "total_ocean_outflow",
    "stored_volume", "ocean_loss_closing", "budget_residual", "exact_budget_residual",
    "total_evap_removed", "recharge_direct", "runoff_to_surface",
    "elapsed_time_s", "solves_done", "rejects_done",
    # Appended for #65: the per-cycle change in WATER VOLUME (|S*dwtd|), the units the equilibrium
    # stop, the adaptive step target and the budget all use. Column 5 stays the HEAD change.
    "abs_change_volume_max", "abs_change_volume_rms",
    # Appended for #105: the off-map ghost flux under boundaries.land: neumann_toposlope, signed
    # + for INFLOW. It is a mass SOURCE the model books, and until this column existed it was
    # visible only inside exact_budget_residual -- a sum it shares with five other terms, where
    # two errors can cancel and read as a closed budget.
    "boundary_inflow_gw",
    # Appended for #136: the DEBIT side of the infiltration-excess channel -- the volume taken OUT
    # of the recharge grid for it. runoff_to_surface is the DEPOSIT side, and the
    # debit-once-per-parcel invariant says the two are equal (tests/runoff_split asserts it).
    #
    # THIS PIN WAS STALE FOR THE WHOLE OF 565bd42's LIFE. The column shipped 2026-10-03 and this
    # list was last touched 2026-09-11, so HEADER PINNED had been failing since -- unnoticed,
    # because this suite declares no ASSUMES tags and was not in the required set. A pin that goes
    # red and is not run is a pin that is not pinning. Both are fixed in the next commit.
    "infiltration_excess_debited",
    # Appended 2026-10-03 (a203760): the coupling passes actually taken, summed over accepted steps.
    # The counter existed and nothing read it; tests/coupling_iteration's GUARD now asserts two exact
    # identities on it, which is why it had to become observable.
    "coupling_passes_total",
    # Appended 2026-12-24: the water the table of record does not show (what its leveling sent over a sill
    # and the next step's solve sheds), which stored_volume includes so the budget closes at every report.
    "water_in_transit",
    # Appended 2026-12-25: the water surface_water.remove_after_step took out of the model, a loss of the
    # books. It was booked in total_surface_removed, which the books treat as an internal transfer, and
    # budget_residual grew by 4.9e-01 of the recharge under the key (benchmark/minneopa/results.txt, 64).
    "total_removed_after_step",
    # Appended 2026-12-25: the surface water that left over a catchment boundary. total_loss_to_ocean is what went
    # to the sea; both are terms of budget_residual.
    "total_loss_over_boundary",
    # Appended 2026-12-26: the UNMET ET, the potential evaporation the extinction depth turned off below ground
    # (model: fully_coupled; 0 in the sequentially coupled model). Not water: in no balance, read by no residual.
    "total_et_not_applied_in_local_water_deficit",
]
fail = 0
def check(name, ok, detail):
    global fail
    print(f"  {'OK  ' if ok else 'FAIL'} {name}  {detail}")
    if not ok: fail = 1

got = L.header_names(sys.argv[1])
check("HEADER PINNED", got == EXPECTED,
      f"{len(got)} columns" if got == EXPECTED else
      f"header changed.\n       expected: {' '.join(EXPECTED)}\n       got:      {' '.join(got)}")

# The reader must reach columns BY NAME and refuse a name that is not there.
log = L.read_log(sys.argv[1])
check("BY NAME", isinstance(log.last("exact_budget_residual"), float),
      f"exact_budget_residual = {log.last('exact_budget_residual'):.3e}")
try:
    log.col("no_such_column"); check("REFUSES UNKNOWN", False, "read a column that does not exist")
except KeyError:
    check("REFUSES UNKNOWN", True, "an absent column raises instead of returning a neighbour")

# POSITIVE CONTROL for the substring trap: est= must not be read out of nest=.
rows = L.read_trace(sys.argv[2], "DTTRACE")
if not rows:
    check("TRACE SUBSTRING-PROOF", False, "no DTTRACE lines to check (did the trace flag stop working?)")
else:
    r = rows[0]
    has_both = "est" in r and "nest" in r
    check("TRACE SUBSTRING-PROOF", has_both and r["est"] != r["nest"],
          f"est={r.get('est')} parsed independently of nest={r.get('nest')}")
sys.exit(fail)
PYEOF
rc=$?
[ "$rc" -eq 0 ] && echo "LOG SCHEMA: ALL PASSED" || echo "LOG SCHEMA: FAILED"
exit $rc

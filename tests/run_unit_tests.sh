#!/usr/bin/env bash
# Run the unit tests (test_dmda.x) across a sweep of MPI rank counts. Three groups:
# the DMDA gather/scatter primitives -- whose row-major layout must hold independent
# of how PETSc decomposes the grid, so running at n>1 is the whole point; the
# pure-math functions (storedVolume / specificYield / effective storativity, and the
# geotransform cell geometry); and the FillSpillMerge water ledger (what FSM does to
# wtd / runoff / total_loss_to_ocean, and the conservation identity between them).
# The latter two run redundantly per rank -- FSM is serial by construction. Exit code
# (not just stdout) is checked on every rank count, so a failure on any rank is caught.
#
# Usage:  tests/run_unit_tests.sh [path/to/test_dmda.x] [ranks...]
# Default binary: ../build/test_dmda.x   Default ranks: 1 2 3 4 8
set -euo pipefail
cd "$(dirname "$0")"

BIN=${1:-../build/test_dmda.x}
shift || true
RANKS=("$@")
if [[ ${#RANKS[@]} -eq 0 ]]; then RANKS=(1 2 3 4 6 8); fi

if [[ ! -x "$BIN" ]]; then
    echo "ERROR: test binary not found at $BIN (build test_dmda.x first)" >&2
    exit 1
fi

# A LOG DIRECTORY OF ITS OWN (2026-12-26). The logs were /tmp/unit_n<N>.log, so two jobs on one node wrote each other's
# logs, and a failure could be reported from the other job's output. Kept after the run, for reading.
LOGDIR=$(mktemp -d "${TMPDIR:-/tmp}/wtm_unit.XXXXXX")

echo "=== unit tests (DMDA gather/scatter + storage + geometry math) ==="
echo "binary: $BIN"
echo "logs:   $LOGDIR"
fail=0
for n in "${RANKS[@]}"; do
    printf "  n=%-2s ... " "$n"
    # A HANG IS A FAILURE (2026-12-27): FillDepressions looped without end on a pond below an exit standing above its
    # land (tests/sequential_outlet, Agate jobs 11425341, 11426249), and a unit run that never returns names nothing.
    # UNIT_TIMEOUT, seconds for one rank count: 300, accepted by Andy on 2026-12-29. It is ten times what a run takes
    # (the whole sweep took 164 s in check.sh unit, job 11425341).
    if OMP_NUM_THREADS=1 timeout "${UNIT_TIMEOUT:-300}" mpirun -n "$n" "$BIN" >"$LOGDIR/unit_n${n}.log" 2>&1; then
        echo "PASS  ($(grep -oE '[0-9]+ passed' "$LOGDIR/unit_n${n}.log" | head -1))"
    else
        rc=$?
        if [ "$rc" -eq 124 ]; then echo "FAIL  (TIMED OUT after ${UNIT_TIMEOUT:-300} s: a hang)"; else echo "FAIL"; fi
        # THE FAILING ASSERTIONS FIRST (2026-12-26). The tail below ends with whatever the last test case printed, and
        # test_storage_math prints MESSAGE lines whether it passes or not: for two days the tail named est_line_volume
        # as the failure while the failing case was test_cell_list.cpp:371, and two reports carried the wrong name.
        echo "    --- failing assertions (n=$n) ---"
        grep -a -E '(FATAL )?ERROR: |^ *values: ' "$LOGDIR/unit_n${n}.log" | sed 's/^/    /' | head -40
        echo "    --- output (n=$n) ---"
        sed 's/^/    /' "$LOGDIR/unit_n${n}.log" | tail -20
        fail=1
    fi
done

if [[ $fail -eq 0 ]]; then
    echo "ALL UNIT TESTS PASSED"
else
    echo "UNIT TESTS FAILED" >&2
fi
exit $fail

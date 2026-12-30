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

# EVERY RANK ON A CORE OF ITS OWN (2026-12-30). The 8-rank run reached its timeout about once in ten sweeps on Agate, in
# the region layout cases, and it was not a hang. MPICH's ranks wait by polling, so a rank that waits looks as busy as
# one that works; left free on the 8 cores a job holds, several ranks are put on one core while other held cores stand
# idle, for minutes, and the kernel does not part them (seen in /proc/<pid>/schedstat and /proc/stat, job 11706914).
# Every collective then waits for whichever rank is not running. The region layout cases, which are nearly all small
# collectives, took 1.4 to 11.8 s by doctest's clock with the ranks pinned (420 runs) and up to 232 s with them free,
# runs in turn on one node (Agate jobs 11706490, 11706491, 11706916). This script's 8-rank run, old against new in
# turn: free 834 runs, median 37 s, 122 over 60 s, 2 at the 300 s timeout; pinned 216 runs, median 26 s, slowest
# 43 s (jobs 11707694 to 11710709). Record: WTM-data/handoffs/2026-12-30_unit_n8_timeout_report.md.
# So: where the launcher is MPICH's (hydra) and the run has at least as many cores as ranks, `-bind-to core`. With
# fewer cores than ranks there is nothing to pin to, and under another launcher (Open MPI) the ranks are left as its
# default has them: either is said on the run's line. UNIT_PIN=none leaves every run free.
# NOT FOR TWO SWEEPS AT ONCE IN ONE ALLOCATION: each mpirun pins to the same first cores. tests/check.sh runs this
# suite by itself for that reason.
# The cores this run may use. nproc answers OMP_NUM_THREADS when that is set, and the jobs set it to 1: the first trial
# of this said "8 ranks on 1 cores" and pinned nothing (Agate job 11707694). So it is asked without them.
CORES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
# The launcher's words are taken whole and then read. Piped into `grep -q` they were read as "not MPICH's" in one sweep
# of two (Agate job 11707912): grep leaves at its first match, mpirun dies writing the rest, and with pipefail the
# pipe has then failed.
HYDRA=0
LAUNCHER=$(mpirun --version 2>&1 || true)
case "$LAUNCHER" in *HYDRA*) HYDRA=1 ;; esac
pin_for() { # $1 = rank count -> sets PIN (the launcher's words) and HOW (said on the run's line)
    PIN=()
    if [ "${UNIT_PIN:-auto}" = none ]; then HOW="ranks free: UNIT_PIN=none"
    elif [ "$HYDRA" -ne 1 ]; then HOW="ranks as the launcher places them: it is not MPICH's"
    elif [ "$1" -gt "$CORES" ]; then HOW="ranks free: $1 ranks on $CORES cores"
    else PIN=(-bind-to core); HOW="ranks pinned"; fi
}

echo "=== unit tests (DMDA gather/scatter + storage + geometry math) ==="
echo "binary: $BIN"
echo "logs:   $LOGDIR"
echo "cores:  $CORES"
fail=0
for n in "${RANKS[@]}"; do
    printf "  n=%-2s ... " "$n"
    pin_for "$n"
    t0=$(date +%s)
    # A HANG IS A FAILURE (2026-12-27): FillDepressions looped without end on a pond below an exit standing above its
    # land (tests/sequential_outlet, Agate jobs 11425341, 11426249), and a unit run that never returns names nothing.
    # UNIT_TIMEOUT, seconds for one rank count: 300, accepted by Andy on 2026-12-29. It is ten times what a run takes
    # (the whole sweep took 164 s in check.sh unit, job 11425341).
    # THE SECONDS ARE ON THE LINE (2026-12-30), so that a run that is slowing is seen before it reaches the timeout.
    if OMP_NUM_THREADS=1 timeout "${UNIT_TIMEOUT:-300}" mpirun ${PIN[@]+"${PIN[@]}"} -n "$n" "$BIN" >"$LOGDIR/unit_n${n}.log" 2>&1; then
        echo "PASS  ($(grep -oE '[0-9]+ passed' "$LOGDIR/unit_n${n}.log" | head -1), $(( $(date +%s) - t0 )) s, $HOW)"
    else
        rc=$?
        # A TIMEOUT IS A HANG OR A SLOW RUN, and this line cannot tell which: the timeouts of 2026-12-29 were slow runs.
        if [ "$rc" -eq 124 ]; then echo "FAIL  (TIMED OUT after ${UNIT_TIMEOUT:-300} s: a hang, or a slow run; $HOW)"; else echo "FAIL  ($(( $(date +%s) - t0 )) s, $HOW)"; fi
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

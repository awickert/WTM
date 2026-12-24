#!/usr/bin/env bash
# RUN ANY SUITE WITH THE GRID CUT AMONG THE RANKS BY ITS LAND CELLS (parallel.rank_cut: land), without touching
# the suite. A stand-in for wtm.x: it turns `rank_cut: equal` into `rank_cut: land` in the config it is handed
# (the suites' configs state `equal`, tests/CONFIG_BASELINE.md) and then runs the real binary with the same
# arguments. The config file itself is changed, so what the run records (full_config.yaml) and what the suite's
# DECLARED check compares against agree.
#
#     WTM_REAL=$PWD/build/wtm.x WTM=$PWD/tests/wtm_land_cut.sh tests/check.sh mpi
#     WTM_REAL=$PWD/build/wtm.x tests/mpi_consistency/run.sh $PWD/tests/wtm_land_cut.sh 4
#
# Under mpirun every rank starts this script with the same config, so the edit is made under a lock, once.
# A config that asks for `land` already, or has no `rank_cut` line, is left as it is: the second case runs
# under the model's default, and the line this prints to stderr says so.
REAL="${WTM_REAL:-$(readlink -f "$(dirname "${BASH_SOURCE[0]}")/../build/wtm.x")}"
cfg="${1:-}"
if [ -f "$cfg" ] && [[ "$cfg" == *.yaml ]]; then
  (
    flock 9
    if grep -q '^  rank_cut: equal' "$cfg"; then
      sed -i 's|^  rank_cut: equal.*|  rank_cut: land   # tests/wtm_land_cut.sh|' "$cfg"
    elif ! grep -q '^  rank_cut: land' "$cfg"; then
      echo "wtm_land_cut.sh: $cfg has no line '  rank_cut: equal' to change; it runs as it is" >&2
    fi
  ) 9> "$cfg.rank_cut.lock"
fi
exec "$REAL" "$@"

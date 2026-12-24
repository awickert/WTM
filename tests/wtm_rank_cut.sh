#!/usr/bin/env bash
# RUN ANY SUITE UNDER ANOTHER CUT OF THE GRID AMONG THE RANKS (parallel.rank_cut: land or work), without
# touching the suite. A stand-in for wtm.x: it turns `rank_cut: equal` into `rank_cut: $WTM_RANK_CUT` (default
# land) in the config it is handed (the configs of the old coupling's and the groundwater's suites state `equal`;
# those of the lakes in the solve state the default, `work`, and are run as they are: tests/CONFIG_BASELINE.md) and then runs
# the real binary with the same arguments. The config file itself is changed, so what the run records
# (full_config.yaml) and what the suite's DECLARED check compares against agree.
#
#     WTM_REAL=$PWD/build/wtm.x WTM=$PWD/tests/wtm_rank_cut.sh tests/check.sh mpi
#     WTM_REAL=$PWD/build/wtm.x WTM_RANK_CUT=work tests/mpi_consistency/run.sh $PWD/tests/wtm_rank_cut.sh 4
#
# tests/check.sh refuses a binary that is older than src/, and it reads this script's date as the binary's:
# after sources change, `touch tests/wtm_rank_cut.sh` (or use a fresh copy of it; WTM_REAL says where wtm.x is).
#
# Under mpirun every rank starts this script with the same config, so the edit is made under a lock, once.
# A config that has no line `rank_cut: equal` is left as it is, and the line this prints to stderr says so.
# So is a config that lies inside a git work tree, as in tests/wtm_pass_check.sh: the suites write their configs
# to a work directory, and a file of the repository handed to the model as it stands (tests/config_schema runs
# the root config.yaml) is not this script's to change. (Its first form changed such a file in place.)
#
# ONE SUITE IS EXPECTED TO FAIL UNDER IT, and it does not say the cut is wrong (benchmark/minneopa/results.txt,
# section 47): under `land`, tests/mpi_consistency's fsm1_rr03 case, where the 12 by 3 grid is cut into widths 4 3 3 2
# and the adaptive step controller, which reads a loosely solved pass's error estimate, takes 17 steps where it
# takes 18 on 1 rank (with fixed steps the two runs agree to rounding).
REAL="${WTM_REAL:-$(readlink -f "$(dirname "${BASH_SOURCE[0]}")/../build/wtm.x")}"
CUT="${WTM_RANK_CUT:-land}"
cfg="${1:-}"
in_a_checkout() { git -C "$(dirname "$1")" rev-parse --is-inside-work-tree > /dev/null 2>&1; }
if [ -f "$cfg" ] && [[ "$cfg" == *.yaml ]] && in_a_checkout "$cfg"; then
  echo "wtm_rank_cut.sh: $cfg lies in a git work tree; it runs as it is" >&2
elif [ -f "$cfg" ] && [[ "$cfg" == *.yaml ]]; then
  (
    flock 9
    if grep -q '^  rank_cut: equal' "$cfg"; then
      sed -i "s|^  rank_cut: equal.*|  rank_cut: $CUT   # tests/wtm_rank_cut.sh|" "$cfg"
    elif ! grep -q "^  rank_cut: $CUT" "$cfg"; then
      echo "wtm_rank_cut.sh: $cfg has no line '  rank_cut: equal' to change; it runs as it is" >&2
    fi
  ) 9> "$cfg.rank_cut.lock"
fi
exec "$REAL" "$@"

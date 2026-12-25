#!/usr/bin/env bash
# RUN ANY SUITE WITH THE CHECKS OF THE RESIDUAL'S PASS ON (output.trace.pass_check: true and layout_check: true),
# without touching the suite. A stand-in for wtm.x: it turns `pass_check: false` into `pass_check: true`, and
# `layout_check` the same, in the config it is handed (the suites' configs state `false`) and then runs the real binary with the same arguments. The config file itself is
# changed, so what the run records (full_config.yaml) and what the suite's DECLARED check compares against agree.
#
#     WTM_REAL=$PWD/build/wtm.x WTM=$PWD/tests/wtm_pass_check.sh tests/check.sh mpi
#
# Every evaluation of the residual then makes the pass over each row's stretch of cells and the pass over every
# cell, and compares every entry they write (src/pass_rows.hpp); and then the pass over rows and columns as it was
# before the layout, and compares again. A run in which any entry differs ends with exit 1 after PASSCHECK or
# LAYOUTCHECK has said how many, so its suite fails. A run with the checks on goes on with what the pass as it was
# wrote: the suites' own assertions are then made on the answer of the pass as it was.
# Every run's PASSCHECK and LAYOUTCHECK lines for all ranks are also appended to $WTM_PASS_CHECK_LOG when that is set, so that a
# job can count the runs that were checked and add up their differences.
#
# tests/check.sh refuses a binary that is older than src/, and it reads this script's date as the binary's:
# after sources change, `touch tests/wtm_pass_check.sh` (or use a fresh copy of it; WTM_REAL says where wtm.x is).
#
# Under mpirun every rank starts this script with the same config, so the edit is made under a lock, once.
# A config that has no such line is left as it is, and the line this prints to stderr says so.
# So is a config that lies inside a git work tree: the suites write their configs to a work directory, and a
# file of the repository handed to the model as it stands (tests/config_schema runs the two reference files) is
# not this script's to change. (Its first form changed that file in the checkout it ran in.)
REAL="${WTM_REAL:-$(readlink -f "$(dirname "${BASH_SOURCE[0]}")/../build/wtm.x")}"
cfg="${1:-}"
in_a_checkout() { git -C "$(dirname "$1")" rev-parse --is-inside-work-tree > /dev/null 2>&1; }
if [ -f "$cfg" ] && [[ "$cfg" == *.yaml ]] && in_a_checkout "$cfg"; then
  echo "wtm_pass_check.sh: $cfg lies in a git work tree; it runs as it is" >&2
elif [ -f "$cfg" ] && [[ "$cfg" == *.yaml ]]; then
  (
    flock 9
    for key in pass_check layout_check; do
      if grep -q "^    $key: false" "$cfg"; then
        sed -i "s|^    $key: false.*|    $key: true   # tests/wtm_pass_check.sh|" "$cfg"
      elif ! grep -q "^    $key: true" "$cfg"; then
        echo "wtm_pass_check.sh: $cfg has no line '    $key: false' to change; it is left as it is" >&2
      fi
    done
  ) 9> "$cfg.pass_check.lock"
fi
if [ -n "${WTM_PASS_CHECK_LOG:-}" ]; then
  "$REAL" "$@" | tee >(grep -aE "^(PASS|LAYOUT)CHECK all ranks" >> "$WTM_PASS_CHECK_LOG")
  exit "${PIPESTATUS[0]}"
fi
exec "$REAL" "$@"

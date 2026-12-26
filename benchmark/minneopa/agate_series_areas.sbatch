#!/bin/bash -l
#SBATCH --job-name=wtm-series-areas
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=3:00:00
#SBATCH --output=series-areas-%j.out
# The areas the extended FSM can reach (results.txt, section 45), with the build AFTER (AFTER, default
# ~/models/WTM-series): the unit level, golden, coupling (tests/check.sh golden coupling), and
# tests/lake_in_solve/run.sh by itself; then the same with the binaries of the build BEFORE (~/models/WTM-chain).
# Nothing is built here. (tests/check.sh refuses binaries older than src/, so its BEFORE half only runs where
# the BEFORE build is newer than this worktree's sources; lake_in_solve/run.sh runs either way.)
set -uo pipefail
AFTER="${AFTER:-$HOME/models/WTM-series}"; BEFORE="$HOME/models/WTM-chain"
source "$AFTER/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
echo "AREAS node $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc --all) cores; after $(git -C "$AFTER" rev-parse --short HEAD) built $(ls -l --time-style=+%F_%T "$AFTER/build/wtm.x" | awk '{print $6}'); before $(git -C "$BEFORE" rev-parse --short HEAD)"
for which in after before; do
  root="$AFTER"; [ "$which" = after ] || root="$BEFORE"
  ( cd "$AFTER" && WTM="$root/build/wtm.x" TDMDA="$root/build/test_dmda.x" tests/check.sh golden coupling > "$AFTER/areas_$which.log" 2>&1; echo "AREAS $which: tests/check.sh golden coupling exit $?" )
  grep -a -i "pass\|fail\|ok\|suite\|^==" "$AFTER/areas_$which.log" | tail -40 | cut -c1-300 | sed "s/^/AREAS $which | /"
  ( cd "$AFTER" && tests/lake_in_solve/run.sh "$root/build/wtm.x" > "$AFTER/lake_in_solve_$which.log" 2>&1; echo "AREAS $which: tests/lake_in_solve/run.sh exit $?" )
  grep -a "PASS\|FAIL" "$AFTER/lake_in_solve_$which.log" | cut -c1-300 | sed "s/^/AREAS $which lake_in_solve | /"
done

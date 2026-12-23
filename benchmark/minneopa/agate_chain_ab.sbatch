#!/bin/bash -l
#SBATCH --job-name=wtm-chain-ab
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=2:00:00
#SBATCH --output=chain-ab-%j.out
#
# TWO BUILDS OF THE MODEL, ONE AFTER THE OTHER ON THE SAME NODE, IN ROUNDS: the Minneopa 30 m run to equilibrium
# from a saturated start as agate_solvetime.sbatch sets it up (adaptive steps from 20 days, error_tol 1.0,
# residual_water_share 0.001, output.trace.timing), with dev.lake_owners: catchment on 16 ranks, where one rank
# holds the lake units at the foot of the chains (results.txt, 42). For a change to the lake walk that must not
# change an answer: each round runs BEFORE, then AFTER; the node's load is printed before each run; at the end
# the rasters of the two are compared byte for byte, and the busiest rank's walk is printed for each.
#     sbatch --export=ALL,BEFORE_ROOT=$HOME/models/WTM-chain-before,AFTER_ROOT=$HOME/models/WTM-chain benchmark/minneopa/agate_chain_ab.sbatch
# Both roots are worktrees with their own build/ ; a build that is missing is made here (BUILD_HPC.md). With
# CHECKS=1 the AFTER build first runs its unit level, the golden area and tests/lake_in_solve. A shared node:
# a load above the node's cores makes a reading unusable (results.txt, 40a); run it again.
set -uo pipefail
BEFORE_ROOT="${BEFORE_ROOT:?the worktree of the build before the change}"
AFTER_ROOT="${AFTER_ROOT:?the worktree of the build after it}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_chain}"
RANKS="${RANKS:-16}"
OWNERS="${OWNERS:-catchment}"
ROUNDS="${ROUNDS:-2}"
CHECKS="${CHECKS:-0}"
source "$AFTER_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
for root in "$BEFORE_ROOT" "$AFTER_ROOT"; do
  for lib in fmt richdem yaml-cpp; do   # a worktree's vendored libraries are empty directories: use the main checkout's
    if [ -d "$root/common/$lib" ] && [ -z "$(ls -A "$root/common/$lib")" ]; then rmdir "$root/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$root/common/$lib"; fi
  done
  if [ ! -x "$root/build/wtm.x" ]; then
    "$root/scripts/build_msi.sh" -j "$RANKS" > "$root/build_msi.log" 2>&1
    echo "CHAINAB built $root: exit $? ; $(ls -l --time-style=+%F_%T "$root/build/wtm.x" 2>&1 | awk '{print $6, $7}')"
  fi
done
echo "CHAINAB node $(hostname), $(nproc) cores of $(nproc --all); before $(git -C "$BEFORE_ROOT" rev-parse --short HEAD), after $(git -C "$AFTER_ROOT" rev-parse --short HEAD)"
if [ "$CHECKS" = 1 ]; then
  source "$AFTER_ROOT/scripts/msi_env.sh" test > /dev/null
  ( cd "$AFTER_ROOT" && tests/check.sh golden 2>&1 | tail -4 ) | sed 's/^/CHAINAB check /'
  ( cd "$AFTER_ROOT" && tests/lake_in_solve/run.sh "$AFTER_ROOT/build/wtm.x" 2>&1 | grep -a "PASS\|FAIL" | head -4 ) | sed 's/^/CHAINAB check /'
  ( cd "$AFTER_ROOT" && build/test_dmda.x -tc="lake*" 2>&1 | grep -a "^LAKE \|test cases\|assertions" ) | cut -c1-260 | sed 's/^/CHAINAB unit /'
fi
for round in $(seq 1 "$ROUNDS"); do
  for which in before after; do
    root="$BEFORE_ROOT"; [ "$which" = before ] || root="$AFTER_ROOT"
    stem=chain_${which}_n${RANKS}_r$round
    "$AFTER_ROOT/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" \
           -e "s|^dev:|dev:\n  lake_owners: $OWNERS|" "$RUNS/$stem.yaml"
    grep -q "lake_owners: $OWNERS" "$RUNS/$stem.yaml" || echo "CHAINAB the owners key was not written"
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$RANKS" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    busiest=$(grep -a "^RANKTIME" "$RUNS/$stem.out" | sed 's/.*rank=\([0-9]*\) .* walk=\([0-9.]*\) .*/\2 \1/' | sort -n -r | head -1)
    b=${busiest#* }
    echo "CHAINAB round $round $which ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); busiest rank $b walk ${busiest% *} s;$(grep -a "^WALKTIME rank=$b " "$RUNS/$stem.out" | grep -o ' quiet=[0-9.]*\| exchange=[0-9.]*\| quiet_moments=[0-9]*\| quiet_plain=[0-9]*' | tr '\n' ' ')"
  done
  same=0; all=0
  for f in "$RUNS"/chain_before_n${RANKS}_r${round}_*.tif; do
    g="${f/chain_before_/chain_after_}"; all=$((all + 1))
    cmp -s "$f" "$g" && same=$((same + 1)) || echo "CHAINAB round $round: $(basename "$f") DIFFERS from $(basename "$g")"
  done
  echo "CHAINAB round $round rasters: $same of $all the same byte for byte"
done

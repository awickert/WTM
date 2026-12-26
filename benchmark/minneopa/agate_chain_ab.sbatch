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
# holds the lake units at the foot of the chains (results.txt, 42). For a change to the extended FSM that must not
# change an answer: each round runs BEFORE, then AFTER; the node's load is printed before each run; the busiest
# rank's extended FSM time (RANKTIME efsm; walk before 2026-12-26) is printed for each, and the rasters of the two are compared value by
# value in every band (compare_rasters.py; NOT byte for byte: a raster carries written_by_commit, so two builds
# never write the same bytes). For a change that may move an answer by rounding, compare_land.py gives the median and the
# largest difference of the water table over land, report by report. OWNERS=cells is the model's default.
#     sbatch --export=ALL,BEFORE_ROOT=$HOME/models/WTM-chain-before,AFTER_ROOT=$HOME/models/WTM-chain benchmark/minneopa/agate_chain_ab.sbatch
# Both roots are worktrees with their own build/ ; a build that is missing is made here (BUILD_HPC.md). With
# CHECKS=1 the AFTER build first runs its unit level, the golden area and tests/lake_in_solve. A shared node:
# a load above the node's cores makes a reading unusable (results.txt, 40a); run it again.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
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
  ( cd "$AFTER_ROOT" && build/test_dmda.x -tc="lake*" 2>&1 | grep -a "^LAKE \|^EXTENDED FSM \|test cases\|assertions" ) | cut -c1-260 | sed 's/^/CHAINAB unit /'
fi
for round in $(seq 1 "$ROUNDS"); do
  for which in before after; do
    root="$BEFORE_ROOT"; [ "$which" = before ] || root="$AFTER_ROOT"
    stem=chain
    here="$RUNS/${which}_n${RANKS}_r$round"; rm -rf "$here"; mkdir -p "$here"
    # EACH BUILD MAKES ITS OWN CONFIG: a build reads the keys of its own commit, and a config made by the
    # other build's make_config.sh may carry a key this one does not know, or lack one it requires.
    "$root/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
    if [ "$OWNERS" != cells ]; then   # (cells is the model's default: no key is written for it)
      sed -i -e "s|^dev:|dev:\n  lake_owners: $OWNERS|" "$here/$stem.yaml"
      grep -q "lake_owners: $OWNERS" "$here/$stem.yaml" || echo "CHAINAB the owners key was not written"
    fi
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    busiest=$(grep -a "^RANKTIME" "$here/$stem.out" | sed 's/.*rank=\([0-9]*\) .* \(efsm\|walk\)=\([0-9.]*\) .*/\3 \1/' | sort -n -r | head -1)
    b=${busiest#* }
    echo "CHAINAB round $round $which ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); busiest rank $b efsm ${busiest% *} s;$(grep -aE "^(EFSMTIME|WALKTIME) rank=$b " "$here/$stem.out" | grep -o ' quiet=[0-9.]*\| exchange=[0-9.]*\| quiet_[a-z]*=[0-9]*' | tr '\n' ' ')"
  done
  ( source "$AFTER_ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$AFTER_ROOT/benchmark/minneopa/compare_rasters.py" "$RUNS/before_n${RANKS}_r$round" "$RUNS/after_n${RANKS}_r$round" | tail -1 ) | sed "s/^/CHAINAB round $round rasters, before against after: /"
  # where the change is allowed to move an answer by rounding (results.txt, 45): the water table over land, report by report
  ( source "$AFTER_ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$AFTER_ROOT/benchmark/minneopa/compare_land.py" "$RUNS/before_n${RANKS}_r$round" "$RUNS/after_n${RANKS}_r$round" | tail -n +5 ) | sed "s/^/CHAINAB round $round land: /"
done

#!/bin/bash -l
#SBATCH --job-name=wtm-walkreuse
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=32gb
#SBATCH --time=3:00:00
#SBATCH --output=walkreuse-%j.out
#
# HOW THE LAKE WALK'S INPUTS AND OUTPUTS CHANGE FROM ONE EVALUATION TO THE NEXT (branch walk-reuse-study;
# src/walk_reuse_probe.hpp; benchmark/minneopa/walk_reuse_design.md; results.txt, section 65). The Minneopa 30 m
# run to equilibrium from a saturated start, as agate_chain_ab.sbatch sets it up (adaptive steps from 20 days,
# error_tol 1.0, residual_water_share 0.001, output.trace.timing), with the default owners (cells).
#   PARTS   build: build BASE_ROOT and ROOT if their build/wtm.x is missing; unit: ROOT's lake unit cases
#           (test_dmda.x -tc="lake*", not the suite); runs: the runs of RUNS, ALL AT ONCE, each on RANKS ranks
#           (so the job needs RANKS x (number of runs) tasks), then each run's rasters against the first's.
#   RUNS    words: base (BASE_ROOT's build, no probe), off (ROOT's build, no probe), probe (ROOT's build with
#           WTM_WALK_REUSE), trial<tol> (ROOT's build with the probe and WTM_WALK_REUSE_TOL=<tol>).
#     sbatch --export=ALL,PARTS="build unit" benchmark/minneopa/agate_walk_reuse.sbatch
#     sbatch --export=ALL,RUNS="base probe" benchmark/minneopa/agate_walk_reuse.sbatch                       (one rank)
#     sbatch --ntasks=32 --mem=80gb --export=ALL,RANKS=16,RUNS="base probe" benchmark/minneopa/agate_walk_reuse.sbatch
# Outputs under OUT (default ~/models/WTM-data/walkreuse/<tag>_n<ranks>/<run>/): the model's own files, and the
# probe's walkreuse_r<rank>.txt (about 1 kB a walk a rank, and a line a unit at the end).
set -uo pipefail
ROOT="${ROOT:-$HOME/models/WTM-walkreuse}"
BASE_ROOT="${BASE_ROOT:-$HOME/models/WTM-walkreuse-base}"
PARTS="${PARTS:-runs}"
RUNS_LIST="${RUNS:-base probe}"
RANKS="${RANKS:-1}"
TAG="${TAG:-minneopa}"
OUT="${OUT:-$HOME/models/WTM-data/walkreuse/${TAG}_n${RANKS}}"
STEP_MEM="${STEP_MEM:-15G}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
echo "WALKREUSE job ${SLURM_JOB_ID:-none} node $(hostname), load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores; root $(git -C "$ROOT" rev-parse --short HEAD), base $(git -C "$BASE_ROOT" rev-parse --short HEAD); parts: $PARTS; runs: $RUNS_LIST; ranks $RANKS"
if [[ " $PARTS " == *" build "* ]]; then
  for root in "$BASE_ROOT" "$ROOT"; do
    for lib in fmt richdem yaml-cpp; do   # a worktree's vendored libraries are empty directories: use the main checkout's
      if [ -d "$root/common/$lib" ] && [ -z "$(ls -A "$root/common/$lib")" ]; then rmdir "$root/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$root/common/$lib"; fi
    done
    "$root/scripts/build_msi.sh" -j 8 > "$root/build_msi.log" 2>&1
    echo "WALKREUSE built $root: exit $? ; $(ls -l --time-style=+%F_%T "$root/build/wtm.x" "$root/build/test_dmda.x" 2>&1 | awk '{print $6, $7}' | tr '\n' ' ')"
    grep -a " error\|Error " "$root/build_msi.log" | head -20 | sed 's/^/WALKREUSE build: /'
  done
fi
if [[ " $PARTS " == *" unit "* ]]; then
  ( cd "$ROOT" && build/test_dmda.x -tc="lake*" 2>&1 | grep -a "test cases\|assertions\|FAILED\|ERROR" ) | cut -c1-260 | sed 's/^/WALKREUSE unit /'
fi
if [[ " $PARTS " == *" small "* ]]; then
  # THE SMALL CASE: the fixture of tests/lake_in_solve (two basins that fill, merge and go over a sill), arms as its
  # run.sh makes them (one rank, saturated start; and from 3 m below with the runoff split), with output.trace.timing
  # on, by the BASE build and by ROOT's build with the probe. Rasters compared as for Minneopa.
  source "$ROOT/scripts/msi_env.sh" test > /dev/null
  T="$ROOT/tests/lake_in_solve"
  ( cd "$T" && [ -f inputs/twobasin_start_3m_below.tif ] || python3 make_inputs.py > /dev/null )
  DRY="'$(readlink -f "$T/inputs")/twobasin_start_3m_below.tif'"
  for arm in "dt1 31536000 4 0 saturated" "dry_rr 7884000 16 0.3 $DRY"; do
    set -- $arm
    for run in base probe; do
      w="$OUT/small_$1/$run"; rm -rf "$w"; mkdir -p "$w"
      sed -e "s|@INPUTS@|$(readlink -f "$T/inputs")|g" -e "s|@WORK@|$w|g" -e "s|@STEM@|$1|g" -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" \
          -e "s|@RATIO@|$4|" -e "s|@START@|$5|" -e "s|^    timing: false|    timing: true|" "$T/config.yaml" > "$w/$1.yaml"
      exe="$ROOT/build/wtm.x"; envs=(WTM_WALK_REUSE="$w")
      [ "$run" = probe ] || { exe="$BASE_ROOT/build/wtm.x"; envs=(); }
      ( cd "$w" && env "${envs[@]}" "$exe" "$1.yaml" > "$1.err" 2>&1 ) && rc=0 || rc=$?
      echo "WALKREUSE small $1 $run exit $rc; $(grep -a '^residual evaluations' "$w/$1.err" | cut -c1-40)"
    done
    python3 "$ROOT/benchmark/minneopa/compare_rasters.py" "$OUT/small_$1/base" "$OUT/small_$1/probe" | tail -1 | sed "s/^/WALKREUSE small $1 rasters base against probe: /"
  done
fi
if [[ " $PARTS " == *" runs "* ]]; then
  mkdir -p "$OUT"
  first=""
  pids=()
  for run in $RUNS_LIST; do
    root="$ROOT"; envs=()
    case "$run" in
      base)    root="$BASE_ROOT" ;;
      off)     ;;
      probe)   envs=(WTM_WALK_REUSE="$OUT/$run") ;;
      trial*)  envs=(WTM_WALK_REUSE="$OUT/$run" WTM_WALK_REUSE_TOL="${run#trial}") ;;
      *)       echo "WALKREUSE unknown run $run"; continue ;;
    esac
    here="$OUT/$run"; rm -rf "$here"; mkdir -p "$here"
    [ -n "$first" ] || first="$run"
    stem=walk
    # each build makes its own config (agate_chain_ab.sbatch: a build reads the keys of its own commit)
    "$root/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
    grep -q "^    timing: true" "$here/$stem.yaml" || echo "WALKREUSE $run: output.trace.timing is not on"
    (
      t0=$(date +%s.%N)
      ( cd "$here" && env "${envs[@]}" srun --mpi=pmi2 --exact -n "$RANKS" --mem="$STEP_MEM" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
      t1=$(date +%s.%N)
      echo "WALKREUSE run $run exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-40); $(grep -a -o 'equilibrium reached' "$here/$stem.out" | head -1); steps $(grep -a -c '^STEPTIME' "$here/$stem.out")"
      grep -a "^RANKTIME rank=0 \|^WALKTIME rank=0 " "$here/$stem.out" | cut -c1-400 | sed "s/^/WALKREUSE $run: /"
      [ -z "${envs[*]}" ] || echo "WALKREUSE $run probe files: $(ls "$here"/walkreuse_r*.txt 2>/dev/null | wc -l), $(du -ch "$here"/walkreuse_r*.txt 2>/dev/null | tail -1 | cut -f1)"
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for run in $RUNS_LIST; do
    [ "$run" != "$first" ] || continue
    # in a fresh login shell: the test environment sourced a second time in this one lost osgeo (job 11081058)
    bash -lc "source '$ROOT/scripts/msi_env.sh' test > /dev/null; python3 '$ROOT/benchmark/minneopa/compare_rasters.py' '$OUT/$first' '$OUT/$run' | tail -1; python3 '$ROOT/benchmark/minneopa/compare_land.py' '$OUT/$first' '$OUT/$run' 2>&1 | tail -n 1" | sed "s/^/WALKREUSE compare $first against $run: /"
  done
fi
echo "WALKREUSE done; load $(cut -d' ' -f1 /proc/loadavg)"

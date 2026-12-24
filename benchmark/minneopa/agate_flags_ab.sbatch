#!/bin/bash -l
#SBATCH --job-name=wtm-flags-ab
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=6:00:00
#SBATCH --output=flags-ab-%j.out
#
# ONE SOURCE, SEVERAL COMPILER FLAG SETS (results.txt, section 62). Each arm is a build directory of the same
# worktree, made by scripts/build_msi.sh --cxx-flags, and named build-<arm> (arm `a` is build-a: today's flags,
# nothing added). ARMS is a list of <arm>=<flags> with the flags' spaces written as commas.
#   MODE=build: makes every arm's build that is missing, prints the node (lscpu), what -march=native means on it,
#     whether perf may count, and the compiler's vectorization report for src/transient_groundwater.cpp under the
#     arm named in VECARM.
#   MODE=run: the Minneopa 30 m run to equilibrium from a saturated start as agate_solvetime.sbatch sets it up
#     (adaptive steps from 20 days, error_tol 1.0, residual_water_share 0.001, output.trace.timing), on RANKS
#     ranks, ROUNDS rounds, the arms in turn inside each round (in the order of ARMS, rotated by one each round),
#     the node's load printed before each run; then each arm's rasters against arm a's of the same round, value by
#     value over land (compare_land.py).
#     sbatch --export=ALL,MODE=build benchmark/minneopa/agate_flags_ab.sbatch
#     sbatch --ntasks=1 --mem=16gb --export=ALL,MODE=run,RANKS=1 benchmark/minneopa/agate_flags_ab.sbatch
#     sbatch --export=ALL,MODE=run,RANKS=16 benchmark/minneopa/agate_flags_ab.sbatch
# Every arm makes its config with its own make_config.sh (one source here, so they are the same file).
set -uo pipefail
ROOT="${ROOT:-$HOME/models/WTM-cellpass}"
MODE="${MODE:?build or run}"
ARMS="${ARMS:-a= v3=-march=x86-64-v3 znver3=-march=znver3 v3nme=-march=x86-64-v3,-fno-math-errno v3nofma=-march=x86-64-v3,-ffp-contract=off}"
VECARM="${VECARM:-v3}"
RANKS="${RANKS:-1}"
ROUNDS="${ROUNDS:-3}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_flags}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
cd "$ROOT"
echo "FLAGSAB node $(hostname), $(nproc) cores of $(nproc --all), features $(scontrol show node "$(hostname -s)" | grep -o 'AvailableFeatures=[^ ]*'); commit $(git rev-parse --short HEAD); $(mpicxx --version | head -1)"
arms=(); for a in $ARMS; do arms+=("$a"); done
if [ "$MODE" = build ]; then
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Socket|NUMA node\(|L3|Flags' | sed 's/^/FLAGSAB lscpu /' | cut -c1-400
  echo "FLAGSAB lscpu avx512: $(grep -o -w 'avx512[a-z_]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
  echo "FLAGSAB native means: $(mpicxx -march=native -Q --help=target 2>/dev/null | grep -E '^\s+-march=|^\s+-mtune=' | tr -s ' ' | tr '\n' ' ')"
  echo "FLAGSAB perf_event_paranoid $(cat /proc/sys/kernel/perf_event_paranoid); $(perf stat -x, -e cycles,instructions -- true 2>&1 | tr '\n' ' ')"
  for a in "${arms[@]}"; do
    arm=${a%%=*}; flags=${a#*=}; flags=${flags//,/ }
    if [ ! -x "build-$arm/wtm.x" ]; then
      scripts/build_msi.sh -j "$(nproc)" --build-dir "$ROOT/build-$arm" --cxx-flags "$flags" > "build-$arm.log" 2>&1
      echo "FLAGSAB built $arm ('$flags'): exit $? ; $(ls -l --time-style=+%F_%T "build-$arm/wtm.x" 2>&1 | awk '{print $6, $7}')"
    else
      echo "FLAGSAB $arm already built: $(ls -l --time-style=+%F_%T "build-$arm/wtm.x" | awk '{print $6}')"
    fi
    echo "FLAGSAB $arm compile line: $(grep '^CXX_FLAGS' "build-$arm/CMakeFiles/wtm.dir/flags.make")"
    echo "FLAGSAB $arm FMA instructions in wtm.x: $(objdump -d "build-$arm/wtm.x" | grep -c -E '\svfn?m(add|sub)[0-9]{3}')  ymm: $(objdump -d "build-$arm/wtm.x" | grep -c ymm)  libmvec calls: $(objdump -d "build-$arm/wtm.x" | grep -c -E 'call.*_ZGV')"
  done
  # the vectorization report of the file that holds the pass over the cells, under VECARM
  cmake -S "$ROOT" -B "$ROOT/build-$VECARM" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > /dev/null
  cmd=$(python3 -c "
import json,sys
for e in json.load(open('$ROOT/build-$VECARM/compile_commands.json')):
    if e['file'].endswith('src/transient_groundwater.cpp') and '/wtm.dir/' in e['command']:
        print(e['command']); break")
  cmd=${cmd% -o *}
  echo "FLAGSAB vec report command: $cmd -fopt-info-vec-all=... -o /dev/null"
  ( cd "$ROOT/build-$VECARM" && eval "$cmd -c $ROOT/src/transient_groundwater.cpp -fopt-info-vec-all=$ROOT/vec-$VECARM.txt -o /dev/null" )
  echo "FLAGSAB vec report: $(wc -l < "$ROOT/vec-$VECARM.txt") lines in $ROOT/vec-$VECARM.txt"
  exit 0
fi
mkdir -p "$RUNS"
n=${#arms[@]}
for round in $(seq 1 "$ROUNDS"); do
  for k in $(seq 0 $((n - 1))); do
    a=${arms[$(( (k + round - 1) % n ))]}; arm=${a%%=*}
    here="$RUNS/${arm}_n${RANKS}_r$round"; rm -rf "$here"; mkdir -p "$here"; stem=flags
    benchmark/minneopa/make_config.sh 3600 "$here" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
    load="load $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$ROOT/build-$arm/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    r0=$(grep -a '^RANKTIME rank=0 ' "$here/$stem.out")
    s0=$(grep -a '^SOLVETIME rank=0 ' "$here/$stem.out")
    pick() { echo "$1" | grep -o " $2=[0-9.]*" | head -1; }
    maxpart() { grep -a "^RANKTIME" "$here/$stem.out" | grep -o " $1=[0-9.]*" | cut -d= -f2 | sort -g | tail -1; }
    echo "FLAGSAB round $round arm $arm ranks $RANKS ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$here/$stem.out"); $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); rank0:$(pick "$r0" evaluations)$(pick "$r0" residual)$(pick "$r0" cells)$(pick "$r0" walk)$(pick "$r0" lake_in)$(pick "$r0" lake_out)$(pick "$r0" lake_resid)$(pick "$s0" snes)$(pick "$s0" solver); largest over ranks: cells=$(maxpart cells) walk=$(maxpart walk) residual=$(maxpart residual); $(grep -a -o 'equilibrium reached' "$here/$stem.out" | head -1)"
  done
  for a in "${arms[@]}"; do
    arm=${a%%=*}; [ "$arm" = a ] && continue
    ( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$ROOT/benchmark/minneopa/compare_land.py" "$RUNS/a_n${RANKS}_r$round" "$RUNS/${arm}_n${RANKS}_r$round" | tail -1 ) | sed "s/^/FLAGSAB round $round land, a against $arm: /"
    cmp -s <(grep -a '^STEPTIME' "$RUNS/a_n${RANKS}_r$round/flags.out" | grep -o ' dt=[^ ]*') <(grep -a '^STEPTIME' "$RUNS/${arm}_n${RANKS}_r$round/flags.out" | grep -o ' dt=[^ ]*') \
      && echo "FLAGSAB round $round steps, a against $arm: the same sequence of step lengths" \
      || echo "FLAGSAB round $round steps, a against $arm: the step lengths DIFFER"
  done
done

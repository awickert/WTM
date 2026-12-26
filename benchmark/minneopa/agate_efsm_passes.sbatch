#!/bin/bash -l
#SBATCH --job-name=wtm-efsmpass
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=24gb
#SBATCH --time=2:30:00
#
# THE EXTENDED FILLSPILLMERGE'S PASSES OVER EVERY LAKE CELL, MEASURED ON ONE RANK (2026-12-26, item 4 of the
# pre-timing list; phase 1, measure and design, no change to src). The DEM watershed of the outlet, section 90's
# config (agate_critpath.sbatch's run(): 20-day first step, error_tol 1.0, serial FillSpillMerge off, crossing rule
# at its default), saturated start to equilibrium, output.trace.timing on. Arms, one rank each, in this order:
#   plain1m   TREE's build/wtm.x on INPUTS (default inputs_3600_dem_outlet_1m, from IN1M): RANKTIME, WALKTIME
#   perf1m    the same sources built with -g -fno-omit-frame-pointer (BUILD), under perf record -F 999 -g
#   plainold  TREE's build/wtm.x on inputs_3600_dem_outlet (section 90's inputs), for comparison with section 90
# After perf1m: perf script, then perf_lines.py attributes the samples to functions and to file:line, inlined frames
# included (addr2line -i on every frame of every call chain).
#     sbatch --export=ALL,TREE=<built tree>,IN1M=<folder of inputs_3600_dem_outlet_1m>,RUNS=<folder>,HERE=<folder of perf_lines.py> \
#         agate_efsm_passes.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
TREE="${TREE:?the built tree whose src is measured}"
IN1M="${IN1M:?the folder that holds inputs_3600_dem_outlet_1m}"
HERE="${HERE:?the folder of perf_lines.py}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
BUILD="$RUNS/build-prof"
ARMS=${ARMS:-plain1m perf1m plainold}
source "$TREE/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "EFSMPASS job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg)"
case " $ARMS " in *" perf1m "*)
  t0=$SECONDS
  CXX=mpicxx CC=mpicc cmake -S "$TREE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DUSE_GDAL=ON \
      -DCMAKE_CXX_FLAGS="-g -fno-omit-frame-pointer" -DCMAKE_C_FLAGS="-g -fno-omit-frame-pointer" > "$RUNS/build-prof.log" 2>&1 \
      && cmake --build "$BUILD" -j 4 --target wtm.x >> "$RUNS/build-prof.log" 2>&1 || { tail -30 "$RUNS/build-prof.log"; exit 1; }
  echo "EFSMPASS build-prof $((SECONDS - t0)) s: $(grep -E '^CMAKE_CXX_FLAGS(_RELEASE)?:' "$BUILD/CMakeCache.txt" | tr '\n' ' ')"
  ;; esac
run() {   # run <stem> <inputs folder> <binary> [perf]
    local stem=$1 in=$2 bin=$3 how=${4:-} load t0 code
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions ""
    sed -i -e "s|^  source: '.*'|  source: '$in'|" \
           -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    grep -E "^  source:|timing:" "$RUNS/$stem.yaml" | sed "s/^/EFSMPASS $stem config:/"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    if [ "$how" = perf ]; then
        ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 1 perf record -F 999 -g -o "$RUNS/$stem.perf.data" "$bin" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    else
        ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 1 "$bin" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    fi
    echo "EFSMPASS $stem exit $code wall $((SECONDS - t0)) s, load before $load"
    grep -aE "^(RANKTIME|EFSMTIME|WALKTIME|LAKEREACH|SOLVETIME) " "$RUNS/$stem.out" | sed "s/^/    /"
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
for arm in $ARMS; do
    case $arm in
        plain1m)  run plain1m "$IN1M/inputs_3600_dem_outlet_1m" "$TREE/build/wtm.x" ;;
        perf1m)   run perf1m "$IN1M/inputs_3600_dem_outlet_1m" "$BUILD/wtm.x" perf
                  t0=$SECONDS
                  perf script -i "$RUNS/perf1m.perf.data" -F ip,sym,symoff,dso 2> "$RUNS/perf1m.script.err" | gzip -1 > "$RUNS/perf1m.script.gz"
                  echo "EFSMPASS perf script $((SECONDS - t0)) s"
                  perf report -i "$RUNS/perf1m.perf.data" --no-children --sort dso,symbol --stdio --percent-limit 0.2 2>/dev/null > "$RUNS/perf1m.flat.txt"
                  head -70 "$RUNS/perf1m.flat.txt" | sed 's/^/    FLAT /'
                  python3 "$HERE/perf_lines.py" "$RUNS/perf1m.script.gz" "$BUILD/wtm.x" > "$RUNS/perf1m.lines.txt" 2> "$RUNS/perf1m.lines.err"
                  echo "EFSMPASS perf_lines exit $? $((SECONDS - t0)) s" ;;
        plainold) run plainold "$TREE/benchmark/minneopa/inputs_3600_dem_outlet" "$TREE/build/wtm.x" ;;
    esac
done

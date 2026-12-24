#!/bin/bash -l
#SBATCH --job-name=wtm-cell-profile
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16gb
#SBATCH --time=3:00:00
#SBATCH --output=cell-profile-%j.out
#
# WHERE THE PASS OVER THE CELLS SPENDS ITS TIME (results.txt, section 62): the Minneopa 30 m run to equilibrium on
# ONE rank, as agate_flags_ab.sbatch sets it up, under perf (user-space cycles, sampled; perf_event_paranoid 2
# allows it for one's own processes). Each `#pragma omp parallel for` of FormFunctionLocal is a function of its
# own (FormFunctionLocal._omp_fn.N), so the samples split the pass into its two loops without touching the code;
# the source lines under the samples (the build carries -g) split the owned loop further.
#   PASS 1: cycles at FREQ Hz, no call graph: symbols, and source lines of the pass's functions (perf annotate).
#   PASS 2 (CALLGRAPH=1): cycles at 199 Hz with DWARF call graphs: whose calls the libm time is (exp, log, ...).
#   perf stat over a third run: cycles, instructions and the processor's own counts of cache traffic.
#     sbatch --export=ALL,ARM=a benchmark/minneopa/agate_cell_profile.sbatch
# Everything is written under $RUNS/profile_<arm>_<jobid>/.
set -uo pipefail
ROOT="${ROOT:-$HOME/models/WTM-cellpass}"
ARM="${ARM:-a}"
FREQ="${FREQ:-1999}"
CALLGRAPH="${CALLGRAPH:-1}"
STAT="${STAT:-1}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_flags}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
cd "$ROOT"
here="$RUNS/profile_${ARM}_${SLURM_JOB_ID:-x}"; mkdir -p "$here"
BIN="$ROOT/build-$ARM/wtm.x"
echo "CELLPROF node $(hostname), features $(scontrol show node "$(hostname -s)" | grep -o 'AvailableFeatures=[^ ]*'); commit $(git rev-parse --short HEAD); binary $BIN $(ls -l --time-style=+%F_%T "$BIN" | awk '{print $6}'); $(perf --version)"
setup() {   # $1 = stem
  benchmark/minneopa/make_config.sh 3600 "$here" "$1" 5000yr 50yr
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
         -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$1.yaml"
}
line() {   # $1 = stem, $2 = wall
  local r0; r0=$(grep -a '^RANKTIME rank=0 ' "$here/$1.out")
  echo "CELLPROF $1 (load $3 before) wall $2 s; steps $(grep -a -c '^STEPTIME' "$here/$1.out"); $(grep -a '^residual evaluations' "$here/$1.out" | cut -c1-34); $(echo "$r0" | grep -o ' evaluations=[0-9]*\| residual=[0-9.]*\| cells=[0-9.]*\| walk=[0-9.]*\| lake_in=[0-9.]*\| lake_out=[0-9.]*\| lake_resid=[0-9.]*\| land_cells=[0-9]*\| stretch_cells=[0-9]*' | tr -d '\n')"
}
# PASS 1
setup flat
load=$(cut -d' ' -f1-3 /proc/loadavg)
t0=$(date +%s.%N)
( cd "$here" && srun -n 1 perf record -e cycles:u -F "$FREQ" -o "$here/flat.perf" "$BIN" flat.yaml > flat.out 2> flat.err )
t1=$(date +%s.%N); line flat "$(echo "$t1 - $t0" | bc)" "$load"
perf report -i "$here/flat.perf" --no-children --sort dso,sym --stdio --percent-limit 0.02 2> /dev/null > "$here/flat_symbols.txt"
head -60 "$here/flat_symbols.txt" | grep -v '^$' | sed 's/^/CELLPROF symbols /'
for f in $(grep -o 'FormFunctionLocal[._a-z0-9]*' "$here/flat_symbols.txt" | sort -u); do
  perf annotate -i "$here/flat.perf" --stdio -l --no-source "$f" 2> /dev/null > "$here/flat_annotate_lines_$f.txt"
  perf annotate -i "$here/flat.perf" --stdio "$f" 2> /dev/null > "$here/flat_annotate_$f.txt"
  echo "CELLPROF annotated $f: $(wc -l < "$here/flat_annotate_$f.txt") lines"
done
# PASS 2
if [ "$CALLGRAPH" = 1 ]; then
  setup graph
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  t0=$(date +%s.%N)
  ( cd "$here" && srun -n 1 perf record -e cycles:u -F 199 --call-graph dwarf,4096 -o "$here/graph.perf" "$BIN" graph.yaml > graph.out 2> graph.err )
  t1=$(date +%s.%N); line graph "$(echo "$t1 - $t0" | bc)" "$load"
  perf report -i "$here/graph.perf" --children --sort sym --stdio -g none --percent-limit 0.5 2> /dev/null > "$here/graph_children.txt"
  perf report -i "$here/graph.perf" --no-children --sort sym --stdio -g caller,0.5,callee,function,percent --percent-limit 0.5 2> /dev/null > "$here/graph_callers.txt"
  grep -v '^$' "$here/graph_children.txt" | head -50 | sed 's/^/CELLPROF inclusive /'
fi
# perf stat
if [ "$STAT" = 1 ]; then
  setup stat
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  t0=$(date +%s.%N)
  ( cd "$here" && srun -n 1 perf stat -x, -o "$here/stat.txt" -e cycles:u,instructions:u,cache-references:u,cache-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,branches:u,branch-misses:u "$BIN" stat.yaml > stat.out 2> stat.err )
  t1=$(date +%s.%N); line stat "$(echo "$t1 - $t0" | bc)" "$load"
  sed 's/^/CELLPROF stat /' "$here/stat.txt"
fi
echo "CELLPROF done: $here"

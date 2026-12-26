#!/bin/bash -l
#SBATCH --job-name=wtm-solver-comm
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=64gb
#SBATCH --time=1:30:00
#
# THE SOLVER'S COMMUNICATION AT 8 AND 16 RANKS, COUNTED AND TIMED (2026-12-26; first used in Agate job 11222823). Section 90's
# runs again (its configs and owner maps, the DEM watershed on hierarchy ranks, saturated start to equilibrium, build
# 962871db; the step path STEP's, set on its configs: STEP=old is section 90's own), each with PETSc's log (-log_view)
# and with libmpi_calls.so in front of MPI (mpi_calls.c: every collective with its clock and call site, so the time in
# it can be split into waiting for the last rank and the call's own cost),
# and the node's own cost of a global sum with no model around it (allreduce_latency.c) before and after. Arms:
#   lat         allreduce_latency at 8 and 16 ranks, srun's default binding and --cpu-bind=cores
#   ip_n<N>     the model with the interposer and -log_view, default binding
#   plain_n16   the model with -log_view only (what the interposer costs)
#   ipb_n<N>    the model with the interposer, --cpu-bind=cores
# Beside every model run, every 5 s: the processes on the node using more than 20 % of a core, with the core they are
# on (ps psr), so another job's process on one of this job's cores can be seen.
#     sbatch --export=ALL,TREE=<built tree>,SRC=<folder with mpi_calls.c ...>,S90=<section 90's run folder>,RUNS=<folder> \
#         agate_solver_comm.sbatch
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0,
# for comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
TREE="${TREE:?the built tree (962871db)}"; SRC="${SRC:?folder holding mpi_calls.c, allreduce_latency.c, mpi_calls_report.py}"
S90="${S90:?section 90 run folder (configs, owner maps)}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test > /dev/null
TOOLS="${TOOLS:-$TREE}"   # a tree holding benchmark/minneopa/step_path.sh (2026-12-26 on), if TREE is older
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"; cd "$RUNS" || exit 1
echo "SOLVERCOMM job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), $(date); $STEP_SAYS"
lscpu | grep -E "^(Model name|Socket|Core|Thread|CPU\(s\)|NUMA node[0-9])" | sed 's/^/SOLVERCOMM lscpu: /'
grep Cpus_allowed_list /proc/self/status | sed 's/^/SOLVERCOMM batch shell: /'
echo "SOLVERCOMM load $(cat /proc/loadavg)"
srun --mpi=pmi2 -n 16 --cpu-bind=verbose true 2>&1 | head -20 | sed 's/^/SOLVERCOMM default binding: /'
srun --mpi=pmi2 -n 16 bash -c 'echo "rank $SLURM_PROCID $(grep Cpus_allowed_list /proc/self/status)"' | sort -n -k2 | sed 's/^/SOLVERCOMM step: /'
echo "SOLVERCOMM mpicc $(command -v mpicc)"
mpicc -O2 -shared -fPIC -o libmpi_calls.so "$SRC/mpi_calls.c" -ldl || exit 1
mpicc -O2 -o allreduce_latency "$SRC/allreduce_latency.c" || exit 1
MYCPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')

lat() {   # lat <tag>
    for n in 8 16; do
        echo "SOLVERCOMM lat $1 n$n load $(cut -d' ' -f1 /proc/loadavg)"
        srun --mpi=pmi2 -n $n ./allreduce_latency 20000 | sed "s/^/SOLVERCOMM lat $1 default: /"
        srun --mpi=pmi2 -n $n --cpu-bind=cores ./allreduce_latency 20000 | sed "s/^/SOLVERCOMM lat $1 cores: /"
    done
}
watch_node() {   # every 5 s, the busy processes on the node with their core
    while true; do
        echo "T $(date +%s) load $(cut -d' ' -f1-3 /proc/loadavg)"
        ps -eo psr,pcpu,user:12,comm --no-headers | awk '$2 > 20'
        sleep 5
    done
}
run() {   # run <stem> <ranks> <interposer 0|1> <bind: default|cores>
    local stem=$1 n=$2 ip=$3 bind=$4 t0 code load pre=() b=()
    sed -e "s|$S90/sched_n${n}_r1|$RUNS/$stem|g" "$S90/sched_n${n}_r1.yaml" > "$stem.yaml"
    step_path "$stem.yaml" || exit 1
    [ "$ip" = 1 ] && pre=(env LD_PRELOAD="$RUNS/libmpi_calls.so" MPICALLS_OUT="$RUNS/$stem")
    [ "$bind" = cores ] && b=(--cpu-bind=cores)
    watch_node > "$stem.ps" 2>&1 & local w=$!
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    srun --mpi=pmi2 -n "$n" "${b[@]}" "${pre[@]}" "$TREE/build/wtm.x" "$stem.yaml" -log_view ":$stem.petsc" > "$stem.out" 2> "$stem.err"; code=$?
    kill $w 2> /dev/null
    echo "SOLVERCOMM $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$stem.out" | grep -oE ' (snes|solver|eval|eval_wait|conv|waterstep_reduce|reswater_reduce|ghost|evals|iterations)=[0-9.]+' | tr -d '\n')"
    [ "$code" = 0 ] || tail -5 "$stem.err"
    # another user's busy process on one of this job's cores, while the model ran
    python3 - "$stem.ps" "$MYCPUS" <<'PY'
import sys
spec = sys.argv[2]
mine = set()
for part in spec.split(","):
    a, _, b = part.partition("-")
    mine.update(range(int(a), int(b or a) + 1))
samples = hits = 0
users = {}
seen = set()
for line in open(sys.argv[1]):
    if line.startswith("T "):
        samples += 1
        continue
    p = line.split()
    if len(p) >= 4:
        seen.add(p[2])
    if len(p) >= 4 and int(p[0]) in mine and p[2] != "awickert":
        hits += 1
        users[p[2] + ":" + p[3]] = users.get(p[2] + ":" + p[3], 0) + 1
print(f"SOLVERCOMM node watch {sys.argv[1]}: {samples} samples; another user's process over 20 % on this job's cores: {hits} times {users}; users seen with a busy process anywhere on the node: {len(seen)} (1: ps sees only this user's)")
PY
}

lat before
run ip_n8 8 1 default
run ip_n16 16 1 default
run plain_n16 16 0 default
run ipb_n16 16 1 cores
run ipb_n8 8 1 cores
lat after
for stem in ip_n8 ip_n16 ipb_n16 ipb_n8; do
    python3 "$SRC/mpi_calls_report.py" "$RUNS/$stem" "$RUNS/$stem.out" --top 40 > "$stem.report" 2>&1
    echo "SOLVERCOMM report $stem:"; grep -E "^(RUN|MATCH|CLASS|OWN)" "$stem.report"
done
for stem in ip_n8 ip_n16 plain_n16 ipb_n16 ipb_n8; do
    echo "SOLVERCOMM petsc $stem:"
    grep -E "^(SNESSolve|SNESFunctionEval|VecNorm|VecDot|VecMDot|VecMax|VecReduceComm|VecReduceArith|VecScatterBegin|VecScatterEnd|VecMAXPY|VecCopy) " "$stem.petsc"
done
python3 "$TREE/benchmark/minneopa/solvetime_summary.py" --brief ip_n8.out ip_n16.out plain_n16.out ipb_n16.out ipb_n8.out \
    | grep -E "^(==|   (counts|mean rank|busiest|snes over| +gw =| +eval =))"

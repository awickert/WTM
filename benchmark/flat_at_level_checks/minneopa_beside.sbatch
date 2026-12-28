#!/bin/bash -l
#SBATCH --job-name=fal-beside
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=48gb
#SBATCH --time=2:00:00
# THE LANDMARK'S CASE ON TWO BUILDS AT THE SAME TIME, 8 ranks each, on one node: so that whatever else the shared node
# is doing falls on both alike. minneopa_ab.sbatch ran the builds one after the other, and its runs of the branch
# stalled for 10 to 30 s in single steps (the same solver iterations, the extended FSM's own seconds the same), which
# run-after-run cannot tell from what the node was doing at that moment (jobs 11505861, 11507239). ROUNDS rounds; the
# two start together each round (srun --exact --mem=20G, 8 pinned ranks each: without its own --mem a step takes the
# job's whole memory and the second waits for the first, as in job 11508421, whose runs were one after the other). Per run: wall, the first eight steps' walls, the
# total of the steps, and rank 0's solver and convergence-test seconds.
#     sbatch --output=<dir>/beside-%j.out --export=ALL,BUILDS="base=<tree> new=<tree>",RUNS=<dir> minneopa_beside.sbatch
set -uo pipefail
BUILDS=${BUILDS:?name=tree name=tree}
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
ROUNDS=${ROUNDS:-3}
first=${BUILDS%% *}; ftree=${first#*=}
source "$ftree/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS" || exit 1
echo "BESIDE job $SLURM_JOB_ID, $(hostname), two builds at once, 8 pinned ranks each, rounds $ROUNDS"
for b in $BUILDS; do echo "BESIDE build ${b%%=*} = ${b#*=} $(git -C "${b#*=}" rev-parse HEAD)"; done
"$ftree/benchmark/minneopa/make_config.sh" 3600 "$RUNS" TEMPLATE 5000yr 50yr || exit 1
for round in $(seq 1 "$ROUNDS"); do
  load=$(cut -d' ' -f1 /proc/loadavg)
  for b in $BUILDS; do
    name=${b%%=*}; tree=${b#*=}; stem=${name}_r$round
    sed -e "s|$RUNS/TEMPLATE|$RUNS/$stem|g" "$RUNS/TEMPLATE.yaml" > "$RUNS/$stem.yaml"
    ( cd "$RUNS" && t0=$SECONDS && srun --mpi=pmi2 --exact --mem=20G --cpu-bind=cores -n 8 "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" < /dev/null; echo "$? $((SECONDS - t0))" > "$stem.rc" ) &
  done
  wait
  for b in $BUILDS; do
    stem=${b%%=*}_r$round
    echo "BESIDE $stem exit and wall (s): $(cat "$RUNS/$stem.rc"); load before the round $load; steps $(grep -ac '^STEPTIME' "$RUNS/$stem.out"); first eight steps' walls: $(grep -a '^STEPTIME' "$RUNS/$stem.out" | head -8 | sed -E 's/.*wall=([0-9.]+) .*/\1/' | xargs printf '%.1f '); all steps $(grep -a '^STEPTIME' "$RUNS/$stem.out" | tail -1 | sed -E 's/.*since_first_step=//') s; steps over 8 s: $(grep -a '^STEPTIME' "$RUNS/$stem.out" | sed -E 's/.*wall=([0-9.]+) .*/\1/' | awk '$1 > 8' | wc -l)"
    grep -a "^SOLVETIME rank=0 " "$RUNS/$stem.out" | grep -oE ' (snes|solver|eval|eval_wait|conv|evals)=[0-9.]+' | tr -d '\n' | sed 's/^/    rank 0:/'; echo
  done
done
echo "BESIDE done"

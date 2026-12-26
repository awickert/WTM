#!/bin/bash -l
#SBATCH --job-name=wtm-chaintrace
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=64gb
#SBATCH --time=1:30:00
#
# THE CHAIN OF OVERFLOW IN THE EXTENDED FSM, TRACED (2026-12-26, item 3 of the pre-timing list: the chain floor).
# Section 90's runs again (its configs and owner maps: the DEM watershed on hierarchy ranks, saturated start to
# equilibrium), ranks pinned (srun --cpu-bind=cores, as section 92), on a tree with trial_chain_trace.patch applied
# (not in the model): with WTM_CHAINTRACE=<dir> every rank writes the moments of every evaluation and call of the extended FSM on the
# node's one steady clock (ChainTrace in the patch); chain_trace.py reads them. Arms, in this order:
#   plain_n16     the patched binary, no trace (what the trace costs, and a repeat of section 92's ipb_n16)
#   trace_n16     the same with the trace
#   trace_n8      8 ranks with the trace
#   plain_n16     again
#     sbatch --export=ALL,TREE=<tree with the patch, built here if build/wtm.x is missing>,S90=<section 90's run
#         folder>,RUNS=<folder> agate_chain_trace.sbatch
set -uo pipefail
TREE="${TREE:?the tree with the trial patch}"
S90="${S90:?section 90 run folder (configs, owner maps, network, one-rank run)}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"; cd "$RUNS" || exit 1
echo "CHAINTRACE job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD) + $(git -C "$TREE" diff --stat | tail -1), $(hostname), $(date)"
echo "CHAINTRACE load $(cat /proc/loadavg)"
if [ ! -x "$TREE/build/wtm.x" ]; then
  "$TREE/scripts/build_msi.sh" -j 16 > "$RUNS/build_msi.log" 2>&1
  echo "CHAINTRACE built: exit $? ; $(ls -l --time-style=+%F_%T "$TREE/build/wtm.x" 2>&1 | awk '{print $6, $7}')"
fi
[ -x "$TREE/build/wtm.x" ] || { tail -30 "$RUNS/build_msi.log"; exit 1; }
run() {   # run <stem> <ranks> <trace 0|1>
    local stem=$1 n=$2 tr=$3 t0 code load pre=()
    sed -e "s|$S90/sched_n${n}_r1|$RUNS/$stem|g" "$S90/sched_n${n}_r1.yaml" > "$stem.yaml"
    if [ "$tr" = 1 ]; then mkdir -p "$RUNS/$stem.trace"; pre=(env WTM_CHAINTRACE="$RUNS/$stem.trace"); fi
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    "${pre[@]}" srun --mpi=pmi2 --cpu-bind=cores -n "$n" "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err"; code=$?
    echo "CHAINTRACE $stem exit $code wall $((SECONDS - t0)) s, load before $load after $(cut -d' ' -f1 /proc/loadavg);$(grep -a 'SOLVETIME rank=0 ' "$stem.out" | grep -oE ' (snes|evals)=[0-9.]+' | tr -d '\n')"
    [ "$code" = 0 ] || tail -5 "$stem.err"
    [ "$tr" = 1 ] && du -sh "$RUNS/$stem.trace" | sed 's/^/CHAINTRACE trace size /'
}
# ARMS: stem:ranks:trace, in order (default the four above)
for a in ${ARMS:-plain_n16_r1:16:0 trace_n16:16:1 trace_n8:8:1 plain_n16_r2:16:0}; do
    IFS=: read -r stem n tr <<< "$a"; run "$stem" "$n" "$tr"
done
for f in "$RUNS"/*.out; do
    python3 - "$f" <<'PY'
import sys, numpy as np
rt = [dict(q.split("=") for q in l.split()[1:]) for l in open(sys.argv[1], errors="replace") if l.startswith("RANKTIME rank=")]
if not rt:
    sys.exit()
g = lambda k: np.array([float(r[k]) for r in rt])
res = g("residual")
print(f"CHAINTRACE {sys.argv[1].rsplit('/', 1)[1][:-4]:<14} evaluations {g('evaluations').max():.0f} residual fastest {res.min():.3f} "
      f"median {np.median(res):.3f} slowest {res.max():.3f} (rank {int(np.argmax(res))}) | exchange sum {g('exchange').sum():.3f}, "
      f"lake_out sum {g('lake_out').sum():.3f}, damping_wait sum {g('damping_wait').sum():.3f}")
PY
done
for n in 16 8; do
  [ -d "$RUNS/trace_n$n.trace" ] || continue
  python3 "$TREE/benchmark/minneopa/chain_trace.py" --trace "$RUNS/trace_n$n.trace" --network "$S90/network" \
      --mask "$(grep -a "source:" "$RUNS/trace_n$n.yaml" | sed "s/.*source: '\(.*\)'.*/\1/")/minneopa_t0_mask.tif" \
      --unitwork "$S90/list_n1_r1.out" --owner "$S90/minneopa_owner_$n.tif" 2>&1 | sed "s/^/CHAINTRACE n$n | /"
done

#!/bin/bash -l
#SBATCH --job-name=wtm-chainclocks
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16gb
#SBATCH --time=1:00:00
#
# PER-LAKE CLOCKS ON THE DEM WATERSHED'S UNITS (2026-12-26, the chain floor, option a). Section 90's one-rank run of the
# DEM watershed (list_n1_r1.yaml) on the lake-clocks build (branch lake-clocks, dbaafa7f), once with the extended FSM by turns
# (WTM_WALK_TURNS set: that branch's switch, kept as it is there) and once with per-lake clocks, pinned; each unit's UNITWORK seconds both ways give the ratio
# clocks / turns unit by unit (chain_options.py --clocks reads the two outputs).
#     sbatch --export=ALL,TREE=<lake-clocks build>,S90=<section 90 run folder>,RUNS=<folder> agate_chain_clocks.sbatch
set -uo pipefail
TREE="${TREE:?the lake-clocks build}"; S90="${S90:?section 90 run folder}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"; cd "$RUNS" || exit 1
echo "CHAINCLOCKS job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), load $(cut -d' ' -f1 /proc/loadavg)"
for arm in turns clocks; do
    sed -e "s|$S90/list_n1_r1|$RUNS/$arm|g" "$S90/list_n1_r1.yaml" > "$arm.yaml"
    pre=(); [ "$arm" = turns ] && pre=(env WTM_WALK_TURNS=1)
    t0=$SECONDS
    "${pre[@]}" srun --mpi=pmi2 --cpu-bind=cores -n 1 "$TREE/build/wtm.x" "$arm.yaml" > "$arm.out" 2> "$arm.err"; code=$?
    echo "CHAINCLOCKS $arm exit $code wall $((SECONDS - t0)) s; $(grep -a '^RANKTIME' "$arm.out" | grep -oE ' (evaluations|efsm|walk)=[0-9.]+' | tr -d '\n'); units $(grep -acE '^(EFSMUNIT|UNITWORK) ' "$arm.out")"
    [ "$code" = 0 ] || tail -5 "$arm.err"
done

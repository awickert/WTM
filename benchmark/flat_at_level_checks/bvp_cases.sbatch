#!/bin/bash -l
#SBATCH --job-name=fal-bvpcases
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=1:00:00
# Chosen cases of tests/bvp_equals_equilibrium (compare.py --cases), at LEVEL (tight, or all for the ladder), on TREE,
# the work kept in OUT. WHOLE=1: the suite's own run.sh instead (every case, with its verdicts).
#     sbatch --output=<dir>/bvpcases-%j.out --export=ALL,TREE=<tree>,OUT=<dir>,CASES=a:b:c,LEVEL=all bvp_cases.sbatch
# (CASES separated by colons: sbatch --export splits values at commas.)
set -u
[ -n "${TREE:-}" ] && [ -n "${OUT:-}" ] || { echo "TREE and OUT needed"; exit 1; }
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
export OMP_NUM_THREADS=1
echo "BVPCASES job ${SLURM_JOB_ID:-none} tree $TREE $(git rev-parse HEAD); changed against it: $(git diff --stat | tail -1)"
cd tests/bvp_equals_equilibrium || exit 1
if [ "${WHOLE:-0}" = 1 ]; then
  WTM_KEEP=1 ./run.sh "$TREE/build/wtm.x"; echo "BVPCASES run.sh exit $?"
  exit 0
fi
python3 make_inputs.py > /dev/null || exit 1
mkdir -p "$OUT" || exit 1
python3 compare.py "$TREE/build/wtm.x" "$OUT" --cases "$(echo "${CASES:?}" | tr ':' ',')" --level "${LEVEL:-tight}"
echo "BVPCASES compare.py exit $?"

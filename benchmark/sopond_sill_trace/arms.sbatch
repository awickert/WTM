#!/bin/bash -l
#SBATCH --job-name=sopond
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16gb
#SBATCH --time=1:00:00
# TREE (a built tree), TOOLS (the directory holding arm.sh), OUT (a work dir), ARMS (a file: one arm a line, the
# arguments of arm.sh after <tree> <out>; a leading NAME=value sets the arm's environment, as INPUTS= or REGION=).
# Up to 8 arms beside each other, one rank each, pinned.
set -u
[ -n "${TREE:-}" ] && [ -n "${OUT:-}" ] && [ -n "${ARMS:-}" ] && [ -n "${TOOLS:-}" ] || { echo "TREE, TOOLS, OUT and ARMS needed"; exit 1; }
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
echo "tree $TREE $(git rev-parse HEAD)"
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
[ -f tests/sequential_outlet/inputs/sopond_t1_topography.tif ] || (cd tests/sequential_outlet && python3 make_inputs.py > /dev/null)   # made once: jobs beside each other read them
while read -r line; do
  [ -n "$line" ] || continue
  eval "set -- $line"
  envs=()
  while [[ "${1:-}" == [A-Z]*=* ]]; do envs+=("$1"); shift; done
  srun -n1 --cpu-bind=cores --exact env "${envs[@]}" bash "$TOOLS/arm.sh" "$TREE" "$OUT" "$@" &
done < "$ARMS"
wait
echo done

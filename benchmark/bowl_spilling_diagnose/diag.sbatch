#!/bin/bash -l
#SBATCH --job-name=bowldiag
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=3:00:00
# TREE (the built tree), OUT (a work dir), and ARGS1 / ARGS2: one diag.py run each, "<region> [options]", run beside
# each other, one rank each, pinned. Each writes $OUT/<label>.txt.
set -u
[ -n "${TREE:-}" ] && [ -n "${OUT:-}" ] || { echo "TREE and OUT needed"; exit 1; }
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
echo "tree $TREE $(git rev-parse HEAD)"
cd tests/bvp_equals_equilibrium || exit 1
python3 make_inputs.py > /dev/null
python3 ../../benchmark/bowl_spilling_diagnose/make_L.py inputs 0.01 001
python3 ../../benchmark/bowl_spilling_diagnose/make_L.py inputs 0.02 002
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
i=0
for args in "${ARGS1:-}" "${ARGS2:-}"; do
  [ -n "$args" ] || continue
  i=$((i + 1))
  label=$(echo "$args" | tr ' /' '__' | tr -s '_')
  srun -n1 --cpu-bind=cores --exact python3 ../../benchmark/bowl_spilling_diagnose/diag.py "$TREE/build/wtm.x" "$OUT/$label" $args > "$OUT/$label.txt" 2>&1 &
done
wait
echo done

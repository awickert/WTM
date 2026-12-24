#!/bin/bash -l
#SBATCH --job-name=wtm-flags-tests
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=32gb
#SBATCH --time=3:00:00
#SBATCH --output=flags-tests-%j.out
#
# DO THE TESTS HOLD UNDER ANOTHER SET OF COMPILER FLAGS (results.txt, section 62)? For each build-<arm> of
# agate_flags_ab.sbatch: the unit level, then tests/check.sh for each model over the areas golden, coupling, budget
# and mpi. Arm a (today's flags) goes last, to say whether a suite that failed fails there as well.
#     sbatch --export=ALL,ARMS="v3nme v3nofma a" benchmark/minneopa/agate_flags_tests.sbatch
set -uo pipefail
ROOT="${ROOT:-$HOME/models/WTM-cellpass}"
ARMS="${ARMS:-v3nme v3nofma a}"
source "$ROOT/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
cd "$ROOT"
echo "FLAGSTEST node $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), commit $(git rev-parse --short HEAD)"
for arm in $ARMS; do
  export WTM="$ROOT/build-$arm/wtm.x" TDMDA="$ROOT/build-$arm/test_dmda.x"
  for model in new old; do
    echo "FLAGSTEST ===== arm $arm, model $model"
    tests/check.sh --model $model -j 3 golden coupling budget mpi; echo "FLAGSTEST arm $arm model $model exit $?"
  done
done

#!/bin/bash -l
#SBATCH --job-name=bvplim-fixture
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=0:30:00
# THE SIZE OF THE LAKESHORE LIMIT ON THE FIXTURE bowl_spilling_flat_sill (tests/bvp_equals_equilibrium), on TREE's build,
# at the suite's tight level: the BVP against the settled time run with the lake given four ways. The suite's own case
# is the last; the other three are NOT cases of the suite (they differ from the time run by the limit itself) and are
# run here through compare.py's own function, so each is made exactly as a case is made:
#   flat_sill_wet        raster:wet       the cells with water above their ground held; the 7 cells of the level ground free
#   flat_sill_atground   raster:atground  every settled cell at or above its ground held; no give
#   flat_sill_spill      spill            the 7 cells held at the lake's level (the arm retired 2026-12-29)
#   bowl_spilling_flat_sill_atground_sheet   raster:atground and the time run's give added to those cells' precipitation
#     sbatch --output=<OUT>/fixture-%j.out --export=ALL,TREE=<built tree>,OUT=<dir> fixture_arms.sbatch
set -u
[ -n "${TREE:-}" ] && [ -n "${OUT:-}" ] || { echo "TREE and OUT needed"; exit 1; }
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
export OMP_NUM_THREADS=1
echo "FIXTURE job ${SLURM_JOB_ID:-none} tree $TREE $(git rev-parse HEAD) src diff '$(git diff --stat -- src | tail -1)'"
cd tests/bvp_equals_equilibrium || exit 1
python3 make_inputs.py > /dev/null || exit 1
mkdir -p "$OUT/fixture" || exit 1
python3 - "$TREE/build/wtm.x" "$OUT/fixture" <<'PY'
import argparse, os, sys
sys.path.insert(0, os.getcwd())
import compare as C
a = argparse.Namespace(wtm=sys.argv[1], work=sys.argv[2], mpirun="mpirun")
inputs = os.path.join(C.HERE, "inputs")
R = "bowl_spilling_flat_sill"
cases = [dict(name="flat_sill_wet", region=R, lakes=True, bvp_lakes="raster:wet"),
         dict(name="flat_sill_atground", region=R, lakes=True, bvp_lakes="raster:atground"),
         dict(name="flat_sill_spill", region=R, lakes=True, bvp_lakes="spill"),
         next(c for c in C.CASES if c["name"] == "bowl_spilling_flat_sill_atground_sheet")]
for c in cases:
    C.one(a, inputs, c, "tight", C.LEVELS["tight"])
PY
echo "FIXTURE done"

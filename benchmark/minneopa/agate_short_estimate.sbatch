#!/bin/bash -l
#SBATCH --job-name=wtm-short-est
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16gb
#SBATCH --time=1:00:00
#
# HOW MANY RANKS FROM THE FIRST FEW STEPS (2026-12-26; Andy: "landscapes that might take 6 months to properly run. If
# you're able to make the estimation within a few time steps, great. But otherwise, a good guess is better than
# nothing."). One rank, the cell-list solve, section 79's config with the defaults of the tree, saturated start, stopped
# after each TOTAL of TOTALS (seconds; about 1, 3 and 10 steps of the step path, STEP's: by default 60 days growing by
# up to 2 a step, with STEP=old 20 days growing by up to 1.5). suggest_ranks.py is then run
# on each short run's EFSMUNIT lines, to be read against its answer from the full run (FULL, a one-rank run's .out).
#     sbatch --export=ALL,TREE=<built tree>,TOOLS=<tree>,RUNS=<folder>,FULL=<one-rank run .out> \
#         benchmark/minneopa/agate_short_estimate.sbatch
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0, for
# comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
TREE="${TREE:?a built tree}"; TOOLS="${TOOLS:-$TREE}"; FULL="${FULL:?the full one-rank run .out}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
INPUTS=${INPUTS:-inputs_3600_dem_outlet}
IN=$TOOLS/benchmark/minneopa/$INPUTS
source "$TOOLS/scripts/msi_env.sh" test
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
if [ "$STEP" = old ]; then
    TOTALS=${TOTALS:-1728000 8208000 195840000}     # about 1, 3 and 10 steps of 20 days growing by 1.5
else
    TOTALS=${TOTALS:-5184000 36288000 5303232000}   # 1, 3 and 10 steps of 60 days growing by 2, if none is cut
fi
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
echo "SHORT job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), tools $(git -C "$TOOLS" rev-parse --short HEAD), $(hostname), $INPUTS; $STEP_SAYS; TOTALS $TOTALS"
"$TOOLS/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
SR="$TOOLS/benchmark/region_partition/suggest_ranks.py"
for total in $TOTALS; do
    stem="short_${total}s"
    "$TOOLS/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" "${total}s" "${total}s" regions ""
    sed -i -e "s|/inputs_3600_basin'|/$INPUTS'|" "$RUNS/$stem.yaml"
    step_path "$RUNS/$stem.yaml" || exit 1
    t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n 1 "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "SHORT $stem exit $code wall $((SECONDS - t0)) s;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (attempts|evals)=[0-9.]+' | tr -d '\n')"
    [ "$code" = 0 ] || { tail -5 "$RUNS/$stem.err"; continue; }
    python3 "$SR" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" --unitwork "$RUNS/$stem.out" \
        --name "$stem" --ranks 1 2 4 8 16 32 64 | grep -E "per evaluation|RULE|CURVE|KNEE" | sed "s/^/SHORT $stem: /"
done
python3 "$SR" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" --unitwork "$FULL" \
    --name full --ranks 1 2 4 8 16 32 64 | grep -E "per evaluation|RULE|CURVE|KNEE" | sed "s/^/SHORT full: /"

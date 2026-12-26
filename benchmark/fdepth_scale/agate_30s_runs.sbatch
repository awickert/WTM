#!/bin/bash -l
#SBATCH --job-name=fdepth-30s-runs
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=24gb
#SBATCH --time=3:00:00
# CALLAGHAN'S 30" CALIBRATION CARRIED DOWN TO 31 m: does the water table follow? Minneopa with its outlet, a 100,
# b 150, fmin 2.5, runs as agate_minneopa_runs.sbatch's (saturated start, catchment_boundary, error_tol 1.0):
#   c30s   the 30" grid (minneopa_block_inputs.py 30, 19 x 43 blocks of the 3600 inputs), f from its own slope: the
#          calibrated model at its own grid
#   f_dir  3600 (31 x 22 m), f from each cell's own slope with the 30" constants (what the model does now)
#   f_uni  3600, every cell its 30" cell's f (fdepth_from_30s.py --rule uniform)
#   f_dist 3600, the 30" cell's f shared out by the cells' own slopes, the mean of T at 1.5 m kept (the rule)
# Each 3600 run's 30 x 30 means against the 30" run (minneopa_compare_runs.py, K 30).
#     sbatch --output=$G/fdepth_scale/runs30s-%j.out benchmark/fdepth_scale/agate_30s_runs.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale; RUNS=$O/runs/$SLURM_JOB_ID; M=$ROOT/benchmark/minneopa; F=$ROOT/benchmark/fdepth_scale
I36=$M/inputs_3600_basin_outlet_1m; V=$O/variants30s
cd "$ROOT"
source scripts/msi_env.sh test >/dev/null
export OMP_NUM_THREADS=1
echo "node $(hostname); source $(git rev-parse --short HEAD)"
mkdir -p "$RUNS" "$V"
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
links() { mkdir -p "$2"; for f in "$1"/*.tif; do [ "${f##*/}" = minneopa_t0_slope.tif ] || ln -sfn "$f" "$2/"; done; }
step python3 "$F/minneopa_block_inputs.py" "$I36" "$V/inputs_120" 30 || exit 1
step python3 "$F/fdepth_from_30s.py" "$V/inputs_120/minneopa_t0_topography.tif" "$V/inputs_120/minneopa_t0_slope.tif" \
    --one-latitude 44.1 || exit 1
links "$I36" "$V/inputs_3600_uni"; links "$I36" "$V/inputs_3600_dist"
step python3 "$F/fdepth_from_30s.py" "$I36/minneopa_t0_topography.tif" "$V/inputs_3600_uni/minneopa_t0_slope.tif" \
    --rule uniform --one-latitude 44.1 || exit 1
step python3 "$F/fdepth_from_30s.py" "$I36/minneopa_t0_topography.tif" "$V/inputs_3600_dist/minneopa_t0_slope.tif" \
    --rule distributed --one-latitude 44.1 || exit 1

run() {   # run <cpd> <stem> <inputs folder>
    local cpd=$1 stem=$2 in=$3
    "$M/make_config.sh" "$cpd" "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|$M/inputs_$cpd'|$in'|" -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" \
           -e "s|^    a: 200$|    a: 100   # Callaghan et al. (2025) App. E13|" -e "s|^    fmin: 2$|    fmin: 2.5|" "$RUNS/$stem.yaml"
    grep -q "^    a: 100 " "$RUNS/$stem.yaml" && grep -q "^    fmin: 2.5$" "$RUNS/$stem.yaml" && grep -q "source: '$in'" "$RUNS/$stem.yaml" \
        || { echo "$stem: config not set"; return 1; }
    local t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); local code=$?
    echo "RUN $stem ($cpd, $in) exit $code wall $((SECONDS - t0)) s; $(tail -1 "$RUNS/$stem.txt" | cut -c1-100)"
    [ $code = 0 ] || { tail -5 "$RUNS/$stem.out"; tail -5 "$RUNS/$stem.err"; }
}
run 120 c30s "$V/inputs_120"
run 3600 f_dir "$I36"
run 3600 f_uni "$V/inputs_3600_uni"
run 3600 f_dist "$V/inputs_3600_dist"
for fine in f_dir f_uni f_dist; do
    CR=$RUNS/compare_$fine; mkdir -p "$CR"
    for f in "$RUNS"/c30s_*yr.tif; do ln -sfn "$f" "$CR/c_M0_${f##*/c30s_}"; done
    for f in "$RUNS"/${fine}_*yr.tif; do ln -sfn "$f" "$CR/f_M0_${f##*/${fine}_}"; done
    echo "COMPARE the 30\" run (c_M0) against $fine (f_M0):"
    python3 "$F/minneopa_compare_runs.py" "$CR" "$CR" "$I36" "$V/inputs_120" 30 | grep -E "^(cells|FINE f_M0|c_M0 )"
done

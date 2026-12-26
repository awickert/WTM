#!/bin/bash -l
#SBATCH --job-name=fdepth-runs
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=24gb
#SBATCH --time=4:00:00
# DOES A WAY OF CONVERTING f KEEP THE MODEL'S ANSWER WHEN THE GRID CHANGES? Minneopa Creek with its outlet, to
# equilibrium from a saturated start, as agate_outlet.sbatch's rectangle run (catchment_boundary, 20-day first step,
# error_tol 1.0: only the settled state is wanted), at 3600 cells per degree (about 31 x 22 m) and at 1200 (93 x 67 m),
# the second 3 x 3 of the first, with the slope inputs of minneopa_slope_variants.py:
#   3600: M0 (its own slope), M1 (30" slope)        1200: M0, M1, M2a (beta of this terrain), M2b (beta of Salta), M3, M4
# Then minneopa_compare_runs.py: each 1200 run against the 3 x 3 mean of the 3600 run it should reproduce.
#     sbatch --export=ALL,BETA_HERE=<b>,BETA_OTHER=<b> --output=$G/fdepth_scale/runs-%j.out \
#         benchmark/fdepth_scale/agate_minneopa_runs.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale; RUNS=$O/runs/$SLURM_JOB_ID; M=$ROOT/benchmark/minneopa
BETA_HERE=${BETA_HERE:?}; BETA_OTHER=${BETA_OTHER:?}
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalwarp --version)"
B=$(dirname "$(command -v gdalwarp)")
export GDALBIN=$ROOT/gdal-module   # the module's tools, each in the module's environment (agate_dem_true_average.sbatch)
mkdir -p "$GDALBIN" "$RUNS"
for t in gdalwarp gdalbuildvrt gdaltransform; do
    printf '#!/bin/bash\nexec env -u PROJ_DATA PROJ_NETWORK=OFF PROJ_LIB=%q GDAL_DATA=%q LD_LIBRARY_PATH=%q %q "$@"\n' \
        "${PROJ_LIB:-}" "${GDAL_DATA:-}" "${LD_LIBRARY_PATH:-}" "$B/$t" > "$GDALBIN/$t"
    chmod +x "$GDALBIN/$t"
done
if [ ! -x build/wtm.x ]; then
    mkdir -p build && ( cd build && CXX=mpicxx CC=mpicc cmake -DCMAKE_BUILD_TYPE=Release -DUSE_GDAL=ON .. > ../build_fdepth.log 2>&1 \
        && make -j 8 wtm.x >> ../build_fdepth.log 2>&1 ) || { tail -30 build_fdepth.log; exit 1; }
fi
source scripts/msi_env.sh test >/dev/null
export PROJ_NETWORK=OFF OMP_NUM_THREADS=1
step() { local t0=$SECONDS; echo "=== $*"; "$@"; local c=$?; echo "=== exit $c, wall $((SECONDS - t0)) s"; return $c; }
D=$O/mdata; mkdir -p "$D"
ln -sfn "$G/dem_watershed/tiles" "$D/3DEP_1m_MN_RiverEast_B23"; cp -n "$G/dem_watershed/huc10_0702000709.geojson" "$D/"
[ -d "$M/inputs_1200_basin_outlet_1m" ] || MINNEOPA_DATA=$D step python3 "$M/make_inputs.py" 1200 outlet || exit 1
V=$O/variants
step python3 benchmark/fdepth_scale/minneopa_slope_variants.py "$M/inputs_3600_basin_outlet_1m" "$M/inputs_1200_basin_outlet_1m" \
    "$V" "$BETA_HERE" "$BETA_OTHER" || exit 1

run() {   # run <cpd> <stem> <inputs folder>
    local cpd=$1 stem=$2 in=$3
    "$M/make_config.sh" "$cpd" "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|$M/inputs_$cpd'|$in'|" -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" "$RUNS/$stem.yaml"
    grep -q "source: '$in'" "$RUNS/$stem.yaml" || { echo "$stem: the inputs were not set"; return 1; }
    local t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); local code=$?
    echo "RUN $stem ($cpd, $in) exit $code wall $((SECONDS - t0)) s"; tail -2 "$RUNS/$stem.txt"
    [ $code = 0 ] || { tail -5 "$RUNS/$stem.out"; tail -5 "$RUNS/$stem.err"; }
}
run 1200 c_M0  "$M/inputs_1200_basin_outlet_1m"
run 1200 c_M1  "$V/inputs_1200_M1"
run 1200 c_M2a "$V/inputs_1200_M2a"
run 1200 c_M2b "$V/inputs_1200_M2b"
run 1200 c_M3  "$V/inputs_1200_M3"
run 1200 c_M4  "$V/inputs_1200_M4"
run 3600 f_M0  "$M/inputs_3600_basin_outlet_1m"
run 3600 f_M1  "$V/inputs_3600_M1"
step python3 benchmark/fdepth_scale/minneopa_compare_runs.py "$RUNS" "$M/inputs_3600_basin_outlet_1m" "$M/inputs_1200_basin_outlet_1m"

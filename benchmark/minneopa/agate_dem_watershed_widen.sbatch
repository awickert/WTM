#!/bin/bash
#SBATCH --job-name=wtm-demwiden
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# One widening of the box for the Minneopa outlet's DEM watershed (dem_watershed_widen.py; its header says what is done).
# sbatch --output=<dir>/demwiden-%j.out agate_dem_watershed_widen.sbatch <name> <cells W> <E> <S> <N> <tile dir> [...]
# The GDAL is the module's (as in agate_dem_watershed_wide.sbatch, whose warp of make_inputs.py's box gave its raster to the
# bit); python is wtmtest's. watershed_of_outlet.x is built by agate_dem_watershed.sbatch.
# CAUTION (2026-12-26): the module's gdalwarp runs here under wtmtest's environment (PROJ_NETWORK=ON, its own PROJ_DATA),
# which moves UTM 15N to EPSG:4326 about 0.2 m away from the module's own (agate_dem_true_average.sbatch, job 11223389).
# The boxes of 2026-12-25 were made so. agate_dem_true_average.sbatch runs the widening in the module's environment.
set -uo pipefail
GROUP=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$GROUP/WTM-demshed}
NAME=$1; shift
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD); $(gdalwarp --version)"
export GDALBIN=$(dirname "$(command -v gdalwarp)")
source scripts/msi_env.sh test >/dev/null
t0=$(date +%s.%N)
python3 benchmark/minneopa/dem_watershed_widen.py "$ROOT/build-region/watershed_of_outlet.x" "$GROUP/dem_watershed/$NAME" "$@"
echo "dem_watershed_widen.py: exit $?; wall $(echo "$(date +%s.%N) - $t0" | bc) s"

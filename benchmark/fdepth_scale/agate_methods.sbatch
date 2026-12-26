#!/bin/bash
#SBATCH --job-name=fdepth-methods
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# fdepth_methods.py on the base DEMs of agate_slope_scaling.sbatch (job 11227614): Minneopa 10 m to 30 and 90 m, the
# calibration grid 1 km; Salta 0.4" to 1.2" and 3.6", the calibration grid 30" (Fan's). The two betas are the median
# slope's power-law exponents between about 100 m and about 1 km of the two terrains (scaling.csv): Minneopa 90 m to
# 1 km 0.605, Salta 3.6" to 30" 0.382; each terrain is given its own and the other's.
#     sbatch --output=$G/fdepth_scale/methods-%j.out benchmark/fdepth_scale/agate_methods.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale
cd "$ROOT"
source scripts/msi_env.sh test >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD)"
python3 benchmark/fdepth_scale/fdepth_methods.py "$O/minneopa" "$O/methods_minneopa" 3,9 100 0.605 0.382
python3 benchmark/fdepth_scale/fdepth_methods.py "$O/salta" "$O/methods_salta" 3,9 75 0.382 0.605

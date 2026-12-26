#!/bin/bash -l
#SBATCH --job-name=fdepth-asweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=24gb
#SBATCH --time=4:00:00
# WHAT a DOES A COARSE GRID NEED TO KEEP THE 31 m RUN'S WATER TABLE? Every way of setting f from slope left the coarse
# Minneopa tables too high beyond about 100 m (job 11230072), and f = fT a / (1 + b s) cannot exceed fT a. So: the
# model grid's own slope (M0), b 150 and fmin 2 as before, and a swept, at 1200, 600, 300, 150 and 100 cells per degree
# (the grids where make_inputs.py's box holds whole cells), each run as agate_minneopa_runs.sbatch's and compared with
# the 3600 run of job 11228200 (a 200) by minneopa_compare_runs.py.
#     sbatch --output=$G/fdepth_scale/asweep-%j.out benchmark/fdepth_scale/agate_a_sweep.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=$G/WTM-fdepth; O=$G/fdepth_scale; RUNS=$O/runs/$SLURM_JOB_ID; M=$ROOT/benchmark/minneopa
FINE_RUNS=${FINE_RUNS:-$O/runs/11228200}
AS=${AS:-150 200 250 300 400 600 800 1200}
CPDS=${CPDS:-1200 600 300 150 100}
cd "$ROOT"
source scripts/msi_env.sh test >/dev/null
export OMP_NUM_THREADS=1
echo "node $(hostname); source $(git rev-parse --short HEAD); a: $AS; cpd: $CPDS; fine runs $FINE_RUNS"
mkdir -p "$RUNS"
for C in $CPDS; do
    K=$((3600 / C)); IN=$M/inputs_${C}_basin_outlet_1m
    [ -d "$IN" ] || { echo "no $IN"; exit 1; }
    for A in $AS; do
        stem=c${C}_a$A
        "$M/make_config.sh" "$C" "$RUNS" "$stem" 5000yr 50yr
        sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
               -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
               -e "s|$M/inputs_$C'|$IN'|" -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" \
               -e "s|^    a: 200$|    a: $A|" "$RUNS/$stem.yaml"
        grep -q "^    a: $A$" "$RUNS/$stem.yaml" && grep -q "source: '$IN'" "$RUNS/$stem.yaml" || { echo "$stem: config not set"; exit 1; }
        t0=$SECONDS
        ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
        echo "RUN $stem exit $code wall $((SECONDS - t0)) s; $(tail -1 "$RUNS/$stem.txt" | cut -c1-120)"
        CR=$RUNS/compare_$stem; mkdir -p "$CR"
        for f in "$RUNS"/${stem}_*yr.tif; do ln -sfn "$f" "$CR/c_M0_${f##*/${stem}_}"; done
        python3 benchmark/fdepth_scale/minneopa_compare_runs.py "$CR" "$FINE_RUNS" "$M/inputs_3600_basin_outlet_1m" "$IN" "$K" \
            | grep -E "^c_M0 .* vs .* of f_M0" | sed "s|^c_M0|SWEEP cpd $C a $A:|"
    done
done

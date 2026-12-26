#!/bin/bash -l
#SBATCH --job-name=fdepth-conserve
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=24gb
#SBATCH --time=6:00:00
# WHAT CONSERVES BOTH THE WATER-TABLE ELEVATION AND THE WATER HELD (Andy, 2026-12-26)? Minneopa, runs as
# agate_a_sweep.sbatch's, with the model binary of every earlier arm (916727cb, kept as tools/wtm-916727cb.x):
#   1. DEPRESSIONS: minneopa_depressions.py on every grid (fill volume from the outlet), with the settled runs on it
#   2. a x b at 600 and 300 cells per degree (M0 slope, fmin 2) against the 31 m run (job 11228200, a 200)
#   3. finer than the calibration: 3600 with a 50, 25, 12.5 (fmin 2.5) and 12.5 with fmin 0.5, b 150, against the 30"
#      run of job 11231947 (Callaghan's 100/150/2.5)
# Every comparison by minneopa_water_held.py (head and water held, by band).
#     sbatch --output=$G/fdepth_scale/conserve-%j.out $G/fdepth_scale/tools/agate_conserve.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm; O=$G/fdepth_scale; T=$O/tools
ROOT=$G/WTM-fdepth; M=$ROOT/benchmark/minneopa; RUNS=$O/runs/$SLURM_JOB_ID; X=$T/wtm-916727cb.x
I36=$M/inputs_3600_basin_outlet_1m; F=$O/runs/11228200; C30=$O/runs/11231947; I120=$O/variants30s/inputs_120
source $ROOT/scripts/msi_env.sh test >/dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "node $(hostname); binary $X; tools $(ls $T)"
snap() { ls "$1"/"$2"_[0-9]*yr.tif | sort | tail -1; }
held() { python3 "$T/minneopa_water_held.py" "$(snap "$1" "$2")" "$3" "$1/$2.txt" "$(snap "$4" "$5")" "$6" "$4/$5.txt" "$7" 0.01 "$8"; }
run() {   # run <cpd> <stem> <inputs> <a> <b> <fmin>
    local cpd=$1 stem=$2 in=$3
    "$M/make_config.sh" "$cpd" "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|$M/inputs_$cpd'|$in'|" -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" \
           -e "s|^    a: 200$|    a: $4|" -e "s|^    b: 150$|    b: $5|" -e "s|^    fmin: 2$|    fmin: $6|" "$RUNS/$stem.yaml"
    grep -q "^    a: $4$" "$RUNS/$stem.yaml" && grep -q "^    b: $5$" "$RUNS/$stem.yaml" && grep -q "^    fmin: $6$" "$RUNS/$stem.yaml" \
        && grep -q "source: '$in'" "$RUNS/$stem.yaml" || { echo "$stem: config not set"; return 1; }
    local t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 "$X" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); local code=$?
    echo "RUN $stem exit $code wall $((SECONDS - t0)) s"
}
echo "=== 1. DEPRESSIONS"
python3 $T/minneopa_depressions.py $I36 "$(snap $F f_M0)" "$(snap $C30 f_dir)" "$(snap $C30 f_uni)"
python3 $T/minneopa_depressions.py $M/inputs_1200_basin_outlet_1m "$(snap $F c_M0)" "$(snap $O/runs/11231084 c1200_a220 2>/dev/null || true)"
for C in 600 300 150 100; do python3 $T/minneopa_depressions.py $M/inputs_${C}_basin_outlet_1m "$(snap $O/runs/11230072 c${C}_M0)"; done
python3 $T/minneopa_depressions.py $I120 "$(snap $C30 c30s)"
echo "=== 2. a x b"
for C in 600 300; do K=$((3600 / C)); IN=$M/inputs_${C}_basin_outlet_1m
    for B in 300 600; do for A in 400 800 1600 3200; do
        run $C c${C}_a${A}_b$B $IN $A $B 2 && held $RUNS c${C}_a${A}_b$B $IN $F f_M0 $I36 $K "$C a$A b$B vs f_M0" | grep -E "^(===|COMPARED)"
    done; done
done
echo "=== 3. 3600 against the 30\" run"
for AF in "50 2.5" "25 2.5" "12.5 2.5" "12.5 0.5"; do set -- $AF
    s=f_a${1}_fmin$2; run 3600 $s $I36 $1 150 $2 && held $C30 c30s $I120 $RUNS $s $I36 30 "30s vs 3600 a$1 fmin$2"
done

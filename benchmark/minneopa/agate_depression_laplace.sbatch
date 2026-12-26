#!/bin/bash -l
#SBATCH --job-name=wtm-deplap
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32gb
#SBATCH --time=6:00:00
#
# THE DEPRESSION LAPLACE STARTS AGAINST SATURATED AND 2 m BELOW (2026-12-26). The 30 m DEM watershed
# (inputs_3600_dem_outlet_1m) to equilibrium from each start of STARTS (depression_laplace.py's start_<variant>.tif),
# from saturated (first and last, the two compared for the node's noise) and from 2 m below the ground, one after another
# on one node. Every run as agate_coarse_spinup.sbatch makes it (section 90's config: make_config.sh 3600 ... regions
# <owner map>, then dt 20 days, error_tol 1.0, dev.fill_spill_merge false), 8 hierarchy ranks (OWNERS, by default job
# 11228513's map of the same network), srun --cpu-bind=cores.
#     sbatch --output=<dir>/deplap-%j.out --export=ALL,TOOLS=<clone>,RUNS=<folder>,STARTS=<folder>[,BUILD=<clone>] \
#         benchmark/minneopa/agate_depression_laplace.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
BUILD=${BUILD:-$G/WTM-962871db}
TOOLS=${TOOLS:?the clone with the scripts and the inputs}
STARTS=${STARTS:?the folder with start_<variant>.tif}
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
OWNERS=${OWNERS:-$G/coarse_spinup/runs/11228513/g3600/minneopa_owner_8.tif}
ARMS=${ARMS:-}
N=8
BIND=${BIND:-cores}
M=$TOOLS/benchmark/minneopa
IN=$M/inputs_3600_dem_outlet_1m
source "$TOOLS/scripts/msi_env.sh" test >/dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "DEPLAP job $SLURM_JOB_ID, build $(git -C "$BUILD" rev-parse --short HEAD), tools $(git -C "$TOOLS" rev-parse --short HEAD), $(hostname), $N ranks, cpu-bind $BIND, owners $OWNERS, starts $STARTS"
run() {   # run <stem> <start: saturated or a raster>
    local stem=$1 start=$2 load t0 code
    "$M/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$OWNERS"
    sed -i -e "s|/inputs_3600_basin'|/inputs_3600_dem_outlet_1m'|" "$RUNS/$stem.yaml"
    # NEWCFG=1: make_config.sh's own step path (from 5542e5f4: 60-day first step, grow 2, error_tol left out = 0.5);
    # otherwise section 90's edits, as job 11228513 made them (for builds before 6896f593, which refuses fill_spill_merge)
    [ "${NEWCFG:-0}" = 1 ] || sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^dev:|dev:\n  fill_spill_merge: false   # as runs will go|" "$RUNS/$stem.yaml"
    [ "$start" = saturated ] || sed -i -e "s|^  initial_water_table: saturated.*|  initial_water_table: '$start'   # the start of this arm|" "$RUNS/$stem.yaml"
    grep -q "/inputs_3600_dem_outlet_1m'" "$RUNS/$stem.yaml" || { echo "DEPLAP $stem: the inputs are not set"; exit 1; }
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$N" "$BUILD/build/wtm.x" "$stem.yaml" < /dev/null > "$stem.out" 2> "$stem.err" ); code=$?
    echo "DEPLAP $stem exit $code wall $((SECONDS - t0)) s, load before $load, start $start;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (run|stepping|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged" "$RUNS/$stem.out" | head -1 | sed 's/^/    /'
    # the lake units that cost most, and their shedding writes
    grep -aE "^(UNITWORK|EFSMUNIT) " "$RUNS/$stem.out" | awk '{for(i=1;i<=NF;i++) if($i ~ /^seconds=/){split($i,s,"="); print s[2], $0}}' \
        | sort -gr | head -3 | cut -d' ' -f2- | sed 's/^/    top unit: /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
python3 "$M/handdown.py" --below=2 "$IN" "$RUNS/start_below2.tif"
if [ -z "$ARMS" ]; then
    ARMS="sat_r1=saturated"
    for f in "$STARTS"/start_*.tif; do s=$(basename "$f" .tif); ARMS="$ARMS ${s#start_}=$f"; done
    ARMS="$ARMS below2=$RUNS/start_below2.tif sat_r2=saturated"
fi
for arm in $ARMS; do run "fine_${arm%%=*}" "${arm#*=}"; done
echo "DEPLAP settle times, shares of fine_sat_r1's whole change:"
python3 "$M/settle_time.py" --scale="$RUNS/fine_sat_r1.out" "$RUNS"/fine_*.out
python3 "$M/depression_laplace_compare.py" --runs "$RUNS" --starts "$STARTS" --inputs "$IN" --ref fine_sat_r1 --start "below2=$RUNS/start_below2.tif"

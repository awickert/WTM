#!/bin/bash -l
#SBATCH --job-name=fal-minneopa
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32gb
#SBATCH --time=4:00:00
# MINNEOPA CREEK HUC-10 AT 30 m, THE LANDMARK'S CASE (benchmark/minneopa/inputs_3600, 321,763 land cells, model:
# fully_coupled, from saturation to equilibrium, 8 ranks; results.txt section 9), ON TWO BUILDS. The config is
# benchmark/minneopa/make_config.sh's of the FIRST build's tree (3600, 5000yr, 50yr: the defaults of today, rectangles),
# the same file for both. ROUNDS rounds, the builds alternated within a round on one node, ranks pinned to cores.
# Per run: wall, the node's load before it, steps, the solver's lines (SOLVETIME rank 0, residual evaluations, solves
# not converged), every rank's EFSMTIME line (sheet_starts, sheet_steps, sheet_declined), and the run log's last
# budget residual over its recharge. Then the first round's settled tables against each other (minneopa_diff.py).
# Each run is 1 to 3 minutes; the model writes its restart file at every report.
#     sbatch --output=<dir>/minneopa-%j.out --export=ALL,BUILDS="base=<tree> new=<tree>",RUNS=<dir>,SCRIPTS=<dir of this file> minneopa_ab.sbatch
# THE CUT THE RULE OF 2026-12-25 WAS WRITTEN FOR (results.txt section 83: the HUC-10 on a list of its own cells, cut
# into 4 drainage regions; one solve stopped at the iteration cap). OWNERS=<owner map of that job> makes the config
# make_config.sh's `regions` one (inputs_3600_basin, boundaries.land: catchment_boundary) with that map; N=4 and
# sbatch -n 4 with it. WAY=old sets that section's step path (20 days, grow 1.5, error_tol 1.0; step_path.sh),
# WAY=new today's, stated; WAY=asis (the default) leaves make_config.sh's config as it is.
#     sbatch -n 4 --output=... --export=ALL,BUILDS=...,RUNS=...,SCRIPTS=...,N=4,WAY=old,OWNERS=<.../minneopa_owner_4.tif> minneopa_ab.sbatch
set -uo pipefail
BUILDS=${BUILDS:?name=tree ...}
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
SCRIPTS=${SCRIPTS:?where minneopa_diff.py is}
ROUNDS=${ROUNDS:-2}
N=${N:-8}
first=${BUILDS%% *}; ftree=${first#*=}
source "$ftree/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS" || exit 1
OWNERS=${OWNERS:-}; WAY=${WAY:-asis}; INPUTS=$ftree/benchmark/minneopa/inputs_3600
[ -z "$OWNERS" ] || INPUTS=${INPUTS}_basin
echo "MINNEOPA job $SLURM_JOB_ID, $(hostname), $N ranks pinned, rounds $ROUNDS, step path $WAY, owner map '${OWNERS:-none: rectangles}'"
for b in $BUILDS; do echo "MINNEOPA build ${b%%=*} = ${b#*=} $(git -C "${b#*=}" rev-parse HEAD) $(git -C "${b#*=}" diff --stat -- src | tail -1)"; done
if [ -n "$OWNERS" ]; then
  [ -f "$OWNERS" ] || { echo "no owner map $OWNERS"; exit 1; }
  "$ftree/benchmark/minneopa/make_config.sh" 3600 "$RUNS" TEMPLATE 5000yr 50yr regions "$OWNERS" || exit 1
else
  "$ftree/benchmark/minneopa/make_config.sh" 3600 "$RUNS" TEMPLATE 5000yr 50yr || exit 1
fi
if [ "$WAY" != asis ]; then
  STEP=$WAY; . "$ftree/benchmark/minneopa/step_path.sh" || exit 1
  step_path "$RUNS/TEMPLATE.yaml" || exit 1
  echo "MINNEOPA $STEP_SAYS"
fi
grep -aE "^    (dt|grow|error_tol|crossing_rule):|^  layout:|^  owner_map:|^  land:|^  source:" "$RUNS/TEMPLATE.yaml" | sed 's/^/    config: /'
grep -q "initial_water_table: saturated" "$RUNS/TEMPLATE.yaml" || { echo "the config does not start saturated"; exit 1; }
for round in $(seq 1 "$ROUNDS"); do
  for b in $BUILDS; do
    name=${b%%=*}; tree=${b#*=}; stem=${name}_r$round
    sed -e "s|$RUNS/TEMPLATE|$RUNS/$stem|g" "$RUNS/TEMPLATE.yaml" > "$RUNS/$stem.yaml"
    grep -q "outfile_prefix: '$RUNS/${stem}_'" "$RUNS/$stem.yaml" || { echo "MINNEOPA $stem: the output prefix is not set"; exit 1; }
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n "$N" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" < /dev/null ); code=$?
    echo "MINNEOPA $stem exit $code wall $((SECONDS - t0)) s, load before $load, steps $(grep -ac '^STEPTIME' "$RUNS/$stem.out")"
    grep -a "^SOLVETIME rank=0 " "$RUNS/$stem.out" | tail -1 | sed 's/^/    /'
    grep -aE "^residual evaluations:|^solves not converged:" "$RUNS/$stem.out" | sed 's/^/    /'
    grep -a "^DTFAIL" "$RUNS/$stem.out" | head -5 | sed 's/^/    /'
    echo "    DTFAIL lines: $(grep -ac '^DTFAIL' "$RUNS/$stem.out"); lines with DIVERGED: $(grep -ac 'DIVERGED' "$RUNS/$stem.out")"
    grep -a "^EFSMTIME " "$RUNS/$stem.out" | sed 's/^/    /'
    python3 "$SCRIPTS/minneopa_log.py" "$RUNS/$stem.txt" | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
  done
done
set -- $BUILDS
a=${1%%=*}; shift
for b in "$@"; do
  python3 "$SCRIPTS/minneopa_diff.py" "$RUNS" "${a}_r1" "${b%%=*}_r1" "$INPUTS"
done
if [ "$ROUNDS" -ge 2 ]; then for b in $BUILDS; do n=${b%%=*}; python3 "$ftree/benchmark/minneopa/table_diff.py" "$RUNS" "${n}_r1" "${n}_r2"; done; fi
echo "MINNEOPA done"

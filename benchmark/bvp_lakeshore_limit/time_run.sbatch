#!/bin/bash -l
#SBATCH --job-name=bvplim-time
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32gb
#SBATCH --time=3:00:00
# THE SETTLED TIME RUN OF MINNEOPA AT 30 m, WITH ITS GIVE TRACE (benchmark/BVP_DESIGN.md, 2026-12-29). model:
# fully_coupled from saturation to equilibrium on 8 pinned ranks, benchmark/minneopa/make_config.sh's config
# (3600, 5000yr, 50yr: today's defaults). Every rank writes the give of its last extended-FSM call to its own file,
# <OUT>/<CASE>/eq.give.<rank> (WTM_TRACE_GIVE; the trace is one path a process, so the rank's number is put in it here).
#   CASE=landmark  the landmark's case: inputs_3600 (the HUC-10, 321,763 land cells), rectangles
#   CASE=dem       the case the BVP comparison of 2026-12-26 was made on ($G/steady_consistency.sbatch, job 11254842):
#                  inputs_3600_dem_outlet_1m (the DEM watershed), layout regions with OWNERS=<its owner map, 8 regions>
#   EQTOL=<m>      run.equilibrium_stop.tol in place of make_config.sh's 0.001 (a longer, more settled run)
#   NAME=<dir>     the run's directory under OUT (default: CASE); AGAINST=<table>: the settled table compared with it
#     sbatch --output=<OUT>/time-%j.out --export=ALL,TREE=<built tree>,OUT=<dir>,CASE=landmark time_run.sbatch
set -uo pipefail
TREE=${TREE:?a built tree}; OUT=${OUT:?where the runs go}; CASE=${CASE:-landmark}
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
export OMP_NUM_THREADS=1
RUNS="$OUT/${NAME:-$CASE}"
mkdir -p "$RUNS" || exit 1
echo "TIME job $SLURM_JOB_ID $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) case $CASE tree $TREE $(git rev-parse HEAD) src diff '$(git diff --stat -- src | tail -1)' wtm.x built $(stat -c %y build/wtm.x | cut -c1-19)"
if [ "$CASE" = landmark ]; then
  IN=$TREE/benchmark/minneopa/inputs_3600
  ./benchmark/minneopa/make_config.sh 3600 "$RUNS" eq 5000yr 50yr || exit 1
elif [ "$CASE" = dem ]; then
  IN=$TREE/benchmark/minneopa/inputs_3600_dem_outlet_1m
  OWNERS=${OWNERS:?the owner map of the DEM watershed}
  [ -f "$OWNERS" ] || { echo "no owner map $OWNERS"; exit 1; }
  ./benchmark/minneopa/make_config.sh 3600 "$RUNS" eq 5000yr 50yr regions "$OWNERS" || exit 1
  sed -i -e "s|^  source: '.*'|  source: '$IN'|" "$RUNS/eq.yaml"
else
  echo "CASE is landmark or dem"; exit 1
fi
if [ -n "${EQTOL:-}" ]; then   # a tighter equilibrium stop than make_config.sh's 0.001 m of water a report
  sed -i -e "s|^    tol: 0.001 |    tol: $EQTOL |" "$RUNS/eq.yaml"
  grep -q "^    tol: $EQTOL " "$RUNS/eq.yaml" || { echo "run.equilibrium_stop.tol was not set"; exit 1; }
fi
grep -q "initial_water_table: saturated" "$RUNS/eq.yaml" || { echo "the config does not start saturated"; exit 1; }
grep -aE "^  source:|^  layout:|^  owner_map:|^  land:|^    tol:|^    (dt|grow):" "$RUNS/eq.yaml" | sed 's/^/    config: /'
rm -f "$RUNS"/eq.give.[0-9]*
t0=$SECONDS
( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 bash -c 'WTM_TRACE_GIVE="$0.$SLURM_PROCID" exec "$1" "$2"' "$RUNS/eq.give" "$TREE/build/wtm.x" eq.yaml > eq.out 2> eq.err < /dev/null ); code=$?
echo "TIME run exit $code wall $((SECONDS - t0)) s, steps $(grep -ac '^STEPTIME' "$RUNS/eq.out")"
grep -aE "^residual evaluations:|^solves not converged:|quilibrium" "$RUNS/eq.out" | tail -6 | sed 's/^/    /'
echo "    DTFAIL lines: $(grep -ac '^DTFAIL' "$RUNS/eq.out")"
[ "$code" = 0 ] || tail -5 "$RUNS/eq.err"
ls -la "$RUNS"/eq_0*.tif "$RUNS"/eq.give.* | sed 's/^/    /'
SAT=$(ls "$RUNS"/eq_0*.tif | tail -1); PREV=$(ls "$RUNS"/eq_0*.tif | tail -2 | head -1)
python3 benchmark/bvp_lakeshore_limit/lakeshore.py settled "$SAT" "$PREV" "$IN"
[ -z "${AGAINST:-}" ] || python3 benchmark/bvp_lakeshore_limit/lakeshore.py same "$SAT" "$AGAINST" "$IN"
echo "TIME done"

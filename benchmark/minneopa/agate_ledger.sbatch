#!/bin/bash -l
#SBATCH --job-name=wtm-ledger
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=4:00:00
#SBATCH --output=ledger-%j.out
#
# THE MINNEOPA LEDGER RESIDUAL (results.txt, 57). The Minneopa 30 m run to equilibrium as agate_chain_ab.sbatch sets
# it up (the build's own make_config.sh; 20-day first step, error_tol 1.0, residual_water_share 0.001), cells owners,
# with each arm in ARMS changing the config as named, and the probe WTM_LEDGER_TRACE on where PROBE=1.
#   ref        ROOT_REF's build, unchanged (the answer the probe must not move)
#   base       the default config
#   tight10    solver.tolerance, water_volume_tol and residual_water_share each a tenth
#   tight100   each a hundredth
#   share10    residual_water_share alone a tenth
#   equal      parallel.rank_cut: equal
#   cont       surface_water.routing: continuous, TOTAL_CONT model years, reports every REPORT_CONT
# A suffix _n<ranks> runs the arm on that many ranks (default 16).
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-ledger,ROOT_REF=$HOME/models/WTM-final,ARMS="ref base" benchmark/minneopa/agate_ledger.sbatch
set -uo pipefail
ROOT="${ROOT:?the worktree of the probe}"
ROOT_REF="${ROOT_REF:-$HOME/models/WTM-final}"
RUNS="${RUNS:-$HOME/models/WTM-data/ledger/runs}"
ARMS="${ARMS:-ref base}"
PROBE="${PROBE:-1}"
BUILD="${BUILD:-0}"
TOTAL_CONT="${TOTAL_CONT:-20yr}"
REPORT_CONT="${REPORT_CONT:-5yr}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
if [ "$BUILD" = 1 ]; then
  for lib in fmt richdem yaml-cpp; do
    if [ -d "$ROOT/common/$lib" ] && [ -z "$(ls -A "$ROOT/common/$lib")" ]; then rmdir "$ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$ROOT/common/$lib"; fi
  done
  "$ROOT/scripts/build_msi.sh" -j 16 > "$ROOT/build_msi.log" 2>&1; brc=$?
  echo "LEDGER build $ROOT at $(git -C "$ROOT" rev-parse --short HEAD): exit $brc"
  grep -a -n " error\|Error " "$ROOT/build_msi.log" | head -20 | cut -c1-300
fi
echo "LEDGER job ${SLURM_JOB_ID:-} node $(hostname); probe build $(git -C "$ROOT" rev-parse --short HEAD), reference build $(git -C "$ROOT_REF" rev-parse --short HEAD)"
for armn in $ARMS; do
  arm=${armn%%_n*}; n=16; [ "$arm" = "$armn" ] || n=${armn##*_n}
  root="$ROOT"; [ "$arm" = ref ] && root="$ROOT_REF"
  here="$RUNS/$armn"; rm -rf "$here"; mkdir -p "$here"; stem=chain
  total=5000yr; report=50yr
  [ "$arm" = cont ] && { total=$TOTAL_CONT; report=$REPORT_CONT; }
  "$root/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" "$total" "$report"
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
         -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
  case "$arm" in
    tight10)  sed -i -e "s|^  tolerance: 1e-8.*|  tolerance: 1e-9|" -e "s|^    water_volume_tol: .*|    water_volume_tol: 1e-09|" \
                     -e "s|^    residual_water_share: .*|    residual_water_share: 0.0001|" "$here/$stem.yaml" ;;
    tight100) sed -i -e "s|^  tolerance: 1e-8.*|  tolerance: 1e-10|" -e "s|^    water_volume_tol: .*|    water_volume_tol: 1e-10|" \
                     -e "s|^    residual_water_share: .*|    residual_water_share: 0.00001|" "$here/$stem.yaml" ;;
    share10)  sed -i -e "s|^    residual_water_share: .*|    residual_water_share: 0.0001|" "$here/$stem.yaml" ;;
    equal)    sed -i -e "s|^parallel:|parallel:\n  rank_cut: equal|" "$here/$stem.yaml" ;;
    cont)     sed -i -e "s|^  routing: in_solve.*|  routing: continuous|" "$here/$stem.yaml" ;;
  esac
  grep -a -n "^  tolerance:\|water_volume_tol:\|residual_water_share:\|rank_cut:\|^  routing:\|^  total:\|report_interval:" "$here/$stem.yaml" | sed "s/^/LEDGER $armn config /"
  load="load $(cut -d' ' -f1 /proc/loadavg)"
  t0=$(date +%s.%N)
  if [ "$PROBE" = 1 ] && [ "$arm" != ref ]; then
    ( cd "$here" && WTM_LEDGER_TRACE=1 srun --mpi=pmi2 -n "$n" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  else
    ( cd "$here" && srun --mpi=pmi2 -n "$n" "$root/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  fi
  t1=$(date +%s.%N)
  echo "LEDGER $armn ranks $n ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); $(grep -a 'it ended' "$here/$stem.out" | sed 's/.*it ended/residual_water_share ended/'); BUDGETTRACE $(grep -a -c '^BUDGETTRACE' "$here/$stem.out"); LEDGERTRACE $(grep -a -c '^LEDGERTRACE' "$here/$stem.out")"
  grep -a -E "^[0-9]+ " "$here/$stem.txt" | awk -v a="$armn" '{print "LEDGER " a " report " $1 " recharge " $9 " budget_residual " $16 " exact_budget_residual " $17 " solves " $22 " rejects " $23 " elapsed_s " $21}'
done
if [ -d "$RUNS/ref" ] && [ -d "$RUNS/base" ]; then
  ( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$ROOT/benchmark/minneopa/compare_rasters.py" "$RUNS/ref" "$RUNS/base" | tail -1 ) | sed "s/^/LEDGER rasters ref against base: /"
fi

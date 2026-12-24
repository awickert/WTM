#!/bin/bash -l
#SBATCH --job-name=wtm-esq
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=8:00:00
#SBATCH --output=esq-%j.out
#
# THE ESQUIBEL PATCH UNDER THE DEFAULT MODEL: the runs named in ARMS, one after the other on this job's node, then
# the checks on everything in RUNS (basincheck.sh; every line it prints begins "BASINCHECK esquibel").
#     sbatch --export=ALL,ARMS="eq_n16 eq_n16_equal eq_n16_catchment" benchmark/esquibel_default/agate_basin.sbatch
#     sbatch --ntasks=1 --mem=16gb --export=ALL,ARMS=eq_n1 benchmark/esquibel_default/agate_basin.sbatch
#     benchmark/esquibel_default/submit_all.sh          (every arm, in four jobs, then the checks)
# THE ARMS (each is make_config.sh's config with the departures named; all from a saturated start, which is the
# "cold start" of the older Esquibel runs: supplied_wt 0, wtd = 0 everywhere):
#   eq_n<R>            to equilibrium on R ranks: 5000 yr at most, a report every 50 yr, the default stop
#                      (run.equilibrium_stop.tol 0.001 m of water, frac 0.001), error_tol derived from it (0.001)
#   eq_n16_equal       the same on 16 ranks under parallel.rank_cut: equal
#   eq_n16_land        the same on 16 ranks under parallel.rank_cut: land (for the pass's balance only)
#   eq_n16_strips      the same on 16 ranks under the equal cut forced to 16 strips of equal width
#                      (-da_processors_x 16 -da_processors_y 1): ranks that differ widely in land, ocean inside the
#                      rows' stretches and ocean outside them, so that the pass's cost by kind of cell can be fitted
#   eq_n16_catchment   the same on 16 ranks with dev.lake_owners: catchment
#   eq_n16_tight       the same on 16 ranks at error_tol 0.0003 (under a third of what the default derives, 0.001;
#                      PROPOSAL). At 0.0001 (eq_n16_tight4) the first step is REJECTED AT THE FLOOR: the estimate does
#                      not fall below 1.55e-4 at dt_min (job 11080636, results.txt)
#   tr_n16             THE TRANSIENT STRETCH: the first 20 yr, a report every year, the stop off (eq_tol 0) and
#                      error_tol 0.1, which is what the model derives for a transient run (src/CreateSNES.cpp:
#                      left out on an equilibrium run whose stop is off it derives 0.5, the ring bound)
#   trA_n16, trB_n16   the same 20 yr in two halves: trA the first 10 yr, trB 10 yr more from trA's last snapshot
#                      (run.initial_water_table: that file). trB needs trA: run them in that order in one job.
# The model: WTM_BIN (default ~/models/WTM-final/build/wtm.x, built at master 4058dc49); its worktree's HEAD and
# the binary's time are printed. The node's load is printed before every run: on a shared node a wall is not a
# measure (benchmark/minneopa/results.txt, 40 and 46g); per-rank parts and counts are.
set -uo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM-esquibel}}"
HERE="$ROOT/benchmark/esquibel_default"
WTM_BIN="${WTM_BIN:-$HOME/models/WTM-final/build/wtm.x}"
RUNS="${RUNS:-$HOME/models/WTM-data/esquibel_default/runs}"
INPUTS="${INPUTS:-$HOME/models/WTM-data/esquibel_default/inputs}"
ARMS="${ARMS:?name the arms to run}"
CHECK="${CHECK:-1}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
"$HERE/stage_inputs.sh" "" "$INPUTS" | sed 's/^/BASINCHECK esquibel inputs: /'
bdir=$(dirname "$(dirname "$WTM_BIN")")
echo "BASINCHECK esquibel job ${SLURM_JOB_ID:-none} node $(hostname), $(nproc) cores here of $(nproc --all); scripts $(git -C "$ROOT" rev-parse --short HEAD); model $WTM_BIN (worktree HEAD $(git -C "$bdir" rev-parse --short HEAD 2>/dev/null), binary $(ls -l --time-style=+%F_%T "$WTM_BIN" | awk '{print $6}'), src files newer than the binary: $(find "$bdir/src" -newer "$WTM_BIN" -type f 2>/dev/null | wc -l))"
for arm in $ARMS; do
  [ "$arm" = none ] && continue   # ARMS=none: the checks alone, on what RUNS holds
  ranks=${arm#*_n}; ranks=${ranks%%_*}
  kv=(); total=5000yr; report=50yr; extra=()
  case "$arm" in
    eq_n*_equal)     kv=(rank_cut=equal) ;;
    eq_n*_land)      kv=(rank_cut=land) ;;
    eq_n*_strips)    kv=(rank_cut=equal); extra=(-da_processors_x "$ranks" -da_processors_y 1) ;;
    eq_n*_catchment) kv=(lake_owners=catchment) ;;
    eq_n*_tight)     kv=(error_tol=0.0003) ;;
    eq_n*_tight4)    kv=(error_tol=0.0001) ;;
    eq_n*)           kv=() ;;
    tr_n*)           kv=(eq_tol=0 error_tol=0.1); total=20yr; report=1yr ;;
    trA_n*)          kv=(eq_tol=0 error_tol=0.1); total=10yr; report=1yr ;;
    trB_n*)          a="$RUNS/trA_n$ranks"; last=$(ls "$a"/trA_n${ranks}_0*yr.tif 2>/dev/null | grep -v postgw | sort | tail -1)
                     [ -n "$last" ] || { echo "BASINCHECK esquibel run $arm: NOT RUN, no snapshot of trA_n$ranks"; continue; }
                     kv=(eq_tol=0 error_tol=0.1 "start=$last"); total=10yr; report=1yr ;;
    *) echo "BASINCHECK esquibel run $arm: unknown arm"; continue ;;
  esac
  here="$RUNS/$arm"; rm -rf "$here"; mkdir -p "$here"
  "$HERE/make_config.sh" "$INPUTS" "$here" "$arm" "$total" "$report" "${kv[@]}" || { echo "BASINCHECK esquibel run $arm: CONFIG FAILED"; continue; }
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && srun --mpi=pmi2 -n "$ranks" "$WTM_BIN" "$arm.yaml" "${extra[@]}" > "$arm.out" 2> "$arm.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "$rc $(echo "$t1 - $t0" | bc) $load" > "$here/run.status"
  echo "BASINCHECK esquibel run $arm: ranks $ranks, $load before, exit $rc, wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$arm.out" | head -1); $(grep -a -o 'equilibrium reached' "$here/$arm.out" | head -1)"
done
if [ "$CHECK" = 1 ]; then
  source "$ROOT/scripts/msi_env.sh" test > /dev/null
  "$HERE/basincheck.sh" "$RUNS" "$INPUTS"
fi

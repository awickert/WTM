#!/bin/bash -l
#SBATCH --job-name=wtm-corsica
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=32gb
#SBATCH --time=6:00:00
#SBATCH --output=corsica-%j.out
#
# CORSICA UNDER THE MODEL'S DEFAULTS, AS A REPEATABLE CHECK (results.txt in this directory). The runs are made one
# after the other on one node, each from its own config (make_config.sh: the repository's config.yaml with only
# what to run and where changed), and then basincheck.py prints the checks, every line beginning
# "BASINCHECK corsica", and the timing, every line beginning "BASINTIME corsica". Run it again after any change
# to the model, with the build of that change:
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-corsica,WTM=$HOME/models/WTM-final/build/wtm.x benchmark/corsica_default/agate_basincheck.sbatch
# ROOT   the worktree whose benchmark/corsica_default and config.yaml are used (the config of the build's own
#        commit: a build reads the keys of its own commit).
# WTM    the model; default $ROOT/build/wtm.x.
# ARMS   the runs, in order (default: all of them). Each arm is a name the case below knows:
#          eq_n1 eq_n4 eq_n16   to equilibrium from a saturated start, 1, 4 and 16 ranks, everything default
#          eq_n16_equal eq_n16_land   the same on 16 ranks under parallel.rank_cut: equal, land
#          eq_n16_catchment     the same on 16 ranks under dev.lake_owners: catchment
#          eq20_n4              to equilibrium from a table 20 m below the ground (demo.py's start; make_start.py)
#          eqtight_n4           eq_n4 at solver.time_step.error_tol 1e-4 (ten times tighter than it resolves to)
#          eqrr_n4              eq_n4 with surface_water.runoff_ratio: raster (the inputs' 0.5; not a default)
#          tr_n4                transient, the first 20 yr from a saturated start, reports every year
#          trh1_n4 trh2_n4      the same 20 yr as 10 + 10, the second half from the first's last snapshot
# RUNS   where the runs go (default ~/models/WTM-data/corsica_default/runs). An arm's directory is emptied first.
# A shared node: the load before each run is printed beside it. Walls there are not reliable; per-rank parts and
# counts are.
set -uo pipefail
ROOT="${ROOT:?the worktree with benchmark/corsica_default}"
WTM="${WTM:-$ROOT/build/wtm.x}"
RUNS="${RUNS:-$HOME/models/WTM-data/corsica_default/runs}"
ARMS="${ARMS:-eq_n1 eq_n4 eq_n16 eq_n16_equal eq_n16_land eq_n16_catchment eq20_n4 eqtight_n4 eqrr_n4 tr_n4 trh1_n4 trh2_n4}"
EQ_TOTAL="${EQ_TOTAL:-10000yr}"; EQ_REPORT="${EQ_REPORT:-50yr}"
D="$ROOT/benchmark/corsica_default"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
[ -x "$WTM" ] || { echo "BASINRUN no model at $WTM"; exit 1; }
wsrc=$(dirname "$(dirname "$WTM")")
echo "BASINRUN job ${SLURM_JOB_ID:-none} node $(hostname), $(nproc --all) cores; scripts at $(git -C "$ROOT" rev-parse --short HEAD); model $WTM built $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}') in a tree at $(git -C "$wsrc" rev-parse --short HEAD 2>/dev/null || echo unknown)"
start20="$RUNS/corsica_start_20m_below.tif"
[ -f "$start20" ] || ( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$D/make_start.py" "$start20" ) | sed 's/^/BASINRUN /'
last_of() { ls "$1"/run_0*.tif 2>/dev/null | sort | tail -1; }
for arm in $ARMS; do
  ranks=${arm##*_n}; ranks=${ranks%%_*}
  here="$RUNS/$arm"; rm -rf "$here"; mkdir -p "$here"
  case "$arm" in
    eq_n*|eqtight_n*|eqrr_n*) "$D/make_config.sh" "$here" run eq "$EQ_TOTAL" "$EQ_REPORT" ;;
    eq20_n*)  "$D/make_config.sh" "$here" run eq "$EQ_TOTAL" "$EQ_REPORT" "$start20" ;;
    tr_n*)    "$D/make_config.sh" "$here" run tr 20yr 1yr ;;
    trh1_n*)  "$D/make_config.sh" "$here" run tr 10yr 1yr ;;
    trh2_n*)  h1=$(last_of "$RUNS/trh1_n$ranks"); [ -n "$h1" ] || { echo "BASINRUN $arm: no snapshot of trh1_n$ranks to continue"; continue; }
              "$D/make_config.sh" "$here" run tr 10yr 1yr "$h1" ;;
    *) echo "BASINRUN unknown arm $arm"; continue ;;
  esac || { echo "BASINRUN $arm: make_config.sh failed"; continue; }
  case "$arm" in
    *_equal) sed -i "s|^  rank_cut: work .*|  rank_cut: equal   # this arm's subject|" "$here/run.yaml"; grep -q "^  rank_cut: equal" "$here/run.yaml" || echo "BASINRUN $arm: the cut was not written" ;;
    *_land)  sed -i "s|^  rank_cut: work .*|  rank_cut: land   # this arm's subject|"  "$here/run.yaml"; grep -q "^  rank_cut: land" "$here/run.yaml"  || echo "BASINRUN $arm: the cut was not written" ;;
    *_catchment) printf 'dev:\n  lake_owners: catchment   # this arm'"'"'s subject\n' >> "$here/run.yaml" ;;
    eqtight_*) sed -i "s|^#   error_tol: .*|    error_tol: 1.0e-4   # this arm's subject: ten times tighter than the 0.001 it resolves to|" "$here/run.yaml"
               grep -q "^    error_tol: 1.0e-4" "$here/run.yaml" || echo "BASINRUN $arm: error_tol was not written" ;;
    eqrr_*)  sed -i "s|^  # runoff_ratio: 0.0 .*|  runoff_ratio: raster   # this arm's subject: the inputs' layer, 0.5|" "$here/run.yaml"
             grep -q "^  runoff_ratio: raster" "$here/run.yaml" || echo "BASINRUN $arm: runoff_ratio was not written" ;;
  esac
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && srun --mpi=pmi2 -n "$ranks" "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "BASINRUN $arm ranks $ranks ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/run.out" | cut -c1-34); $(grep -a -o 'equilibrium reached\|did not settle[^.]*' "$here/run.out" | head -1)"
  [ "$rc" = 0 ] || { tail -5 "$here/run.out" "$here/run.err" | cut -c1-300 | sed "s/^/BASINRUN $arm tail: /"; }
done
( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$D/basincheck.py" "$RUNS" )

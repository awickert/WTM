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
# after the other on one node, each from its own config (make_config.sh: the repository's config_fully_coupled.yaml with only
# what to run and where changed), and then basincheck.py prints the checks, every line beginning
# "BASINCHECK corsica", and the timing, every line beginning "BASINTIME corsica". Run it again after any change
# to the model, with the build of that change:
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-corsica,WTM=$HOME/models/WTM-final/build/wtm.x benchmark/corsica_default/agate_basincheck.sbatch
# ROOT   the worktree whose benchmark/corsica_default and config_fully_coupled.yaml are used (the config of the build's own
#        commit: a build reads the keys of its own commit).
# WTM    the model; default $ROOT/build/wtm.x.
# ARMS   the runs, in order. An arm is <kind>_n<ranks>[_<change>...]:
#          kind  eq    to equilibrium from a saturated start (reports every EQ_REPORT, at most EQ_TOTAL)
#                eq20  the same from a table 20 m below the ground (demo.py's start; make_start.py)
#                tr    transient, the first 20 yr from a saturated start, a report every year
#                trh1, trh2   the same 20 yr as 10 + 10; trh2_<rest> continues trh1_<rest>'s last snapshot
#          change (each is one line of the config, and the arm's name says it; none is a default):
#                equal, land     parallel.rank_cut (the default is work)
#                catchment       dev.lake_owners (the default is cells)
#                rr              surface_water.runoff_ratio: raster (the inputs' layer, 0.5; the default is off)
#                tol<x>          solver.time_step.error_tol: <x> m of water (unstated by default: it resolves to
#                                0.001 on an equilibrium run, 0.1 on a transient one)
#                dt<s>           solver.time_step.dt: <s> seconds, the first step (the default is 31536000, 1 yr)
#                share<x>        solver.convergence.residual_water_share: <x> (the default is 0.001)
#                stopmax         run.equilibrium_stop.metric: max (the default is frac: all but 0.1 % of the cells)
# RUNS   where the runs go (default ~/models/WTM-data/corsica_default/runs). An arm's directory is emptied first.
# A shared node: the load before each run is printed beside it. Walls there are not reliable; per-rank parts and
# counts are.
set -uo pipefail
ROOT="${ROOT:?the worktree with benchmark/corsica_default}"
WTM="${WTM:-$ROOT/build/wtm.x}"
RUNS="${RUNS:-$HOME/models/WTM-data/corsica_default/runs}"
# THE STANDING SET (results.txt, section 3). eq_n4 is the default exactly as shipped, kept to show whether it still
# refuses the saturated start; the other saturated arms carry dt86400 (section 4).
STANDING="eq_n4 eq_n1_dt86400 eq_n4_dt86400 eq_n16_dt86400 eq_n16_dt86400_equal eq_n16_dt86400_land eq_n16_dt86400_catchment
          eq20_n1 eq20_n4 eq20_n16 eq20_n4_dt3600 eq_n4_dt86400_stopmax eq20_n4_stopmax
          eq_n4_dt3600 eq_n4_dt86400_tol1e-4 eq_n4_tol0.01 eq_n4_tol1_dt1728000 eq_n4_dt86400_share0 eq_n4_dt86400_rr
          tr_n4 trh1_n4 trh2_n4 tr_n4_share0"
ARMS="${ARMS:-$STANDING}"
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
  kind=${arm%%_n*}; rest=${arm#*_n}; ranks=${rest%%_*}; mods=""; [ "$rest" = "$ranks" ] || mods=${rest#*_}
  here="$RUNS/$arm"; rm -rf "$here"; mkdir -p "$here"
  case "$kind" in
    eq)   "$D/make_config.sh" "$here" run eq "$EQ_TOTAL" "$EQ_REPORT" ;;
    eq20) "$D/make_config.sh" "$here" run eq "$EQ_TOTAL" "$EQ_REPORT" "$start20" ;;
    tr)   "$D/make_config.sh" "$here" run tr 20yr 1yr ;;
    trh1) "$D/make_config.sh" "$here" run tr 10yr 1yr ;;
    trh2) h1=$(last_of "$RUNS/trh1_${arm#trh2_}"); [ -n "$h1" ] || { echo "BASINRUN $arm: no snapshot of trh1_${arm#trh2_} to continue"; continue; }
          "$D/make_config.sh" "$here" run tr 10yr 1yr "$h1" ;;
    *) echo "BASINRUN unknown arm $arm"; continue ;;
  esac || { echo "BASINRUN $arm: make_config.sh failed"; continue; }
  bad=0
  for m in ${mods//_/ }; do
    case "$m" in
      equal|land) want="  rank_cut: $m   # this arm's change"; sed -i "s|^  rank_cut: work .*|$want|" "$here/run.yaml" ;;
      catchment)  want="  lake_owners: catchment   # this arm's change"; printf 'dev:\n%s\n' "$want" >> "$here/run.yaml" ;;
      rr)         want="  runoff_ratio: raster   # this arm's change: the inputs' layer, 0.5"; sed -i "s|^  # runoff_ratio: 0.0 .*|$want\n  runoff_ratio_of: precipitation   # required with a ratio (2026-12-26)|" "$here/run.yaml" ;;
      tol*)       want="    error_tol: ${m#tol}   # this arm's change"; sed -i "s|^#   error_tol: .*|$want|" "$here/run.yaml" ;;
      dt*)        want="    dt: ${m#dt}   # this arm's change: the first step, s"; sed -i "s|^    dt: 31536000 .*|$want|" "$here/run.yaml" ;;
      share*)     want="    residual_water_share: ${m#share}   # this arm's change"; sed -i "s|^    residual_water_share: 0.001 .*|$want|" "$here/run.yaml" ;;
      stopmax)    want="    metric: max   # this arm's change: every cell, not all but a fraction"; sed -i "s|^    metric: frac .*|$want|" "$here/run.yaml" ;;
      *) echo "BASINRUN $arm: unknown change $m"; bad=1; continue ;;
    esac
    grep -qxF "$want" "$here/run.yaml" || { echo "BASINRUN $arm: the change $m was not written"; bad=1; }
  done
  [ "$bad" = 0 ] || continue
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && srun --mpi=pmi2 -n "$ranks" "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "BASINRUN $arm ranks $ranks ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/run.out" | cut -c1-34); $(grep -a -o 'equilibrium reached\|did not settle[^.]*' "$here/run.out" | head -1)" | tee "$here/basinrun.txt"
  echo "node $(hostname)" >> "$here/basinrun.txt"
  [ "$rc" = 0 ] || { tail -5 "$here/run.out" "$here/run.err" | cut -c1-300 | sed "s/^/BASINRUN $arm tail: /"; }
done
# EQ_CHANGE: the change the saturated equilibrium arms carry (basincheck.py's second argument; "" for none)
( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$D/basincheck.py" "$RUNS" "${EQ_CHANGE-_dt86400}" )

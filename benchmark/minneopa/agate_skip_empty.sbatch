#!/bin/bash -l
#SBATCH --job-name=wtm-skip-empty
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=4:00:00
#SBATCH --output=skip-empty-%j.out
#
# THE RESIDUAL'S PASS OVER EVERY CELL OF A RANK'S RECTANGLE AGAINST THE PASS OVER EACH ROW'S STRETCH OF LAND
# (src/pass_rows.hpp; results.txt, 50): TWO BUILDS, before the change and after it, under each cut of the grid
# among the ranks (parallel.rank_cut), the arms taken in turn within each round on one node. The run is the
# Minneopa 30 m run to equilibrium as agate_chain_ab.sbatch sets it up (adaptive steps from 20 days, error_tol
# 1.0, residual_water_share 0.001, output.trace.timing). This is agate_rank_cut.sbatch with a build for each
# arm, and it prints the same lines, so rank_cut_table.py and pass_by_cells.py read its output.
#   CUTS    the cuts, each run with the build before and then the build after in every round.
#   OWNERS  dev.lake_owners: cells (the model's default) or catchment.
# For every run: the node's load before it, the wall, the evaluations, the cut as the run itself states it, and
# from RANKTIME the pass over the cells (the mean rank's, the slowest rank's, their ratio, and the sum over the
# ranks), the same for the land cells, and the mean and the largest of every other part. RANKTIME itself is
# printed for round 1. Then, per round and cut, the build after against the build before: every band of every
# raster by value (compare_rasters.py; the change must not move an answer, so 0.000e+00 is expected), and the
# water table over land (compare_land.py).
#     sbatch --ntasks=16 --export=ALL,BEFORE_ROOT=$HOME/models/WTM-skip-before,AFTER_ROOT=$HOME/models/WTM-skip,CUTS="equal land work" benchmark/minneopa/agate_skip_empty.sbatch
# A shared node: walls there have been 4 to 14 times as long for one binary (46g). Read the parts and the counts.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
BEFORE_ROOT="${BEFORE_ROOT:?the worktree of the build before the change}"
AFTER_ROOT="${AFTER_ROOT:?the worktree of the build after it}"
BEFORE_WTM="${BEFORE_WTM:-$BEFORE_ROOT/build/wtm.x}"
AFTER_WTM="${AFTER_WTM:-$AFTER_ROOT/build/wtm.x}"
ROOT="$AFTER_ROOT"   # the tools (make_config.sh, the comparisons) are the build after's
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_skip_empty}"
RANKS="${RANKS:-$SLURM_NTASKS}"
OWNERS="${OWNERS:-cells}"
ROUNDS="${ROUNDS:-3}"
CUTS="${CUTS:-equal land work}"
ARMS=""; for c in $CUTS; do ARMS="$ARMS before-$c after-$c"; done
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
[ -x "$BEFORE_WTM" ] || { echo "RANKCUT no build at $BEFORE_WTM"; exit 1; }
[ -x "$AFTER_WTM" ] || { echo "RANKCUT no build at $AFTER_WTM"; exit 1; }
echo "RANKCUT job $SLURM_JOB_ID node $(hostname), $(nproc --all) cores; before $(git -C "$BEFORE_ROOT" rev-parse --short HEAD) $BEFORE_WTM, $(ls -l --time-style=+%F_%T "$BEFORE_WTM" | awk '{print $6}'); after $(git -C "$AFTER_ROOT" rev-parse --short HEAD) $AFTER_WTM, $(ls -l --time-style=+%F_%T "$AFTER_WTM" | awk '{print $6}'); $RANKS ranks, owners $OWNERS, arms:$ARMS"
dir_of() { echo "$RUNS/${OWNERS}_n${RANKS}_$(echo "$1" | tr ':' '_')_r$2"; }
for round in $(seq 1 "$ROUNDS"); do
  for arm in $ARMS; do
    build=${arm%%-*}; cut=${arm#*-}; opts=()
    WTM="$BEFORE_WTM"; [ "$build" = before ] || WTM="$AFTER_WTM"
    stem=chain
    here=$(dir_of "$arm" "$round"); rm -rf "$here"; mkdir -p "$here"
    "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
    if [ "$OWNERS" != cells ]; then   # (cells is the model's default: no key is written for it)
      sed -i -e "s|^dev:|dev:\n  lake_owners: $OWNERS|" "$here/$stem.yaml"
      grep -q "lake_owners: $OWNERS" "$here/$stem.yaml" || echo "RANKCUT the owners key was not written"
    fi
    sed -i -e "s|^parallel:|parallel:\n  rank_cut: $cut|" "$here/$stem.yaml"
    grep -q "^  rank_cut: $cut" "$here/$stem.yaml" || echo "RANKCUT the cut key was not written"
    # the build before does not know output.trace.pass_check, which the configs of the build after state
    [ "$build" = after ] || sed -i -e "/^    pass_check: /d" "$here/$stem.yaml"
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$WTM" "$stem.yaml" "${opts[@]}" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    echo "RANKCUT round $round $arm $OWNERS $RANKS ranks ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); $(grep -a '^RANKTIME' "$here/$stem.out" | awk '
      { for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
        if ("walk" in v) { v["efsm"] = v["walk"]; delete v["walk"] }   # `walk` in runs before 2026-12-26
        r = v["rank"]; if (r == 0) res0 = v["residual"]
        n++
        for (k in v) if (k == "cells" || k == "lake_in" || k == "efsm" || k == "exchange" || k == "lake_out" || k == "lake_resid" || k == "damping_wait" || k == "rest" || k == "land_cells") {
          s[k] += v[k]; if (n == 1 || v[k] > m[k]) { m[k] = v[k]; w[k] = r } }
        we = v["efsm"] + v["exchange"]; if (we > most) { most = we; who = r } }
      END { printf "pass over the cells: mean rank %.3f, slowest %.3f (rank %d), slowest / mean %.3f; land cells: mean %.0f, most %.0f (rank %d), most / mean %.3f; residual of rank 0 %.3f; mean rank (largest): lake_in %.3f (%.3f) efsm %.3f (%.3f) exchange %.3f (%.3f) lake_out %.3f (%.3f) lake_resid %.3f (%.3f) damping_wait %.3f (%.3f) rest %.3f (%.3f); efsm + exchange longest on rank %d: %.3f; pass over the cells summed over the ranks %.3f",
            s["cells"]/n, m["cells"], w["cells"], m["cells"] / (s["cells"]/n), s["land_cells"]/n, m["land_cells"], w["land_cells"], m["land_cells"] / (s["land_cells"]/n), res0,
            s["lake_in"]/n, m["lake_in"], s["efsm"]/n, m["efsm"], s["exchange"]/n, m["exchange"], s["lake_out"]/n, m["lake_out"], s["lake_resid"]/n, m["lake_resid"],
            s["damping_wait"]/n, m["damping_wait"], s["rest"]/n, m["rest"], who, most, s["cells"] }')"
    grep -a "^c WTM git commit" "$here/$stem.out" | head -1 | sed "s/^/RANKCUT round $round $arm: /"
    grep -a "^rank cut: " "$here/$stem.out" | cut -c1-700 | sed "s/^/RANKCUT round $round $arm: /"
    grep -a "^lakes in the solve: .*units given to ranks\|^lakes in the solve: .*units of lakes" "$here/$stem.out" | head -2 | cut -c1-420 | sed "s/^/RANKCUT round $round $arm: /"
    [ "$round" != 1 ] || grep -a "^RANKTIME" "$here/$stem.out" | sed "s/^/RANKCUT round 1 $arm /"
  done
  for c in $CUTS; do
    ( source "$ROOT/scripts/msi_env.sh" test > /dev/null
      python3 "$ROOT/benchmark/minneopa/compare_rasters.py" "$(dir_of "before-$c" "$round")" "$(dir_of "after-$c" "$round")" | tail -1 | sed "s/^/RANKCUT round $round rasters, $c, before against after: /"
      python3 "$ROOT/benchmark/minneopa/compare_land.py" "$(dir_of "before-$c" "$round")" "$(dir_of "after-$c" "$round")" | tail -1 | sed "s/^/RANKCUT round $round land, $c, before against after: /" )
  done
done

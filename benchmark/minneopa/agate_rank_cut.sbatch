#!/bin/bash -l
#SBATCH --job-name=wtm-rank-cut
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=3:00:00
#SBATCH --output=rank-cut-%j.out
#
# THE GRID CUT AMONG THE RANKS BY EQUAL RECTANGLES AGAINST BY LAND CELLS OR BY WORK (parallel.rank_cut; results.txt, 47):
# ONE BUILD, the key switches the cut, the arms taken in turn within each round on one node. The run is the
# Minneopa 30 m run to equilibrium as agate_chain_ab.sbatch sets it up (adaptive steps from 20 days, error_tol
# 1.0, residual_water_share 0.001, output.trace.timing).
#   ARMS    the cuts, in the order they are run in every round. `equal`, `land` and `work` are the key's values
#           with the shape left alone; `equal:2x8` or `land:4x4` fix the shape as columns x rows (PETSc's
#           -da_processors_x / -da_processors_y). The FIRST arm is the one every other is compared with.
#           `work:w30` is the cut by work with a land cell weighing 30, `work:w14` with 14. They pass PETSc's
#           option -wtm_rank_cut_land_work, which only a build of commit 503c8038 reads (results.txt, 52; the
#           -wtm_ namespace is retired, so the option was taken out again once the weight was measured).
#   OWNERS  dev.lake_owners: cells (the model's default) or catchment.
# For every run: the node's load before it, the wall, the evaluations, the cut as the run itself states it, and
# from RANKTIME the pass over the cells (the mean rank's, the slowest rank's, and their ratio), the same for the
# land cells, and the mean and the largest of every other part. RANKTIME itself is printed for round 1. Then, per
# round, each arm's water table against the first arm's over land (compare_land.py) and every band of every
# raster (compare_rasters.py). A cut changes the order in which sums over the ranks are taken, so the answers
# differ at rounding level; the comparison prints how much, and thresholds nothing.
#     sbatch --ntasks=16 --export=ALL,ROOT=$HOME/models/WTM-landcut,OWNERS=cells,ARMS="equal land:4x4 land:2x8 land" benchmark/minneopa/agate_rank_cut.sbatch
# A shared node: walls there have been 4 to 14 times as long for one binary (46g). Read the parts and the counts.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the build}"
WTM="${WTM:-$ROOT/build/wtm.x}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_rank_cut}"
RANKS="${RANKS:-$SLURM_NTASKS}"
OWNERS="${OWNERS:-cells}"
ROUNDS="${ROUNDS:-3}"
ARMS="${ARMS:-equal land}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
[ -x "$WTM" ] || { echo "RANKCUT no build at $WTM"; exit 1; }
echo "RANKCUT job $SLURM_JOB_ID node $(hostname), $(nproc --all) cores; tools at $(git -C "$ROOT" rev-parse --short HEAD); binary $WTM, $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}'); $RANKS ranks, owners $OWNERS, arms: $ARMS"
dir_of() { echo "$RUNS/${OWNERS}_n${RANKS}_$(echo "$1" | tr ':' '_')_r$2"; }
first=${ARMS%% *}
for round in $(seq 1 "$ROUNDS"); do
  for arm in $ARMS; do
    cut=${arm%%:*}; shape=""; [ "$arm" = "$cut" ] || shape=${arm#*:}
    opts=()
    if [[ "$shape" == w* ]]; then opts=(-wtm_rank_cut_land_work "${shape#w}")
    elif [ -n "$shape" ]; then opts=(-da_processors_x "${shape%x*}" -da_processors_y "${shape#*x}"); fi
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
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$WTM" "$stem.yaml" "${opts[@]}" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    echo "RANKCUT round $round $arm $OWNERS $RANKS ranks ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); $(grep -a '^RANKTIME' "$here/$stem.out" | awk '
      { for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
        if ("walk" in v) { v["efsm"] = v["walk"]; delete v["walk"] }   # `walk` in runs before 2026-12-26
        r = v["rank"]; if (r == 0) res0 = v["residual"]
        n++
        for (k in v) if (k == "cells" || k == "lake_in" || k == "efsm" || k == "exchange" || k == "lake_out" || k == "lake_resid" || k == "damping_wait" || k == "rest" || k == "land_cells" || k == "residual") {
          s[k] += v[k]; if (n == 1 || v[k] > m[k]) { m[k] = v[k]; w[k] = r } }
        we = v["efsm"] + v["exchange"]; if (we > most) { most = we; who = r } }
      END { printf "pass over the cells: mean rank %.3f, slowest %.3f (rank %d), slowest / mean %.3f; land cells: mean %.0f, most %.0f (rank %d), most / mean %.3f; residual of rank 0 %.3f; mean rank (largest): lake_in %.3f (%.3f) efsm %.3f (%.3f) exchange %.3f (%.3f) lake_out %.3f (%.3f) lake_resid %.3f (%.3f) damping_wait %.3f (%.3f) rest %.3f (%.3f); efsm + exchange longest on rank %d: %.3f; residual: mean rank %.3f, longest %.3f (rank %d)",
            s["cells"]/n, m["cells"], w["cells"], m["cells"] / (s["cells"]/n), s["land_cells"]/n, m["land_cells"], w["land_cells"], m["land_cells"] / (s["land_cells"]/n), res0,
            s["lake_in"]/n, m["lake_in"], s["efsm"]/n, m["efsm"], s["exchange"]/n, m["exchange"], s["lake_out"]/n, m["lake_out"], s["lake_resid"]/n, m["lake_resid"],
            s["damping_wait"]/n, m["damping_wait"], s["rest"]/n, m["rest"], who, most, s["residual"]/n, m["residual"], w["residual"] }')"
    grep -a "^c WTM git commit" "$here/$stem.out" | head -1 | sed "s/^/RANKCUT round $round $arm: /"
    grep -a "^rank cut: " "$here/$stem.out" | cut -c1-700 | sed "s/^/RANKCUT round $round $arm: /"
    grep -a "^lakes in the solve: .*units given to ranks\|^lakes in the solve: .*units of lakes" "$here/$stem.out" | head -2 | cut -c1-420 | sed "s/^/RANKCUT round $round $arm: /"
    [ "$round" != 1 ] || grep -a "^RANKTIME" "$here/$stem.out" | sed "s/^/RANKCUT round 1 $arm /"
  done
  for arm in $ARMS; do
    [ "$arm" != "$first" ] || continue
    ( source "$ROOT/scripts/msi_env.sh" test > /dev/null
      python3 "$ROOT/benchmark/minneopa/compare_land.py" "$(dir_of "$first" "$round")" "$(dir_of "$arm" "$round")" | tail -1 | sed "s/^/RANKCUT round $round land, $first against $arm: /"
      python3 "$ROOT/benchmark/minneopa/compare_rasters.py" "$(dir_of "$first" "$round")" "$(dir_of "$arm" "$round")" | tail -1 | sed "s/^/RANKCUT round $round rasters, $first against $arm: /" )
  done
done

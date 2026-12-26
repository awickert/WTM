#!/bin/bash -l
#SBATCH --job-name=wtm-owners-ab
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=2:00:00
#SBATCH --output=owners-ab-%j.out
#
# ONE BUILD, THE LAKE UNITS GIVEN TO RANKS IN TWO WAYS, IN TURN ON ONE NODE (results.txt, 46): the Minneopa 30 m
# run to equilibrium of agate_chain_ab.sbatch with the model's default (dev.lake_owners: cells) and with
# dev.lake_owners: catchment, ROUNDS times each, alternating; the node's load is printed before each run. For
# each run: the wall, the evaluations, and from RANKTIME the residual of rank 0, the largest and the mean of the
# ranks' pass over their cells, lake_in, efsm, exchange and lake_out, and the rank whose efsm and exchange
# together are longest. The two answers are then compared over land (compare_land.py): they are two orders of
# the same additions. ROOT is run, not built.
#     sbatch --ntasks=16 --export=ALL,ROOT=$HOME/models/WTM-series4,RANKS=16,ROUNDS=3 benchmark/minneopa/agate_owners_ab.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?a built worktree}"
TOOLS="${TOOLS:-$ROOT}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_exchange/owners}"
RANKS="${RANKS:-16}"
ROUNDS="${ROUNDS:-3}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "OWNERSAB node $(hostname), $(nproc --all) cores; build $(git -C "$ROOT" rev-parse --short HEAD), $(ls -l --time-style=+%F_%T "$ROOT/build/wtm.x" | awk '{print $6}')"
for round in $(seq 1 "$ROUNDS"); do
  for owners in cells catchment; do
    stem=chain
    here="$RUNS/${owners}_n${RANKS}_r$round"; rm -rf "$here"; mkdir -p "$here"
    "$TOOLS/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
    if [ "$owners" != cells ]; then
      sed -i -e "s|^dev:|dev:\n  lake_owners: $owners|" "$here/$stem.yaml"
      grep -q "lake_owners: $owners" "$here/$stem.yaml" || echo "OWNERSAB the owners key was not written"
    fi
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    echo "OWNERSAB round $round $owners $RANKS ranks ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); $(grep -a '^RANKTIME' "$here/$stem.out" | awk '
      { for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
        if ("walk" in v) { v["efsm"] = v["walk"]; delete v["walk"] }   # `walk` in runs before 2026-12-26
        r = v["rank"]; if (r == 0) res0 = v["residual"]
        n++; for (k in v) if (k == "cells" || k == "lake_in" || k == "efsm" || k == "exchange" || k == "lake_out") { s[k] += v[k]; if (v[k] > m[k]) m[k] = v[k] }
        we = v["efsm"] + v["exchange"]; if (we > most) { most = we; who = r } }
      END { printf "residual of rank 0 %.3f; mean rank (largest): cells %.3f (%.3f) lake_in %.3f (%.3f) efsm %.3f (%.3f) exchange %.3f (%.3f) lake_out %.3f (%.3f); efsm + exchange longest on rank %d: %.3f",
            res0, s["cells"]/n, m["cells"], s["lake_in"]/n, m["lake_in"], s["efsm"]/n, m["efsm"], s["exchange"]/n, m["exchange"], s["lake_out"]/n, m["lake_out"], who, most }')"
  done
  ( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$TOOLS/benchmark/minneopa/compare_land.py" "$RUNS/cells_n${RANKS}_r$round" "$RUNS/catchment_n${RANKS}_r$round" | tail -n +5 ) | sed "s/^/OWNERSAB round $round land, cells against catchment: /"
done

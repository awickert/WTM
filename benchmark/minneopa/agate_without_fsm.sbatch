#!/bin/bash -l
#SBATCH --job-name=wtm-without-fsm
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=32gb
#SBATCH --time=1:30:00
#SBATCH --output=withoutfsm-%j.out
#
# MINNEOPA CREEK AT 30 m ON A LIST OF ITS OWN CELLS, 16 RANKS BY DRAINAGE REGIONS: THE FULLY COUPLED MODEL WITH AND WITHOUT
# FILLSPILLMERGE IN ITS COUPLING (dev.fill_spill_merge), saturated start to equilibrium, on one node. Made from
# agate_list_scaling.sbatch (same config, same cut). Arms, in this order:
#     with_r1, without_r1, without_r2, with_r2   timing, ABBA, output.trace.fsm off as in section 84
#     with_where                                  with FillSpillMerge and output.trace.fsm on: FSMWHERE and LEVELWHERE
# Then the final water tables of with_r1 and without_r1 are compared on land.
#     sbatch --export=ALL,TREE=<worktree with the build> benchmark/minneopa/agate_without_fsm.sbatch
# The key was removed on 2026-12-26, so TREE must be a tree before that (fork-master f13d29c8 or earlier); a later
# tree refuses the config by name.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
TREE="${TREE:?the worktree with the build}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_without_fsm}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
IN=$TREE/benchmark/minneopa/inputs_3600_basin
N=16
echo "NOFSM job $SLURM_JOB_ID, $(git -C "$TREE" rev-parse --short HEAD), $(hostname)"
"$TREE/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$TREE/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks $N --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <stem> <fill_spill_merge true|false> <trace fsm true|false>
    local stem=$1 load t0 code
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$RUNS/minneopa_owner_$N.tif"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
           -e "s|^dev:|dev:\n  fill_spill_merge: $2   # THE SUBJECT|" \
           -e "s|^    fsm: false|    fsm: $3|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n $N "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "NOFSM $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple[a-z_]*|snes|attempts|rejected|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -a "SOLVETIME rank=0 " "$RUNS/$stem.out" | sed 's/^/    /'
    grep -aE "^solves not converged|fill_spill_merge|^coupling" "$RUNS/$stem.out" | head -8 | sed 's/^/    /'
    [ $code = 0 ] || tail -5 "$RUNS/$stem.err"
}
run with_r1 true false
run without_r1 false false
run without_r2 false false
run with_r2 true false
run with_where true true
python3 - "$RUNS" "$IN/minneopa_t0_mask.tif" "$IN/minneopa_t0_topography.tif" <<'PY'
import glob, sys
import numpy as np, rasterio
runs, mask, topo = sys.argv[1:]
read = lambda f: rasterio.open(f).read(1).astype(float)
land = read(mask) == 1
z = read(topo)
last = lambda stem: sorted(glob.glob(f"{runs}/{stem}_0*yr.tif"))[-1]
def log(stem):   # the run log's last row, by column name
    rows = [l.split() for l in open(f"{runs}/{stem}.txt") if l.strip()]
    head = next(r for r in rows if "exact_budget_residual" in r)
    return dict(zip(head, rows[-1]))
for stem in ("with_r1", "without_r1", "without_r2", "with_r2", "with_where"):
    try:
        L = log(stem)
        print(f"NOFSM {stem}: final {last(stem).split('/')[-1]}, exact_budget_residual {L['exact_budget_residual']}, "
              f"budget_residual {L['budget_residual']}, total_recharge_added {L['total_recharge_added']}, "
              f"elapsed_time_s {L['elapsed_time_s']}, solves_done {L['solves_done']}")
    except Exception as e:
        print(f"NOFSM {stem}: no run log row ({e})")
for a, b in (("with_r1", "without_r1"), ("with_r1", "with_r2"), ("without_r1", "without_r2"), ("with_r1", "with_where")):
    ha, hb = read(last(a)), read(last(b))
    d = np.abs(ha - hb)[land]
    print(f"NOFSM final table {a} against {b}, land: median {np.median(d):.3e} m, max {d.max():.3e} m, "
          f"{(d > 1e-3).sum()} cells over 1 mm of {land.sum()}")
    if a == "with_r1" and b == "without_r1":
        dd = np.where(land, np.abs(ha - hb), -1.0)
        order = np.argsort(dd, axis=None)[::-1][:8]
        for i in order:
            r, c = np.unravel_index(i, dd.shape)
            if dd[r, c] <= 0: break
            print(f"NOFSM   row {r} col {c}: z {z[r, c]:.3f} m, with {ha[r, c]:+.6f} m, without {hb[r, c]:+.6f} m, "
                  f"difference {ha[r, c] - hb[r, c]:+.3e} m")
PY

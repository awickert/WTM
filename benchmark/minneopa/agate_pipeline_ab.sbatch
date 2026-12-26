#!/bin/bash -l
#SBATCH --job-name=wtm-pipeline-ab
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=2:00:00
#SBATCH --output=pipelineab-%j.out
#
# THE EXTENDED FSM LEVEL BY LEVEL AGAINST UNIT BY UNIT (2026-12-25; branch pipeline-walk): two builds of the model on the
# SAME node, one after the other, Minneopa Creek at 30 m on a list of its own cells, the cells given out by drainage
# regions (partition.py), at 64 and then 16 ranks: OLD, NEW, OLD, NEW. The runs are agate_list_scaling.sbatch's
# (section 79's config, the crossing rule on, saturated start to equilibrium) with output.trace.timing.
#     sbatch --export=ALL,OLD=<tree of the old build>,NEW=<tree of the new build>,ONERANK=<a one-rank run's .out> \
#         benchmark/minneopa/agate_pipeline_ab.sbatch
# Each tree's build/wtm.x and its own inputs_3600_basin are used; the network and the owner maps are made once, with
# the NEW tree's hierarchy_export.x and partition.py. ONERANK (a one-rank run with output.trace.timing) is the
# --unitwork of partition.py --compare. The node is shared, so the load before each run is printed.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
OLD="${OLD:?the tree of the old build}"; NEW="${NEW:?the tree of the new build}"; ONERANK="${ONERANK:?a one-rank run with timing}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_pipeline_ab}/$SLURM_JOB_ID"
source "$NEW/scripts/msi_env.sh" test
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
echo "AB job $SLURM_JOB_ID, $(hostname); OLD $(git -C "$OLD" rev-parse --short HEAD) $OLD; NEW $(git -C "$NEW" rev-parse --short HEAD) $NEW"
IN=$NEW/benchmark/minneopa/inputs_3600_basin
"$NEW/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$NEW/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 16 64 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <old|new> <ranks>
    local tree stem=$1_n$2 load t0 code
    [ "$1" = old ] && tree=$OLD || tree=$NEW
    "$tree/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$RUNS/minneopa_owner_$2.tif"
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 -n "$2" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "AB $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|attempts|rejected|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "DROPPED|differed from the water sent|LakePartsPipe|ExtendedFsmPartsPipe" "$RUNS/$stem.out" "$RUNS/$stem.err" | head -3 | sed 's/^/    /'
}
for n in 64 16; do run old $n; run new $n; done
python3 - "$RUNS" "$IN/minneopa_t0_mask.tif" <<'PY'
import glob, sys
import numpy as np, rasterio
runs, mask = sys.argv[1:]
print("AB RANKTIME per run: residual over the ranks fastest / median / slowest; sums over the ranks of exchange, lake_out, damping_wait (s)")
for stem in ("old_n64", "new_n64", "old_n16", "new_n16"):
    rt = {}
    for line in open(f"{runs}/{stem}.out", errors="replace"):
        if line.startswith("RANKTIME rank="):
            kv = dict(q.split("=") for q in line.split()[1:])
            rt[int(kv["rank"])] = {k: float(v) for k, v in kv.items()}
    if not rt:
        print(f"AB   {stem}: no RANKTIME lines"); continue
    res = np.array([r["residual"] for r in rt.values()])
    s = {k: sum(r.get(k, 0.0) for r in rt.values()) for k in ("exchange", "lake_out", "damping_wait")}
    print(f"AB   {stem}: residual {res.min():.3f} / {np.median(res):.3f} / {res.max():.3f}; exchange {s['exchange']:.3f}, "
          f"lake_out {s['lake_out']:.3f}, damping_wait {s['damping_wait']:.3f}")
read = lambda f: rasterio.open(f).read(1).astype(np.float64)
land = read(mask) == 1
print("AB final water tables, new against old, over land: median and largest |new - old| (m), cells that differ at all")
for n in (64, 16):
    fo, fn = sorted(glob.glob(f"{runs}/old_n{n}_0*yr.tif")), sorted(glob.glob(f"{runs}/new_n{n}_0*yr.tif"))
    if not fo or not fn:
        print(f"AB   {n} ranks: a final table is missing"); continue
    a, b = read(fo[-1]), read(fn[-1])
    ok = land & np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[ok]
    print(f"AB   {n} ranks ({fo[-1].split('/')[-1]} against {fn[-1].split('/')[-1]}): land cells {d.size}, median {np.median(d):.3e}, "
          f"max {d.max():.3e}, differ {(d > 0).sum()}, a number in one only {int((land & (np.isfinite(a) != np.isfinite(b))).sum())}")
PY
for n in 64 16; do
  python3 "$NEW/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" --unitwork "$ONERANK" \
      --ranks "$n" --rectangles --compare "$RUNS/new_n$n.out" "$RUNS/minneopa_owner_$n.tif" --compare "$RUNS/old_n$n.out" "$RUNS/minneopa_owner_$n.tif" \
      > "$RUNS/compare_$n.out" 2>&1
  grep -E "COMPARE (on|totals)|^PATH" "$RUNS/compare_$n.out" | sed 's/^/AB /'
done

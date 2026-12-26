#!/bin/bash -l
#SBATCH --job-name=wtm-efsm-clocks
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=96gb
#SBATCH --time=3:00:00
#
# PER-LAKE CLOCKS IN THE BIG UNITS ONLY (branch efsm-clocks, 2026-12-26; dev.lake_clocks_from), MEASURED. The Minneopa
# DEM watershed (inputs_3600_dem_outlet_1m) to equilibrium from a saturated start, at make_config.sh's settings (the
# equilibrium step path of results.txt, section 95), output.trace.timing on, on one node, every rank pinned
# (srun --cpu-bind=cores). Arms: dev.lake_clocks_from at OFF (above every unit's size: every unit by turns, the extended
# FSM as it was), 58 and 250, on 1, 16 and 32 ranks (16 and 32 by partition.py's drainage regions), alternated: round 1
# in the order off, 58, 250 at each rank count, round 2 in the order 250, 58, off. For each run: its wall, the slowest
# rank's residual seconds (RANKTIME), the units run with clocks and by turns (EFSMTIME), and the chain's EFSMUNIT seconds
# (chain_sum.py, the chain fixed by the first one-rank run by turns); and its final water table held against the run by
# turns at the same rank count and round, on land: median and max of the difference, and the cells more than 1 mm apart.
#     sbatch --export=ALL,TREE=<built efsm-clocks tree>,IN=<inputs_3600_dem_outlet_1m>,RUNS=<folder> agate_efsm_clocks.sbatch
# ROUNDS (default "1 2") and RANKS (default "1 16 32") pick the runs.
set -uo pipefail
TREE="${TREE:?the efsm-clocks tree, built}"
IN="${IN:?the inputs (inputs_3600_dem_outlet_1m)}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
OFF=1000000000
source "$TREE/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"; cd "$RUNS" || exit 1
echo "EFSMCLOCKS job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), inputs $IN"
"$TREE/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$TREE/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 16 32 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <threshold> <ranks> <round>
    local T=$1 n=$2 r=$3 stem own="" t0 code load name
    name=$T; [ "$T" = "$OFF" ] && name=off
    stem=T${name}_n${n}_r${r}
    [ "$n" = 1 ] || own=$RUNS/minneopa_owner_$n.tif
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions $own
    sed -i -e "s|^  source: '.*'|  source: '$IN'|" -e "s|^dev:|dev:\n  lake_clocks_from: $T|" "$RUNS/$stem.yaml"
    grep -q "^  lake_clocks_from: $T" "$RUNS/$stem.yaml" || { echo "EFSMCLOCKS $stem: the config has no dev.lake_clocks_from"; exit 1; }
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    srun --mpi=pmi2 --cpu-bind=cores -n "$n" "$TREE/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" < /dev/null; code=$?
    echo "EFSMCLOCKS $stem exit $code wall $((SECONDS - t0)) s, load before $load after $(cut -d' ' -f1 /proc/loadavg)"
    grep -a "per-lake clocks in units of" "$stem.out" | sed 's/^/    /'
    grep -aE "^solves not converged|extended FSM calls" "$stem.out" | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$stem.err"
}
for r in ${ROUNDS:-1 2}; do
    order="$OFF 58 250"; [ "$r" = 2 ] && order="250 58 $OFF"
    for n in ${RANKS:-1 16 32}; do for T in $order; do run "$T" "$n" "$r"; done; done
done
python3 - "$RUNS" <<'PY'
import glob, os, re, sys
import numpy as np, rasterio
runs = sys.argv[1]
def last(stem):
    path = sorted(glob.glob(f"{runs}/{stem}_*.tif"))[-1]
    with rasterio.open(path) as s:
        return s.read(1).astype(float), s.nodata, os.path.basename(path)
for out in sorted(glob.glob(f"{runs}/T*_n*_r*.out")):
    stem = os.path.basename(out)[:-4]
    text = open(out, errors="replace").read()
    rk = [dict(re.findall(r"(\w+)=([-0-9.e+]+)", l)) for l in text.splitlines() if l.startswith("RANKTIME rank=")]
    et = [dict(re.findall(r"(\w+)=([-0-9.e+]+)", l)) for l in text.splitlines() if l.startswith("EFSMTIME rank=")]
    if not rk:
        print(f"EFSMCLOCKS {stem}: no RANKTIME"); continue
    res = [float(r["residual"]) for r in rk]
    ev = max(float(r["evaluations"]) for r in rk)
    cu = sum(float(e.get("clock_units", 0)) for e in et); tu = sum(float(e.get("turn_units", 0)) for e in et)
    print(f"EFSMCLOCKS {stem}: evaluations {ev:.0f}; residual slowest {max(res):.3f} s (rank {int(np.argmax(res))}), median {np.median(res):.3f} s; "
          f"efsm max {max(float(r['efsm']) for r in rk):.3f} s; unit runs with clocks {cu:.0f}, by turns {tu:.0f}")
    m = re.match(r"T(\w+)_n(\d+)_r(\d+)", stem)
    if m.group(1) == "off":
        continue
    ref, nd, fref = last(f"Toff_n{m.group(2)}_r{m.group(3)}")
    new, _, fnew = last(stem)
    land = ref != nd
    d = np.abs(new - ref)[land]
    print(f"EFSMCLOCKS {stem} against Toff_n{m.group(2)}_r{m.group(3)} ({fnew} / {fref}), {land.sum()} land cells: median {np.median(d):.3e} m, "
          f"max {d.max():.3e} m, cells over 1 mm {(d > 1e-3).sum()}")
PY
base=$(ls "$RUNS"/Toff_n1_r1.out 2>/dev/null)
if [ -n "$base" ]; then
    args=()
    for out in "$RUNS"/T*_n*_r*.out; do
        n=$(basename "$out" | sed -E 's/.*_n([0-9]+)_r.*/\1/')
        if [ "$n" = 1 ]; then args+=(--run "$out"); else args+=(--run "$out:$RUNS/minneopa_owner_$n.tif"); fi
    done
    python3 "$TREE/benchmark/region_partition/chain_sum.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" --base "$base" "${args[@]}"
fi
echo "EFSMCLOCKS done"

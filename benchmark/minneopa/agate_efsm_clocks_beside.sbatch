#!/bin/bash -l
#SBATCH --job-name=wtm-efsm-clocks-beside
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --mem=48gb
#SBATCH --time=3:00:00
#
# THE IDENTITY CHECK (WTM_EFSM_BESIDE) WITH PER-LAKE CLOCKS IN THE BIG UNITS (branch efsm-clocks, 2026-12-26). The
# Minneopa DEM watershed (inputs_3600_dem_outlet_1m) to equilibrium, make_config.sh's settings, every call of the
# extended FSM held against the frozen one: units with clocks (and the units of their part they send to) to the
# tolerance, every other unit to the last bit (src/extended_fsm.hpp, ExtendedFsmBeside). Three runs side by side, pinned:
# one rank with every unit by turns (dev.lake_clocks_from above every unit), one rank at 58, eight ranks (partition.py's
# drainage regions) at 58. For each: the check's totals, and every call that differs.
#     sbatch --export=ALL,TREE=<built efsm-clocks tree>,IN=<inputs_3600_dem_outlet_1m>,RUNS=<folder> agate_efsm_clocks_beside.sbatch
# ARMS ("name:threshold:ranks ...", default the three above) and TOTAL (the run's length, default 5000yr: to
# equilibrium) pick the runs. For each call whose counts differ, the log's `counts` line (the call's, then the frozen
# extended FSM's) is summed: in how many calls each count differs, and by how much in all.
set -uo pipefail
TREE="${TREE:?the efsm-clocks tree, built}"
IN="${IN:?the inputs (inputs_3600_dem_outlet_1m)}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$TREE/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"; cd "$RUNS" || exit 1
echo "CLOCKBESIDE job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg)"
"$TREE/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$TREE/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks 8 --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
arm() {   # arm <name> <threshold> <ranks>
    local d=$RUNS/$1 own=""
    mkdir -p "$d/beside"
    [ "$3" = 1 ] || own=$RUNS/minneopa_owner_$3.tif
    "$TREE/benchmark/minneopa/make_config.sh" 3600 "$d" efsm "${TOTAL:-5000yr}" 50yr regions $own
    sed -i -e "s|^  source: '.*'|  source: '$IN'|" -e "s|^dev:|dev:\n  lake_clocks_from: $2|" "$d/efsm.yaml"
    local t0=$SECONDS
    ( cd "$d" && WTM_EFSM_BESIDE=$d/beside srun --mpi=pmi2 --cpu-bind=cores --exact -n "$3" "$TREE/build/wtm.x" efsm.yaml > efsm.out 2> efsm.err < /dev/null
      echo "CLOCKBESIDE $1 exit $? wall $((SECONDS - t0)) s" )
}
ARMS=${ARMS:-off_n1:1000000000:1 T58_n1:58:1 T58_n8:58:8}
names=()
for a in $ARMS; do IFS=: read -r name T n <<< "$a"; names+=("$name"); arm "$name" "$T" "$n" & done
wait
for a in "${names[@]}"; do
    d=$RUNS/$a
    grep -a "per-lake clocks in units of" "$d/efsm.out" | sed "s/^/CLOCKBESIDE $a /"
    grep -a "BESIDE (process" "$d/efsm.err" | cut -c1-900 | sed "s/^/CLOCKBESIDE $a /"
    for f in "$d"/beside/beside.*.txt; do
        grep -a "^call" "$f" | grep -v "cells_differ 0 lakes_same 1 counts_same 1 sends_differ 0 memo_same 1 own_differ 0 changed_unmade 0 outside_prefix 0 f1 0 standing_unlike 0 units_differ 0" \
            | head -20 | cut -c1-300 | sed "s/^/    $a $(basename "$f") /"
        python3 - "$f" <<'PY' | sed "s/^/    $a /"
import sys
from collections import Counter
n, by, size = 0, Counter(), Counter()
for line in open(sys.argv[1], errors="replace"):
    if not line.startswith("counts "):
        continue
    q = line.split()
    n += 1
    for name in ("events", "merges", "splits", "spills", "stays", "ran_out"):
        i = q.index(name)
        a, b = int(q[i + 1]), int(q[i + 2])
        if a != b:
            by[name] += 1; size[name] += a - b
    i = q.index("dropped")
    if q[i + 1] != q[i + 2]:
        by["dropped"] += 1
print(f"{sys.argv[1].rsplit('/', 1)[1]}: calls whose counts differ {n}; by count (calls, call less frozen summed): "
      + ", ".join(f"{k} {by[k]} ({size[k]:+d})" for k in by))
PY
    done
done
echo "CLOCKBESIDE done"

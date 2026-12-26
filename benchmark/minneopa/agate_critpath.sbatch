#!/bin/bash -l
#SBATCH --job-name=wtm-critpath
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --mem=64gb
#SBATCH --time=3:00:00
#
# MINNEOPA CREEK AT 30 m: THE EXTENDED FSM'S CRITICAL PATH, BY SCHEDULE AND BY CUT, AND THE RECTANGLES BESIDE THEM, on one node.
# Section 79's config, rule on, saturated start to equilibrium, no serial FillSpillMerge in any arm (dev.fill_spill_merge
# false until the key was removed on 2026-12-26). Arms:
#   base    BASE tree (fe03577f: the extended FSM as a pipe, the first ready unit first) on the regions of partition.py
#   sched   NEW tree (the ready unit with the longest chain downstream first) on the same regions
#   cut     NEW tree on the cut for the predicted evaluation (partition.py --finish 60, priority lakes)
#   requal  NEW tree, parallel.layout rectangles, rank_cut equal, inputs_3600_basin with catchment_boundary (section 81)
#   rwork   the same, rank_cut work
#   sland   NEW tree on strips of whole columns of equal land (benchmark/region_partition/strips.py, as section 83's strips)
#   swork   NEW tree on strips of equal predicted work (strips.py: suggest_ranks.py's per-cell and per-lake constants)
#   list    NEW tree, the cell-list solve on ONE rank (the whole watershed; no owner map)
#   metis   NEW tree on METIS's k-way cut of the same pieces, land balanced (benchmark/region_partition/metis_cut.py, made
#           beforehand where pymetis is: METIS=<folder holding minneopa_metis_<n>.tif>; the arm is skipped without it)
# INPUTS: the inputs folder (default inputs_3600_basin, the HUC-10; inputs_3600_dem_outlet is the outlet's watershed from
# the DEM, Andy's study area since 2026-12-25), for the cell-list arms; the rectangle arms take inputs_3600_basin always.
# SUGGEST: before the runs, benchmark/region_partition/suggest_ranks.py on the exported network with its constants, and
# after them again with the one-rank list run's measured unit seconds when there is one (list_n1_r1).
# At each rank count of RANKS (default 64 16 8 4) the arms run in the order of ARMS and then back (default base sched cut
# metis requal rwork rwork requal metis cut sched base; ARMS_<n> for n ranks alone). The final water tables of each run are compared with base's first run.
#     sbatch --export=ALL,BASE=<tree>,NEW=<tree>,RUNS=<folder>,UNITWORK=<one-rank run with output.trace.timing> \
#         benchmark/minneopa/agate_critpath.sbatch
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0, for
# comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
# BIND: srun --cpu-bind for every run (default cores: each rank held on one core; none for srun's own default).
# Pinned, 16 ranks of the DEM watershed took 62 s against 99 s (Agate job 11222823, results section 92).
BIND=${BIND:-cores}
BASE="${BASE:?the tree at fe03577f, built}"
NEW="${NEW:?the tree to measure, built}"
TOOLS="${TOOLS:-$NEW}"   # the tree whose scripts (partition, strips, configs, settle times) are used; NEW's binary runs
UNITWORK="${UNITWORK:-}"   # a one-rank run of the list with output.trace.timing (EFSMUNIT lines, UNITWORK before 2026-12-26); the cut, sland and swork arms need it
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
source "$TOOLS/scripts/msi_env.sh" test
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network"
# REFDIR: a folder holding the REF run's rasters, linked here so that every run is compared with that one run
[ -n "${REFDIR:-}" ] && [ -n "${REF:-}" ] && ln -s "$REFDIR/$REF"_0*.tif "$RUNS/"
INPUTS=${INPUTS:-inputs_3600_basin}
IN=$TOOLS/benchmark/minneopa/$INPUTS
RANKS=${RANKS:-64 16 8 4}
PR=$(for n in $RANKS; do [ "$n" -gt 1 ] && printf '%s ' "$n"; done)   # the rank counts that are cut (1 rank is not)
echo "CRITPATH job $SLURM_JOB_ID, base $(git -C "$BASE" rev-parse --short HEAD), new $(git -C "$NEW" rev-parse --short HEAD), tools $(git -C "$TOOLS" rev-parse --short HEAD), $(hostname), $INPUTS, cpu-bind $BIND; $STEP_SAYS"
"$TOOLS/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
# the regions as runs take them (a unit's lake work its cells), and the cut for the predicted evaluation (the one-rank seconds)
python3 "$TOOLS/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks $PR --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
python3 "$TOOLS/benchmark/region_partition/suggest_ranks.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --name minneopa | sed 's/^/SUGGEST constants: /'
if [ -n "$UNITWORK" ]; then
python3 "$TOOLS/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --unitwork "$UNITWORK" --priority lakes --finish 60 --ranks $PR --name predicted --out "$RUNS" > "$RUNS/partition_finish.out" \
    || { tail "$RUNS/partition_finish.out"; exit 1; }
grep -E "^(PATH|ROW)" "$RUNS/partition_finish.out"
python3 "$TOOLS/benchmark/region_partition/strips.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --unitwork "$UNITWORK" --priority lakes --ranks $PR --name minneopa --out "$RUNS" > "$RUNS/strips.out" \
    || { tail "$RUNS/strips.out"; exit 1; }
grep -E "^(STRIPS|PATH)" "$RUNS/strips.out"
fi
run() {   # run <tree> <ranks> <stem> <layout: regions|equal|work> <owner map or ->
    local tree=$1 n=$2 stem=$3 lay=$4 own=$5 load t0 code
    if [ "$lay" = regions ]; then
        "$TOOLS/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr regions "$own"
        sed -i -e "s|/inputs_3600_basin'|/$INPUTS'|" "$RUNS/$stem.yaml"
    else
        "$TOOLS/benchmark/minneopa/make_config.sh" 3600 "$RUNS" "$stem" 5000yr 50yr rectangles
        sed -i -e "s|^  source: '\(.*\)/inputs_3600'|  source: '\1/inputs_3600_basin'|" -e "s|^  land: neumann_toposlope|  land: catchment_boundary|" \
               -e "s|^  layout: rectangles|  layout: rectangles\n  rank_cut: $lay|" "$RUNS/$stem.yaml"
    fi
    step_path "$RUNS/$stem.yaml" || exit 1
    # CROSSING: solver.time_step.crossing_rule set in every run (off by default from 962871db; section 79 has it on)
    [ -z "${CROSSING:-}" ] || sed -i -e "s|^    mode: adaptive   # the default|&\n    crossing_rule: $CROSSING   # section 79's config|" "$RUNS/$stem.yaml"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$n" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "CRITPATH $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|couple|snes|solver|passes|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged" "$RUNS/$stem.out" | head -1 | sed 's/^/    /'
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
}
ARMS=${ARMS:-base sched cut metis requal rwork rwork requal metis cut sched base}
for n in $RANKS; do
    declare -A seen=()
    v="ARMS_$n"; arms=${!v:-$ARMS}   # ARMS_<n>: the arms at n ranks only (e.g. ARMS_4 for one run of each)
    for arm in $arms; do
        seen[$arm]=$(( ${seen[$arm]:-0} + 1 ))
        stem="${arm}_n${n}_r${seen[$arm]}"
        case $arm in
            base)   run "$BASE" "$n" "$stem" regions "$RUNS/minneopa_owner_$n.tif" ;;
            list)   run "$NEW" "$n" "$stem" regions "" ;;
            sched)  run "$NEW" "$n" "$stem" regions "$RUNS/minneopa_owner_$n.tif" ;;
            cut)    run "$NEW" "$n" "$stem" regions "$RUNS/predicted_finish_$n.tif" ;;
            sland)  run "$NEW" "$n" "$stem" regions "$RUNS/minneopa_strips_land_$n.tif" ;;
            swork)  run "$NEW" "$n" "$stem" regions "$RUNS/minneopa_strips_work_$n.tif" ;;
            requal) run "$NEW" "$n" "$stem" equal - ;;
            rwork)  run "$NEW" "$n" "$stem" work - ;;
            metis)  [ -f "${METIS:-}/minneopa_metis_$n.tif" ] && run "$NEW" "$n" "$stem" regions "$METIS/minneopa_metis_$n.tif" ;;
        esac
    done
    unset seen
done
# per run: wall is above; here the residual per rank (fastest / median / slowest) and the waits summed over ranks
for f in "$RUNS"/*_n*_r*.out; do
    python3 - "$f" <<'PY'
import sys, numpy as np
rt = [dict(q.split("=") for q in l.split()[1:]) for l in open(sys.argv[1], errors="replace") if l.startswith("RANKTIME rank=")]
if not rt:
    sys.exit()
g = lambda k: np.array([float(r[k]) for r in rt])
res = g("residual")
print(f"CRITPATH {sys.argv[1].rsplit('/', 1)[1][:-4]:<16} evaluations {g('evaluations').max():.0f} residual fastest {res.min():.3f} median "
      f"{np.median(res):.3f} slowest {res.max():.3f} | exchange sum {g('exchange').sum():.3f}, lake_out sum {g('lake_out').sum():.3f}, "
      f"damping_wait sum {g('damping_wait').sum():.3f}")
PY
done
python3 "$TOOLS/benchmark/minneopa/settle_time.py" "$RUNS"/*_n*_r*.out
[ -f "$RUNS/list_n1_r1.out" ] && python3 "$TOOLS/benchmark/region_partition/suggest_ranks.py" --network "$RUNS/network" \
    --mask "$IN/minneopa_t0_mask.tif" --unitwork "$RUNS/list_n1_r1.out" --name minneopa | sed 's/^/SUGGEST measured: /'
python3 - "$RUNS" <<'PY'
import glob, sys
import numpy as np, rasterio
runs = sys.argv[1]
def last(stem):
    path = sorted(glob.glob(f"{runs}/{stem}_0*.tif"))[-1]
    with rasterio.open(path) as s:
        return s.read(1).astype(float), s.nodata
import os
REF = os.environ.get("REF")   # one stem every run is compared with (else base's first run at each rank count)
groups = ([(None, REF)] if REF else
          [(n, f"base_n{n}_r1") for n in sorted({int(p.split("_n")[1].split("_")[0]) for p in glob.glob(f"{runs}/base_n*_r1_0*.tif")}, reverse=True)])
for n, refstem in groups:
    ref, nd = last(refstem)
    land = ref != nd
    pat = f"{runs}/*_n*_r*_0*.tif" if n is None else f"{runs}/*_n{n}_r*_0*.tif"
    for stem in sorted({p.split("/")[-1].rsplit("_", 2)[0] for p in glob.glob(pat)} - {refstem}):
        a = last(stem)[0]
        d = np.abs(a - ref)[land]
        print(f"CRITPATH {stem} against {refstem} on {land.sum()} land cells: median {np.median(d):.3e} m, "
              f"max {d.max():.3e} m, over 1 mm {(d > 1e-3).sum()}")
PY

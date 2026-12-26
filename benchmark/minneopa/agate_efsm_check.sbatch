#!/bin/bash -l
#SBATCH --job-name=wtm-efsm-check
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32gb
#SBATCH --time=2:00:00
#
# THE RENAMES OF 2026-12-26 CHANGE NO ANSWER. First the lake walk became the extended FSM (its files, its identifiers,
# the timing tags EFSMTIME and EFSMUNIT, and the FSM time line); then, branch efsm-events, "walk" became
# FillSpillMerge's alone (LakeWalk* -> ExtendedFsm*, RANKTIME efsm=, LAKEREACH calls=, "N extended FSM calls", the
# EFSM switches and tags). One job, NEW (the renamed tree, built) against BASE (a build of the same source before the
# rename):
#   (a) the unit level (tests/check.sh unit; its log_schema and unit_tests again by hand on BASE and NEW, logs
#       kept), the frozen extended FSM's check (margin_frozen_check.py) and every
#       lake_in_solve* suite, NEW's binaries;
#   (b) Minneopa Creek at 30 m (INPUTS, default inputs_3600_dem_outlet) on RANKS ranks (default 8) on partition.py's
#       regions, agate_critpath.sbatch's config, BASE and NEW in folders of their own
#       under one stem, and every raster each writes compared byte for byte (cmp), and band by band with every
#       metadata item (a raster carries written_by_commit); then the lines of NEW's stderr that
#       give the FSM time (one: rank 0's) against BASE's (one a rank);
#   (c) benchmark/region_partition/test_partition.py, and again with --bites (REGION_NETWORKS, REGION_MINNEOPA_MASK);
#   (d) suggest_ranks.py on a one-rank NEW run of the same config (EFSMUNIT lines, RANKTIME efsm=) and on OLDUNIT, an
#       older one-rank run (UNITWORK lines, RANKTIME walk=); with BASEONE=1, on a one-rank BASE run too (EFSMUNIT
#       lines, RANKTIME walk=: the form between the two renames).
#     sbatch --export=ALL,BASE=<tree>,NEW=<tree>,RUNS=<folder>,OLDUNIT=<.out>,REGION_NETWORKS=<dir>,REGION_MINNEOPA_MASK=<tif> \
#         benchmark/minneopa/agate_efsm_check.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
BASE="${BASE:?the tree before the rename, built}"
NEW="${NEW:?the renamed tree, built}"
OLDUNIT="${OLDUNIT:?a one-rank run with UNITWORK lines}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
INPUTS=${INPUTS:-inputs_3600_dem_outlet}
RANKS=${RANKS:-8}
source "$NEW/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS/network" "$RUNS/base" "$RUNS/new" "$RUNS/one" "$RUNS/one_base"
echo "EFSM job $SLURM_JOB_ID, $(hostname); base $(git -C "$BASE" rev-parse --short HEAD), new $(git -C "$NEW" rev-parse --short HEAD), $INPUTS, $RANKS ranks"

# (a) the unit level and the lake_in_solve suites
( cd "$NEW" && tests/check.sh unit 2>&1 | tail -6 ) | sed 's/^/EFSM unit: /'
# the two parts of the unit level that can fail, run by hand on BOTH trees with their logs kept (check.sh keeps them
# in the node's /tmp): what fails on BASE as well is not the rename's
for w in base new; do
    [ $w = base ] && tree=$BASE || tree=$NEW
    ( cd "$tree/tests" && ./log_schema/run.sh "$tree/build/wtm.x" > "$RUNS/log_schema_$w.log" 2>&1 ); code=$?
    echo "EFSM $w log_schema exit $code: $(grep -a 'FAIL\|LOG SCHEMA' "$RUNS/log_schema_$w.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
    ( cd "$tree/tests" && ./run_unit_tests.sh "$tree/build/test_dmda.x" > "$RUNS/unit_tests_$w.log" 2>&1 ); code=$?
    echo "EFSM $w unit_tests exit $code: $(grep -a 'n=\|PASSED\|FAILED' "$RUNS/unit_tests_$w.log" | head -8 | tr '\n' ' ' | cut -c1-400)"
done
( cd "$NEW" && python3 benchmark/minneopa/margin_frozen_check.py 2>&1 ) | sed 's/^/EFSM frozen copy: /'
# each suite on BASE and on NEW: a check that fails on both is not the rename's; the FAIL lines of each are printed
for s in "$NEW"/tests/lake_in_solve*/; do
    s=$(basename "$s"); [ -f "$NEW/tests/$s/run.sh" ] || continue
    for w in base new; do
        [ $w = base ] && tree=$BASE || tree=$NEW
        t0=$SECONDS
        ( cd "$tree/tests" && "./$s/run.sh" "$tree/build/wtm.x" > "$RUNS/suite_${s}_$w.log" 2>&1 ); code=$?
        echo "EFSM suite $s $w exit $code ($((SECONDS - t0)) s); $(grep -acE '^ *OK +' "$RUNS/suite_${s}_$w.log") OK lines; failing checks: $(grep -aE '^ *FAIL +[A-Z]' "$RUNS/suite_${s}_$w.log" | awk '{print $2}' | sort | tr '\n' ' ')"
    done
done

# (b) BASE and NEW, one config, every raster byte for byte
IN=$NEW/benchmark/minneopa/$INPUTS
"$NEW/build-region/hierarchy_export.x" "$IN/minneopa_t0_topography.tif" "$IN/minneopa_t0_mask.tif" "$RUNS/network" > "$RUNS/export.out" || exit 1
python3 "$NEW/benchmark/region_partition/partition.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --ranks "$RANKS" --name minneopa --out "$RUNS" > "$RUNS/partition.out" || { tail "$RUNS/partition.out"; exit 1; }
run() {   # run <tree> <folder> <ranks> <owner map, or empty for one rank>
    local tree=$1 dir=$2 n=$3 own=$4 stem=efsm t0 code
    "$NEW/benchmark/minneopa/make_config.sh" 3600 "$dir" "$stem" 5000yr 50yr regions "$own"
    sed -i -e "s|/inputs_3600_basin'|/$INPUTS'|" \
           -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$dir/$stem.yaml"
    t0=$SECONDS
    ( cd "$dir" && srun --mpi=pmi2 -n "$n" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "EFSM run $dir on $n ranks: exit $code, wall $((SECONDS - t0)) s; $(grep -ac '^EFSMTIME' "$dir/$stem.out") EFSMTIME, $(grep -ac '^WALKTIME' "$dir/$stem.out") WALKTIME, $(grep -ac '^EFSMUNIT' "$dir/$stem.out") EFSMUNIT, $(grep -ac '^UNITWORK' "$dir/$stem.out") UNITWORK lines; RANKTIME with efsm= $(grep -ac '^RANKTIME .* efsm=' "$dir/$stem.out"), with walk= $(grep -ac '^RANKTIME .* walk=' "$dir/$stem.out"); LAKEREACH with calls= $(grep -ac '^LAKEREACH .* calls=' "$dir/$stem.out"), with walks= $(grep -ac '^LAKEREACH .* walks=' "$dir/$stem.out"); lake report: $(cat "$dir/$stem.out" "$dir/$stem.err" | grep -ac 'extended FSM calls; events') 'extended FSM calls', $(cat "$dir/$stem.out" "$dir/$stem.err" | grep -ac 'lake walks; events') 'lake walks'"
    [ "$code" = 0 ] || tail -5 "$dir/$stem.err"
}
run "$BASE" "$RUNS/base" "$RANKS" "$RUNS/minneopa_owner_$RANKS.tif"
run "$NEW"  "$RUNS/new"  "$RANKS" "$RUNS/minneopa_owner_$RANKS.tif"
same=0; differ=0
for f in "$RUNS"/base/*.tif; do
    b=$(basename "$f")
    if cmp -s "$f" "$RUNS/new/$b"; then same=$((same + 1)); echo "EFSM cmp $b identical"
    else differ=$((differ + 1)); echo "EFSM cmp $b DIFFERS"; fi
done
echo "EFSM cmp: $same rasters identical, $differ differ, of $(ls "$RUNS"/base/*.tif | wc -l) (base) and $(ls "$RUNS"/new/*.tif | wc -l) (new)"
# A raster carries the build that wrote it (written_by_commit), so the files of two builds differ in that tag. So also:
# every band's bytes, and every metadata item, compared one by one, and the items that differ named.
python3 - "$RUNS/base" "$RUNS/new" <<'PY'
import glob, os, sys
from osgeo import gdal
gdal.UseExceptions()
a_dir, b_dir = sys.argv[1], sys.argv[2]
same_all = 0; files = sorted(glob.glob(os.path.join(a_dir, "*.tif")))
for pa in files:
    f = os.path.basename(pa); da, db = gdal.Open(pa), gdal.Open(os.path.join(b_dir, f))
    bands = da.RasterCount == db.RasterCount and all(
        da.GetRasterBand(i).ReadRaster() == db.GetRasterBand(i).ReadRaster()
        and da.GetRasterBand(i).GetDescription() == db.GetRasterBand(i).GetDescription()
        for i in range(1, da.RasterCount + 1))
    geo = da.GetGeoTransform() == db.GetGeoTransform() and da.GetProjection() == db.GetProjection()
    differ = []
    for dom in set((da.GetMetadataDomainList() or []) + (db.GetMetadataDomainList() or [])):
        ma, mb = da.GetMetadata(dom) or {}, db.GetMetadata(dom) or {}
        differ += [f"{dom}:{k}" for k in sorted(set(ma) | set(mb)) if ma.get(k) != mb.get(k)]
    ok = bands and geo
    same_all += ok
    print(f"EFSM bands {f}: {da.RasterCount} band(s) {'bit-identical' if bands else 'DIFFER'}, geotransform and "
          f"projection {'same' if geo else 'DIFFER'}; metadata items that differ: {', '.join(differ) or 'none'}")
print(f"EFSM bands: {same_all} of {len(files)} rasters have every band bit-identical")
PY
for w in base new; do
    echo "EFSM FSM time lines in $w's stderr: $(grep -ac 'FSM time (report)' "$RUNS/$w/efsm.err") in all, $(grep -a 'FSM time (report)' "$RUNS/$w/efsm.err" | head -1)"
done

# (c) the partition tool's tests
( cd "$NEW/benchmark/region_partition" && python3 test_partition.py 2>&1 | tail -4 ) | sed 's/^/EFSM test_partition: /'
( cd "$NEW/benchmark/region_partition" && python3 test_partition.py --bites 2>&1 | tail -4 ) | sed 's/^/EFSM test_partition --bites: /'

# (d) suggest_ranks.py on the new tag and on the old
run "$NEW" "$RUNS/one" 1 ""
python3 "$NEW/benchmark/region_partition/suggest_ranks.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --unitwork "$RUNS/one/efsm.out" --name minneopa 2>&1 | sed 's/^/EFSM suggest new tag: /'
python3 "$NEW/benchmark/region_partition/suggest_ranks.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
    --unitwork "$OLDUNIT" --name minneopa 2>&1 | sed 's/^/EFSM suggest old tag: /'
if [ "${BASEONE:-0}" = 1 ]; then
    run "$BASE" "$RUNS/one_base" 1 ""
    python3 "$NEW/benchmark/region_partition/suggest_ranks.py" --network "$RUNS/network" --mask "$IN/minneopa_t0_mask.tif" \
        --unitwork "$RUNS/one_base/efsm.out" --name minneopa 2>&1 | sed 's/^/EFSM suggest between tags: /'
fi
echo "EFSM done"

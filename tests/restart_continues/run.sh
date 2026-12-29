#!/usr/bin/env bash
# ASSUMES: fixed-dt, adaptive-dt, surface-water-routing, restart-equivalence   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SNAPSHOT CARRIES THE STATE: does a run started from one continue the run that wrote it?
#
# Every snapshot <prefix><n>_<T>yr.tif holds the water table (band 1) and everything else the model
# carries from one step to the next (src/restart.hpp). A run whose starting water table is such a
# file continues from the state in it. Before, a snapshot held the table alone, and the first steps
# of a run started from it filled every lake in one instant: on Corsica at 5-yr steps the first
# ten years after such a start jumped by up to 9 m (benchmark/corsica_transient).
#
# THE CHECK IS AN IDENTITY, and it is what proves the catalog in the file complete: a run split in
# two at a report must end exactly where the unbroken run ends. Anything a step reads from the step
# before it that the file does not carry shows as a difference.
#
# Two fixtures. tests/lake_fill's slug of water settling into a lake (inputs_slug), 32 steps per
# year, half a year unbroken against two quarter years. And tests/marginal_lake's bowl, whose lake
# edge evaporates at a rate between land and open water, 60 years unbroken against two of 30.
#
# THE SLUG FIXTURE'S PLAIN IS TILTED TOWARDS ITS LAKE (2026-12-29; tests/lake_fill/make_inputs.py, TILT). It was
# exactly level, so where its water went was a tie; under the depression hierarchy's present rule a level plain
# between a lake and the sea drains to the sea, the lake got the water of 224 cells where it had 400, and it stood
# 1.720393447 m deep at the end of the unbroken run where it had stood 3.909996640 m. On that lake the run started
# from band 1 alone ended on the unbroken run's water to 13 digits (0.002 m3 apart, where 3747 m3 before), so BITES
# read 1.426e-13 m and failed: the lake_fill arm no longer showed what the carried state is for. Why the lost state
# is recovered on the shallower lake was not measured. With the tilt the lake stands 3.721116726 m deep and BITES
# reads 2.545e-07 m (Agate jobs 11565211, 11566110, 11568625, 11575957). RISES, below, says so in the suite.
#
# Asserts:
#   CARRIES    : the last snapshot names the carried fields, band 1 is the water table, and the
#                snapshot written before the first step holds the table alone.
#   CONTINUES  : fixed steps. Every field of the final snapshot is the same, split or unbroken.
#   ADAPTIVE   : the same under adaptive steps, where the step controller's memory is carried too.
#                Not bit for bit: the split run's clock starts again from zero, and rounding of the
#                clock reaches the table (found on Corsica: 2.3e-12 m, and exactly 0 with the clock
#                carried over as a probe).
#   MARGINAL   : the bowl, fixed steps: the same, split or unbroken. It is the fixture on which the
#                carried evaporation fractions matter (1.5 m without them, measured by leaving
#                them out of the load).
#   RANKS      : written on 1 rank, continued on 4, against the unbroken run on 1 rank.
#   CUT        : written on 4 ranks under the equal cut of the grid (parallel.rank_cut: equal, 2 columns by
#                2 rows of rectangles), continued on 4 under the land cut as 4 columns by 1 row, against the
#                unbroken run on 1 rank. The file holds whole fields in the grid's own order, not any rank's
#                part of them, so a run may be continued under another cut; this arm is what says so. Its
#                guard: the two runs' own RANKTIME lines (output.trace.timing, on in this arm alone) must say
#                that some rank holds another number of cells, or of land cells, in one than in the other. Two cuts
#                that agree in every count would fail the guard though they differ; two that do not cannot be one.
#   BITES      : the second half started from band 1 alone does NOT end exactly where the unbroken
#                run ends, on either fixture. Without this the checks above could pass on a
#                fixture that carries nothing.
#   RISES      : the guard of BITES on the lake_fill arm (2026-12-29): at the end of the unbroken run the lake
#                stands deeper than RISE_MIN on every cell of its floor, so it has taken the plain's water. On a
#                lake that took only part of it BITES read 1.426e-13 m (the note on the tilted plain, above).
#   TABLE ALONE: ...but it ends close. The first steps of a run from a table alone iterate, with
#                the supplied table leveled first, and find the carried state again nearly.
#   REFUSED    : a snapshot from another grid stops the run, naming the two sizes.
#   REFUSED OLD: a snapshot of version 1 (written before 2026-12-25: this suite's own snapshot with its version mark
#                set to 1 and its water_in_transit and first_pass_change removed, which is what such a file is) stops
#                the run, naming the version and the water in transit; one of version 2 (its mark set to 2 and its
#                first_pass_change removed) stops it naming version 2 and first_pass_change.
#   REFUSED LACKING: a snapshot of the current version lacking one carried scalar (first_pass_change; water_in_transit)
#                stops the run, naming that scalar: there is no default for a carried value (Andy, 2026-12-25: no
#                snapshot from before need stay readable).
#
# THE BOOKS CONTINUE TOO (2026-12-25; benchmark/minneopa/results.txt, section 60). Water owed to the next step that the
# leveling of the table of record sent over a sill (the water in transit) is counted as stored by the run log; a
# snapshot carries it since version 2, and the continued run's budget baseline includes it. Before, the continued
# run's books were short of it for the whole run (6.62e+04 m3 here, on tests/lake_in_solve's shipped fixture split at
# 12 yr, job 11076200). These arms run that fixture (routing: continuous, method: iterated), 16 yr against 12 + 4, where
# water is in transit at the split, at fixed and adaptive steps, from 1 rank to 4 and from the equal cut to the land
# cut; and with surface_water.remove_after_step: true at fixed and adaptive steps. tests/restart_books.py states the
# three questions of each check.
#   BASELINE   : the second half's printed budget baseline is the stored volume the first half ended with, read from
#                the snapshot, exactly, and its water in transit the snapshot's. Guard: water in transit at the split
#                (not under remove_after_step, where none is: 0 at every report, job 11077275).
#   BOOKS      : the second half's budget_residual at its first report against the unbroken run's change over the same
#                report, within BOOKS_TOL of the report's recharge.
#   REMOVED    : remove_after_step: the same CONTINUES, BASELINE and BOOKS.
#   REMOVED BOOKS: remove_after_step: the unbroken runs' books CLOSE, at every report (CLOSES_TOL) and every step
#                (STEP_TOL), at fixed and adaptive steps under continuous and under impulse and off; and the deletion
#                moves the model's store by exactly what it books (REMOVEDTRACE, IDENT_TOL). Until 2026-12-25 they did
#                not: the deleted water was booked in total_surface_removed, which the books count as the solve's
#                hand-over to the routing, and budget_residual grew by 4.9e-01 of each report's recharge at fixed steps
#                (job 11077275; results.txt, sections 60 and 64). This assertion was then "closure is not asserted; the
#                restart must only not change them". Under off the same: the water the solve hands to the surface,
#                which nothing routes, 6.8e-01.
#   HAND-OFF   : a snapshot of a run under continuous, with water in transit, continued under a routing that writes no
#                hand-off of its own: off, impulse, and impulse with infiltration_during_flow (the recharge built on
#                rank 0). The hand-off is delivered by the first step and then spent: the books close at every report
#                (CLOSES_TOL) and every step (STEP_TOL). Guard: water in transit in the starting snapshot.
#   CHECKED    : the second halves' RESTARTCHECK (output.trace.budget): the snapshot's solve table and owed water,
#                leveled with the coupling's own functions, give its band 1 and water in transit bit for bit; under
#                remove_after_step the line says it was not made.
# SHOWN TO BITE 2026-12-25, on Agate. A throwaway build that takes the continued run's baseline BEFORE the water in
# transit is read (the defect, put back by WTM_BITE_BASELINE, never committed): BASELINE and BOOKS fail, apart
# -6.622e+04 m3 (fixed, 1 rank then 4, cut) and -3.941e+04 m3 (adaptive); REMOVED does not, having no water in
# transit at its split. Job 11077792. The binary before the fix (8f4af4e9): REFUSED OLD fails (exit 0: it reads the
# version-1 file), BASELINE, REMOVED and CHECKED fail (no baseline line, no RESTARTCHECK), BOOKS fails (-6.622e+04,
# -3.941e+04 m3). Job 11077791.
#
# Usage:  tests/restart_continues/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f ../lake_fill/inputs_slug/lake_fill_t0_topography.tif ]] || (cd ../lake_fill && python3 make_inputs.py >/dev/null)
[[ -f ../multilake/inputs/multilake_t0_topography.tif ]] || (cd ../multilake && python3 make_inputs.py >/dev/null)
[[ -f ../marginal_lake/inputs/bowl_t0_topography.tif ]] || (cd ../marginal_lake && python3 make_inputs.py >/dev/null)
make_work restart
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"

run() { # $1 stem, $2 initial_water_table, $3 total, $4 mode, $5 ranks, $6 inputs dir, $7 rank cut (equal), $8.. PETSc options
  sed -e "s|@INPUTS@|$(readlink -f "${6:-../lake_fill/inputs_slug}")|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@IWT@|$2|" -e "s|@TOTAL@|$3|" -e "s|@MODE@|$4|" config.yaml > "$WORK/$1.yaml"
  [ "$4" = adaptive ] && sed -i 's|^    # @ADAPTIVE@.*|    dt_min: "9.855s"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' "$WORK/$1.yaml"
  [ "${7:-equal}" = equal ] || sed -i "s|^  rank_cut: equal.*|  rank_cut: $7   # this arm's subject|" "$WORK/$1.yaml"
  case "$1" in cut_*) sed -i "s|^    timing: false.*|    timing: true   # the CUT arm's guard reads the cells each rank holds|" "$WORK/$1.yaml" ;; esac
  if [ "$5" = 1 ]; then "$WTM" "$WORK/$1.yaml" "${@:8}" > "$WORK/$1.err" 2>&1
  else "$MPIRUN" -n "$5" "$WTM" "$WORK/$1.yaml" "${@:8}" > "$WORK/$1.err" 2>&1; fi
}
must() { run "$@" || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }; }
restart_of() { ls "$WORK/$1"_0*.tif | sort | tail -1; }   # the run's last snapshot
echo "=== the snapshot carries the state: does a run started from one continue the run that wrote it? ==="
for m in fixed adaptive; do
  must ${m}_whole supplied 0.5yr $m 1
  must ${m}_half1 supplied 0.25yr $m 1
  must ${m}_half2 "$(restart_of ${m}_half1)" 0.25yr $m 1
done
must ranks_half2 "$(restart_of fixed_half1)" 0.25yr fixed 4
must cut_half1 supplied 0.25yr fixed 4
must cut_half2 "$(restart_of cut_half1)" 0.25yr fixed 4 "" land -da_processors_x 4 -da_processors_y 1
# The table alone: band 1 of the same snapshot, written to a file of its own.
"$PY" - "$(restart_of fixed_half1)" "$WORK/table_alone.tif" <<'PY'
import sys
from osgeo import gdal
gdal.UseExceptions()
src = gdal.Open(sys.argv[1])
dst = gdal.GetDriverByName("GTiff").Create(sys.argv[2], src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Float64)
dst.SetGeoTransform(src.GetGeoTransform()); dst.SetProjection(src.GetProjection())
dst.GetRasterBand(1).WriteArray(src.GetRasterBand(1).ReadAsArray()); dst = None
PY
must table_half2 "$WORK/table_alone.tif" 0.25yr fixed 1
strip_state() { # $1 snapshot, $2 output: band 1 alone
"$PY" - "$1" "$2" <<'PY'
import sys
from osgeo import gdal
gdal.UseExceptions()
src = gdal.Open(sys.argv[1])
dst = gdal.GetDriverByName("GTiff").Create(sys.argv[2], src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Float64)
dst.SetGeoTransform(src.GetGeoTransform()); dst.SetProjection(src.GetProjection())
dst.GetRasterBand(1).WriteArray(src.GetRasterBand(1).ReadAsArray()); dst = None
PY
}
# MARGINAL: tests/marginal_lake's own config, at 1-yr steps, from its saturated start.
bowl() { # $1 stem, $2 total, $3 initial_water_table
  sed -e "s|@INPUTS@|$(readlink -f ../marginal_lake/inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|31536000|" -e "s|@REPORT@|5|" -e "s|total: \"300yr\"|total: \"$2\"|" \
      -e "s|initial_water_table: saturated|initial_water_table: $3|" ../marginal_lake/config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
bowl bowl_whole 60yr saturated
bowl bowl_half1 30yr saturated
bowl bowl_half2 30yr "$(restart_of bowl_half1)"
strip_state "$(restart_of bowl_half1)" "$WORK/bowl_table_alone.tif"
bowl bowl_table2 30yr "$WORK/bowl_table_alone.tif"
# REFUSED: this fixture's snapshot, given to a run on tests/multilake's grid.
run wrong_grid "$(restart_of fixed_half1)" 0.25yr fixed 1 ../multilake/inputs
sed -i "s|region: 'lake_fill'|region: 'multilake'|" "$WORK/wrong_grid.yaml"
"$WTM" "$WORK/wrong_grid.yaml" > "$WORK/wrong_grid.err" 2>&1; WRONG_RC=$?
# REFUSED OLD, REFUSED LACKING: this fixture's snapshot with its version mark set ($3; "" keeps it) and scalars removed.
doctor() { # $1 snapshot, $2 output, $3 version or "", $4.. scalars to remove (each must be there to remove)
"$PY" - "$@" <<'PY'
import shutil, sys
from osgeo import gdal
gdal.UseExceptions()
shutil.copy(sys.argv[1], sys.argv[2])
ds = gdal.Open(sys.argv[2], gdal.GA_Update)
md = ds.GetMetadata("WTM_RESTART")
if sys.argv[3]: md["version"] = sys.argv[3]
for k in sys.argv[4:]: md.pop(k)
ds.SetMetadata(md, "WTM_RESTART"); ds = None
PY
}
doctor "$(restart_of fixed_half1)" "$WORK/old_v1.tif" 1 water_in_transit first_pass_change stored_volume_of_that_run
run old_v1 "$WORK/old_v1.tif" 0.25yr fixed 1; OLD_RC=$?
doctor "$(restart_of fixed_half1)" "$WORK/old_v2.tif" 2 first_pass_change
run old_v2 "$WORK/old_v2.tif" 0.25yr fixed 1; OLD2_RC=$?
doctor "$(restart_of fixed_half1)" "$WORK/lack_fpc.tif" "" first_pass_change
run lack_fpc "$WORK/lack_fpc.tif" 0.25yr fixed 1; LACK_FPC_RC=$?
doctor "$(restart_of fixed_half1)" "$WORK/lack_wit.tif" "" water_in_transit
run lack_wit "$WORK/lack_wit.tif" 0.25yr fixed 1; LACK_WIT_RC=$?
# BASELINE, BOOKS, REMOVED: tests/lake_in_solve's shipped fixture. $1 stem, $2 total, $3 start, $4 fixed|adaptive,
# $5 ranks, $6 rank cut, $7 remove_after_step (false|true), $8 routing (continuous, the default; impulse and off take
# one coupling pass, the most they allow), $9 infiltration_during_flow (false, the default; true builds the recharge on
# rank 0)
LS=$(readlink -f ../lake_in_solve)
# (vertical_ksat joined the fixture with HAND-OFF; an older inputs/ lacks it)
[[ -f "$LS/inputs/twobasin_start_3m_below.tif" && -f "$LS/inputs/twobasin_vertical_ksat.tif" ]] || ( cd "$LS" && python3 make_inputs.py >/dev/null )
ADAPT_LS='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|'
shp() {
  sed -e "s|@INPUTS@|$LS/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|7884000|" -e "s|@REPORT@|16|" \
      -e "s|@RATIO@|0|" -e "s|@START@|$3|" -e "s|total: \"40yr\"|total: \"$2\"|" \
      -e "s|^  rank_cut: work.*|  rank_cut: $6   # this arm's|" "$LS/config.yaml" \
    | python3 ../to_model.py sequentially_coupled "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}" \
        "surface_water.routing=${8:-continuous}   # the FillSpillMerge coupling (tests/lake_in_solve's shipped arm), or this arm's" \
        "surface_water.infiltration_during_flow=${9:-false}   # this arm's" \
        "surface_water.remove_after_step=$7   # this arm's" > "$WORK/$1.yaml" || exit 2
  [ "$4" = adaptive ] && sed -i -e "$ADAPT_LS" "$WORK/$1.yaml"
  case "${8:-continuous}" in impulse|off) sed -i -e "s|^    iterations: 12.*|    iterations: 1   # the most routing: ${8} allows|" "$WORK/$1.yaml" ;; esac
  if [ "$5" = 1 ]; then "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$MPIRUN" -n "$5" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
for m in fixed adaptive; do
  shp tr_${m}_whole 16yr saturated $m 1 work false
  shp tr_${m}_h1    12yr saturated $m 1 work false
  shp tr_${m}_h2     4yr "'$(restart_of tr_${m}_h1)'" $m 1 work false
  shp rm_${m}_whole 16yr saturated $m 1 work true
  shp rm_${m}_h1    12yr saturated $m 1 work true
  shp rm_${m}_h2     4yr "'$(restart_of rm_${m}_h1)'" $m 1 work true
done
for r in impulse off; do shp rm_${r}_whole 16yr saturated fixed 1 work true $r; done   # REMOVED BOOKS: the other routings
# The off arm is read for its books alone and compares no field. Its final water table is identically 0, the surface
# at every cell (job 11080792), so tests/nonvacuous.py rightly fails it as a compared field; it is not compared, so
# its snapshots are not kept.
rm -f "$WORK"/rm_off_whole_0*.tif
shp tr_ranks_h2 4yr "'$(restart_of tr_fixed_h1)'" fixed 4 work false
shp tr_cut_h1  12yr saturated fixed 4 equal false
shp tr_cut_h2   4yr "'$(restart_of tr_cut_h1)'" fixed 4 land false
# HAND-OFF: the same first half, continued under the routings that write no hand-off.
shp ho_off     8yr "'$(restart_of tr_fixed_h1)'" fixed 1 work false off
shp ho_impulse 8yr "'$(restart_of tr_fixed_h1)'" fixed 1 work false impulse
shp ho_serial  8yr "'$(restart_of tr_fixed_h1)'" fixed 1 work false impulse true
rm -f "$WORK"/ho_off_0*.tif   # read for its books alone, as rm_off_whole above and for the same reason

# ADAPT_TOL: m, the largest difference in any field, adaptive steps. Measured 2026-12-19: 0 here,
#   and 2.3e-12 m on Corsica, which is rounding of the clock. Set at 1e-8, the per-solve water
#   tolerance. My choice.
export ADAPT_TOL="${ADAPT_TOL:-1e-8}"
# RANKS_TOL: m, the largest difference in any field, 1 rank against 4. Measured 1.753e-09 m
#   (2026-12-19), which is the rank count's rounding through the solver. 1e-8 as above. My choice.
export RANKS_TOL="${RANKS_TOL:-1e-8}"
# BITES_MIN: m. The start from band 1 alone must NOT be the unbroken run, on both fixtures.
#   Measured 1.230e-07 m (lake_fill) and 7.202e-06 m (the bowl) on 2026-12-19, deterministic, against
#   exactly 0 for the split runs. 1e-9 is my choice. (It was 1e-4 against a measured 6.694e-03 m
#   while the first two steps of a run took one coupling pass each; they iterate now.)
export BITES_MIN="${BITES_MIN:-1e-9}"
# RISE_MIN: m. The depth of the lake at the end of the unbroken lake_fill run (RISES): the lake must have taken the
#   plain's water. Measured 2026-12-29: 3.721116726 m with the plain tilted towards it, and 1.720393447 m when the
#   level plain drained to the sea and BITES stopped biting. 3.0 is a PROPOSAL (mine), between the two.
export RISE_MIN="${RISE_MIN:-3.0}"
# ALONE_MAX: m. How close a start from the table alone comes to the unbroken run, which is what the
#   first steps of such a start are now for. Measured as above; 1e-4 is my choice, 14 times the larger.
export ALONE_MAX="${ALONE_MAX:-1e-4}"
export WRONG_RC OLD_RC OLD2_RC LACK_FPC_RC LACK_WIT_RC
# BOOKS_TOL: of the first report's recharge after the split. tests/lake_in_solve_ranks' REPORT_TOL (1e-10), a proposal.
#   Measured on this fixture where nothing was in transit at the split (8 yr, job 11076036): 1.8e-03 and 1.3e-02 m3 of a
#   report's 4.03e+10 m3 of recharge, about 3e-13; the water in transit at 12 yr is 1.6e-06 of it.
export BOOKS_TOL="${BOOKS_TOL:-1e-10}"
# CLOSES_TOL: of each report's recharge, |change of budget_residual over the report|, REMOVED BOOKS. tests/lake_in_solve's
#   CLOSES_TOL, the bound that suite holds this fixture's shipped arm to without remove_after_step. Measured here without
#   it (remove_after_step: false, job 11079950): 9.8e-11 to 2.7e-09 a report; with it, before 2026-12-25, 4.9e-01.
export CLOSES_TOL="${CLOSES_TOL:-1e-8}"
# STEP_TOL: of each step's d_rech, |BUDGETTRACE d_resid|, REMOVED BOOKS. tests/budget_step_ledger's RESID_TOL, the bound the
#   old suite holds every step of its sweep to. Measured here without remove_after_step (job 11079950, 11080455): worst
#   2.8e-08 (continuous, fixed), 7.1e-09 (adaptive), 3.3e-09 (impulse), 6.5e-13 (off).
export STEP_TOL="${STEP_TOL:-1e-6}"
# IDENT_TOL: of the step's removed water, |model_before - model_after - removed| on REMOVEDTRACE, REMOVED BOOKS. An identity
#   of two sums of one store, rank 0's whole table against the ranks' own cells, so rounding alone. PROPOSAL, my choice.
export IDENT_TOL="${IDENT_TOL:-1e-12}"
#
# WHICH ITEMS OF THE FILE THIS SUITE PROVES NEEDED (2026-12-19, by leaving each out of the load in
# turn): solve_table, owed, placement_guess, ceiling_now, ceiling_before, prev_step_consumed_owed,
# second_pass_change and solver_floor_reference on the lake_fill arms; lake_evap_fraction on the
# bowl. NOT shown needed by any arm here, nor on Corsica: placement, lake_ceiling, table_before.
# They are carried because the code has a reader for each (the step controller; the active set
# with routing off; time_integration: bdf2).
WORK="$WORK" "$PY" - <<'PY'
import os, sys, glob
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
W = os.environ["WORK"]; ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and bool(cond)
def restart(stem):
    ds = gdal.Open(sorted(glob.glob(f"{W}/{stem}_0*.tif"))[-1]); out = {}   # the last snapshot
    for b in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(b); out[band.GetDescription()] = band.ReadAsArray().astype(float)
    return out
def worst(a, b):
    """Largest difference in any field, and the field. A field one side lacks is infinitely different."""
    out = (0.0, "none")
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b: return (float("inf"), k + " (in one file only)")
        x, y = a[k], b[k]
        if (np.isnan(x) != np.isnan(y)).any(): return (float("inf"), k + " (NaN in different cells)")
        d = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        if d > out[0]: out = (d, k)
    return out
whole = restart("fixed_whole")
first = gdal.Open(sorted(glob.glob(f"{W}/fixed_whole_0*.tif"))[0])
alone = first.RasterCount == 1 and first.GetMetadataItem("version", "WTM_RESTART") is None
want = ["water_table", "solve_table", "owed", "placement", "lake_ceiling", "placement_guess", "ceiling_now",
        "ceiling_before", "lake_evap_fraction"]
check("CARRIES", list(whole)[0] == "water_table" and all(k in whole for k in want) and alone,
      f"the snapshot before the first step holds the table alone: {alone}; the last one: {', '.join(whole)}")
d, k = worst(whole, restart("fixed_half2"))
check("CONTINUES", d == 0.0, f"fixed steps, split against unbroken: largest difference in any field {d:.3e} m ({k}); must be 0")
d, k = worst(restart("adaptive_whole"), restart("adaptive_half2")); tol = float(os.environ["ADAPT_TOL"])
check("ADAPTIVE", d < tol, f"adaptive steps, split against unbroken: {d:.3e} m ({k}) (tol ADAPT_TOL={tol})")
d, k = worst(restart("bowl_whole"), restart("bowl_half2"))
check("MARGINAL", d == 0.0, f"the bowl, split against unbroken: largest difference in any field {d:.3e} m ({k}); must be 0")
d, k = worst(whole, restart("ranks_half2")); tol = float(os.environ["RANKS_TOL"])
check("RANKS", d < tol, f"written on 1 rank, continued on 4: {d:.3e} m ({k}) (tol RANKS_TOL={tol})")
sys.path.insert(0, "..")
import restart_books as RB   # held, cells: the cells each rank of a run holds
a, b = RB.held(W, "cut_half1"), RB.held(W, "cut_half2")
# The guard is on the CELLS THE RANKS HOLD, not on the names of the cuts: under tests/wtm_rank_cut.sh the first half's
# `equal` is another cut, and the arm still tests what it is for as long as the ranks of the two halves hold other cells.
differ = len(a) == len(b) == 4 and a != b
d, k = worst(whole, restart("cut_half2"))
check("CUT", differ and d < tol,
      f"written on 4 ranks that hold {RB.cells(a)} cells (land cells), continued on 4 that hold {RB.cells(b)}: {d:.3e} m ({k}) "
      f"(tol RANKS_TOL={tol}); the ranks hold other cells: {bool(differ)}")
# RISES: the guard of BITES on the lake_fill arm. (1) the water the lake has taken by the end of the unbroken run;
# (2) the final water table on the 168 cells of its floor (rows 6 to 17, columns 5 to 18 of tests/lake_fill's pit;
# floor 92 m, sill 96 m), which is that water's depth; (3) the same.
floor = whole["water_table"][6:18, 5:19]
rise_min = float(os.environ["RISE_MIN"])
check("RISES", floor.size == 168 and float(floor.min()) > rise_min,
      f"the lake at the end of the unbroken lake_fill run: {float(floor.min()):.9f} to {float(floor.max()):.9f} m deep on the "
      f"{floor.size} cells of its floor (min RISE_MIN={rise_min}; the sill is at 4 m)")
lo, hi = float(os.environ["BITES_MIN"]), float(os.environ["ALONE_MAX"])
d  = float(np.abs(whole["water_table"] - restart("table_half2")["water_table"]).max())
db = float(np.abs(restart("bowl_whole")["water_table"] - restart("bowl_table2")["water_table"]).max())
check("BITES", d > lo and db > lo,
      f"started from band 1 alone: water table off by {d:.3e} m (lake_fill) and {db:.3e} m (the bowl); both must exceed BITES_MIN={lo}")
check("TABLE ALONE", d < hi and db < hi,
      f"started from band 1 alone: {d:.3e} m and {db:.3e} m from the unbroken run (tol ALONE_MAX={hi})")
err = open(f"{W}/wrong_grid.err", errors="replace").read()
said = "the starting water table" in err and "cells and the topography is" in err
check("REFUSED", os.environ["WRONG_RC"] != "0" and said,
      f"a snapshot from another grid: exit code {os.environ['WRONG_RC']}, message names both sizes: {said}")
err = open(f"{W}/old_v1.err", errors="replace").read()
said = "snapshot of version 1" in err and "water_in_transit" in err
check("REFUSED OLD", os.environ["OLD_RC"] != "0" and said,
      f"a snapshot of version 1: exit code {os.environ['OLD_RC']}, message names the version and water_in_transit: {said}")
err = open(f"{W}/old_v2.err", errors="replace").read()
said = "snapshot of version 2" in err and "first_pass_change" in err
check("REFUSED OLD (version 2)", os.environ["OLD2_RC"] != "0" and said,
      f"a snapshot of version 2: exit code {os.environ['OLD2_RC']}, message names the version and first_pass_change: {said}")
said = {k: f"lacks {k}" in open(f"{W}/{s}.err", errors="replace").read()
        for k, s in (("first_pass_change", "lack_fpc"), ("water_in_transit", "lack_wit"))}
rc = {"first_pass_change": os.environ["LACK_FPC_RC"], "water_in_transit": os.environ["LACK_WIT_RC"]}
check("REFUSED LACKING", all(rc[k] != "0" and said[k] for k in said),
      "; ".join(f"a current snapshot without {k}: exit code {rc[k]}, message names it: {said[k]}" for k in said))
# ---- BASELINE, BOOKS, REMOVED, CHECKED (tests/lake_in_solve's shipped fixture) ----
import re
bt = float(os.environ["BOOKS_TOL"])
arms = {"fixed": ("tr_fixed_whole", "tr_fixed_h1", "tr_fixed_h2"), "adaptive": ("tr_adaptive_whole", "tr_adaptive_h1", "tr_adaptive_h2"),
        "1 rank then 4": ("tr_fixed_whole", "tr_fixed_h1", "tr_ranks_h2"), "equal cut then land cut": ("tr_fixed_whole", "tr_cut_h1", "tr_cut_h2")}
rm = {"removed, fixed": ("rm_fixed_whole", "rm_fixed_h1", "rm_fixed_h2"), "removed, adaptive": ("rm_adaptive_whole", "rm_adaptive_h1", "rm_adaptive_h2")}
base = {k: RB.baseline(W, a[1], a[2]) for k, a in {**arms, **rm}.items()}
check("BASELINE (shipped fixture split at 12 yr: the second half's budget baseline is the stored volume the first half ended with, exactly)",
      all(base[k][0] and base[k][2] > 0.0 for k in arms), "; ".join(f"{k}: {base[k][1]}" for k in arms))
bk = {k: RB.books(W, *a) for k, a in {**arms, **rm}.items()}
check("BOOKS (shipped fixture split at 12 yr: the second half's budget_residual at its first report against the unbroken run's change)",
      all(abs(bk[k][0]) < bt * bk[k][1] and bk[k][2] > 100 * bt * bk[k][1] for k in arms),
      "; ".join(f"{k}: apart {bk[k][0]:.3e} m3 = {abs(bk[k][0]) / bk[k][1]:.1e} of the report's recharge, in transit {bk[k][2]:.6e} m3"
                for k in arms) + f" (tol BOOKS_TOL={bt}; guard: in transit above 100 x the bound)")
cont = {k: worst(restart(a[0]), restart(a[2])) for k, a in rm.items()}
check("REMOVED (remove_after_step: CONTINUES, BASELINE and BOOKS as an unbroken run has them; that its books close is REMOVED BOOKS)",
      all(cont[k][0] == 0.0 and base[k][0] and abs(bk[k][0]) < bt * bk[k][1] for k in rm),
      "; ".join(f"{k}: every field {cont[k][0]:.1e} m ({cont[k][1]}), {base[k][1]}, BOOKS apart {bk[k][0]:.3e} m3 "
                f"= {abs(bk[k][0]) / bk[k][1]:.1e}" for k in rm))
# REMOVED BOOKS (2026-12-25): with remove_after_step the books close, at every report and every step, under the three
# routings that can take it; the questions are restart_books.closes'. GUARD: the run took water out, by the mechanism
# under test, at least 100 x the water the report bound allows over the whole run: total_removed_after_step under
# continuous and impulse; under off, where the active set leaves no water standing for the deletion to cut (measured,
# job 11080455), the water the solve handed to the surface with no routing to take it (total_surface_removed, booked as
# leaving in total_shed_to_ocean). How much that should be cannot be had from the inputs alone: it is what the lakes
# and the surface gather of the rain the ground does not take, which is the model's answer. Its share of the recharge
# is printed instead; before 2026-12-25 budget_residual grew by all of it, 0.49 of a report's recharge (continuous,
# fixed), 0.43 to 0.48 (adaptive), 0.57 (impulse), 0.68 (off).
ct, st, it = float(os.environ["CLOSES_TOL"]), float(os.environ["STEP_TOL"]), float(os.environ["IDENT_TOL"])
rb = {"continuous, fixed": ("rm_fixed_whole", "total_removed_after_step"), "continuous, adaptive": ("rm_adaptive_whole", "total_removed_after_step"),
      "impulse": ("rm_impulse_whole", "total_removed_after_step"), "off": ("rm_off_whole", "total_surface_removed")}
cl = {}
for k, (stem, col) in rb.items():
    try:
        cl[k] = RB.closes(W, stem) + (col,)
    except (KeyError, AssertionError) as e:
        cl[k] = (float("inf"), float("inf"), float("inf"), 0, {}, col); print(f"    {k}: {type(e).__name__}: {str(e).splitlines()[0]}")
def took(c):
    return c[4].get(c[5], 0.0)
check("REMOVED BOOKS (remove_after_step: the books close at every report and every step; what is deleted is the store's fall)",
      all(c[0] < ct and c[1] < st and c[2] < it and took(c) > 100 * ct * c[4].get("total_recharge_added", 0.0)
          and (c[3] > 0 or k == "off") for k, c in cl.items()),
      "; ".join(f"{k}: worst report {c[0]:.1e}, worst step {c[1]:.1e}, identity {c[2]:.1e} over {c[3]} REMOVEDTRACE lines, "
                f"took {took(c):.4e} m3 ({c[5]}) = {took(c) / (c[4].get('total_recharge_added') or float('nan')):.2f} of the recharge"
                for k, c in cl.items())
      + f" (tol CLOSES_TOL={ct} of a report's recharge, STEP_TOL={st} of a step's, IDENT_TOL={it} of the step's removed water;"
        f" guard: took above 100 x CLOSES_TOL of the run's recharge)")
ho = {}
for k, stem in (("off", "ho_off"), ("impulse", "ho_impulse"), ("impulse, recharge built on rank 0", "ho_serial")):
    try:
        ho[k] = RB.closes(W, stem)[:2]
    except (KeyError, AssertionError) as e:
        ho[k] = (float("inf"), float("inf")); print(f"    {k}: {type(e).__name__}: {str(e).splitlines()[0]}")
transit = base["fixed"][2]
check("HAND-OFF (a hand-off carried into a run under a routing that writes none is delivered once: the books close)",
      transit > 0.0 and all(c[0] < ct and c[1] < st for c in ho.values()),
      "; ".join(f"{k}: worst report {c[0]:.1e}, worst step {c[1]:.1e}" for k, c in ho.items())
      + f" (tol CLOSES_TOL={ct}, STEP_TOL={st}; guard: {transit:.6e} m3 in transit in the snapshot)")
lines = {k: re.search(r"^RESTARTCHECK .*$", open(f"{W}/{a[2]}.err", errors="replace").read(), re.M) for k, a in {**arms, **rm}.items()}
check("CHECKED (RESTARTCHECK agrees on every second half that levels its table; says it was not made under remove_after_step)",
      all(lines[k] and lines[k].group(0).startswith("RESTARTCHECK agrees") for k in arms)
      and all(lines[k] and "not made: surface_water.remove_after_step" in lines[k].group(0) for k in rm),
      "; ".join(f"{k}: {lines[k].group(0)[:120] if lines[k] else 'NO RESTARTCHECK LINE'}" for k in {**arms, **rm}))
print("\nRESTART CONTINUES: " + ("ALL PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PY

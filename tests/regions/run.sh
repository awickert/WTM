#!/usr/bin/env bash
# ASSUMES: fixed-dt, rank-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# REGIONS: does the fully coupled model give one answer however the land is cut among the ranks: by rectangles, or by
# regions of any shape (benchmark/REGION_LAYOUT_DESIGN.md, section 7.3)?
#
# Small landscapes with known depressions (tests/landscapes): single pits of several shapes, pits that merge, pits in a
# chain, a coast, none, fields of hills, and Corsica and Minneopa on coarse cells. Each is run once on 1 rank and then cut as
# arms.tsv says. 12 yr at fixed 1-yr steps from a table 3 m down, a report every 2 yr: the ground fills, then the lakes. no_lake
# starts 30 m down, so that its ground is still filling at the end.
# FIXED STEPS, ON PURPOSE: with adaptive steps another cut can change the number of steps (tests/lake_in_solve_ranks).
#
# THE CUT IS A COLUMN OF arms.tsv. `equal` and `land` are rectangles. A file name is an owner map: the region of each land
# cell, for parallel.layout: regions. A binary of before 2026-12-25 has no such key: there these arms are SKIPPED, each by
# name and with a count at the end. REGIONS_REQUIRE=1 makes a skipped arm a failure. (config.yaml
# now states an edge such a binary does not know: take it out to run one.)
# REGIONS_ALL=1 adds the arms marked `asked` (minneopa8, more maps, and 16 regions, which want 16 ranks).
# REGIONS_MAPS="chain nested" runs those landscapes only.
#
# Each check with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one object:
#   LAKES, TABLE : (1) the heads each rank solves for and the lake series the extended FSM hands back; (2) the reports, gathered to
#                  one raster; (3) no: downstream. A wrong exchange moves them, but they cannot say which.
#   CLOSES, BOOKS: (1) the reduced accumulators; (2) the run log and BUDGETTRACE; (3) yes.
#   LINKS        : (1) the records at the two ends of the exchange (src/lake_link_tally.hpp); (2) LINKTRACE; (3) yes.
#   CROSSES, SEES: guards. Lakes hold water and change, and each cut crosses what arms.tsv says it does: read off the 1-rank
#                  tables and the owner of each cell, and for lakes and links also off the model's own count. WOULD CROSS
#                  asks the same of the owner maps that are skipped, as far as the 1-rank run can answer.
#   MAPS         : each owner map for the hard cases is what its name says (owner_maps.py).
#
# MEASURED (Agate, job 11144542, 24 cuts of rectangles beside 15 runs on 1 rank): lakes and water table 2.0e-12 m at most
#   (corsica4; 3.1e-13 m elsewhere), land median 2.8e-14 m; budget 4.2e-10 of the recharge, 1.1e-09 at one step;
#   links 2.7e-16; books 1.1e-12.
# MEASURED with the 20 owner maps too (Agate, job 11148407, commit d648d4db, 44 cuts): lakes and water table 1.9e-12 m at
#   most; budget 4.2e-10, 1.1e-09 at one step; links 3.7e-16; books 1.1e-12. Before the repair in CHANGELOG, "A cell no
#   depression holds has no lake", BOOKS failed on chain: 2.3e-04 to 7.0e-04.
#   Those numbers are of boundaries.land: neumann_toposlope, and of regions whose rank 0 held the whole raster. Since then
#   config.yaml states catchment_boundary and the regions' arms run on a list of cells: NOT YET RUN SO.
# SHOWN TO BITE (the same job, six landscapes, a model broken on purpose):
#   the first link record received at a level dropped: LAKES 0.52 m, TABLE 0.69 m, CLOSES 0.14, LINKS 1.0, BOOKS 0.31.
#   one ghost cell of a rank kept at the first head it had: TABLE 0.049 m, LAKES 1.4e-03 m, CLOSES 3.7e-04, BOOKS
#   7.2e-03; LINKS passes, as it must.
#
# Usage:  tests/regions/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
PY="${PY:-python3}"; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
MPIRUN="${MPIRUN:-mpirun}"
"$PY" make_inputs.py || { echo "ERROR: make_inputs.py failed"; exit 1; }   # every time: it takes a second, and no old input survives
make_work regions
IN=$(readlink -f inputs)
fail=0
echo "=== regions: one answer however the land is cut among the ranks? ==="
echo "  MAPS (the owner maps for the hard cases are what they say)"
"$PY" owner_maps.py verify || fail=1

config() { # $1 stem, $2 map, $3 parallel.rank_cut, $4 what the @LAYOUT@ line becomes
  sed -e "s|@INPUTS@|$IN|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@REGION@|$2|g" -e "s|@CUT@|$3|" \
      -e "s|^  # @LAYOUT@.*|$4|" config.yaml > "$WORK/$1.yaml"
}
# DOES THIS BINARY TAKE AN OWNER MAP? Asked of the binary: it refuses a key it does not know, by name.
config probe one_cell equal '  layout: rectangles'
if "$WTM" "$WORK/probe.yaml" > "$WORK/probe.err" 2>&1; then regions=1; RECT='  layout: rectangles'
elif grep -q "unknown key 'parallel.layout'" "$WORK/probe.err"; then regions=0; RECT='  # no parallel.layout in this binary'
else echo "RUN FAILED: the probe for parallel.layout"; tail -5 "$WORK/probe.err"; exit 2; fi
rm -f "$WORK"/probe*

run() { # $1 stem, $2 map, $3 cut, $4 ranks, $5 crosses
  local launch=""; [ "$4" -gt 1 ] && launch="$MPIRUN -n $4"
  $launch "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 < /dev/null || { echo "RUN FAILED: $1"; tail -5 "$WORK/$1.err"; exit 2; }
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> "$WORK/ran.tsv"
}
skipped=0; done_maps=" "
while IFS=$'\t' read -r map cut ranks crosses when; do
  case "$map" in ''|'#'*) continue ;; esac
  [ "$when" = always ] || [ "${REGIONS_ALL:-0}" = 1 ] || continue
  [ -z "${REGIONS_MAPS:-}" ] || case " $REGIONS_MAPS " in *" $map "*) ;; *) continue ;; esac
  case "$cut" in
    *.asc)
      stem="${cut%.asc}"; file="owners/$cut"; [ -f "$file" ] || file="../landscapes/$cut"
      if [ "$regions" = 0 ]; then
        echo "  SKIPPED  $cut on $ranks ranks: this model has no parallel.layout and parallel.owner_map"
        printf '%s\t%s\t%s\t%s\n' "$stem" "$map" "$file" "$crosses" >> "$WORK/skipped.tsv"
        skipped=$((skipped + 1)); continue
      fi
      cp "$file" "$WORK/$stem.owner.asc" || exit 2
      config "$stem" "$map" equal "  layout: regions\n  owner_map: '$WORK/$stem.owner.asc'" ;;
    *) stem="$map.$cut$ranks"; config "$stem" "$map" "$cut" "$RECT" ;;
  esac
  case "$done_maps" in
    *" $map "*) ;;
    *) config "$map.one" "$map" equal "$RECT"; run "$map.one" "$map" - 1 -; done_maps="$done_maps$map " ;;
  esac
  run "$stem" "$map" "$cut" "$ranks" "$crosses"
done < arms.tsv
[ -s "$WORK/ran.tsv" ] || { echo "RUN FAILED: no arm was run"; exit 2; }

# TABLE_TOL: the largest difference between an arm and the 1-rank run, m: in stored water at any land cell, and in any lake's
#   level and mean depth, at any report. DERIVED as tests/lake_in_solve_ranks derives RANKS_TOL: ten times the water each
#   solve is asked to meet (solver.convergence.water_volume_tol, 1e-08 m).
export TABLE_TOL=1e-7
# LINKS_TOL: |sent - received| / sent across rank links at any step: two sums of the same records in other orders, the
#   model's own LINK_ROUNDING (WTM.cpp).
export LINKS_TOL=1e-12
# CLOSES_TOL: |budget_residual| / recharge over the run (tests/lake_in_solve_ranks').
export CLOSES_TOL=1e-8
# RESID_TOL: the same at one step (tests/budget_step_ledger's).
export RESID_TOL=1e-6
# BOOKS_TOL: relative difference of a budget column from the 1-rank run's (tests/lake_in_solve_ranks').
export BOOKS_TOL=1e-9
# FLOW_MIN: the guard on groundwater between ranks, m/yr over a cell at the pair of cells where most flows, estimated
#   from the heads. A thousand times TABLE_TOL: an exchange that lost it would be seen.
export FLOW_MIN=1e-4
# CHANGE_MIN: the guard on lakes, m: how much a lake's mean depth (or the map's lake water over its land) must change.
export CHANGE_MIN=1e-3
"$PY" judge.py "$WORK" || fail=1

if [ "$skipped" -gt 0 ]; then
  echo "  SKIPPED  $skipped arms of owner maps DID NOT RUN: only rectangles were judged here"
  [ "${REGIONS_REQUIRE:-0}" = 1 ] && { echo "  FAIL REGIONS_REQUIRE=1 and arms were skipped"; fail=1; }
fi
[ "$fail" -eq 0 ] && { echo "REGIONS TESTS PASSED"; exit 0; }
echo "REGIONS TESTS FAILED"; exit 1

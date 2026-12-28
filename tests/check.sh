#!/usr/bin/env bash
# RUN THE TESTS FOR WHAT YOU CHANGED, and no more.
#
#   check.sh                    list the areas, with suite counts and measured wall time
#   check.sh unit               the unit level only: no model fixture, a few seconds
#   check.sh <area> [<area>..]  the unit level, then every suite in those areas
#   check.sh --changed [base]   areas chosen from the files changed against <base> (default HEAD)
#   check.sh required           the suites tests/required.sh runs (cross-configuration checks)
#   check.sh all                every suite
#   check.sh --model fully_coupled         every suite for model: fully_coupled: its own suites, the
#                                          groundwater-only suites (subsurface) and the ones that run no model (tools)
#   check.sh --model sequentially_coupled  every suite for model: sequentially_coupled: its own + subsurface + tools
#   options:  --list   show what would run and its measured time; run nothing
#             -j N     run N suites at once (default 4; 1 = one at a time)
#             --model M   keep only the suites that test model M: fully_coupled or sequentially_coupled
#                         (each with subsurface and tools), or subsurface or tools alone. With areas it
#                         narrows them (check.sh --model fully_coupled coupling fsm); alone it means `all`
#                         for that model. The unit level always runs. (--model new | old and the column
#                         values in-solve | old-coupling were renamed 2026-12-28 and are refused by name.)
#
# WHY IT EXISTS (2026-12-18). Every change was being checked against the whole required set, four to
# five minutes each time, several times per change. Most of that time tested things the change could
# not reach. The areas below are the parts of the model that change together; each suite is filed
# under the areas whose code it would catch a mistake in.
#
# THE TABLE IS tests/AREAS.tsv (suite, areas, measured seconds, model runs, model). A suite directory
# that is not in the table makes this script stop, so a new suite cannot be left out without anyone
# noticing.
#
# TWO MODELS (2026-12-24), chosen by the first line of every config. model: fully_coupled follows the lakes
# inside the groundwater solve. model: sequentially_coupled is the FillSpillMerge coupling (routing: continuous,
# impulse, off), and its suites stay. The table's last column says which of the two a suite tests, so a
# change to one model need not run the other's suites. Without --model every command means what it
# meant before: `all` is every suite of both.
#
# WHAT THIS DOES NOT REPLACE. Before a push, run `check.sh all`. An area run says the change did not
# break what it was aimed at; it does not say nothing else moved.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$(readlink -f ..)
WTM="${WTM:-$ROOT/build/wtm.x}"
TDMDA="${TDMDA:-$ROOT/build/test_dmda.x}"
TABLE=AREAS.tsv
JOBS=4; LIST=0; MODEL=""; ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --list) LIST=1 ;;
        --model) shift; MODEL="${1:-}" ;;
        --model=*) MODEL="${1#--model=}" ;;
        -j) shift; JOBS="$1" ;;
        -j*) JOBS="${1#-j}" ;;
        *) ARGS+=("$1") ;;
    esac
    shift
done

# How each table row is run. Most are <suite>/run.sh; the rest are named here.
cmd_for() {
    case "$1" in
        unit_tests)        echo "./run_unit_tests.sh $TDMDA" ;;
        verify_wtm_volume) echo "./verify_wtm_volume.sh" ;;
        lint_norms)        echo "./lint_norms.sh" ;;
        assertion_tools)   echo "./test_assertion_tools.py" ;;
        ghost_cell)        echo "./ghost_cell/run_test.sh $WTM" ;;
        mass_balance)      echo "$ROOT/benchmark/mass_balance_test.sh $WTM 4" ;;
        # The rank-sweep suites run at the STANDARD tier here, as tests/run_all.sh does: the core
        # assertion at n=1 against n=4. Their own defaults sweep more rank counts.
        mpi_consistency|fsm_consistency|taper|ghost_boundary) echo "./$1/run.sh $WTM 4" ;;
        golden|golden_in_solve|xrank_adaptive)               echo "./$1/run.sh $WTM 1 4" ;;
        *)                 echo "./$1/run.sh $WTM" ;;
    esac
}
rows()      { awk -F'\t' 'NR > 1 && $1 !~ /^#/ && NF >= 3' "$TABLE"; }
all_areas() { rows | cut -f2 | tr ',' '\n' | sort -u; }
in_area()   { rows | awk -F'\t' -v a="$1" '{ n = split($2, t, ","); for (i = 1; i <= n; i++) if (t[i] == a) print $1 }'; }
secs_of()   { rows | awk -F'\t' -v s="$1" '$1 == s { print $3 }'; }
model_of()  { rows | awk -F'\t' -v s="$1" '$1 == s { print $5 }'; }
in_model()  { rows | awk -F'\t' -v m="$1" '$5 == m { print $1 }'; }
# The four values of the table's model column, and the two selections named for the models. subsurface and
# tools belong to both models: the groundwater solve and the helpers are the same code under either.
MODELS="fully_coupled sequentially_coupled subsurface tools"
models_for() { # $1 = fully_coupled | sequentially_coupled | subsurface | tools  ->  the model values it keeps ("" = not a model)
    case "$1" in
        fully_coupled)        echo "fully_coupled subsurface tools" ;;
        sequentially_coupled) echo "sequentially_coupled subsurface tools" ;;
        *)   case " $MODELS " in *" $1 "*) echo "$1" ;; *) echo "" ;; esac ;;
    esac
}

# AUDIT: every suite directory must be in the table, and every table row must exist.
missing=0
for d in */; do s=${d%/}
    [ -f "$s/run.sh" ] || [ "$s" = ghost_cell ] || continue
    rows | cut -f1 | grep -qx "$s" || { echo "ERROR: suite '$s' is not in tests/$TABLE -- file it under its areas" >&2; missing=1; }
done
while read -r s; do
    set -- $(cmd_for "$s"); [ -e "$1" ] || { echo "ERROR: tests/$TABLE names '$s' but $1 does not exist" >&2; missing=1; }
done < <(rows | cut -f1)
# ... and every row must say which model the suite tests, in one of the four words. A suite with no
# model would be left out of BOTH --model fully_coupled and --model sequentially_coupled without a word, so it stops here.
while IFS='|' read -r s m; do
    echo "ERROR: suite '$s' has no model in tests/$TABLE (column 5 is '$m') -- give it one of: $MODELS" >&2; missing=1
done < <(rows | awk -F'\t' -v ms="$MODELS" 'BEGIN { n = split(ms, a, " "); for (i = 1; i <= n; i++) ok[a[i]] = 1 } !($5 in ok) { print $1 "|" $5 }')
[ $missing -eq 0 ] || exit 2

KEEP=""
if [ -n "$MODEL" ]; then
    # The old names (renamed 2026-12-28, as the models were on 2026-12-27) are refused BY NAME, with the new one.
    case "$MODEL" in
        new|in-solve)     echo "ERROR: --model $MODEL was RENAMED (2026-12-28): use --model fully_coupled" >&2; exit 2 ;;
        old|old-coupling) echo "ERROR: --model $MODEL was RENAMED (2026-12-28): use --model sequentially_coupled" >&2; exit 2 ;;
    esac
    KEEP=$(models_for "$MODEL")
    [ -n "$KEEP" ] || { echo "ERROR: no model '$MODEL'. Models: $MODELS" >&2; exit 2; }
    [ ${#ARGS[@]} -eq 0 ] && ARGS=(all)     # --model alone: every suite of that model
fi

if [ ${#ARGS[@]} -eq 0 ]; then
    echo "areas (suites, measured wall time one at a time):"
    for a in $(all_areas); do
        n=$(in_area "$a" | wc -l)
        t=$(for s in $(in_area "$a"); do secs_of "$s"; done | paste -sd+ | bc)
        printf "  %-10s %2d suites  %6.0f s\n" "$a" "$n" "$t"
    done
    printf "  %-10s %2d suites  %6.0f s\n" all "$(rows | wc -l)" "$(rows | cut -f3 | paste -sd+ | bc)"
    echo "models (which model a suite tests; each suite has exactly one):"
    for m in $MODELS; do
        printf "  %-21s %2d suites  %6.0f s\n" "$m" "$(in_model "$m" | wc -l)" "$(for s in $(in_model "$m"); do secs_of "$s"; done | paste -sd+ | bc)"
    done
    for sel in fully_coupled sequentially_coupled; do
        ss=$(for m in $(models_for "$sel"); do in_model "$m"; done)
        printf "  --model %-21s %2d suites  %6.0f s   = %s\n" "$sel" "$(echo "$ss" | wc -l)" "$(for s in $ss; do secs_of "$s"; done | paste -sd+ | bc)" "$(models_for "$sel" | sed 's/ / + /g')"
    done
    echo "run:  tests/check.sh <area>...   |   tests/check.sh --changed   |   tests/check.sh --list <area>"
    echo "      tests/check.sh --model fully_coupled   |   tests/check.sh --model sequentially_coupled"
    echo "      tests/check.sh --model fully_coupled <area>..."
    exit 0
fi

# FILE -> AREAS, for --changed. The two large files hold several areas each, so a change there
# cannot be narrowed by file name: it falls back to the required set, and says so.
areas_for_file() {
    case "$1" in
        src/irf.cpp|src/irf.hpp|src/grid_geometry.cpp)                       echo "inputs" ;;
        src/fill_spill_merge.hpp|src/run_dephier.cpp)                       echo "fsm" ;;
        src/parameters.cpp|src/parameters.hpp|src/resolve_defaults.cpp|src/resolved_config.hpp) echo "config" ;;
        src/fill_vectors.cpp|src/fill_vectors.hpp|src/dmda_gather.hpp) echo "mpi" ;;
        src/coupling_snapshot.hpp)                                           echo "coupling timestep" ;;
        src/CreateSNES.cpp|src/CreateSNES.hpp|src/update_effective_storativity.cpp) echo "solver" ;;
        src/tr_bdf2_coefficients.hpp)                                        echo "solver timestep" ;;
        src/et_access_ramp.hpp)                                              echo "et" ;;
        src/test_*.cpp|CMakeLists.txt)                                       echo "unit" ;;
        src/*)                                                               echo "required" ;;
        tests/*/*)                                                           echo "suite:$(echo "$1" | cut -d/ -f2)" ;;
        *)                                                                   echo "" ;;
    esac
}

WANT=()
if [ "${ARGS[0]}" = "--changed" ]; then
    base="${ARGS[1]:-HEAD}"
    files=$(cd "$ROOT" && { git diff --name-only "$base"; git ls-files --others --exclude-standard; } | sort -u)
    [ -n "$files" ] || { echo "nothing changed against $base"; exit 0; }
    echo "changed against $base:"
    for f in $files; do a=$(areas_for_file "$f"); printf "  %-44s -> %s\n" "$f" "${a:-(no tests)}"; WANT+=($a); done
else
    WANT=("${ARGS[@]}")
fi

# Resolve the request to a list of suites. The unit level always runs first: it is a few seconds.
SUITES=($(in_area unit))
for w in "${WANT[@]}"; do
    case "$w" in
        unit) ;;
        all) SUITES+=($(rows | cut -f1)) ;;
        required)
            while read -r line; do SUITES+=("$(echo "$line" | awk '{print $1}')"); done \
                < <(./required.sh --list | grep -E '^  [a-z_]+ ') ;;
        suite:*) s=${w#suite:}; rows | cut -f1 | grep -qx "$s" && SUITES+=("$s") ;;
        *) all_areas | grep -qx "$w" || { echo "ERROR: no area '$w'. Areas: $(all_areas | tr '\n' ' ')" >&2; exit 2; }
           SUITES+=($(in_area "$w")) ;;
    esac
done
# The golden area is the catch-all for an answer that moved: it joins every run that goes beyond the unit level.
# It holds tests/golden (the FillSpillMerge coupling) and tests/golden_in_solve (the default model, 2026-12-24);
# --model keeps the one of the model asked for.
[ "${#SUITES[@]}" -gt "$(in_area unit | wc -l)" ] && SUITES+=($(in_area golden))
SUITES=($(printf '%s\n' "${SUITES[@]}" | awk '!seen[$0]++'))
# --model: keep the suites of that model. The unit level stays whatever the model, as it always runs.
# What the request named and the model leaves out is SAID, so a narrowed run cannot pass for the whole.
if [ -n "$KEEP" ]; then
    KEPT=(); LEFT=()
    for s in "${SUITES[@]}"; do
        if in_area unit | grep -qx "$s" || case " $KEEP " in *" $(model_of "$s") "*) true ;; *) false ;; esac
        then KEPT+=("$s"); else LEFT+=("$s"); fi
    done
    SUITES=("${KEPT[@]}")
    echo "--model $MODEL keeps: $(echo "$KEEP" | sed 's/ / + /g').  Left out, ${#LEFT[@]} suites of the other model: ${LEFT[*]:-(none)}"
fi

total=$(for s in "${SUITES[@]}"; do secs_of "$s"; done | paste -sd+ | bc)
if [ $LIST -eq 1 ]; then
    for s in "${SUITES[@]}"; do printf "  %-24s %6.1f s   %-21s %s\n" "$s" "$(secs_of "$s")" "$(model_of "$s")" "$(rows | awk -F'\t' -v s="$s" '$1 == s { print $2 }')"; done
    printf "%d suites, %.0f s one at a time\n" "${#SUITES[@]}" "$total"
    exit 0
fi

[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM" >&2; exit 1; }
. ./lib.sh
wtm_stale "$WTM" && { echo "ERROR: src/ is newer than $WTM -- rebuild first" >&2; exit 2; }

LOGDIR=$(mktemp -d /tmp/wtm_check_XXXX)
printf "%d suites, %.0f s one at a time, %s at once.  logs: %s\n" "${#SUITES[@]}" "$total" "$JOBS" "$LOGDIR"
one() { # $1 = suite ; prints one result line
    local s=$1 t0 t1 rc
    t0=$(date +%s.%N)
    $(cmd_for "$s") > "$LOGDIR/$s.log" 2>&1; rc=$?
    t1=$(date +%s.%N)
    if [ $rc -eq 0 ]; then printf "  %-24s ok    %6.1f s\n" "$s" "$(echo "$t1 - $t0" | bc)"
    else printf "  %-24s FAIL  %6.1f s   (%s)\n" "$s" "$(echo "$t1 - $t0" | bc)" "$LOGDIR/$s.log"; fi
    return $rc
}
export -f one cmd_for; export LOGDIR WTM TDMDA ROOT
T0=$(date +%s.%N)
printf '%s\n' "${SUITES[@]}" | xargs -P "$JOBS" -I{} bash -c 'one {}' | tee "$LOGDIR/summary.txt"
T1=$(date +%s.%N)
nfail=$(grep -c " FAIL " "$LOGDIR/summary.txt")
nrun=$(grep -c . "$LOGDIR/summary.txt")
printf "\n%d of %d passed in %.0f s wall\n" "$((nrun - nfail))" "$nrun" "$(echo "$T1 - $T0" | bc)"
[ "$nrun" -eq "${#SUITES[@]}" ] || { echo "ERROR: ${#SUITES[@]} suites were asked for and $nrun reported"; exit 1; }
[ "$nfail" -eq 0 ]

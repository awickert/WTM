#!/usr/bin/env bash
# Shared helpers for the test suite. Source it:  . "$(dirname "$0")/../lib.sh"
#
# Growing file. Today it carries the run-log column lookup; the binary-identity guards
# (wtm_provenance / compare_binaries / bg_run) and make_work land here next.

# wtm_col <run-log> <column-name>  ->  the 1-based awk field number
#
# WHY NOT JUST WRITE $24. Because that is the failure this suite has been removing: the run log's
# columns are emitted once in src/WTM.cpp, and a literal field number in an awk one-liner is a silent
# reindex waiting for someone to insert a column. The Python side reads by name via wtm_log.py; this
# is the same guarantee for the shell side. Exits non-zero, naming the column, if it is not there --
# an awk field that does not exist is the empty string, which compares as 0 and passes quietly.
wtm_col() {
    local file="$1" want="$2" n
    n=$(awk -v want="$want" '/^Cycles_done/{for (i = 1; i <= NF; i++) if ($i == want) { print i; exit } }' "$file")
    if [ -z "$n" ]; then
        echo "wtm_col: run log '$file' has no column '$want'" >&2
        echo "  it has: $(awk '/^Cycles_done/{print; exit}' "$file")" >&2
        return 1
    fi
    printf '%s' "$n"
}

# ---------------------------------------------------------------------------------------------------
# BINARY IDENTITY. A measurement is only as trustworthy as the knowledge of WHICH BINARY produced it.
# This is not abstract: a 1.43 m golden discrepancy was attributed to a convergence-metric change when
# the comparison had actually been run against a binary still carrying an unrelated controller defect,
# and the wrong conclusion reached a commit message, the CHANGELOG and a memory note before it was
# caught. These helpers make that class of mistake refuse to happen rather than rely on remembering.

# wtm_binary_commit <binary>  ->  "<commit> <clean|dirty>"
wtm_binary_commit() { "$1" -wtm_version 2>/dev/null | awk '/^wtm_git_commit/{c=$2} /^wtm_git_state/{s=$2} END{print c, s}'; }

# wtm_stale <binary>  ->  0 (true) if any tracked source is NEWER than the binary
#
# STALENESS IS CHECKED BY MTIME, NOT BY COMPARING THE STAMP TO HEAD. The stamp records the commit at
# BUILD time, so a tests-only or docs-only commit moves HEAD without invalidating the binary at all --
# a commit comparison would cry wolf on nearly every run and be switched off within a day. Observed
# live: a binary stamped bce7cc8 while HEAD was several tests-only commits ahead, and it was current.
wtm_stale() {
    local bin="$1" root newer
    # Resolve the repo root from THIS FILE, not from $0. When lib.sh is SOURCED, $0 is the calling
    # shell ("bash"), so dirname "$0" is "." and the path landed outside the repo -- find then had
    # nothing to look at and the guard silently reported "not stale" for everything. Caught by
    # probing it rather than by reading it. BASH_SOURCE is correct whether sourced or executed.
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd) || return 1
    [ -x "$bin" ] || return 1
    newer=$(find "$root/src" -newer "$bin" -name '*.cpp' -o -newer "$bin" -name '*.hpp' 2>/dev/null | head -3)
    [ -n "$newer" ] && { printf '%s\n' "$newer"; return 0; }
    return 1
}

# wtm_provenance <binary>   Announce which build this is; FAIL only on staleness.
#
# THE DIRTY/STALE DISTINCTION IS DELIBERATE, and it is a considered departure from "fail on dirty".
# STALE is unambiguously an error: source is newer than the binary, so you are testing code you did
# not build, and the run means nothing. DIRTY is merely unreproducible-from-the-hash -- and it is the
# NORMAL state while iterating, which is exactly when the suite is run most. Failing on it would
# train everyone to export WTM_ALLOW_DIRTY=1 permanently and the guard would be gone. So dirty is
# recorded loudly and does not block; compare_binaries below IS strict about it, because an A/B is
# not the routine case and is precisely where an uncommitted difference misleads.
wtm_provenance() {
    local bin="${1:-../build/wtm.x}" info commit state newer
    info=$(wtm_binary_commit "$bin"); commit=${info% *}; state=${info#* }
    echo "  binary: $bin"
    echo "  built from: ${commit:0:12} ($state)"
    [ "$state" = dirty ] && echo "  NOTE: built from a DIRTY tree -- these results are not reproducible from the hash alone."
    if newer=$(wtm_stale "$bin"); then
        echo "  ERROR: source is NEWER than the binary -- you would be testing code you did not build:" >&2
        printf '    %s\n' $newer >&2
        echo "    rebuild first (cmake --build build)" >&2
        return 1
    fi
    return 0
}

# compare_binaries <A> <B>   Refuse an A/B that cannot mean what it claims.
compare_binaries() {
    local a="$1" b="$2" ia ib rc=0
    ia=$(wtm_binary_commit "$a"); ib=$(wtm_binary_commit "$b")
    echo "  A: $a  ${ia}"
    echo "  B: $b  ${ib}"
    if [ "${ia% *}" = "${ib% *}" ]; then
        echo "  REFUSING: both binaries were built from the SAME commit (${ia% *}); this A/B compares a" >&2
        echo "  build with itself and any difference you find is noise." >&2
        rc=1
    fi
    for x in "$a" "$b"; do
        [ "$(wtm_binary_commit "$x" | awk '{print $2}')" = dirty ] && {
            echo "  REFUSING: $x was built from a DIRTY tree, so what it contains is not knowable from" >&2
            echo "  its hash -- commit or stash first. (WTM_ALLOW_DIRTY=1 to override deliberately.)" >&2
            [ "${WTM_ALLOW_DIRTY:-0}" = 1 ] || rc=1; }
        wtm_stale "$x" >/dev/null && { echo "  REFUSING: $x is stale against src/" >&2; rc=1; }
    done
    return $rc
}

# bg_run <dir> <cmd...>   Background a job with its directory captured AT CALL TIME.
#
# A backgrounded job inherits whatever cwd it happens to start in. Launching one without an explicit
# cd is how a run intended for an isolated worktree executed in the main tree and began writing its
# output into a file labelled "baseline".
bg_run() {
    local dir="$1"; shift
    [ -d "$dir" ] || { echo "bg_run: no such directory: $dir" >&2; return 1; }
    ( cd "$dir" && "$@" ) &
}

# expect_resolved <coverage-log> key=value [key=value ...]
#
# Assert that the MOST RECENT run resolved to what the arm asked for. The model itself writes that
# line (src/transient_groundwater.cpp::emit_coverage_fingerprint) AFTER every override, downgrade and
# auto-enable, so it records what the run ACTUALLY did rather than what a config appears to say.
#
# WHY THIS MATTERS MORE THAN IT SOUNDS: the fingerprint exists because "twice during this work a sed
# meant to switch a collector silently did nothing and a whole measurement was made on the wrong
# configuration". Until now it only fed COVERAGE.md, which run_all.sh calls "a map, not a gate". This
# turns it into a gate for the arms that care. It is also the antidote to the vacuous-arm class: an
# arm that quietly inherits a default -- because a key was misspelled, or a default later moved -- is
# testing the control twice and proving nothing, and only the model can say so.
#
# Keyed on the LAST coverage line rather than on the test tag: tags contain spaces, so `test=<tag>`
# cannot be tokenised unambiguously, whereas "the run I just did" is exact. Call it straight after
# the run whose resolution you mean.
expect_resolved() {
    local log="$1"; shift
    local line rc=0 pair k v got
    [ -s "$log" ] || { echo "  FAIL  RESOLVED  no coverage fingerprints in $log (is WTM_COVERAGE_LOG set?)" >&2; return 1; }
    line=$(grep '^coverage ' "$log" | tail -1)
    for pair in "$@"; do
        k=${pair%%=*}; v=${pair#*=}
        # tokenise on whitespace, then split at the FIRST '=' -- substring-proof, as in wtm_log.py
        got=$(printf '%s\n' $line | awk -F= -v k="$k" '$1==k {print substr($0, index($0,"=")+1); exit}')
        if [ "$got" != "$v" ]; then
            echo "  FAIL  RESOLVED  the run resolved $k=${got:-<absent>}, but the arm asked for $k=$v" >&2
            echo "                  full fingerprint: $line" >&2
            rc=1
        fi
    done
    [ $rc -eq 0 ] && echo "  OK   RESOLVED  the run actually used: $*"
    return $rc
}

# make_work <tag>   Create the work directory, and KEEP IT WHEN THE TEST FAILS.
#
# 38 of the 39 runners carried `WORK=$(mktemp -d ...); trap 'rm -rf "$WORK"' EXIT`, so the moment a
# number surprised you the evidence was already gone. That is not a hypothetical inconvenience: a
# hand-built reproduction of one arm gave IDENTICAL results with and without the change under test,
# and the real arm could only be recovered by patching the trap out of the script. Failure-keeps-
# evidence should be the default, not a flag you remember to set after the fact.
#
# The directory name carries the tag, the commit and the time, so two runs never collide and a kept
# directory says which build produced it without opening anything.
# SUITES WHOSE CONFIGS ARE FULLY DECLARED. A suite listed here is CHECKED AND ENFORCED: every key the
# run resolved must already be stated in the config it was given, or the suite fails.
#
# THE DECLARED-CONFIG RULE IS UNCONDITIONAL NOW (#79 Phase 5). It used to be opt-in per suite via
# WTM_DECLARED_SUITES, which was scaffolding for the migration: a suite joined the list once its
# configs stated everything its runs resolved to. All 39 suites have been materialised (#83), so the
# list has served its purpose and is gone -- every suite is enforced, and a new suite is enforced the
# day it is written rather than the day someone remembers to add it.
#
# TWO SUITES ARE EXEMPT, and each exemption is STRUCTURAL rather than a to-do. They are named here,
# in the code that would otherwise fail them, because an exemption a reader cannot see is a hole:
#
#   config_schema    every arm ABORTS AT PARSE -- that is its subject. No run completes, so no run
#                    writes a full_config.yaml, so there is nothing to compare a config against.
#   route_equality   its arms compare the FLAG route against the CONFIG route. The DIFFERENCE between
#                    the two IS the assertion, so making both configs identical would delete the test.
#
# runoff_collector USED TO BE THE THIRD and no longer is, which is why it is written down rather than
# simply deleted: its `unset` arm became declarable via the OPTIONAL marker (#92) and now states what it
# expects to resolve to, so the exemption was retired with the arm that needed it. The prose kept saying
# THREE for a while after the variable said two -- a list and its description drifting apart is the same
# defect class this file exists to prevent, so it is noted here rather than quietly corrected.
#
# An exempt suite still REPORTS its progress; it just cannot fail on it.
WTM_DECLARED_EXEMPT="config_schema route_equality"

# NON-VACUITY: a compared field must HAVE STRUCTURE. See tests/nonvacuous.py for the mechanism and for
# the three suites that were simultaneously green while comparing identically-zero fields (#34).
#
# THE EXEMPTION LIST IS EMPTY, AND THAT WAS ESTABLISHED BY RUNNING THE SUITES, NOT BY REASONING ABOUT
# THEM. It was first written as "direct_to_runoff flicker_evap config_schema", on the argument that the
# first two assert the water table is HELD flat and the third aborts at parse. All three were wrong:
#     direct_to_runoff   2 final fields, all have structure
#     flicker_evap       2 final fields, all have structure
#     config_schema      emits no STRUCTURE line at all -- no run completes, so no snapshot exists, and
#                        the check returns silently rather than needing to be excused
# Holding wtd at 0 does not make the OUTPUT RASTER constant: the ocean ring, the unsaturated cells and
# the approach to the surface all carry structure. Guessing which suites would need excusing produced
# three false exemptions -- exactly the hole an exemption list is meant to avoid.
#
# So: add a suite here only after SEEING it fail the check, and write the measurement, not the argument.
#
#   combination_sweep  ADDED 2026-09-11, having failed the check: 44 of 86 final fields identically 0.
#                      Structural, and its own header says why: "THE ASSERTION IS NOT 'everything
#                      works'. It is: every combination must either RUN, or REFUSE with a legible
#                      message." It never compares a field -- it records what each solver x integrator
#                      x collector x run_type DOES. A run that saturates still ran, so a structureless
#                      output is outside what this suite claims.
#                      WORTH KNOWING ANYWAY: half its arms reach a saturated state, so half the sweep
#                      exercises a degenerate regime. That does not weaken its runnability claim, and it
#                      is recorded here rather than hidden by the exemption.
WTM_VACUITY_EXEMPT="combination_sweep"

_wtm_declared_check() { # $1 = suite tag ; reports always, returns 1 only for an ENFORCED suite
    local tag="$1" tests_dir out rc=0
    tests_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    [ -d "${WORK:-}" ] || return 0
    command -v python3 >/dev/null 2>&1 || return 0
    out=$("$tests_dir/config_identity.py" --summary "$WORK" 2>/dev/null) || return 0
    [ -n "$out" ] || return 0
    case " $WTM_DECLARED_EXEMPT " in
        *" $tag "*) echo "  note  DECLARED  $tag is structurally exempt (see lib.sh): $out" ;;
        *)
            if ! printf '%s' "$out" | command grep -q "all declared"; then
                echo "  FAIL  DECLARED  $tag: its configs no longer state everything its runs resolve to:" >&2
                "$tests_dir/config_identity.py" --report "$WORK" >&2
                rc=1
            else
                echo "  OK   DECLARED  $out"
            fi ;;
    esac
    return $rc
}

_wtm_vacuity_check() { # $1 = suite tag ; reports always, returns 1 only for a NON-exempt suite
    local tag="$1" tests_dir out rc=0
    tests_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    [ -d "${WORK:-}" ] || return 0
    command -v python3 >/dev/null 2>&1 || return 0
    out=$("$tests_dir/nonvacuous.py" --summary "$WORK" 2>/dev/null)
    [ -n "$out" ] || return 0
    case " $WTM_VACUITY_EXEMPT " in
        *" $tag "*) echo "  note  STRUCTURE $tag is structurally exempt (see lib.sh): $out" ;;
        *)
            if printf '%s' "$out" | command grep -q "no structure"; then
                echo "  FAIL  STRUCTURE $tag: $out -- it compared fields that assert nothing:" >&2
                "$tests_dir/nonvacuous.py" --report "$WORK" >&2
                rc=1
            else
                echo "  OK   STRUCTURE $out"
            fi ;;
    esac
    return $rc
}

# WHICH BOUNDARY CONDITION DOES THIS SUITE'S FIXTURE ACTUALLY EXERCISE? Printed by every suite, because
# the absence of that answer is what let #105 live -- a 45x-of-recharge mass leak in the DEFAULT land
# boundary, invisible because every budget fixture is ocean-ringed and no test said so. A config saying
# `boundaries.land: neumann_toposlope` means nothing if the mask has no land edge; the mask decides.
# See tests/edge_composition.py. Reports only -- it never fails a suite.
_wtm_edges_note() {
    local tests_dir
    tests_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    command -v python3 >/dev/null 2>&1 || return 0
    [ -d "./inputs" ] || return 0
    "$tests_dir/edge_composition.py" ./inputs 2>/dev/null || true
}

_wtm_work_cleanup() {
    local rc=$?
    # Run BEFORE the work dir is deleted -- the configs, full_config.yaml records and output snapshots
    # all live in it. Does not mask a real failure: a suite that already failed keeps its own exit code.
    _wtm_edges_note
    if [ "$rc" -eq 0 ] && ! _wtm_declared_check "${WORK_TAG:-unknown}"; then rc=3; fi
    if [ "$rc" -eq 0 ] && ! _wtm_vacuity_check  "${WORK_TAG:-unknown}"; then rc=4; fi
    if [ "$rc" -ne 0 ] || [ "${WTM_KEEP:-0}" = 1 ]; then
        [ -d "${WORK:-}" ] && echo "  kept: $WORK  (exit $rc)" >&2
    else
        [ -n "${WORK:-}" ] && rm -rf "$WORK"
    fi
    exit "$rc"
}

# ratio_of_sed <runoff ratio> <mode>   ONE sed expression for a template's `# runoff_ratio_of: @RATIO_OF@` line
# (surface_water.runoff_ratio_of, 2026-12-26: required wherever a runoff ratio acts, refused where none does). Where
# the ratio the template is given acts (anything but 0), the line is uncommented and given the mode; where it is 0 the
# line stays a comment. The mode is the one that reproduces the suite's results: `precipitation` under model:
# integrated and under the separate model's surface_transition taper (r P, its split since it was written);
# `surplus` (v2.0.1's r of P - ET) under the separate model otherwise.
ratio_of_sed() {
    case "$1" in
        0|0.0|0.00|"") echo 's|@RATIO_OF@|@RATIO_OF@|' ;;
        *) echo "s|^\( *\)# runoff_ratio_of: @RATIO_OF@ .*|\1runoff_ratio_of: ${2:?ratio_of_sed needs a mode}|" ;;
    esac
}

make_work() {
    local tag="${1:?make_work needs a tag}" root commit
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)
    commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo nogit)
    WORK=$(mktemp -d "/tmp/wtm_${tag}_${commit}_$(date +%H%M%S)_XXXX") || return 1
    # The SUITE DIRECTORY name, not the mktemp tag -- every suite cds to its own dir first, and the
    # ratchet list below is maintained by hand, so it must name suites the way a person does
    # ("budget_step_ledger"), not by the abbreviation that suite happens to pass to make_work ("bledger").
    WORK_TAG="${PWD##*/}"
    trap _wtm_work_cleanup EXIT
}

# The coupling iteration (#112) exists ONLY to remove the lag in `continuous` routing:
# FillSpillMerge's per-cell volume change is handed to the NEXT step as a source, and the
# extra passes retire that lag.  Under `impulse` (the water table is overwritten in place)
# and `off` (no FillSpillMerge at all) there is no lagged source, so the model REFUSES an
# explicit iterations > 1 by name.  A suite whose arms vary routing must therefore vary
# this key with them -- one literal value for the whole config cannot be right for both.
# See tests/COUPLING_COVERAGE.md for the rule and the per-suite classification.
coupling_iters_for() {   # $1 = the arm's routing
    case "$1" in
        continuous) printf '4' ;;   # THE SHIPPED DEFAULT (#112)
        *)          printf '1' ;;   # inert, and an explicit >1 is refused
    esac
}

# WHAT A CONFIG OF THE LAKE SUITES NEEDS STATED TO RUN UNDER THE SEPARATE MODEL, for the arms that set the two
# models side by side (tests/to_model.py, which drops the integrated model's own keys). The routing is not here:
# each arm states its own. The evaporation takes the same straight-line shape in both models, so the two are
# compared like for like; the coupling tolerance is the 1e-6 m those suites ask for.
SEPARATE_FOR_LAKES=(
    'surface_water.remove_after_step=false'
    'surface_water.infiltration_during_flow=false'
    'surface_water.collection.method=active_set'
    'surface_water.coupling.tolerance=1e-6   # NOT the default (0.01 m): what the integrated arms ask for'
    'evaporation.et_iterated=true'
    'evaporation.depth_ramp=line   # the shape the integrated model follows'
    'evaporation.et_sigmoid.wtd_center=0.05   # shipped ET sigmoid'
    'evaporation.et_sigmoid.logistic_width=0.1   # as above'
    'evaporation.tapers.surface_transition=false'
    'evaporation.tapers.depth_extinction=true   # shipped'
    'solver.method=anderson'
    'solver.time_integration=tr-bdf2   # what `anderson` resolves to'
    'dev.storage_form=volume   # exact dV rather than the secant approximation'
)

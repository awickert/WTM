# tests/golden/golden_lib.sh -- THE GOLDEN MACHINERY, SHARED. Sourced (not run) by tests/golden/run.sh and
# tests/golden_in_solve/run.sh, so that the two suites run a case, refuse an unfinished run, write a
# reference and compare against it in ONE way. The comparison itself is golden.py, beside this file.
#
# Moved here from tests/golden/run.sh on 2026-12-24, when the default model got references of its own,
# so that the second suite would call this code rather than carry a copy of it. The code and its notes are
# as they stood there.
#
# What a suite supplies before calling golden_main (each is the suite's own):
#   CASES        the case names, in order
#   case_cfg     case name -> the case's config on stdout, with @STOL@ left for run_case to fill
#   case_tol     case name -> a tolerance in m, or "" for golden.py's default (1e-6)
#   WORK         from make_work (tests/lib.sh), which the suite calls after golden_args
#
#   golden_args "$@"      GEN, WTM, RANKS, REFDIR and GOLDEN_STOL from the suite's arguments and environment
#   run_case <name> <n>   one run on n ranks; sets PREFIX; nonzero if the run did not finish
#   golden_main           every case: regenerate the references, or check every rank count; returns 0 or 1

golden_args() { # the suite's "$@": [--generate] [path/to/wtm.x] [rank counts...]
    GOLDEN_COMMAND="tests/$(basename "$PWD")/$(basename "$0") $*"   # written into each reference a --generate writes
    export GOLDEN_COMMAND
    GEN=0; TRUTH=0
    [[ "${1:-}" == "--generate" ]] && { GEN=1; shift; }
    # --truth [case ...]: (re)make the cases' fixed-step truths (truth/<case>.txt; golden.py write_truth), all cases
    # when none is named. The binary is then GOLDEN_WTM or ../../build/wtm.x, since the arguments are case names.
    # --pin: write each case's distance from truth into its committed reference (golden.py pin); no model run.
    PIN=0
    if [[ "${1:-}" == "--pin" ]]; then PIN=1; shift; set -- "${GOLDEN_WTM:-../../build/wtm.x}" 1; fi
    if [[ "${1:-}" == "--truth" ]]; then
        TRUTH=1; shift; TRUTH_CASES=("$@"); set -- "${GOLDEN_WTM:-../../build/wtm.x}" 1
    fi
    # A REGOLD MUST SAY WHY, and it must say so BEFORE any run starts rather than after the references
    # have already been overwritten. The reason is written into every file this invocation rewrites.
    if [[ ( $GEN -eq 1 || $TRUTH -eq 1 ) && -z "${GOLDEN_REASON:-}" ]]; then
        echo "ERROR: --generate needs GOLDEN_REASON set to one line saying why these references are being" >&2
        echo "  regenerated. It is written into each file (#85). Example:" >&2
        echo "    GOLDEN_REASON='#105 booked the neumann_toposlope off-map flux; every arm moved' \\" >&2
        echo "      $0 --generate" >&2
        exit 2
    fi
    WTM=$(readlink -f "${1:-../../build/wtm.x}")
    shift || true
    RANKS="${*:-1 2 4 6 8}"   # cross-rank check counts (run_all.sh passes the tier's set); default = full sweep
    REFDIR="${GOLDEN_REFDIR:-reference}"
    # THE TRUTH (golden.py, "TWO NUMBERS PER CASE"): truth/<case>.txt, the case at FIXED steps of TRUTH_DT s, checked
    # against TRUTH_CHECK_DT s. Absent for a case, the distance is neither printed nor pinned.
    TRUTHDIR="${GOLDEN_TRUTHDIR:-truth}"
    TRUTH_DT="${GOLDEN_TRUTH_DT:-21600}"          # 1/1460 yr
    TRUTH_CHECK_DT="${GOLDEN_TRUTH_CHECK_DT:-86400}"  # 1/365 yr
    # Overridable so the references can be re-derived at a TIGHTER solve and diffed against the committed
    # set -- the check that they are converged rather than merely different. Production value: 1e-10.
    # It is applied to BOTH per-solve gates, because which one governs is a config choice (#61): -snes_stol
    # is the head gate and -wtm_snes_vol_tol the water gate, and water is the default. Setting only
    # -snes_stol, as this did, silently stopped tightening anything the moment the default moved -- the
    # knob would still turn and the solve would not get tighter, which is the worst kind of dead control.
    GOLDEN_STOL="${GOLDEN_STOL:-1e-10}"
    mkdir -p "$REFDIR"

    if [[ ! -x "$WTM" ]]; then echo "ERROR: WTM binary not found at $WTM" >&2; exit 1; fi
}

# A golden is only as trustworthy as the run that produced it. A run that aborts partway leaves
# its EARLY cycles on disk, and golden.py's last_tif takes the newest file that exists -- so a
# truncated run looks exactly like a finished one. Under --generate that silently enshrines a
# half-finished run as the reference; under check, a truncated run then PASSES against it. This
# is not hypothetical: at 5feb2c3 the transient reference was overwritten with the cycle-0
# INITIAL CONDITION (bit-exactly the masked input water table), and the case passed vacuously
# until later fixes let the run complete. Hence two preconditions below, both fatal: the model
# must exit 0, and it must have written the output for the configured total_time.
run_case() { # name nranks [fixed dt s] -> sets $PREFIX; nonzero if the run did not finish
    local name="$1" n="$2" fdt="${3:-}"
    local stem="${name}${fdt:+_fixed$fdt}_n${n}"
    local cfg="$WORK/${stem}.yaml"
    local log="$WORK/${stem}.log"
    PREFIX="$WORK/${stem}_"
    export STEM="$stem"
    # The config is a FILE now (#83): case_cfg renders the suite's config.yaml with this case's
    # values. The per-solve gates and the outputs are tokens in that file rather than lines appended
    # here -- appending would be a duplicate YAML key, silently dropped.
    STEM="$stem" case_cfg "$name" | sed -e "s|@STOL@|$GOLDEN_STOL|g" > "$cfg"
    # A TRUTH RUN: the same config at fixed steps of fdt (golden.py fixed_steps_config).
    if [[ -n "$fdt" ]]; then python3 "$GOLDEN_PY" fixcfg "$cfg" "$fdt" || return 2; fi
    # -wtm_eq_tol 0: run the full fixed total_time so the reference and the cross-rank checks compare at the
    # SAME cycle (the equilibrium auto-stop default could otherwise fire at MPI-decomposition-dependent cycles).
    # -snes_stol 1e-10, NOT 1e-8. snes_stol is a STEP tolerance: it stops when the iterate stops
    # moving, which in a near-null direction of this operator leaves real positional slack in the
    # answer. At 1e-8 the transient fixture's step-7 solve landed 1.3916e-01 m apart at n=1 vs n=4 --
    # from IDENTICAL inputs (lake stage agreeing to 5.8e-13) with ZERO difference in the active set --
    # and that fed a 2.126e-03 m difference in the final field, which read as MPI non-reproducibility.
    # Measured across the tolerance: 1e-8 -> 1.3916e-01 m, 1e-10 -> 2.9179e-10 m, 1e-12 -> 2.9179e-10,
    # 1e-14 -> 2.9179e-10. It collapses to round-off at 1e-10 and SATURATES there, so 1e-10 is
    # sufficient and nothing pathological sits underneath.
    # The principle is budget_closure's, applied here: an assertion is only meaningful if the SOLVE is
    # resolved tighter than the agreement it asserts, or the arm measures solver noise. These goldens
    # assert 1e-6..1e-5 m, so they must not be solved to a tolerance that permits 1e-1 m.
    ( cd "$WORK" && OMP_NUM_THREADS=1 mpirun -n "$n" "$WTM" "$cfg" >"$log" 2>&1 )
    local rc=$?
    if [[ $rc -ne 0 ]]; then
        printf "  %-14s n=%-2s : MODEL FAILED (exit %d) -- refusing to use its output\n" "$name" "$n" "$rc" >&2
        tail -n 15 "$log" | sed 's/^/      | /' >&2
        return "$rc"
    fi
    # The run exited 0; require the output for the CONFIGURED end time, so a short run cannot pass
    # itself off as a finished one. WTM names outputs <prefix><cycle>_<elapsed>.tif.
    local tt
    tt=$(STEM="$stem" case_cfg "$name" | sed -n 's/^  total: *"\([^"]*\)".*/\1/p' | head -1)
    if ! compgen -G "${PREFIX}*_${tt}.tif" >/dev/null; then
        printf "  %-14s n=%-2s : INCOMPLETE -- no output at total_time=%s (have: %s)\n" \
               "$name" "$n" "$tt" "$(basename -a ${PREFIX}*.tif 2>/dev/null | tr '\n' ' ')" >&2
        return 1
    fi
    return 0
}

golden_main() { # every case in CASES; returns 0 when all generated or all passed
    local fail=0 name n
    if [[ $PIN -eq 1 ]]; then
        for name in "${CASES[@]}"; do
            [[ -f "$TRUTHDIR/${name}.txt" ]] || { echo "  $name: no truth, nothing pinned"; continue; }
            STEM="${name}_pin" case_cfg "$name" | sed -e "s|@STOL@|$GOLDEN_STOL|g" > "$WORK/${name}_pin.yaml"
            python3 "$GOLDEN_PY" pin "$REFDIR/${name}.txt" "$TRUTHDIR/${name}.txt" "$WORK/${name}_pin.yaml" || fail=1
        done
        return $fail
    fi
    if [[ $TRUTH -eq 1 ]]; then
        mkdir -p "$TRUTHDIR"
        local t0 t1
        local -a which=("${CASES[@]}")
        [[ ${#TRUTH_CASES[@]} -gt 0 ]] && which=("${TRUTH_CASES[@]}")
        for name in "${which[@]}"; do
            # A case may need a finer rung: the suite's case_truth_dt <case> prints "<rung s> <check s>" for it.
            local tdt="$TRUTH_DT" cdt="$TRUTH_CHECK_DT"
            if declare -F case_truth_dt >/dev/null && [[ -z "${GOLDEN_TRUTH_DT:-}" ]]; then read -r tdt cdt <<<"$(case_truth_dt "$name")"; fi
            run_case "$name" 1 "$cdt" || { echo "  REFUSING the truth of $name: its check rung did not finish" >&2; fail=1; continue; }
            local cprefix="$PREFIX"
            t0=$(date +%s.%N)
            run_case "$name" 1 "$tdt" || { echo "  REFUSING the truth of $name: its rung did not finish" >&2; fail=1; continue; }
            t1=$(date +%s.%N)
            python3 "$GOLDEN_PY" truth "$PREFIX" "$TRUTHDIR/${name}.txt" "$WORK/${name}_fixed${tdt}_n1.yaml" \
                    "$GOLDEN_REASON" "$(wtm_binary_commit "$WTM")" "$cprefix" "$tdt" "$cdt" \
                    "$(echo "$t1 - $t0" | bc)" || fail=1
        done
        echo; [[ $fail -eq 0 ]] && echo "GOLDEN TRUTHS WRITTEN -- review the diff before committing" || echo "GOLDEN TRUTHS INCOMPLETE" >&2
        return $fail
    fi
    for name in "${CASES[@]}"; do
        # The case's truth, if it has one, and the run's config: golden.py prints and pins the distance from it.
        export GOLDEN_TRUTH="$TRUTHDIR/${name}.txt"
        if [[ $GEN -eq 1 ]]; then
            if ! run_case "$name" 1; then
                echo "  REFUSING to regenerate $name from a run that did not finish" >&2; fail=1; continue
            fi
            # PASS THE PROVENANCE, and REQUIRE THE REASON (#85). A reference IS the assertion, so it has
            # to be able to say what produced it: the binary's commit, the config (hashed, so a later
            # check can tell whether the settings moved), the date, and WHY it was regenerated. #55
            # regolded five references each with a stated reason -- and every one of those reasons lived
            # only in a commit message, so the files could not say why they had changed.
            GOLDEN_RUNCFG="$WORK/${name}_n1.yaml" python3 "$GOLDEN_PY" generate "$PREFIX" "$REFDIR/${name}.txt" \
                    "$WORK/${name}_n1.yaml" "$GOLDEN_REASON" "$(wtm_binary_commit "$WTM")" || fail=1
        else
            for n in $RANKS; do
                if ! run_case "$name" "$n"; then
                    printf "  %-14s n=%-2s : FAIL (run did not finish)\n" "$name" "$n"; fail=1; continue
                fi
                local out rc
                out=$(GOLDEN_RUNCFG="$WORK/${name}_n${n}.yaml" python3 "$GOLDEN_PY" check "$PREFIX" "$REFDIR/${name}.txt" $(case_tol "$name")); rc=$?
                if [[ $rc -eq 0 ]]; then
                    printf "  %-14s n=%-2s : PASS\n" "$name" "$n"
                else
                    printf "  %-14s n=%-2s : FAIL\n" "$name" "$n"; fail=1
                fi
                [[ -n "$out" ]] && echo "$out"   # the distance from truth, beside the check
            done
        fi
    done

    echo
    if [[ $GEN -eq 1 ]]; then
        [[ $fail -eq 0 ]] && echo "GOLDEN REFERENCES REGENERATED -- review the diff before committing" \
                          || echo "GOLDEN REGENERATION INCOMPLETE (see refusals above)" >&2
    else
        [[ $fail -eq 0 ]] && echo "GOLDEN CHECKS PASSED" || echo "GOLDEN CHECKS FAILED" >&2
    fi
    return $fail
}

# The one comparison, wherever the suite that sources this file lives.
GOLDEN_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/golden.py"

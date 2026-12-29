#!/usr/bin/env bash
# CONFIG SCHEMA: a YAML key the model does not take must ABORT the run, with a message that names it. That is a
# key no model knows, and a key that belongs to another of the three models (fully_coupled, sequentially_coupled, bvp).
#
# WHY THIS EXISTS. yaml-cpp reads by lookup, so a key nobody looks up is simply never seen. Before the
# schema check, a typo, a key retired by a migration, and a setting a user believed was in force were
# all indistinguishable from not writing the key at all: the run proceeded and reported success.
#
# The cost is not a lost setting, it is a LOST NEGATIVE RESULT. A sweep over a key nothing reads returns
# "no effect" for a reason that has nothing to do with the model, and it reads exactly like a finding.
# Two of those happened in this repo: `total_cycles` (retired when the config went nested YAML) sat in
# ten benchmark scripts doing nothing for weeks, and a step-size-controller sweep reported byte-identical
# results at every setting because the flag it varied was parsed on a different code path.
#
# WHAT IT ASSERTS
#   REFERENCE  config_fully_coupled.yaml and config_sequentially_coupled.yaml pass the schema -- the check must not reject
#              valid configs. This is the arm that fails if a key is added to a reader and not to the dictionary.
#   MODEL      a file must say which model it runs: no `model:` line, or a value that is none of the three models,
#              aborts and names the three choices.
#   BVP        config_bvp.yaml, the BVP's own reference file, is read through; every key of the time-stepping models
#              that the BVP refuses by name is refused, with its reason (bvp_refusals, src/parameters.cpp), and so is
#              run.type under model: bvp, at any value.
#   REJECT     an unknown key aborts, non-zero, and the message NAMES the offending key. Doubles as the
#              positive control: if validation were compiled out, everything else here would pass
#              vacuously, so this arm proves the check can actually fire.
#   SUGGEST    a near-miss typo gets a "did you mean" pointing at the intended key.
#   NESTED     the walk reaches nested sections, not just the top level (a top-level-only check would
#              pass REJECT while ignoring every section key).
#   MULTI      all offending keys are reported at once, not one abort per run.
#   INTERVAL   under fixed steps, a report interval in time that the step does not divide aborts by name. Until
#              2026-12-24 it was rounded to whole steps, and the run ended short of its total time.
#   EVAPORATION  the sequentially coupled model's evaporation.method, .extinction and .surface_transition: each method's
#              refusals by name, the combinations each takes read through, and the five old keys (et_iterated,
#              depth_ramp, taper, tapers, et_sigmoid) refused with the translation (2026-12-27).
#   DOCS       each reference file shows every key its model takes, as a setting or as a commented-out line; the
#              BVP's shows the keys of the BVP's own table (bvp_schema), and no key of that table is missing from the
#              dictionary.
#
# WHICH KEYS BELONG TO WHICH TIME-STEPPING MODEL is held by tests/lake_in_solve_settings, key by key.
#
# Usage:  tests/config_schema/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
ROOT=$(readlink -f ../..)
REF_INT="$ROOT/config_fully_coupled.yaml"; REF_SEP="$ROOT/config_sequentially_coupled.yaml"
for ref in "$REF_INT" "$REF_SEP"; do
    [ -f "$ref" ] || { echo "ERROR: reference config not found at $ref"; exit 1; }
done
# The reference an arm starts from. The fully coupled model's, except in the arms whose keys only the
# sequentially coupled model takes, which set REF for themselves.
REF="$REF_INT"
make_work cfgschema
export OMP_NUM_THREADS=1

echo "=== config schema: unknown keys must abort, informatively ==="
echo "WTM binary: $WTM"
echo
fail=0

# The model aborts on missing input data long AFTER config parsing, so every arm here greps the MESSAGE
# rather than trusting the exit status: a config-schema abort and a missing-raster abort both exit
# non-zero. Run through an inner shell so the expected abort's "Aborted (core dumped)" job-control notice
# goes to that shell's stderr instead of this suite's output.
msg() { sh -c '"$0" "$1" 2>&1' "$WTM" "$1" 2>/dev/null; }

# Inject a key by ROUND-TRIPPING the YAML, not by text substitution. The reference files mix block and inline
# flow style ("fdepth: { a: 200, ... }"), so splicing a line after a key can land inside a flow mapping
# and produce invalid YAML -- which the model then reports as a PARSE error, and the arm fails for a
# reason that has nothing to do with the schema. (It did exactly that on first run.)
inject() { # $1 out-file, $2.. dotted paths to add as bogus keys
    local out="$1"; shift
    python3 - "$REF" "$out" "$@" <<'PY'
import sys, yaml
ref, out, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = yaml.safe_load(open(ref))
for p in paths:
    node, *rest = p.split(".")
    d = cfg
    for k in [node] + rest[:-1]:
        d = d.setdefault(k, {})
    d[rest[-1] if rest else node] = 1
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
PY
}


# Set a dotted path to a VALUE (same round-trip rationale as inject above).
setval() { # $1 out-file, $2 dotted path, $3 value
    python3 - "$REF" "$1" "$2" "$3" <<'PY2'
import sys, yaml
ref, out, path, val = sys.argv[1:5]
cfg = yaml.safe_load(open(ref))
d = cfg
ks = path.split(".")
for k in ks[:-1]:
    d = d.setdefault(k, {})
d[ks[-1]] = val
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
PY2
}

# ---- REFERENCE: a valid config must NOT be rejected ------------------------------------------------
for ref in "$REF_INT" "$REF_SEP"; do
    OUT=$(msg "$ref")
    # The run stops later, on input data this checkout does not have. "Reading configuration file" shows that it
    # got as far as the file, so a binary that failed to start cannot pass here.
    if echo "$OUT" | grep -q "does not take\|config: \|does not say which model" || ! echo "$OUT" | grep -q "Reading configuration file"; then
        echo "  FAIL  REFERENCE  ${ref##*/} is REJECTED:"
        echo "$OUT" | grep -A6 "does not take\|config: \|does not say" | sed 's/^/        /'
        echo "        A reader gained a key that the dictionary in src/parameters.cpp does not list, or a key moved model."
        fail=1
    else
        echo "  PASS  REFERENCE  ${ref##*/} passes the schema (no valid config is rejected)"
    fi
done

# ---- BVP: config_bvp.yaml, the BVP's own reference, passes the schema and its refusals ----------
# It must get PAST the config: the run then stops on the inputs this checkout does not have, after printing its
# git commit line (`c WTM git commit`, printed once the config is read). Passing on the absence of a config message alone let a parse that threw
# ("invalid node") read as a pass (2026-12-26).
OUT=$(msg "$ROOT/config_bvp.yaml")
if echo "$OUT" | grep -q "does not take\|config: \|does not say which model\|invalid node" || ! echo "$OUT" | grep -q "c WTM git commit"; then
    echo "  FAIL  BVP        config_bvp.yaml is REJECTED:"; echo "$OUT" | grep -A6 "does not take\|config: " | sed 's/^/        /'; fail=1
else
    echo "  PASS  BVP        config_bvp.yaml passes the schema and the BVP's refusals"
fi
# WHAT THE BVP REFUSES, key by key: config_bvp.yaml with ONE key of the time-stepping models set, and the message
# that must name it. The list is written out here and not read from the model's table (bvp_refusals, bvp_schema), so
# a reason dropped from the table fails. The control is the arm above: the file itself is read through.
WTM="$WTM" WORK="$WORK" REF_BVP="$ROOT/config_bvp.yaml" python3 - <<'BVPPY' || fail=1
import os, subprocess, sys, yaml
W, WTM, REF = os.environ["WORK"], os.environ["WTM"], os.environ["REF_BVP"]
not_read = lambda k: f"'{k}' is not read by model: bvp: "
REFUSED = [
    ("time", {"total": "10yr"}, not_read("time") + "the BVP has no clock"),
    ("run.type", "equilibrium", not_read("run.type") + "the BVP is a model of its own and has no run type"),
    ("run.type", "bvp", "run.type: bvp became `model: bvp` (2026-12-29)"),
    ("run.equilibrium_stop", {"tol": 0.001}, not_read("run.equilibrium_stop") + "bvp.tolerance_share ends the solve"),
    ("surface_water.coupling", {"iterations": 1}, not_read("surface_water.coupling") + "the lakes are held"),
    ("dev", {"under_relaxation": 1}, not_read("dev") + "every key of it is about the time-stepping solve"),
    ("solver.method", "anderson", not_read("solver.method") + "bvp.solver, bvp.tolerance_share and bvp.max_iterations are the BVP solve's"),
    ("solver.time_step", {"dt": 3600}, not_read("solver.time_step") + "bvp.solver"),
    ("output.trace", {"dt": False}, not_read("output.trace") + "its channels are written per step"),
    ("output.extra_rasters", {"post_groundwater": False}, not_read("output.extra_rasters") + "post_groundwater is written after the routing"),
    ("evaporation.method", "iterated", "'evaporation.method' belongs to model: sequentially_coupled, and this file says model: bvp"),
    ("surface_water.remove_after_step", False, "'surface_water.remove_after_step' belongs to model: sequentially_coupled, and this file says model: bvp"),
    ("surface_water.collection", {"method": "active_set"}, "'surface_water.collection' is a key of the two time-stepping models, and this file says model: bvp"),
    ("surface_water.routing", "continuous", "surface_water.routing under model: bvp may only be off"),
    ("bvp.nonsense_key", 1, "unknown key 'bvp.nonsense_key'"),
]
bad = []
for n, (key, value, want) in enumerate(REFUSED):
    cfg = yaml.safe_load(open(REF)); d = cfg
    ks = key.split(".")
    for k in ks[:-1]:
        if d.get(k) is None: d[k] = {}   # a section the file shows with every key commented out loads as None
        d = d[k]
    d[ks[-1]] = value
    path = f"{W}/bvp_refused_{n}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), default_flow_style=False)
    r = subprocess.run([WTM, path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    out = " ".join(r.stdout.split())
    if r.returncode == 0 or want not in out: bad.append(f"{key}: {value}")
print(f"  {'FAIL' if bad else 'PASS'}  BVP        {len(REFUSED) - len(bad)} of {len(REFUSED)} keys the BVP does not read are "
      f"refused by name, each with its reason" + (f"; NOT: {'; '.join(bad)}" if bad else ""))
sys.exit(1 if bad else 0)
BVPPY

# ---- MODEL: every file says which model it runs ----------------------------------------------------
for arm in absent wrong; do
    python3 -c "import sys,yaml; c=yaml.safe_load(open('$REF')); c.pop('model'); c.update({'model':'both'} if '$arm'=='wrong' else {}); yaml.safe_dump(c,open('$WORK/model.yaml','w'),default_flow_style=False)"
    OUT=$(msg "$WORK/model.yaml")
    [ $arm = absent ] && want="does not say which model to run" || want="config: model must be fully_coupled | sequentially_coupled | bvp, got 'both'"
    if echo "$OUT" | grep -qF "$want" && echo "$OUT" | grep -q "fully_coupled" && echo "$OUT" | grep -q "sequentially_coupled" && echo "$OUT" | grep -qw "bvp"; then
        echo "  PASS  MODEL      model: $arm aborts and names the three choices"
    else
        echo "  FAIL  MODEL      model: $arm was not refused by name, so a file can run a model its owner did not choose"
        fail=1
    fi
done

# ---- REJECT: an unknown key aborts and is NAMED. Also the positive control for this whole file. -----
inject "$WORK/bogus.yaml" time.nonsense_key
OUT=$(msg "$WORK/bogus.yaml")
if echo "$OUT" | grep -q "unknown key" && echo "$OUT" | grep -q "nonsense_key"; then
    echo "  PASS  REJECT     an unknown key aborts and the message names it ('time.nonsense_key')"
else
    echo "  FAIL  REJECT     an unknown key was NOT rejected -- validation is not running."
    echo "        Every other arm in this file would then pass vacuously."
    fail=1
fi

# ---- SUGGEST: a near-miss gets a did-you-mean ------------------------------------------------------
# Was time.detlat -> time.deltat until the step moved to solver.time_step.dt. Retargeted at another
# one-transposition typo of a key that still exists, so the arm keeps testing the same thing.
python3 -c "import sys,yaml; c=yaml.safe_load(open('$REF')); c['time']['totla']=c['time'].pop('total'); yaml.safe_dump(c,open('$WORK/typo.yaml','w'),default_flow_style=False)"
OUT=$(msg "$WORK/typo.yaml")
if echo "$OUT" | grep -q "did you mean 'time.total'"; then
    echo "  PASS  SUGGEST    'time.totla' suggests 'time.total'"
else
    echo "  FAIL  SUGGEST    no did-you-mean for a one-transposition typo:"
    echo "$OUT" | grep -A2 "unknown key" | sed 's/^/        /'
    fail=1
fi

# ---- NESTED: the walk descends into sections ------------------------------------------------------
inject "$WORK/nested.yaml" transmissivity.fdepth.bogus_subkey
OUT=$(msg "$WORK/nested.yaml")
if echo "$OUT" | grep -q "transmissivity.fdepth.bogus_subkey"; then
    echo "  PASS  NESTED     a bad key inside a nested section is caught, with its full dotted path"
else
    echo "  FAIL  NESTED     nested sections are not walked (a top-level-only check would still pass REJECT)"
    fail=1
fi

# ---- MULTI: report every offender in one run ------------------------------------------------------
inject "$WORK/multi.yaml" time.bad_one io.bad_two
OUT=$(msg "$WORK/multi.yaml")
if echo "$OUT" | grep -q "bad_one" && echo "$OUT" | grep -q "bad_two"; then
    echo "  PASS  MULTI      both offending keys reported in one abort (not one run per typo)"
else
    echo "  FAIL  MULTI      only the first offender was reported; fix the whole file in one pass"
    fail=1
fi

# ---- ENUM: a key's VALUE must be checked, not just its name ----------------------------------------
# The schema above validates KEYS. That left the same defect one level down: `solver.method: pickard`
# fell through the bridge's if/else chain to the DEFAULT and the run reported success, so a sweep over a
# misspelled solver silently compared Anderson with Anderson -- the lost-negative-result cost again, on
# the setting most likely to be swept. Five keys behaved that way (solver.method, time_integration,
# storage, boundaries.land, run.equilibrium_stop.metric); five others already validated.
#
# BOTH HALVES MATTER. A validator that rejected everything would pass a reject-only test, so every legal
# value is exercised too -- including the three RETIRED eq_metric spellings, which must keep working
# (the consumer maps them with a NOTE) rather than becoming errors.
# Three of the five are the sequentially coupled model's keys, and only its reference file may hold them.
ref_for() { case "$1" in solver.method|solver.time_integration|dev.storage_form) echo "$REF_SEP" ;; *) echo "$REF_INT" ;; esac; }
ENUM_BAD=(solver.method solver.time_integration dev.storage_form boundaries.land run.equilibrium_stop.metric)
for k in "${ENUM_BAD[@]}"; do
    REF=$(ref_for "$k")
    setval "$WORK/enum.yaml" "$k" "definitely_not_a_value"
    # CAPTURE FIRST. `msg ... | grep -q` would take the MODEL's exit status under `set -o pipefail`
    # (134 from the very abort being tested), so the test would fail whenever it should pass -- and its
    # ENUM-OK counterpart would pass vacuously. Every other arm in this file captures for the same reason.
    OUT=$(msg "$WORK/enum.yaml")
    if echo "$OUT" | command grep -q "config: $k must be"; then
        echo "  PASS  ENUM-BAD   $k rejects an unknown value and lists the legal ones"
    else
        echo "  FAIL  ENUM-BAD   $k ACCEPTED 'definitely_not_a_value'. It falls through to the default and"
        echo "        the run reports success -- a swept parameter that silently does nothing."
        fail=1
    fi
done

ENUM_OK=("solver.method anderson" "solver.method picard" "solver.method newton"
         "solver.time_integration backward-euler" "solver.time_integration bdf2"
         "solver.time_integration tr-bdf2" "dev.storage_form volume" "dev.storage_form secant"
         "boundaries.land neumann_toposlope" "boundaries.land dirichlet_sea_level"
         "boundaries.land catchment_boundary"
         "run.equilibrium_stop.metric max" "run.equilibrium_stop.metric rms"
         "run.equilibrium_stop.metric frac" "run.equilibrium_stop.metric water"
         "run.equilibrium_stop.metric water-max" "run.equilibrium_stop.metric water-rms")
bad_ok=0
for kv in "${ENUM_OK[@]}"; do
    set -- $kv
    REF=$(ref_for "$1")
    setval "$WORK/enum.yaml" "$1" "$2"
    OUT=$(msg "$WORK/enum.yaml")
    # "does not take": the key refused for its MODEL never reached the check of its value.
    if echo "$OUT" | command grep -q "config: $1 must be\|does not take"; then
        echo "  FAIL  ENUM-OK    $1: $2 is a LEGAL value but was rejected"
        bad_ok=1; fail=1
    fi
done
REF="$REF_INT"
[ $bad_ok -eq 0 ] && echo "  PASS  ENUM-OK    all ${#ENUM_OK[@]} legal values across the 5 enums are still accepted"

# ---- NAMESPACE: the -wtm_ command-line namespace is RETIRED, in both directions ---------------------
# Every WTM setting is a config key. The options-database round-trip -- YAML -> string -> PETSc options
# DB -> re-parsed -- is gone (#86), and with it the second route into a setting: set_opt_if_unset took
# the FIRST setter, so a -wtm_ typed on the command line silently WON over the config key it duplicated
# and full_config.yaml recorded the winner, leaving the file the user was reading wrong.
#
# THE SOURCE LOCK lives here; the RUNTIME lock lives in tests/runoff_collector, which has a fixture (a
# run started from this suite's reference config aborts in GDAL long before it reaches the guard).
# BOTH are needed: the runtime guard fires only on an option NOTHING READ, so one
# PetscOptionsGetReal(..., "-wtm_x", ...) would quietly make -wtm_x acceptable again and the runtime arm
# would still pass. Only counting call sites catches that.
NSRC=$(command grep -rc 'PetscOptions[A-Za-z]*(.*"-wtm_' "$ROOT/src" 2>/dev/null | command grep -v ':0' | wc -l)
if [ "$NSRC" -eq 0 ]; then
    echo "  PASS  NAMESPACE  no source file reads a -wtm_ option (0 call sites)"
else
    echo "  FAIL  NAMESPACE  $NSRC source file(s) read a -wtm_ option. Every setting must arrive through"
    echo "        Parameters; a PetscOptions read of -wtm_ reopens the command-line route:"
    command grep -rn 'PetscOptions[A-Za-z]*(.*"-wtm_' "$ROOT/src" | sed 's/^/          /'
    fail=1
fi

# ---- RETIRED: a key that was REMOVED must abort, not drift ------------------------------------------
# dev.active_set was a SECOND YAML route to the same enforcement as surface_water.collection.method,
# and it silently OVERRODE an explicit method: with `method: explicit` plus `dev: {active_set: true}`
# the run used active_set instead, differing on 54 of 256 cells (max 0.127 m) with NO log line. It was
# removed 2026-09-01. This arm pins the REMOVAL: a config carrying the old key must say so and stop.
# Distinct from REJECT above, which uses an invented key -- this one is a real spelling that used to
# work, which is exactly the case a user upgrading an old config will hit.
for rk in dev.active_set dev.allow_aboveground_water_columns; do
inject "$WORK/retired.yaml" "$rk"
OUT=$(msg "$WORK/retired.yaml")
if echo "$OUT" | grep -q "unknown key" && echo "$OUT" | grep -q "$rk"; then
    echo "  PASS  RETIRED    the removed key '$rk' aborts and is named"
else
    echo "  FAIL  RETIRED    '$rk' was accepted. It is a SECOND route to the active-set"
    echo "        enforcement and silently overrides surface_water.collection.method -- if it is back in"
    echo "        the schema, the dual-route defect is back. See task #28 (dev.active_set) and #35"
    echo "        (dev.allow_aboveground_water_columns, read and then overwritten by every branch of"
    echo "        the collector selector, so it could not affect any run)."
    fail=1
fi
done

# ---- MIGRATED: two keys merged into one, so the refusal must TRANSLATE, not just reject ------------
# surface_water.mode and surface_water.fsm_coupling became the single key surface_water.routing
# (2026-09-10). Distinct from RETIRED above: those keys went away, and "unknown key ... did you
# mean" is a sufficient answer. Here the VALUES remap as well --
#     mode: routed + fsm_coupling: continuous  ->  routing: continuous
#     mode: ponded (or removed)                ->  routing: off
# -- so a bare "did you mean routing?" would send a user to a key whose obvious value produces a
# DIFFERENT RUN. The refusal therefore has to carry the table, and this arm pins that it does.
#
# WHY THE MERGE: the split made a contradiction writable. `mode: ponded` with `fsm_coupling:
# continuous` asks for a coupling that cannot happen, and full_config.yaml then recorded
# `fsm_coupling: impulse` for a run in which NO coupling ran -- so 72 FSM-off test configs would have
# had to declare a mechanism they never used (#89).
for mk in surface_water.mode surface_water.fsm_coupling; do
python3 - "$REF_SEP" "$WORK/migrated.yaml" "$mk" <<'PYEOF'
import sys, yaml
ref, out, path = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(open(ref))
# A REAL old spelling, not a bogus value: this is what an upgrading user's file actually contains.
cfg["surface_water"].pop("routing", None)
cfg["surface_water"][path.split(".")[1]] = "routed" if path.endswith("mode") else "continuous"
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
PYEOF
OUT=$(msg "$WORK/migrated.yaml")
if echo "$OUT" | grep -q "surface_water.routing" && echo "$OUT" | grep -q -- "-> *routing: off"; then
    echo "  PASS  MIGRATED   '$mk' aborts, names surface_water.routing, and gives the translation"
else
    echo "  FAIL  MIGRATED   '$mk' did not produce the migration message with its value table."
    echo "        Either the key is accepted again -- which would let 'mode: ponded' coexist with"
    echo "        'fsm_coupling: continuous', the contradiction the merge removed -- or the refusal"
    echo "        lost the routed/ponded -> continuous/off translation, leaving an upgrading user to"
    echo "        guess a value. See task #89."
    fail=1
fi
done

# The same for the two changes of 2026-12-24: a value that became the fully coupled model, and a key that moved.
# "unknown key" or a bare list of values would not say where either went.
setval_from() { local r="$REF"; REF="$1"; shift; setval "$@"; REF="$r"; }
setval_from "$REF_SEP" "$WORK/in_solve.yaml" surface_water.routing in_solve
setval_from "$REF_INT" "$WORK/loose.yaml" surface_water.coupling.loose_passes true
while IFS='|' read -r f label want; do
    OUT=$(msg "$WORK/$f.yaml")
    if echo "$OUT" | grep -qF "$want"; then
        echo "  PASS  MIGRATED   $label aborts and says where it went"
    else
        echo "  FAIL  MIGRATED   $label was not refused with '$want'"; fail=1
    fi
done <<'EOF'
in_solve|surface_water.routing: in_solve|surface_water.routing: in_solve became `model: fully_coupled`
loose|surface_water.coupling.loose_passes|surface_water.coupling.loose_passes moved to dev.loose_passes
EOF

# ---- ARGV: an argument nothing reads is refused, an option and its value are not -----------------
# The model aborts on a -wtm_ FLAG nothing consumed; until 59b7006 it had no equivalent for a
# positional ARGUMENT and took any number of them silently -- `wtm.x a.yaml b.yaml` ran a.yaml and
# ignored b.yaml, exit 0. That is the same defect class as a swallowed config key: a thing the caller
# asked for that had no effect and no complaint.
#
# It is tested HERE, beside the schema refusals, because it is the same property one level out: what
# the model is GIVEN must either be used or refused. The negative arm matters as much as the positive
# -- a guard that also rejected `-snes_stol 1e-8` would make every arm in this suite unrunnable.
ARGOK=0
OUT=$("$WTM" "$REF" second.yaml 2>&1 || true)
if echo "$OUT" | grep -q "nothing reads" && echo "$OUT" | grep -q "second.yaml"; then
    echo "  PASS  ARGV-STRAY a second positional argument aborts and is NAMED"
else
    echo "  FAIL  ARGV-STRAY 'wtm.x cfg second.yaml' did not abort. An extra argument has no effect on"
    echo "        the run, so accepting it silently means a caller can pass a second config -- or a"
    echo "        quoting mistake -- and never learn it did nothing. See 59b7006."
    ARGOK=1; fail=1
fi
# POSITIVE assertion, not "no error appeared". $WORK/valid.yaml -- which this arm used at first -- was
# never created by this suite, so the model aborted on a missing file, printed no "nothing reads", and
# the arm PASSED having tested nothing. Requiring the run to REACH the config-reading stage cannot be
# satisfied that way: the guard runs before it, so the message only appears if the option and its value
# were let through.
OUT=$("$WTM" "$REF" -snes_stol 1e-8 2>&1 || true)
if echo "$OUT" | grep -q "nothing reads" || ! echo "$OUT" | grep -q "Reading configuration file"; then
    echo "  FAIL  ARGV-OPT   an option and its VALUE were mistaken for stray arguments. '-snes_stol 1e-8'"
    echo "        is two argv entries and must pass; a guard this blunt would break every suite."
    ARGOK=1; fail=1
elif [ "$ARGOK" -eq 0 ]; then
    echo "  PASS  ARGV-OPT   '-snes_stol 1e-8' is accepted (an option's value is not a stray)"
fi

# THE FOUR SHIM ARMS WERE DELETED WITH THE SHIM (#83, 2026-09-10). They asserted that every key
# tests/emit_config.sh could emit validated against this dictionary, that every key it was GIVEN
# changed what it emitted, that each did something alone, and that fsm_on/fsm_coupling mapped onto
# surface_water.routing. All four took the shim as their SUBJECT, so they had nothing left to test
# once every suite read a real config file. Their history is in git, not in a stub.

# ---- DOCS: each reference file shows every key its model takes -------------------------------------
# As a setting, or as a commented-out line (`#   key: ...`), which is how a file shows a key whose default is not
# a value one can write. `derived` is the run's own record of its input and nothing a user sets. A section whose
# every key belongs to another model is not this model's to show (the bvp section, which is the BVP's whole).
# The BVP's keys are its own table, bvp_schema(), and config_bvp.yaml is held to that; every key of that table
# must also be in the dictionary, which is what the walk and the writer of full_config.yaml read.
echo
python3 - "$ROOT" <<'PY' || fail=1
import re, sys, yaml
root = sys.argv[1]; sys.path.insert(0, root + "/tests")
from to_model import ownership
src = open(root + "/src/parameters.cpp").read()
def table(name):
    block = src[src.index(f"static const std::map<std::string, std::set<std::string>> {name}"):src.index(f"return {name};")]
    return {m.group(1): set(re.findall(r'"([a-z_0-9]+)"', m.group(2)))
            for m in re.finditer(r'\{"([a-z_.]*)",\s*\{([^}]*)\}\}', block, re.S)}
keys_of = lambda t: {(p + "." if p else "") + k for p, ks in t.items() for k in ks}
schema, bvp = table("schema"), table("bvp_keys")
leaves = keys_of(schema) - set(schema)
bvp_leaves = keys_of(bvp) - set(bvp)
own, bad = ownership(), 0
def owner(k):   # the model that owns the key, or a section it lies in; None: both time-stepping models take it
    parts = k.split(".")
    return next((own[".".join(parts[:i])] for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in own), None)
strays = sorted((keys_of(bvp) | set(bvp)) - keys_of(schema) - set(schema)); bad += len(strays)
print(f"  {'FAIL' if strays or not bvp_leaves else 'PASS'}  DOCS       the BVP's own table: {len(bvp_leaves)} keys, each in the dictionary"
      + (f"; NOT: {' '.join(strays)}" if strays else ""))
bad += 0 if bvp_leaves else 1
for model in ("fully_coupled", "sequentially_coupled", "bvp"):
    text = open(f"{root}/config_{model}.yaml").read()
    stated = set()
    def walk(n, p=""):
        for k, v in (n or {}).items():
            stated.add(p + k)
            if isinstance(v, dict): walk(v, p + k + ".")
    walk(yaml.safe_load(text))
    takes = {k for k in (bvp_leaves if model == "bvp" else leaves)
             if (model == "bvp" or owner(k) in (None, model)) and not k.startswith("derived.")}
    shown = {k for k in takes if k in stated or re.search(rf"^\s*#\s*{k.split('.')[-1]}:", text, re.M)}
    gone = sorted(takes - shown); bad += len(gone)
    print(f"  {'FAIL' if gone else 'PASS'}  DOCS       config_{model}.yaml shows {len(shown)} of the {len(takes)} keys "
          f"its model takes" + (f"; missing: {' '.join(gone)}" if gone else ""))
sys.exit(1 if bad else 0)
PY

# RESOLVED: every schema key must be emitted into full_config.yaml. That file is the record of what a
# run did -- under a defaults-heavy schema the config a user WRITES no longer describes its own run --
# so a key the dump cannot see is a setting whose value is unrecoverable after the fact. This is the
# exact drift parameters.cpp:463 records for the older Parameters::print(): it "went dead once" and
# "drifted behind the config walk's new keys while runs quietly logged nothing; that gap turned a
# silently overridden setting into a wrong conclusion."
#
# STATIC by design: it reads the emitter's source rather than running the model, so it needs no input
# rasters and fires in any checkout. The limitation is real and worth stating -- it proves each key is
# WRITTEN, not that the value written is the one in force. Round-tripping catches that second class, and
# did: a run with storativity_surface 0.37 emitted 0.01, because the smoothing widths are parsed inside
# the solve and the dump ran before them.
python3 - "$ROOT/src/parameters.cpp" "$ROOT/src/WTM.cpp" <<'RESOLVEDPY' || fail=1
import sys, re
schema_src, emit_src = open(sys.argv[1]).read(), open(sys.argv[2]).read()
block = schema_src[schema_src.index("static const std::map<std::string, std::set<std::string>> schema")
                   :schema_src.index("return schema;")]
schema = {m.group(1): set(re.findall(r'"([a-z_0-9]+)"', m.group(2)))
          for m in re.finditer(r'\{"([a-z_.]*)",\s*\{([^}]*)\}\}', block, re.S)}
fn = emit_src[emit_src.index("static void write_full_config("):]
fn = fn[:fn.index("\n}\n")]
emitted = set(re.findall(r'"(?:\\n)*\s*([a-z_0-9]+):', fn))
allkeys = {k for keys in schema.values() for k in keys}
missing = sorted(allkeys - emitted)
if missing:
    print("  FAIL  RESOLVED   %d schema key(s) are never written to full_config.yaml:" % len(missing))
    for k in missing:
        print("                     %s" % k)
    print("                   A key the resolved dump cannot see is a setting no one can recover")
    print("                   from a finished run. Add it to write_full_config in src/WTM.cpp.")
    sys.exit(1)
print("  PASS  RESOLVED   all %d schema key names have a line in the writer of full_config.yaml" % len(allkeys))
RESOLVEDPY

# ---- ROUTING: under the sequentially coupled model the routing is stated, or the run is refused ----------------
# It has no default (Andy, 2026-12-24). `continuous` used to be one, and two settings make it impossible:
# collection.method: explicit (the post-solve clamp fights the source term) and infiltration_during_flow: true
# (the serial recharge loop carries no FillSpillMerge source). An absent key then became `impulse` with a printed
# NOTE, so a reader who left it out, or a harness that did not keep stdout, believed they ran the coupling that
# carries the water and had run the overwrite. Both conserve mass and they are not the same model
# (Andy, 2026-10-01).
#
# TWO ARMS PER SETTING, because the refusal has to be SPECIFIC and not merely loud: absent must abort, and the same
# config with `routing: impulse` STATED must be read through. A refusal that rejected both would pass a one-sided
# check while making the setting unusable.
for pair in "none=" "collection.method=explicit" "infiltration_during_flow=true"; do
key="${pair%%=*}"; val="${pair##*=}"
for arm in absent stated; do
python3 - "$REF_SEP" "$WORK/routing.yaml" "$key" "$val" "$arm" <<'ROUTINGPY'
import sys, yaml
ref, out, key, val, arm = sys.argv[1:6]
cfg = yaml.safe_load(open(ref))
sw  = cfg["surface_water"]
if arm == "absent": sw.pop("routing", None)         # THE SUBJECT: the key is not written at all
else:               sw["routing"] = "impulse"       # the control: stated, so nothing is inferred
sw["coupling"].pop("iterations", None)              # stated above 1 it needs continuous, which is not the subject
if key == "collection.method":          sw["collection"]["method"] = val
elif key == "infiltration_during_flow": sw[key] = (val == "true")
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
ROUTINGPY
OUT=$(msg "$WORK/routing.yaml")
named=$(echo "$OUT" | grep -c "config: model: sequentially_coupled needs surface_water.routing")
refused=$(echo "$OUT" | grep -c "config: \|does not take")
label="${key/none/no other change}${val:+: $val}"
if [[ "$arm" == "absent" && $named -gt 0 ]]; then
    echo "  PASS  ROUTING    routing ABSENT ($label) aborts and names the key to write"
elif [[ "$arm" == "stated" && $refused -eq 0 ]] && echo "$OUT" | grep -q "Reading configuration file"; then
    echo "  PASS  ROUTING    routing: impulse STATED ($label) is accepted"
else
    echo "  FAIL  ROUTING    routing $arm ($label): expected $([ $arm = absent ] && echo 'the refusal that names it' || echo 'no refusal'), got:"
    echo "$OUT" | grep "config: \|does not take\|what()" | head -4 | sed 's/^/        /'
    fail=1
fi
done
done

# ---- SHARE: each model has one coupling tolerance, and refuses the other's by name -----------------
# (2026-12-24.) A share of the accuracy the run asks for under the fully coupled model, meters of water under the sequentially coupled model. A key
# that read as honored and was not is what this refuses, so each message must also name the key to use instead.
setval_from "$REF_INT" "$WORK/share_int.yaml" surface_water.coupling.tolerance 0.01
setval_from "$REF_SEP" "$WORK/share_sep.yaml" surface_water.coupling.tolerance_share 0.01
while IFS='|' read -r f key model other; do
    OUT=$(msg "$WORK/$f.yaml")
    if echo "$OUT" | grep -qF "'$key' belongs to model: $model" && echo "$OUT" | grep -q "state $other[ ,]"; then
        echo "  PASS  SHARE      $key is refused by the model that does not take it, which names $other"
    else
        echo "  FAIL  SHARE      $key was not refused by its model, with $other named"; fail=1
    fi
done <<'EOF'
share_int|surface_water.coupling.tolerance|sequentially_coupled|surface_water.coupling.tolerance_share
share_sep|surface_water.coupling.tolerance_share|fully_coupled|surface_water.coupling.tolerance
EOF

# ---- LAYOUT: an owner map is for regions, and what is about the raster is refused beside them --------------------
# (That more than one rank needs a map is said when the layout is made, once the number of ranks is known: not here.)
setval "$WORK/layout_edge.yaml"   parallel.layout regions   # the reference states boundaries.land: neumann_toposlope
setval_from "$WORK/layout_edge.yaml" "$WORK/layout_nomap.yaml" boundaries.land catchment_boundary
setval "$WORK/layout_rect.yaml"   parallel.owner_map some_map.tif
setval_from "$WORK/layout_nomap.yaml" "$WORK/layout_both.yaml" parallel.owner_map some_map.tif
while IFS='|' read -r f want; do
    OUT=$(msg "$WORK/$f.yaml"); got=$(echo "$OUT" | grep "config: ")
    if [ -z "$want" ] && [ -z "$got" ] && echo "$OUT" | grep -q "Reading configuration file"; then
        echo "  PASS  LAYOUT     $f is read through"
    elif [ -n "$want" ] && echo "$got" | grep -qF "$want"; then echo "  PASS  LAYOUT     refused: $want"
    else echo "  FAIL  LAYOUT     $f: expected '${want:-no refusal}', got: ${got:-no refusal}"; fail=1; fi
done <<'EOF'
layout_edge|State boundaries.land: catchment_boundary, or leave the key out
layout_nomap|
layout_rect|parallel.owner_map is read under parallel.layout: regions only
layout_both|
EOF

# ---- INTERVAL: fixed steps must divide a report interval given as a time ------------------------------
# 50 yr is 50 steps of a year and 2607.14 steps of a week. Three arms: only fixed steps of a week are refused.
while IFS='|' read -r mode dt want; do
    f="$WORK/interval_${mode}_$dt.yaml"
    setval_from "$REF_SEP" "$f.1" time.report_interval 50yr
    setval_from "$f.1" "$f.2" solver.time_step.mode "$mode"
    setval_from "$f.2" "$f" solver.time_step.dt "$dt"
    OUT=$(msg "$f"); got=accepted
    echo "$OUT" | grep -q "config: " && got="another refusal"
    echo "$OUT" | grep -qF "time.report_interval" && echo "$OUT" | grep -qF "is not an integer multiple of solver.time_step.dt" && got=refused
    echo "$OUT" | grep -q "Reading configuration file" || got="not read"
    if [ "$got" = "$want" ]; then echo "  PASS  INTERVAL   50yr, mode: $mode, dt $dt s: $got"
    else echo "  FAIL  INTERVAL   50yr, mode: $mode, dt $dt s: $got, expected $want"; echo "$OUT" | grep "config: " | head -3; fail=1; fi
done <<'EOF'
fixed|604800|refused
fixed|31536000|accepted
adaptive|604800|accepted
EOF

# ---- EVAPORATION: the sequentially coupled model's three keys, each method's refusals, and the old keys -------------------
# (2026-12-27.) evaporation.method (iterated | implicit_sink | netted), .extinction (shape, acts_on) and
# .surface_transition replaced et_iterated, depth_ramp, taper, tapers.* and et_sigmoid.*. Each arm below is
# config_sequentially_coupled.yaml with its evaporation section REPLACED by the arm's (and, for two arms, one surface_water
# key), and the arm passes on the refusal it names, or, with no refusal named, when the file is read through
# with no `config: ` message at all. The accepted arms are what keeps the refusals SPECIFIC: a check that refused
# every method but iterated would pass every refused arm. implicit_sink with no shape is read through: the shape
# defaults to the curve it requires (Andy, 2026-12-27), and only a STATED line is refused (implicit_sink_line);
# tests/et_eff's comparator arm holds full_config.yaml to `shape: curve` for it.
while IFS='|' read -r f evap sw want; do
python3 - "$REF_SEP" "$WORK/evap_$f.yaml" "$evap" "$sw" <<'EVAPPY'
import json, sys, yaml
ref, out, evap, sw = sys.argv[1:5]
cfg = yaml.safe_load(open(ref))
cfg["evaporation"] = {"extinction_depth": 8, **json.loads(evap)}
cfg["surface_water"].update(json.loads(sw or "{}"))
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
EVAPPY
    OUT=$(msg "$WORK/evap_$f.yaml"); got=$(echo "$OUT" | grep "config: ")
    if [ -z "$want" ] && [ -z "$got" ] && echo "$OUT" | grep -q "Reading configuration file"; then
        echo "  PASS  EVAPORATION $f is read through"
    elif [ -n "$want" ] && echo "$OUT" | grep -qF "$want"; then echo "  PASS  EVAPORATION $f refused: $want"
    else echo "  FAIL  EVAPORATION $f: expected '${want:-no refusal}', got: ${got:-no refusal}"; fail=1; fi
done <<'EOF'
iterated_default|{}||
iterated_deficit|{"method": "iterated", "extinction": {"shape": "line", "acts_on": "deficit"}}||
implicit_sink|{"method": "implicit_sink", "extinction": {"shape": "curve"}}||
implicit_sink_default_shape|{"method": "implicit_sink"}||
implicit_sink_none|{"method": "implicit_sink", "extinction": {"shape": "curve", "acts_on": "none"}, "surface_transition": {"wtd_center": 0.05, "logistic_width": 0.1}}||
netted|{"method": "netted"}||
method_bogus|{"method": "taper"}||evaporation.method must be iterated | implicit_sink | netted
netted_extinction|{"method": "netted", "extinction": {"shape": "line"}}||evaporation.method: netted takes no evaporation.extinction or evaporation.surface_transition
netted_transition|{"method": "netted", "surface_transition": {"wtd_center": 0.05}}||evaporation.method: netted takes no evaporation.extinction or evaporation.surface_transition
iterated_transition|{"method": "iterated", "surface_transition": {"wtd_center": 0.05}}||evaporation.surface_transition belongs to method: implicit_sink
iterated_none|{"method": "iterated", "extinction": {"acts_on": "none"}}||evaporation.extinction.acts_on: none is not built for method: iterated
iterated_deficit_curve|{"method": "iterated", "extinction": {"shape": "curve", "acts_on": "deficit"}}||acts_on: deficit under method: iterated is the fully coupled model's rule
implicit_sink_all|{"method": "implicit_sink", "extinction": {"shape": "curve", "acts_on": "all"}}||evaporation.extinction.acts_on: all is not built for method: implicit_sink
implicit_sink_line|{"method": "implicit_sink", "extinction": {"shape": "line"}}||evaporation.method: implicit_sink is not built for evaporation.extinction.shape: line
implicit_sink_remove|{"method": "implicit_sink", "extinction": {"shape": "curve"}}|{"remove_after_step": true}|surface_water.remove_after_step: true is not implemented with evaporation.method: implicit_sink
implicit_sink_surplus|{"method": "implicit_sink", "extinction": {"shape": "curve"}}|{"runoff_ratio": 0.3, "runoff_ratio_of": "surplus"}|surface_water.runoff_ratio_of: surplus is not built for evaporation.method: implicit_sink
old_et_iterated|{"et_iterated": true}||the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)
old_depth_ramp|{"depth_ramp": "line"}||the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)
old_taper|{"taper": "all"}||the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)
old_tapers|{"tapers": {"surface_transition": false, "depth_extinction": true}}||the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)
old_et_sigmoid|{"et_sigmoid": {"wtd_center": 0.05, "logistic_width": 0.1}}||the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)
EOF

# ---- RESTART: a key that was removed with a reason is refused BY NAME, whatever its value -----------
# solver.anderson.restart was removed (2026-12-26), and the solver.anderson section with it. Unlike RETIRED
# above, "unknown key" is not a sufficient answer: every config of this repository stated the block, with
# enabled: false, and its owner needs to hear that deleting it changes nothing. TWO ARMS: the block as those
# configs state it, and with enabled: true. Both must abort, name the key, and say it was removed.
for on in false true; do
python3 - "$REF" "$WORK/restart.yaml" "$on" <<'RESTARTPY'
import sys, yaml
ref, out, on = sys.argv[1:4]
cfg = yaml.safe_load(open(ref))
cfg["solver"]["anderson"] = {"restart": {"enabled": on == "true", "rho": 0.9, "patience": 2,
                                         "max_it": 40, "max_restarts": 30}}
yaml.safe_dump(cfg, open(out, "w"), default_flow_style=False)
RESTARTPY
OUT=$(msg "$WORK/restart.yaml")
if echo "$OUT" | grep -q "config: solver.anderson.restart was REMOVED"; then
    echo "  PASS  RESTART    solver.anderson.restart (enabled: $on) aborts, is named, and is said to be removed"
else
    echo "  FAIL  RESTART    solver.anderson.restart (enabled: $on) was not refused by name. Either the key is"
    echo "        accepted again, and does nothing, or an old config is told only that the key is unknown."
    fail=1
fi
done

echo
if [[ $fail -eq 0 ]]; then echo "CONFIG SCHEMA: ALL PASSED"; else echo "CONFIG SCHEMA: FAILED" >&2; fi
exit $fail

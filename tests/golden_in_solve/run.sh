#!/usr/bin/env bash
# ASSUMES: adaptive-dt, golden-reference, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# GOLDEN REFERENCES FOR THE FULLY COUPLED MODEL (model: fully_coupled) with every method setting at its
# default. For each case, runs the model and checks the final water table against a committed reference
# made from an n=1 run, at n=1 AND n=4, by tests/golden's machinery (golden_lib.sh) and its one
# comparison (golden.py: max |run - reference| over every cell, NaN where both are NaN).
#
#   tests/golden_in_solve/run.sh [wtm.x] [ranks...]      check against the committed references
#   GOLDEN_REASON='...' tests/golden_in_solve/run.sh --generate [wtm.x]
#                                                        (re)generate them; review the diff!
#   tests/golden_in_solve/run.sh --spread [wtm.x]        the measurement behind the tolerance (below)
#
# WHY THIS SUITE EXISTS. tests/golden pins the FillSpillMerge coupling (filed sequentially_coupled) and none of its
# eleven references was made under the fully coupled model, the default since 2026-12-21. Andy, 2026-12-24: the old suite
# stays whole in its own category, and the new model gets its own suites, with references made once the extended
# FSM's arithmetic had stopped changing. It had: the whole suite passed on master (71 of 71) on 2026-12-24.
#
# THE CASES are tests/golden's fixtures with their physical inputs, under the default model:
#   lakes      tests/fsm_consistency's plateau with an off-center pit and the water table supplied above the
#              surface (golden's fsm_evap1 and continuous_eti_lakes)
#   runoff     golden/inputs_runoff (two hills, two closed depressions, a deep table), the runoff ratio
#              from its raster (golden's fsm_runoff and continuous_eti_runoff)
#   transient  golden/inputs: the topography changes between ta and tb, so the pit moves and the lake set is
#              rebuilt at every report (golden's transient and continuous_eti_transient)
#   arid       tests/et_eff's fixture: a humid half with a pit lake, an arid half where evaporation is four
#              times the rain, a hill below the extinction depth, rain on the ocean ring, runoff ratio 0.3
#              (golden's continuous_eti_arid)
#   runoff_hi  golden/inputs_runoff's second region: the same forcing on terrain with overtones, so more and
#              smaller basins: more lakes, more sills and more overflow links for the extended FSM than any other
#              fixture of tests/golden (golden's fsm_runoff_hi)
#   split      tests/lake_in_solve_evaporation's fall arm, by reference (its inputs and its starting lake): two
#              bowls in a closed rim under one lake at 59.5 m that evaporation lowers to the saddle, where it
#              SPLITS (expect.py puts the moment at 1.4468 yr), and each part then falls on its own. Added
#              2026-12-25: no other case has a lake that splits. Its guard, SPLITS, says that it does.
#   below_ground  tests/ghost_cell's single row of ten flat cells, started saturated (groundwater only under
#              routing: off in tests/golden). A case since 2026-12-26. Until the step's error estimate was drawn in
#              stored water (results.txt, section 61), THE DEFAULT MODEL COULD NOT RUN IT: under adaptive steps the
#              first step was rejected sixteen times, every stage solve converging in one or two iterations, and the run
#              stopped with "adaptive dt: step failed after max retries" (jobs 11075329, 11076205, on every rank count,
#              cut and owner, at both gates); the estimate's floor, where the head line misses a table leaving the
#              surface, was the cause. It runs now, and is pinned like the others.
#
# THE CONFIG is config.yaml: the model's defaults, stated, with the suite's own settings named in its
# header. DEFAULTS (below) is the check that it is still what a user gets.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   <case> n=<n> : the final water table against the reference, max |difference| <= the tolerance. (1) the
#              table the run ends with; (2) the last raster it writes, which is that table; (3) yes.
#   DEFAULTS : a config that states only what a user must state (the case, dt, fdepth, the outputs)
#              resolves, key by key, to what config.yaml resolves to, except the suite's own settings
#              (OWN_KEYS). (1) the settings the run used; (2) full_config.yaml, which each run writes from
#              them; (3) yes. And the second tier's runs (below) resolve to what a user gets in every key but
#              the equilibrium stop, error_tol (see OWN_KEYS) and the outputs: they ARE the default solver settings.
#   SPLITS   : the split case's lake splits, on every rank count checked: the run's own end-of-run count of
#              splits is above 0. (1) the extended FSM's split events; (2) the line "lakes in the solve: ...
#              splits N"; (3) yes. Without it the split case could pass on a run whose lake never split.
#   PROMISE  : THE SECOND TIER (2026-12-25). Each case run at the model's DEFAULT solver settings (both per-solve
#              gates 1e-8, residual_water_share 0.001, the default coupling tolerance) ends within the accuracy
#              the run asks for of its tight reference, on 1 and 4 ranks. The bound is the run's own
#              requested_accuracy() (CreateSNES.cpp), the one number residual_water_share and tolerance_share are
#              shares of, read from the line the run prints ("... of X m of water (the accuracy the run asks
#              for)"). This is the promise the stopping rules make: a run stopped where the defaults stop it is
#              as close to the converged answer as it asked to be. (1) the final water table of a default run;
#              (2) its last raster, against the reference made at 1e-10; (3) yes. COMPARED AS TABLE DEPTH, in m:
#              the accuracy is m of water, and a table difference is never less than the water it holds
#              (porosity <= 1 below ground, 1 above), so the check is at least as strict as the promise.
#
# TOLERANCE (a PROPOSAL): golden.py's 1e-6 m, the same as tests/golden. MEASURED by --spread on the build the
# references were remade from (5d10668b, laptop, SPREAD_RANKS 1 2 4 6, load 1.0 to 2.4, 256 s; 2026-12-26): the largest
# |table - the n=1 table| over 1, 2, 4 and 6 ranks, the equal and the work cut, and lake units given out by cells and
# by catchment (16 runs a case and a step mode), and the largest difference between any two of them, in m:
#                adaptive (pinned)          fixed 1-yr steps   n=1 extended FSM: fills  merges  splits
#   lakes        6.556e-10 / 6.556e-10      1.440e-10 / 2.859e-10              371       0       0
#   runoff       1.847e-13 / 1.847e-13      2.558e-13 / 2.558e-13                0       0       0
#   transient    2.020e-09 / 2.020e-09      1.041e-09 / 1.175e-09              468       0       0
#   arid         2.436e-09 / 3.268e-09      3.468e-09 / 4.429e-09              209       0       0
#   runoff_hi    1.705e-13 / 1.705e-13      1.705e-13 / 1.705e-13                0       0       0
#   split        6.395e-14 / 7.105e-14      6.395e-14 / 7.105e-14                0       5       4
#   below_ground 2.731e-09 / 2.805e-09      1.137e-13 / 1.137e-13                0       0       0
# So 1e-6 sits three hundred times above the largest spread of the pinned (adaptive) runs, and the bites below move
# the tables by far more. (The earlier measurement, job 11076205 on master 8f4af4e9, had 1.03e-08 at most.) What the
# table does NOT say: the cut is not exercised by these fixtures (squares ringed by ocean: the work cut lays out the
# same rectangles as the equal cut; tests/lake_in_solve_ranks is where the cut and the owners bite).
# At the model's default gates (1e-8, share 0.001) the runs differ between 1 and 4 ranks by up to 2.379e-06 m (arid)
# and from the tight table by up to 2.441e-05 m (below_ground): hence the tight gates for the first tier, and PROMISE
# for the second.
#
# THE DISTANCE FROM TRUTH (tests/golden's form, golden.py; this suite's truths in truth/, 1/1460 yr checked against
# 1/365 yr, the check within 1.117e-06 m of the rung at most): pinned largest, m: lakes 3.655e-04, runoff 4.083e-04,
# transient 3.600e-04, arid 2.914e-04, runoff_hi 1.030e-03, split 3.678e-10, below_ground 3.445e-04. Two notes: the
# split case ends with both bowls at rest, so its distance is round-off (its check rung 3.7e-11 m from the rung); and
# runoff_hi's distance, 1.030e-03 m at one cell, is above the 1e-3 m its error_tol asks for: the error tolerance is a
# step's local error, and the distance is the error carried to the end of the run (not a defect of this suite;
# recorded in benchmark/minneopa/results.txt, section 68).
#
# THE SECOND TIER, MEASURED (laptop, 2026-12-26). At the default settings every case is within 2.441e-05 m of its
# tight reference (below_ground; the others 2.8e-08 to 1.0e-05 m), against the bound 1e-3 m. SHOWN TO BITE by
# raising residual_water_share in the second tier only (scratch copies of this script): 0.01 (tenfold) still passes,
# largest 2.744e-04 m; 0.1 (a HUNDREDFOLD) FAILS, below_ground 2.695e-03 m, 2.7 times the bound; 1 fails (transient
# 2.764e-02 m), 10 fails (arid 1.480e-01 m).
#
# SHOWN TO BITE 2026-12-24, on Agate, from copies of this suite and a throwaway build in a worktree of their own,
# never committed:
#   evaporation.extinction_depth 8 m -> 7 m, master's build (job 11078866): arid fails, 3.825e-01 m on 1 and 4 ranks.
#     The other four pass: arid is the only reference with a water table inside the depth ramp (239 cells between
#     1 mm and 8 m below ground; runoff_hi has one, the others none), so it is the only case the change can reach.
#     DEFAULTS fails as well and names the key.
#   horizontal conductivity x 1.01 in every fixture, master's build (job 11079073): all five fail on 1 and 4 ranks,
#     lakes 2.088e-01, runoff 3.843e-04, transient 2.370e-01, arid 7.278e-02, runoff_hi 1.916e-03 m.
# 2026-12-26, laptop, a throwaway copy of the source with an environment switch (never committed): the stage-2 carry
#   of a lake cell put back as it was before the split-lake repair (trbdf2::lake_stage2_carried, C2 x the whole stage-1
#   change): THE SPLIT CASE FAILS, 4.784e-03 m on 1 and 4 ranks, with its lake split 4 times; runoff 3.606e+00, arid
#   3.342e-03 and runoff_hi 2.219e+01 m fail as on 2026-12-24 (the runoff the old carry also carried); lakes,
#   transient and below_ground pass. The same build without the switch passes every case.
#
# Regenerate ONLY when a behavior change is intended and understood, after --spread says the cases are
# still small across rank counts (a case whose spread is above about 1e-7 m is a finding, not a reason to
# loosen the tolerance).
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
. ../golden/golden_lib.sh              # golden_args, run_case, golden_main: shared with tests/golden

SPREAD=0
[[ "${1:-}" == "--spread" ]] && { SPREAD=1; shift; }
# THE PER-SOLVE GATES ARE THE ONE METHOD SETTING THIS SUITE DOES NOT TAKE AT ITS DEFAULT: tests/golden's 1e-10 on
# both gates (GOLDEN_STOL, golden_lib.sh) and residual_water_share 0 (GOLDEN_SHARE), where the model's defaults are
# 1e-8 and 0.001. MEASURED (job 11075329, --spread at the defaults): at the default gates the table differs between
# rank counts by up to 3.7e-06 m (lakes) and 7.9e-06 m (transient), and the 1-rank table differs from the one
# solved to 1e-10 by 1.4e-05 m on both. That is the accuracy the default solve asks for, not the decomposition: the
# cut and the lake owners changed nothing at a given rank count, and at 1e-10 with share 0 the 4-rank table met
# the 1-rank one to 3.1e-09 and 5.6e-09 m. It is tests/golden's rule again: an assertion means something only
# when the solve is resolved tighter than the agreement it asserts, and 1e-6 m cannot be asserted on solves that
# stop at 1e-5 m. --spread still runs 1 and 4 ranks at the model's default gates, beside the matrix.
GOLDEN_SHARE="${GOLDEN_SHARE:-0}"
golden_args "$@"
GD=$(readlink -f ../golden)

# Ensure fixtures exist (tests/golden's).
[[ -f ../fsm_consistency/inputs/fsm_test_t0_topography.tif ]] || ( cd ../fsm_consistency && python3 make_inputs.py >/dev/null )
[[ -f ../ghost_cell/inputs/ghost_cell_test_t0_topography.tif ]] || ( cd ../ghost_cell && python3 make_inputs.py >/dev/null )
[[ -f "$GD/inputs/transient_test_ta_topography.tif" ]] || ( cd "$GD" && python3 make_transient_inputs.py >/dev/null )
[[ -f "$GD/inputs_runoff/runoff_test_t0_topography.tif" ]] || ( cd "$GD" && python3 make_runoff_inputs.py >/dev/null )
[[ -f ../et_eff/inputs/et_eff_t0_topography.tif ]] || ( cd ../et_eff && python3 make_inputs.py >/dev/null )
EV=$(readlink -f ../lake_in_solve_evaporation)   # the split case's landscape, by reference
[[ -f "$EV/inputs/fall_start_lake.tif" ]] || ( cd "$EV" && python3 make_inputs.py >/dev/null )

make_work goldenis

GOLDEN_CFG="config.yaml"
emit_cfg() { # $1 inputs, $2 region, $3 initial_water_table, $4 run.type, $5 time.total, $6 runoff_ratio,
             # $7 time_start, $8 time_end   -> stdout config (the variant, if any, applied by case_cfg)
    sed -e "s|@INPUTS@|$1|g" -e "s|@REGION@|$2|g" -e "s|@IWT@|$3|g" -e "s|@RUNTYPE@|$4|g" \
        -e "s|@TOTAL@|$5|g" -e "s|@RR@|$6|g" -e "$(ratio_of_sed "$6" precipitation)" -e "s|@TSTART@|$7|g" -e "s|@TEND@|$8|g" \
        -e "s|@SHARE@|$GOLDEN_SHARE|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$STEM|g" "$GOLDEN_CFG"
}

# A VARIANT (used only by --spread) rides on the case name: <case>__<cut>_<owners>_<mode>, for example
# lakes__equal_catchment_fixed. It changes parallel.rank_cut, dev.lake_owners, and the step: `fixed` states
# mode: fixed at the case's dt with the error_tol that mode resolves to, and drops the controller's dials,
# which a fixed run does not resolve. Without a variant the case is the default run.
variant() { # $1 cut, $2 owners, $3 mode  (stdin -> stdout)
    local mode_sed=()
    [[ "$3" == fixed ]] && mode_sed=(-e 's|^    error_tol: 0.001.*|    mode: fixed\n    error_tol: 0.1|'
                                     -e '/^    grow: /d' -e '/^    shrink: /d'
                                     -e '/^    max_retries: /d' -e '/^    norm: /d' -e '/^# OPTIONAL: solver.time_step.mode/d')
    sed -e "s|^  rank_cut: work.*|  rank_cut: $1|" -e "s|^  lake_owners: cells.*|  lake_owners: $2|" "${mode_sed[@]}"
}

case_cfg() {
    local base="${1%%__*}" v="" GHOST FSM TRANS RUNOFF ETEFF
    [[ "$1" == *__* ]] && v="${1#*__}"
    GHOST=$(readlink -f ../ghost_cell/inputs)
    FSM=$(readlink -f ../fsm_consistency/inputs)
    TRANS="$GD/inputs"
    RUNOFF="$GD/inputs_runoff"
    ETEFF=$(readlink -f ../et_eff/inputs)
    {
    case "$base" in
      lakes)        emit_cfg "$FSM" fsm_test          supplied  equilibrium 6yr 0      t0 t0 ;;
      runoff)       emit_cfg "$RUNOFF" runoff_test    supplied  equilibrium 6yr raster t0 t0 ;;
      transient)    emit_cfg "$TRANS" transient_test  supplied  transient   8yr 0      ta tb ;;
      arid)         emit_cfg "$ETEFF" et_eff          supplied  equilibrium 6yr 0.3    t0 t0 ;;
      runoff_hi)    emit_cfg "$RUNOFF" runoff_test_hi supplied  equilibrium 6yr raster t0 t0 ;;
      split)        emit_cfg "$EV/inputs" fall "'$EV/inputs/fall_start_lake.tif'" equilibrium 6yr 0 t0 t0 ;;
      below_ground) emit_cfg "$GHOST" ghost_cell_test saturated equilibrium 6yr 0      t0 t0 ;;
      *) echo "unknown case $1" >&2; return 1 ;;
    esac
    } | if [[ -n "$v" ]]; then IFS=_ read -r cut own mode <<<"$v"; variant "$cut" "$own" "$mode"; else cat; fi
}

CASES=(lakes runoff transient arid runoff_hi split below_ground)

# TOLERANCE: golden.py's default, 1e-6 m, for every case (a PROPOSAL; the measurement is above).
case_tol() { case "$1" in *) echo "" ;; esac; }

# --spread: every case on 1, 2, 4 and 6 ranks (SPREAD_RANKS), under the equal and the work cut, with the lake units
# given out by cells and by catchment, at adaptive (the default) and fixed 1-yr steps, at the suite's gates; and on
# 1 and 4 ranks at the model's default gates (1e-8, share 0.001). SPREAD_KEEP=<dir> copies the run logs there. Prints, per case and per step mode, the largest
# |table - the n=1 default table| and the largest difference between any two runs. Runs nothing it compares
# against a reference; it is the measurement a tolerance is chosen from.
if [[ $SPREAD -eq 1 ]]; then
    for name in "${CASES[@]}"; do
        for mode in adaptive fixed; do
            for cut in work equal; do
                for own in cells catchment; do
                    for n in ${SPREAD_RANKS:-1 2 4 6}; do
                        run_case "${name}__${cut}_${own}_${mode}" "$n" || echo "  SPREAD ${name}__${cut}_${own}_${mode} n=$n : RUN FAILED"
                    done
                done
            done
        done
        for n in 1 4; do
            GOLDEN_STOL=1e-08 GOLDEN_SHARE=0.001 run_case "${name}__work_cells_dgates" "$n" \
                || echo "  SPREAD ${name} default gates n=$n : RUN FAILED"
        done
    done
    [[ -n "${SPREAD_KEEP:-}" ]] && { mkdir -p "$SPREAD_KEEP"; cp "$WORK"/*.log "$WORK"/*.txt "$SPREAD_KEEP"/ 2>/dev/null; }
    WORK="$WORK" python3 - "${CASES[@]}" <<'PY'
import glob, os, re, sys, itertools
import numpy as np
sys.path.insert(0, os.path.join("..", "golden")); sys.path.insert(0, "..")
import golden as G
W = os.environ["WORK"]
def field(stem):
    try: return G.read_field(f"{W}/{stem}_")
    except Exception: return None
def d(a, b):
    both = np.isnan(a) & np.isnan(b); x = np.abs(np.where(both, 0.0, a - b))
    return float(np.where(np.isnan(a) ^ np.isnan(b), np.inf, x).max())
print("SPREAD  max |table - n=1 default| and largest pairwise |difference| of the final table, m")
for case in sys.argv[1:]:
    ref = field(f"{case}__work_cells_adaptive_n1")
    rep = open(f"{W}/{case}__work_cells_adaptive_n1.log", errors="replace").read() if ref is not None else ""
    m = re.search(r"lakes in the solve: (\d+) extended FSM calls; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+)", rep)
    print(f"  {case}: n=1 default run: " + (f"{m[1]} calls, {m[2]} events, {m[3]} fills to a sill, {m[4]} merges, {m[5]} splits" if m else "no lake report"))
    for mode in ("adaptive", "fixed"):
        runs = {f"{c}_{o}_n{n}": field(f"{case}__{c}_{o}_{mode}_n{n}") for c in ("work", "equal") for o in ("cells", "catchment")
                for n in map(int, os.environ.get("SPREAD_RANKS", "1 2 4 6").split())}
        bad = [k for k, v in runs.items() if v is None]
        ok = {k: v for k, v in runs.items() if v is not None}
        base = ok.get("work_cells_n1")
        vs = {k: d(v, base) for k, v in ok.items()} if base is not None else {}
        pair = max((d(a, b) for a, b in itertools.combinations(ok.values(), 2)), default=float("nan"))
        worst = max(vs, key=vs.get) if vs else None
        print(f"    {mode:8s}: {len(ok)} of {len(runs)} runs; vs n=1 work cells: max {vs[worst]:.3e} ({worst}); pairwise max {pair:.3e}"
              + (f"; MISSING {bad}" if bad else ""))
        if mode == "adaptive" and vs:
            print("      each: " + ", ".join(f"{k} {v:.1e}" for k, v in vs.items()))
    t1, t4 = field(f"{case}__work_cells_dgates_n1"), field(f"{case}__work_cells_dgates_n4")
    if ref is not None and t1 is not None and t4 is not None:
        print(f"    the model's default gates (1e-8, share 0.001): n4 vs n1 {d(t4, t1):.3e}; against the suite's gates at n=1 {d(ref, t1):.3e}")
PY
    exit 0
fi

# DEFAULTS: the run a user gets. A config stating only what the model requires (its `model:` line, the case, dt, fdepth, the
# outputs) is run beside the lakes case, in a directory of its own, so that the declared-config check of
# tests/lib.sh (which requires every resolved key to be stated) does not read it: leaving keys out is its
# subject. Its full_config.yaml is then compared with the lakes run's, key by key.
# solver.time_step.error_tol is the suite's own since 2026-12-26: it states 0.001, the default of an equilibrium run with
# the stop on until then, which the references stand on; the default is now 0.5 (benchmark/minneopa/results.txt, 94).
# In both tiers: their stop is off (tol 0), so error_tol is the accuracy the run asks for (requested_accuracy), and at
# the new default the second tier's promise would be checked to 0.5 m.
OWN_KEYS="run.equilibrium_stop.tol solver.time_step.error_tol solver.tolerance solver.convergence.water_volume_tol solver.convergence.residual_water_share output.outfile_prefix output.run_log output.directory output.if_exists"
defaults_check() { # after the lakes case has run at n=1 in this invocation
    local U="$WORK/user"; mkdir -p "$U"
    cat > "$U/user.yaml" <<YML
model: fully_coupled
run:
  type: equilibrium
  initial_water_table: supplied
time:
  total: "6yr"
  report_interval: "2"
  save_every_n_reports: 9999
transmissivity:
  fdepth:
    a: 200
    b: 150
    fmin: 2
solver:
  time_step:
    dt: 31536000
io:
  source: '$(readlink -f ../fsm_consistency/inputs)'
  region: 'fsm_test'
  time_start: 't0'
  time_end: 't0'
output:
  outfile_prefix: '$U/user_'
  run_log: '$U/user.txt'
  directory: '$U/user_prov'
  if_exists: overwrite
YML
    ( cd "$U" && OMP_NUM_THREADS=1 "$WTM" "$U/user.yaml" > "$U/user.log" 2>&1 ) \
        || { echo "  FAIL DEFAULTS: the user's config did not run"; tail -5 "$U/user.log"; return 1; }
    python3 - "$U/user_prov/full_config.yaml" "$WORK/lakes_n1_prov/full_config.yaml" "$OWN_KEYS" \
              $(ls "$WORK/lakes__work_cells_default_n1_prov/full_config.yaml" 2>/dev/null) <<'PY'
import sys, yaml
sys.path.insert(0, "..")
from config_identity import flatten, same, _settings_only
u = _settings_only(flatten(yaml.safe_load(open(sys.argv[1]))))
s = _settings_only(flatten(yaml.safe_load(open(sys.argv[2]))))
own = set(sys.argv[3].split())
diff = sorted(k for k in set(u) | set(s) if k not in own and not (k in u and k in s and same(u[k], s[k])))
for k in diff:
    print(f"    {k}: a user gets {u.get(k, '(absent)')!r}, this suite runs {s.get(k, '(absent)')!r}")
print(f"  {'OK  ' if not diff else 'FAIL'} DEFAULTS (config.yaml is what a config that states nothing resolves to): "
      f"{len(diff)} of {len(set(u) | set(s))} keys differ, the suite's own {len(own)} left out")
if len(sys.argv) > 4:   # the second tier's run: everything a user gets but the equilibrium stop and the outputs
    t = _settings_only(flatten(yaml.safe_load(open(sys.argv[4]))))
    own2 = {k for k in own if k.startswith(("run.equilibrium_stop", "output.", "solver.time_step.error_tol"))}
    diff2 = sorted(k for k in set(u) | set(t) if k not in own2 and not (k in u and k in t and same(u[k], t[k])))
    for k in diff2:
        print(f"    {k}: a user gets {u.get(k, '(absent)')!r}, the second tier runs {t.get(k, '(absent)')!r}")
    print(f"  {'OK  ' if not diff2 else 'FAIL'} DEFAULTS (the second tier runs the default solver settings): "
          f"{len(diff2)} of {len(set(u) | set(t))} keys differ, the equilibrium stop, error_tol and the outputs left out")
    diff += diff2
sys.exit(1 if diff else 0)
PY
}

# SPLITS: the split case's lake splits on every rank count checked (the guard of the split case).
splits_check() {
    local n line k bad=0 said=""
    for n in $RANKS; do
        line=$(grep -a -o "merges [0-9]*, splits [0-9]*" "$WORK/split_n${n}.log" 2>/dev/null | tail -1)
        k=${line##*splits }
        said+="n=$n: ${k:-no count} splits; "
        [[ -n "$k" && "$k" -gt 0 ]] || bad=1
    done
    echo "  $([[ $bad -eq 0 ]] && echo 'OK  ' || echo 'FAIL') SPLITS (the split case's lake splits, on every rank count checked): ${said% ; }"
    return $bad
}

# THE SECOND TIER, PROMISE: each case at the model's default solver settings, on 1 and 4 ranks, against its tight
# reference, within the accuracy the run asks for (see the header). TIER2_STOL and TIER2_SHARE are the model's
# defaults (src/parameters.hpp, tests/CONFIG_BASELINE.md); DEFAULTS checks that these runs resolve to what a user gets.
TIER2_STOL=1e-08
TIER2_SHARE=0.001
promise_check() {
    local name n
    for name in "${CASES[@]}"; do
        for n in 1 4; do
            GOLDEN_STOL=$TIER2_STOL GOLDEN_SHARE=$TIER2_SHARE run_case "${name}__work_cells_default" "$n" \
                || echo "  PROMISE ${name} n=$n : RUN FAILED"
        done
    done
    WORK="$WORK" REFDIR="$REFDIR" python3 - "${CASES[@]}" <<'PY'
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.join("..", "golden"))
import golden as G
W, R = os.environ["WORK"], os.environ["REFDIR"]
ACC = re.compile(r"of ([0-9.eE+-]+) m of water \(the accuracy the run asks for\)")
ok, rows = True, []
for case in sys.argv[1:]:
    ref = G.load_ref(f"{R}/{case}.txt")
    for n in (1, 4):
        stem = f"{case}__work_cells_default_n{n}"
        try:
            a = G.read_field(f"{W}/{stem}_")
            acc = float(ACC.findall(open(f"{W}/{stem}.log", errors="replace").read())[-1])
        except Exception as e:
            ok = False; rows.append(f"{case} n={n}: NOT MEASURED ({e})"); continue
        both = np.isnan(a) & np.isnan(ref)
        d = np.where(np.isnan(a) ^ np.isnan(ref), np.inf, np.abs(np.where(both, 0.0, a - ref)))
        m = float(d.max())
        ok = ok and m <= acc
        rows.append(f"{case} n={n}: {m:.3e} m of {acc:g} m ({m / acc:.1e} of it)")
print(f"  {'OK  ' if ok else 'FAIL'} PROMISE (at the default solver settings each case ends within the accuracy it asks "
      f"for of its tight reference): " + "; ".join(rows))
sys.exit(0 if ok else 1)
PY
}

golden_main; rc=$?
if [[ $GEN -eq 0 && $TRUTH -eq 0 && $PIN -eq 0 ]]; then   # the checks; not after --truth or --pin
    if [[ " $RANKS " == *" 1 "* ]] && [[ -f "$WORK/lakes_n1_prov/full_config.yaml" ]]; then
        promise_check || rc=1
        defaults_check || rc=1
    else
        echo "  FAIL DEFAULTS: needs the lakes case on 1 rank in this invocation"; rc=1
    fi
    splits_check || rc=1
fi
[[ $rc -eq 0 ]] && echo "GOLDEN IN SOLVE TESTS PASSED" || echo "GOLDEN IN SOLVE TESTS FAILED"
exit $rc

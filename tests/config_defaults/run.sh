#!/usr/bin/env bash
# ASSUMES: surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# CONFIG DEFAULTS: are config_fully_coupled.yaml and config_sequentially_coupled.yaml, the annotated configurations every user
# copies, still what the model does when a key is left out? And is the sequentially coupled model's table of
# solver-dependent defaults still what the model resolves?
#
# WHY THIS SUITE EXISTS. Each file writes a value beside every key and calls the values the defaults
# (its header). Nothing held a reference file to that: tests/config_schema checks that its KEYS parse, and
# tests/golden_in_solve's DEFAULTS holds that suite's own config to the defaults, not these files. On
# 2026-12-24 config.yaml, the one file there was then, said `solver.tolerance: 1e-6` where the default had been
# 1e-8 since 2026-07-31, and its solver-dependent defaults table had no row for the routing three days after the
# routing became solver-dependent (docs/DEFAULTS_AUDIT_2026-12.md).
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   SHIPPED : each file as shipped, with only what a run must state about its case changed (OWN, below),
#             resolves key by key to what a config stating only those keys resolves to; the one difference
#             allowed is ALLOWED's. (1) the settings each run used; (2) the full_config.yaml each run writes
#             from them, at the decision sites (src/resolve_defaults.cpp records the resolved ones); (3) yes.
#   TABLE   : every cell of config_sequentially_coupled.yaml's "DEFAULTS ARE SOLVER-DEPENDENT" table is what a config stating only
#             the required keys and that column's solver.method resolves to. (1), (2) and (3) as SHIPPED. The
#             routing is a required key: `continuous`, and `impulse` for picard, whose default collector
#             cannot take `continuous`.
#   ERROR_TOL: solver.time_step.error_tol left out resolves to 0.5 m on an equilibrium run and to 0.1 m on a
#             transient one (2026-12-26: on an equilibrium run it had tracked run.equilibrium_stop.tol, 0.001 m).
#             (1) the step controller's tolerance as resolved; (2) its start-up line and full_config.yaml; (3) yes.
#   CONTROL : the two checks can fail. SHIPPED's comparison, given each file with
#             evaporation.extinction_depth changed from the default 8 to 7, reports that key and no other;
#             TABLE's, given the table with newton's step mode changed to adaptive, reports that cell.
#
# OWN: the keys a run must state, or that name its files, set the same in every run here: model, run.type,
# run.initial_water_table, time.total, time.report_interval, io.*, output.outfile_prefix, output.run_log,
# output.directory, output.if_exists, transmissivity.fdepth.*, solver.time_step.dt, and under the sequentially coupled model
# surface_water.routing.
# ALLOWED: solver.time_step.dt_min. Each file writes `mode: adaptive`, and a config that writes it must
# state the floor (src/parameters.cpp); a config that leaves `mode` out resolves to adaptive with no floor.
#
# SHOWN TO BITE: by CONTROL, which is part of the suite; and by master's config.yaml of 2026-12-24
# (feb7fe6d; Agate job 11080649, before there were two files): SHIPPED fails on `solver.tolerance: config.yaml gives '1e-6',
# left out it is '1e-8'`, and TABLE on a table of three rows, with no row for the routing.
#
# Usage:  tests/config_defaults/run.sh [path/to/wtm.x]
#         CONFIG_FULLY_COUPLED=<file> and CONFIG_SEQUENTIALLY_COUPLED=<file> hold other files to the same checks.
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
FIX=$(readlink -f ../fsm_consistency)
[[ -f "$FIX/inputs/fsm_test_t0_topography.tif" ]] || ( cd "$FIX" && python3 make_inputs.py >/dev/null )
make_work cfgdefaults
export OMP_NUM_THREADS=1
echo "=== the reference files' values and defaults table against what the model resolves ==="

# Every run goes in $WORK/runs, not $WORK: their configs leave keys out on purpose, which is the subject, so
# the suite-wide check that a config states everything its run resolved to (tests/lib.sh) must not read them.
CONFIG_FULLY_COUPLED="$(readlink -f "${CONFIG_FULLY_COUPLED:-../../config_fully_coupled.yaml}")"
CONFIG_SEQUENTIALLY_COUPLED="$(readlink -f "${CONFIG_SEQUENTIALLY_COUPLED:-../../config_sequentially_coupled.yaml}")"
echo "fully_coupled:        $CONFIG_FULLY_COUPLED"; echo "sequentially_coupled: $CONFIG_SEQUENTIALLY_COUPLED"
WORK="$WORK" FIX="$FIX" WTM="$WTM" CONFIG_FULLY_COUPLED="$CONFIG_FULLY_COUPLED" CONFIG_SEQUENTIALLY_COUPLED="$CONFIG_SEQUENTIALLY_COUPLED" python3 - <<'PY'
import os, re, subprocess, sys
import yaml
sys.path.insert(0, "..")
from config_identity import flatten, same, _settings_only

W, FIX, WTM = os.environ["WORK"], os.environ["FIX"], os.environ["WTM"]
R = os.path.join(W, "runs"); os.makedirs(R, exist_ok=True)
TEXT = {m: open(os.environ["CONFIG_" + m.upper()]).read() for m in ("fully_coupled", "sequentially_coupled")}
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)

def setk(c, dotted, v):
    ks = dotted.split("."); d = c
    for k in ks[:-1]:
        if not isinstance(d.get(k), dict): d[k] = {}
        d = d[k]
    d[ks[-1]] = v

def own(c, stem, model, routing="continuous"):
    """Set the keys a run must state, or that name its files: the same values in every run."""
    for k, v in [("model", model), ("run.type", "equilibrium"), ("run.initial_water_table", "saturated"), ("time.total", "1yr"),
                 ("time.report_interval", 1), ("io.source", f"{FIX}/inputs"), ("io.region", "fsm_test"),
                 ("io.time_start", "t0"), ("io.time_end", "t0"), ("output.outfile_prefix", f"{R}/{stem}_"),
                 ("output.run_log", f"{R}/{stem}.txt"), ("output.directory", f"{R}/{stem}_prov"),
                 ("output.if_exists", "overwrite"), ("transmissivity.fdepth.a", 200),
                 ("transmissivity.fdepth.b", 150), ("transmissivity.fdepth.fmin", 2),
                 ("solver.time_step.dt", 31536000)]:
        setk(c, k, v)
    if model == "sequentially_coupled": setk(c, "surface_water.routing", routing)
    return c
OWN = ("model", "surface_water.routing", "run.type", "run.initial_water_table", "time.total", "time.report_interval", "io.", "output.outfile_prefix",
       "output.run_log", "output.directory", "output.if_exists", "transmissivity.fdepth.", "solver.time_step.dt")
ALLOWED = {"solver.time_step.dt_min"}
is_own = lambda k: any(k == o or (o.endswith(".") and k.startswith(o)) for o in OWN)

def run(stem, cfg):
    p = os.path.join(R, stem + ".yaml")
    yaml.safe_dump(cfg, open(p, "w"), default_flow_style=False)
    r = subprocess.run([WTM, p], cwd=R, capture_output=True, text=True)
    open(os.path.join(R, stem + ".out"), "w").write(r.stdout)
    open(os.path.join(R, stem + ".err"), "w").write(r.stderr)
    fc = os.path.join(R, stem + "_prov", "full_config.yaml")
    res = _settings_only(flatten(yaml.safe_load(open(fc)))) if os.path.exists(fc) else None
    return r.returncode, res, r.stderr

def compare(a, b):
    """Keys that differ between two resolved configs, OWN and ALLOWED left out."""
    keys = sorted(k for k in set(a) | set(b) if not is_own(k) and k not in ALLOWED)
    return [k for k in keys if not (k in a and k in b and same(a[k], b[k]))], keys

# ---- SHIPPED ---------------------------------------------------------------------------------------------
res_min, control = {}, []
for m, text in TEXT.items():
    f = f"config_{m}.yaml"
    rc_s, res_s, err_s = run(f"shipped_{m}", own(yaml.safe_load(text), f"shipped_{m}", m))
    rc_m, res_m, err_m = run(f"minimal_{m}", own({}, f"minimal_{m}", m))
    res_min[m] = res_m
    if res_s is None or res_m is None:
        check(f"SHIPPED {f}", False, f"a run wrote no full_config.yaml (shipped exit {rc_s}, minimal exit {rc_m}); "
              f"stderr: {(err_s + err_m).strip()[-400:]}")
        continue
    diff, keys = compare(res_s, res_m)
    check(f"SHIPPED ({f} as shipped resolves to what a config that states nothing resolves to)", not diff,
          f"{len(diff)} of {len(keys)} keys differ" + "".join(f"\n        {k}: {f} gives {res_s.get(k, '(absent)')!r}, "
                                                         f"left out it is {res_m.get(k, '(absent)')!r}" for k in diff))
    allowed_seen = [k for k in ALLOWED if res_s.get(k) != res_m.get(k)]
    print(f"        allowed to differ, and does: {allowed_seen}")
    # CONTROL for this file: one value made wrong, and the comparison must report that key and no other.
    wrong = yaml.safe_load(text); setk(wrong, "evaporation.extinction_depth", 7)
    res_w = run(f"wrong_{m}", own(wrong, f"wrong_{m}", m))[1]
    control.append((m, compare(res_w, res_m)[0] if res_w else None, diff))

# ---- TABLE -----------------------------------------------------------------------------------------------
def parse_table(text):
    lines = text.splitlines()
    i = next(n for n, l in enumerate(lines) if re.match(r"^#\s+key\s{2,}anderson\s{2,}picard\s{2,}newton\s*$", l))
    rows = []
    for l in lines[i + 2:]:
        body = l.lstrip("#").strip()
        if not body: break
        f = re.split(r"\s{2,}", body)
        if len(f) != 4: raise ValueError(f"table row does not have four columns: {l!r}")
        rows.append(f)
    return rows

def table_cells(rows):
    """[(key, method, cell)] for every cell."""
    return [(r[0], m, r[j]) for r in rows for j, m in ((1, "anderson"), (2, "picard"), (3, "newton"))]

runs = {"anderson": res_min.get("sequentially_coupled")}
for m, routing in (("picard", "impulse"), ("newton", "continuous")):
    c = own({}, m, "sequentially_coupled", routing); setk(c, "solver.method", m)
    runs[m] = run(m, c)[1]

def judge(cells):
    bad = []
    for key, m, cell in cells:
        word, res = cell.split()[0].rstrip(":,"), runs[m]
        if res is None:
            bad.append(f"{key} under {m}: the table says {word}; the run wrote no full_config.yaml")
        elif key not in res:
            bad.append(f"{key}: full_config.yaml has no such key")
        elif not same(res[key], word):
            bad.append(f"{key} under {m}: the table says {word}, the model resolves {res[key]!r}")
    return bad

rows = parse_table(TEXT["sequentially_coupled"])
cells = table_cells(rows)
bad = judge(cells)
# At least the three rows the table has: a row dropped is a default no longer documented.
check("TABLE (each cell of the solver-dependent defaults table is what that solver resolves to)", not bad and len(rows) >= 3,
      f"{len(rows)} rows (at least 3: integrator, step mode, collector), {len(cells)} cells, {len(bad)} wrong"
      + "".join(f"\n        {b}" for b in bad))

# ---- ERROR_TOL -------------------------------------------------------------------------------------------
# solver.time_step.error_tol left out resolves by run type: 0.5 m on an equilibrium run (the free-surface ring
# bound, whatever run.equilibrium_stop.tol is; until 2026-12-26 it tracked that tol, 0.001 m by default) and
# 0.1 m on a transient one (src/CreateSNES.cpp, InitialiseSNES). (1) user_context.dt_tol as resolved; (2) the
# controller's start-up line ("adaptive dt (tol=...") and full_config.yaml's error_tol, both written from
# that one value; (3) yes. The equilibrium run is minimal_fully_coupled above (equilibrium, stop on at its
# default tol, mode adaptive by default).
def resolved_tol(stem):
    out = open(os.path.join(R, stem + ".out")).read()
    m = re.search(r"adaptive dt \(tol=([0-9.eE+-]+) m water", out)
    fc = os.path.join(R, stem + "_prov", "full_config.yaml")
    fv = flatten(yaml.safe_load(open(fc))).get("solver.time_step.error_tol") if os.path.exists(fc) else None
    return (float(m.group(1)) if m else None), (float(fv) if fv is not None else None)
c = own({}, "transient_fully_coupled", "fully_coupled"); setk(c, "run.type", "transient")
run("transient_fully_coupled", c)
for stem, want in (("minimal_fully_coupled", 0.5), ("transient_fully_coupled", 0.1)):
    line, fc = resolved_tol(stem)
    check(f"ERROR_TOL ({stem.split('_')[0]} run, solver.time_step.error_tol left out, resolves to {want} m)",
          line == want and fc == want, f"start-up line says {line}, full_config.yaml says {fc}")

# ---- CONTROL ---------------------------------------------------------------------------------------------
t_wrong = [(k, m, ("adaptive" if (k, m) == ("solver.time_step.mode", "newton") else c)) for k, m, c in cells]
b_w = judge(t_wrong)
check("CONTROL (each check reports a value made wrong on purpose, and nothing else)",
      len(control) == 2 and all(d is not None and set(d) - set(was) == {"evaporation.extinction_depth"} for _, d, was in control)
      and len(b_w) == len(bad) + 1 and any("solver.time_step.mode under newton" in b for b in b_w),
      f"SHIPPED given extinction_depth 7 reports {[(m, d) for m, d, _ in control]}; TABLE given newton's mode as adaptive reports "
      f"{[b for b in b_w if b not in bad]}")
print("CONFIG DEFAULTS TESTS PASSED" if ok else "CONFIG DEFAULTS TESTS FAILED")
sys.exit(0 if ok else 1)
PY

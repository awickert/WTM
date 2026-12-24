#!/usr/bin/env bash
# ASSUMES: surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# CONFIG DEFAULTS: is config.yaml, the annotated configuration every user copies, still what the model
# does when a key is left out? And is its table of solver-dependent defaults still what the model resolves?
#
# WHY THIS SUITE EXISTS. config.yaml writes a value beside every key and calls the values the defaults
# (its header). Nothing held it to that: tests/config_schema checks that its KEYS parse, and
# tests/golden_in_solve's DEFAULTS holds that suite's own config to the defaults, not this file. On
# 2026-12-24 config.yaml said `solver.tolerance: 1e-6` where the default had been 1e-8 since 2026-07-31,
# and its solver-dependent defaults table had no row for the routing three days after the routing became
# solver-dependent (docs/DEFAULTS_AUDIT_2026-12.md).
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   SHIPPED : config.yaml as shipped, with only what a run must state about its case changed (OWN, below),
#             resolves key by key to what a config stating only those keys resolves to; the one difference
#             allowed is ALLOWED's. (1) the settings each run used; (2) the full_config.yaml each run writes
#             from them, at the decision sites (src/resolve_defaults.cpp records the resolved ones); (3) yes.
#   TABLE   : every cell of config.yaml's "DEFAULTS ARE SOLVER-DEPENDENT" table is what a config stating only
#             the required keys and that column's solver.method resolves to; a cell that reads REFUSED is a
#             run that stops and names the row's key. (1) and (2) as SHIPPED, and the exit status and stderr
#             for a refusal; (3) yes.
#   CONTROL : the two checks can fail. SHIPPED's comparison, given config.yaml with
#             evaporation.extinction_depth changed from the default 8 to 7, reports that key and no other;
#             TABLE's, given the table with newton's step mode changed to adaptive, reports that cell.
#
# OWN: the keys a run must state, or that name its files, set the same in every run here: run.type,
# run.initial_water_table, time.total, time.report_interval, io.*, output.outfile_prefix, output.run_log,
# output.directory, output.if_exists, transmissivity.fdepth.*, solver.time_step.dt.
# ALLOWED: solver.time_step.dt_min. config.yaml writes `mode: adaptive`, and a config that writes it must
# state the floor (src/parameters.cpp); a config that leaves `mode` out resolves to adaptive with no floor.
#
# SHOWN TO BITE: by CONTROL, which is part of the suite; and by master's config.yaml of 2026-12-24
# (feb7fe6d; Agate job 11080649, CONFIG_YAML=): SHIPPED fails on `solver.tolerance: config.yaml gives '1e-6',
# left out it is '1e-8'`, and TABLE on a table of three rows, with no row for the routing.
#
# Usage:  tests/config_defaults/run.sh [path/to/wtm.x]
#         CONFIG_YAML=<file> holds another file to the same checks (default: the repository's config.yaml).
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
FIX=$(readlink -f ../fsm_consistency)
[[ -f "$FIX/inputs/fsm_test_t0_topography.tif" ]] || ( cd "$FIX" && python3 make_inputs.py >/dev/null )
make_work cfgdefaults
export OMP_NUM_THREADS=1
echo "=== config.yaml's values and defaults table against what the model resolves ==="

# Every run goes in $WORK/runs, not $WORK: their configs leave keys out on purpose, which is the subject, so
# the suite-wide check that a config states everything its run resolved to (tests/lib.sh) must not read them.
CONFIG_YAML="$(readlink -f "${CONFIG_YAML:-../../config.yaml}")"
echo "config: $CONFIG_YAML"
WORK="$WORK" FIX="$FIX" WTM="$WTM" CONFIG_YAML="$CONFIG_YAML" python3 - <<'PY'
import os, re, subprocess, sys, copy
import yaml
sys.path.insert(0, "..")
from config_identity import flatten, same, _settings_only

W, FIX, WTM = os.environ["WORK"], os.environ["FIX"], os.environ["WTM"]
R = os.path.join(W, "runs"); os.makedirs(R, exist_ok=True)
SHIPPED_TEXT = open(os.environ["CONFIG_YAML"]).read()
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

def own(c, stem):
    """Set the keys a run must state, or that name its files: the same values in every run."""
    for k, v in [("run.type", "equilibrium"), ("run.initial_water_table", "saturated"), ("time.total", "1yr"),
                 ("time.report_interval", 1), ("io.source", f"{FIX}/inputs"), ("io.region", "fsm_test"),
                 ("io.time_start", "t0"), ("io.time_end", "t0"), ("output.outfile_prefix", f"{R}/{stem}_"),
                 ("output.run_log", f"{R}/{stem}.txt"), ("output.directory", f"{R}/{stem}_prov"),
                 ("output.if_exists", "overwrite"), ("transmissivity.fdepth.a", 200),
                 ("transmissivity.fdepth.b", 150), ("transmissivity.fdepth.fmin", 2),
                 ("solver.time_step.dt", 31536000)]:
        setk(c, k, v)
    return c
OWN = ("run.type", "run.initial_water_table", "time.total", "time.report_interval", "io.", "output.outfile_prefix",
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
shipped = own(yaml.safe_load(SHIPPED_TEXT), "shipped")
minimal = own({}, "minimal")
rc_s, res_s, err_s = run("shipped", shipped)
rc_m, res_m, err_m = run("minimal", minimal)
if res_s is None or res_m is None:
    check("SHIPPED", False, f"a run wrote no full_config.yaml (shipped exit {rc_s}, minimal exit {rc_m}); "
          f"stderr: {(err_s + err_m).strip()[-400:]}")
else:
    diff, keys = compare(res_s, res_m)
    check("SHIPPED (config.yaml as shipped resolves to what a config that states nothing resolves to)", not diff,
          f"{len(diff)} of {len(keys)} keys differ" + "".join(f"\n        {k}: config.yaml gives {res_s.get(k, '(absent)')!r}, "
                                                         f"left out it is {res_m.get(k, '(absent)')!r}" for k in diff))
    allowed_seen = [k for k in ALLOWED if res_s.get(k) != res_m.get(k)]
    print(f"        allowed to differ, and does: {allowed_seen}")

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

runs = {"anderson": (rc_m, res_m, err_m)}
for m in ("picard", "newton"):
    c = own({}, m); setk(c, "solver.method", m)
    runs[m] = run(m, c)
# ...and each again with a routing it can take stated, so that a column whose routing cell is REFUSED still has
# its other cells checked: picard's collector (explicit) takes impulse, newton's (active_set) continuous.
for m, routing in (("picard", "impulse"), ("newton", "continuous")):
    c = own({}, m + "_stated"); setk(c, "solver.method", m); setk(c, "surface_water.routing", routing)
    runs[m + "_stated"] = run(m + "_stated", c)

def judge(cells):
    bad = []
    for key, m, cell in cells:
        word = cell.split()[0].rstrip(":,")
        rc, res, err = runs[m]
        if word == "REFUSED":
            if rc == 0 or key not in " ".join(err.split()):
                bad.append(f"{key} under {m}: the table says REFUSED; the run exited {rc}"
                           + ("" if key in err else f" and its stderr does not name {key}"))
            continue
        if key == "surface_water.routing":    # what the routing resolves to: only the run that left it out says
            pass
        elif res is None:                     # refused, so read the same method with the routing stated
            rc, res, err = runs[m + "_stated"]
        if res is None:
            bad.append(f"{key} under {m}: the table says {word}; the run was refused (exit {rc})"); continue
        if word == "none":                    # the key is not in force under this column: no value is recorded
            if key in res:
                bad.append(f"{key} under {m}: the table says none; the model records {res[key]!r}")
            continue
        if key not in res:
            bad.append(f"{key}: full_config.yaml has no such key"); continue
        if not same(res[key], word):
            bad.append(f"{key} under {m}: the table says {word}, the model resolves {res[key]!r}")
    return bad

rows = parse_table(SHIPPED_TEXT)
cells = table_cells(rows)
bad = judge(cells)
# At least the four rows the table has had since 2026-12-21: a row dropped is a default no longer documented.
check("TABLE (each cell of the solver-dependent defaults table is what that solver resolves to)", not bad and len(rows) >= 4,
      f"{len(rows)} rows (at least 4: integrator, step mode, collector, routing), {len(cells)} cells, {len(bad)} wrong"
      + "".join(f"\n        {b}" for b in bad))

# ---- CONTROL ---------------------------------------------------------------------------------------------
wrong = copy.deepcopy(shipped); setk(wrong, "evaporation.extinction_depth", 7); own(wrong, "shipped_wrong")
rc_w, res_w, err_w = run("shipped_wrong", wrong)
d_w = compare(res_w, res_m)[0] if res_w and res_m else None
t_wrong = [(k, m, ("adaptive" if (k, m) == ("solver.time_step.mode", "newton") else c)) for k, m, c in cells]
b_w = judge(t_wrong)
check("CONTROL (each check reports a value made wrong on purpose, and nothing else)",
      d_w == ["evaporation.extinction_depth"] and len(b_w) == len(bad) + 1 and any("solver.time_step.mode under newton" in b for b in b_w),
      f"SHIPPED given extinction_depth 7 reports {d_w}; TABLE given newton's mode as adaptive reports "
      f"{[b for b in b_w if b not in bad]}")
print("CONFIG DEFAULTS TESTS PASSED" if ok else "CONFIG DEFAULTS TESTS FAILED")
sys.exit(0 if ok else 1)
PY

#!/usr/bin/env bash
# ASSUMES: fixed-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# EACH MODEL'S OWN SETTINGS: is a setting of one model refused, by name, in a file of the other?
#
# WHY THIS SUITE EXISTS. A config says `model: fully_coupled` (lakes and groundwater in one solve) or
# `model: sequentially_coupled` (FillSpillMerge between groundwater solves), and each takes only its own settings (Andy,
# 2026-12-24). A setting of the other model that was read and ignored would leave a run doing something other than
# what its file says, so it stops the run instead. The model refuses by one table, model_keys() in
# src/parameters.cpp; the list this suite holds it to is written out below, as agreed, and not read from it.
# The third model, `model: bvp` (2026-12-29), owns the bvp section whole, and that is in the table and held here
# too. What the BVP itself takes and refuses (its own table, bvp_schema) is held by tests/config_schema.
#
# The fixture: tests/lake_in_solve_evaporation's rise region and its config (two bowls filling from a
# saturated start), run for 2 yr at 1-yr steps, and the same file turned over to the sequentially coupled model.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether
# they are one object:
#   REFUSED   : the base file with one setting of the other model added stops the run and names the setting and the
#               model it belongs to, for every such setting, both ways. (1) the throw; (2) the exit status and the
#               message; (3) yes.
#   SAME LIST : the list below is the model's: the same settings, the same owners. (1) model_keys(); (2) its text, as
#               tests/to_model.py reads it; (3) yes. Without it a setting given to one model later would go untested.
#   ELSEWHERE : what the fully coupled model refuses that is not a whole setting: solver.time_step.mode: ramp (the
#               Newton solver's), every surface_water.routing but off, which is groundwater only (in_solve is the old
#               name of the model), and the retired dev.lake_path, dev.evaporation_path and dev.fill_spill_merge
#               (removed 2026-12-26; refused at either value). As REFUSED. And in a file of EITHER model, each of the
#               sequentially coupled model's evaporation keys regrouped on 2026-12-27 (et_iterated, depth_ramp, taper,
#               tapers.*, et_sigmoid.*), refused by name, with the translation.
#   BVP       : run.type: bvp, the way a BVP was asked for until 2026-12-29, in a file of either time-stepping model
#               stops the run and says to write `model: bvp`. (1) the throw; (2) the exit status and the message;
#               (3) yes. The control is CONTROLS: neither base file prints it.
#   OLD NAMES : a file that states the old name of either model (integrated, separate; renamed 2026-12-27) stops the
#               run, and the message names the new value. (1) the throw; (2) the exit status and the message; (3) yes.
#   STARTUP   : the base run records `model: fully_coupled`, says that the lake network's leaf of every land cell is the
#               depression hierarchy's label (0 cells differ) and what damping the scaled residual took.
#   CONTROLS  : neither base file is refused and neither prints any of the messages above, so a check that passed on
#               a message found anywhere, or on any failing run, would fail here.
#
# Usage:  tests/lake_in_solve_settings/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
FIX=$(readlink -f ../lake_in_solve_evaporation)
[[ -f "$FIX/inputs/fall_start_two_lakes.tif" ]] || ( cd "$FIX" && python3 make_inputs.py >/dev/null )
make_work lakesettings
PY="${PY:-python3}"; export OMP_NUM_THREADS=1

# THE CONFIG IS tests/lake_in_solve_evaporation's (#83), rendered for its rise region.
render() { # $1 stem
  sed -e "s|@INPUTS@|$FIX/inputs|g" -e "s|@REGION@|rise|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|31536000|" -e "s|@REPORT@|1|" -e "s|@TOTAL@|2yr|" -e "s|@START@|saturated|" "$FIX/config.yaml"
}
echo "=== each model's own settings: refused by name in a file of the other? ==="
render fully_coupled > "$WORK/fully_coupled.yaml"
render sequentially_coupled | "$PY" ../to_model.py sequentially_coupled "surface_water.routing=continuous" "${SEQUENTIALLY_COUPLED_FOR_LAKES[@]}" > "$WORK/sequentially_coupled.yaml" || exit 2
mkdir "$WORK/refused"                  # files that must not run: apart from those lib.sh checks (DECLARED)

WTM="$WTM" WORK="$WORK" "$PY" - <<'PY'
import os, re, subprocess, sys
sys.path.insert(0, "..")
import to_model
W, WTM = os.environ["WORK"], os.environ["WTM"]
# THE LIST, as agreed 2026-12-24, with a value each setting takes.
SEQUENTIALLY_COUPLED = {
    "surface_water.remove_after_step": "false",
    "surface_water.infiltration_during_flow": "false", "surface_water.collection.method": "active_set",
    "surface_water.coupling.tolerance": "0.01", "evaporation.method": "iterated",
    "evaporation.extinction.shape": "line", "evaporation.extinction.acts_on": "all",
    "evaporation.surface_transition.wtd_center": "0.05", "evaporation.surface_transition.logistic_width": "0.1",
    "solver.method": "anderson", "solver.time_integration": "tr-bdf2", "solver.newton.dt0": "3600",
    "solver.time_step.grow_if_niter_leq": "8",
    "dev.storage_form": "volume",
}
FULLY_COUPLED = {"surface_water.coupling.tolerance_share": "0.1", "dev.scaled_residual": "true", "dev.lake_owners": "cells",
                 "dev.lake_clocks_from": "58"}
# model: bvp (2026-12-29; run.type: bvp of the fully coupled model from 2026-12-26 until then): its section belongs
# to it whole, and each key of it is refused in a file of either time-stepping model.
BVP = {"bvp.lakes": "full", "bvp.solver": "newton", "bvp.tolerance_share": "0.001", "bvp.max_iterations": "10000"}
# Whole sections that one model owns, in the model's table but not stated alone (a section takes no value):
BVP_SECTIONS = {"bvp"}

ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def run(path):
    r = subprocess.run([WTM, path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    open(path + ".out", "w").write(r.stdout)
    return r.returncode, " ".join(r.stdout.split())
def added(base, key, value):          # the base file with this one setting stated
    lines = open(f"{W}/{base}.yaml").read().split("\n")
    to_model.state(lines, key, value)
    p = f"{W}/refused/{base}_{key}_{value}.yaml"
    open(p, "w").write("\n".join(lines))
    return run(p)
belongs = lambda key, owner, here: f"'{key}' belongs to model: {owner}, and this file says model: {here}"

base = {m: run(f"{W}/{m}.yaml") for m in ("fully_coupled", "sequentially_coupled")}

for here, owner, keys in (("fully_coupled", "sequentially_coupled", SEQUENTIALLY_COUPLED),
                          ("sequentially_coupled", "fully_coupled", FULLY_COUPLED),
                          ("fully_coupled", "bvp", BVP), ("sequentially_coupled", "bvp", BVP)):
    got = {k: added(here, k, v) for k, v in keys.items()}
    # A key inside a section the owner holds whole (BVP_SECTIONS) is refused by its SECTION's name: the
    # schema walk names the section and does not descend into it (src/parameters.cpp, collect_unknown_keys).
    # Measured 2026-12-26 (Agate jobs 11270701, 11270294): bvp.lakes in a model: sequentially_coupled file printed "'bvp' belongs
    # to model: fully_coupled", and this check failed for all four bvp keys (steady.* before the rename) until it took
    # the section's name for them. (The section is model: bvp's since 2026-12-29.)
    named = lambda k: belongs(k.split(".")[0] if k.split(".")[0] in BVP_SECTIONS and owner == "bvp" else k, owner, here)
    bad = [k for k, (rc, out) in got.items() if rc == 0 or named(k) not in out]
    check(f"REFUSED (model: {here}, each setting of the {owner} model)", not bad,
          f"{len(got) - len(bad)} of {len(got)} refused by name" + (f"; NOT: {', '.join(bad)}" if bad else ""))

agreed = {**{k: "sequentially_coupled" for k in SEQUENTIALLY_COUPLED}, **{k: "fully_coupled" for k in FULLY_COUPLED},
          **{k: "bvp" for k in BVP_SECTIONS}}
theirs = to_model.ownership()
differ = sorted(k for k in agreed.keys() | theirs.keys() if agreed.get(k) != theirs.get(k))
check("SAME LIST (the model's table is the list above)", not differ, f"{len(theirs)} settings in the model's table; not the same: {differ or 'none'}")

MORE = {
    ("solver.time_step.mode", "ramp"): "solver.time_step.mode: ramp belongs to model: sequentially_coupled",
    **{("surface_water.routing", v): f"surface_water.routing under model: fully_coupled may only be off (groundwater only: no lakes), got '{v}'"
       for v in ("in_solve", "continuous", "impulse")},
    ("dev.lake_path", "true"): "dev.evaporation_path and dev.lake_path were replaced by the `model:` line",
    ("dev.evaporation_path", "true"): "dev.evaporation_path and dev.lake_path were replaced by the `model:` line",
    **{("dev.fill_spill_merge", v): "dev.fill_spill_merge was REMOVED (2026-12-26)" for v in ("false", "true")},
}
# THE OLD EVAPORATION KEYS (regrouped 2026-12-27): refused by name in a file of either model, with the translation.
OLD_EVAPORATION = {"evaporation.et_iterated": "true", "evaporation.depth_ramp": "line", "evaporation.taper": "all",
                   "evaporation.tapers.surface_transition": "false", "evaporation.tapers.depth_extinction": "true",
                   "evaporation.et_sigmoid.wtd_center": "0.05", "evaporation.et_sigmoid.logistic_width": "0.1"}
regrouped = "the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27)"
MORE.update({kv: regrouped for kv in OLD_EVAPORATION.items()})
got = {kv: added("fully_coupled", *kv) for kv in MORE}
got[("sequentially_coupled: surface_water.routing", "in_solve")] = added("sequentially_coupled", "surface_water.routing", "in_solve")
MORE[("sequentially_coupled: surface_water.routing", "in_solve")] = "surface_water.routing: in_solve became `model: fully_coupled`"
for k, v in OLD_EVAPORATION.items():
    got[("sequentially_coupled: " + k, v)] = added("sequentially_coupled", k, v)
    MORE[("sequentially_coupled: " + k, v)] = regrouped
bad = [kv for kv, (rc, out) in got.items() if rc == 0 or MORE[kv] not in out]
check("ELSEWHERE (the ramp, the ways of routing, the model's old name, the three retired keys, the old evaporation keys)", not bad,
      f"{len(got) - len(bad)} of {len(got)} refused by name" + (f"; NOT: {bad}" if bad else ""))

# run.type: bvp BECAME model: bvp (2026-12-29). In a file of either time-stepping model it is refused by name, and the
# message says what to write. (On the code before the change the fully coupled file was read as a BVP and stopped on
# its time section with another message, and the sequentially coupled one was told the run type was the fully coupled
# model's: this check fails there.)
became = "run.type: bvp became `model: bvp` (2026-12-29)"
got = {m: added(m, "run.type", "bvp") for m in ("fully_coupled", "sequentially_coupled")}
bad = [m for m, (rc, out) in got.items() if rc == 0 or became not in out or "Write `model: bvp` as the first line" not in out]
check("BVP (run.type: bvp refused by name in a file of either time-stepping model, with what to write)", not bad,
      f"{len(got) - len(bad)} of {len(got)} refused by name" + (f"; NOT: {bad}" if bad else ""))

# THE OLD NAMES OF THE TWO MODELS (renamed 2026-12-27): each base file with its model line set to the old name stops
# the run, naming the old value and the new one.
OLD_NAMES = {"integrated": "fully_coupled", "separate": "sequentially_coupled"}
said_renamed = {old: f"model: {old} -> model: {new}" for old, new in OLD_NAMES.items()}
got = {}
for old, new in OLD_NAMES.items():
    p = f"{W}/refused/old_name_{old}.yaml"
    open(p, "w").write(re.sub(r"(?m)^model: \S+", f"model: {old}", open(f"{W}/{new}.yaml").read()))
    got[old] = run(p)
bad = [old for old, (rc, out) in got.items()
       if rc == 0 or f"model: {old} was RENAMED (2026-12-27)" not in out or said_renamed[old] not in out]
check("OLD NAMES (model: integrated and model: separate refused by name, with the new value)", not bad,
      f"{len(got) - len(bad)} of {len(got)} refused by name" + (f"; NOT: {bad}" if bad else ""))

b = open(f"{W}/fully_coupled.yaml.out").read()
m = re.search(r"land cells whose leaf differs from the hierarchy's label array: (\d+)", b)
damp = re.search(r"dev.scaled_residual: damping 1 / \(1 \+ rho\) from (\S+) to (\S+) over the solves", b)
rec = re.search(r"^model: (\S+)", open(f"{W}/fully_coupled_prov/full_config.yaml").read(), re.M)
check("STARTUP (the network's leaves are the hierarchy's labels; the run says what damping the scaled residual took)",
      m is not None and int(m[1]) == 0 and damp is not None and rec is not None and rec[1] == "fully_coupled",
      f"cells whose leaf differs: {m[1] if m else 'NOT PRINTED'}; damping line: {damp[0] if damp else 'NOT PRINTED'}; "
      f"model recorded: {rec[1] if rec else None}")

said = {k: [t for t in ["belongs to model:", "was RENAMED", became, *MORE.values()] if t in out] for k, (rc, out) in base.items()}
check("CONTROLS (neither base file is refused, nor prints any of these messages)",
      all(rc == 0 for rc, _ in base.values()) and not any(said.values()),
      ", ".join(f"{k}: exit {rc}, printed {said[k] or 'none'}" for k, (rc, _) in base.items()))
print("PASS: a setting of one model is refused by name in a file of the other" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE SETTINGS TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE SETTINGS TESTS FAILED"; exit 1

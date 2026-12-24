#!/usr/bin/env bash
# ASSUMES: fixed-dt, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE SETTINGS AROUND THE LAKES IN THE SOLVE: does routing: in_solve refuse what it cannot run, by name;
# is a config that leaves routing out beside a setting in_solve cannot take refused, naming the setting
# and the two ways out (until 2026-12-24 it fell back to the FillSpillMerge coupling with a NOTE); and do
# the keys it overrides change nothing, and say so?
#
# WHY THIS SUITE EXISTS. The rules are in src/resolve_defaults.cpp and src/parameters.cpp, and until
# this suite only one of them was run: an absent routing with et_iterated: true stated (tests/lake_in_solve,
# DEFAULT). tests/config_schema names none of in_solve's refusals.
#
# The fixture: tests/lake_in_solve_evaporation's rise region and its config (two bowls filling from a
# saturated start), run for 2 yr at 1-yr steps. Each arm changes that config in one place.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether
# they are one object:
#   REFUSED   : routing: in_solve STATED with what it cannot run stops the run and names the setting:
#               solver.method picard or newton, time_integration backward-euler or bdf2, a collector
#               other than active_set, the surface_transition taper, remove_after_step: true,
#               infiltration_during_flow: true; dev.scaled_residual: true under another routing; the
#               retired dev.lake_path and dev.evaporation_path. (1) the throw; (2) the exit status and
#               the message; (3) yes.
#   ABSENT    : routing ABSENT with each setting in_solve cannot take (time_integration backward-euler,
#               collector implicit, the surface_transition taper, infiltration_during_flow,
#               remove_after_step, et_iterated: true) stops the run and names that setting and the
#               routing to state. (1) the throw where the absent routing is resolved; (2) the exit
#               status and the message; (3) yes.
#   INERT     : under in_solve, evaporation.depth_ramp: curve (WARNING, the run uses line),
#               evaporation.et_iterated left to its default (NOTE), and evaporation.tapers.depth_extinction:
#               false give the same water table as the base arm at every report, exactly. (1) the solve;
#               (2) the snapshots; (3) yes. depth_extinction prints nothing: whether it should is open
#               (tests/README.md, the gaps of the new model).
#   STARTUP   : the base run says that the lake network's leaf of every land cell is the depression
#               hierarchy's label (0 cells differ) and what damping the scaled residual took.
#   CONTROLS  : the base arm is refused by nothing, falls back to nothing, and is warned about nothing
#               above; and the same identity as INERT between the base arm and the base arm at
#               half-year steps is NOT exactly 0 (the identity can see a difference at that level).
#
# SHOWN TO BITE: by the CONTROLS, which are part of the suite. The base arm, run the same way, exits 0 and prints
# none of the refusals, NOTEs and WARNINGs the other checks look for, so a check that passed on a message found
# anywhere, or on any failing run, would fail there; and the INERT identity, exactly 0, reads 6.4e-14 m between
# 1-yr and half-year steps of the base arm (Agate job 11056626), so it can see a difference at that level.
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

# THE CONFIG IS tests/lake_in_solve_evaporation's (#83), rendered for its rise region and changed per arm.
render() { # $1 stem, $2 dt in seconds, $3 report interval in steps
  sed -e "s|@INPUTS@|$FIX/inputs|g" -e "s|@REGION@|rise|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" -e "s|@TOTAL@|2yr|" -e "s|@START@|saturated|" "$FIX/config.yaml" > "$WORK/$1.yaml"
}
arm() { # $1 stem, $2... sed programs applied to the rendered config; the run's exit status goes to $1.rc
  local stem=$1; shift
  render "$stem" 31536000 1
  local p; for p in "$@"; do sed -i -e "$p" "$WORK/$stem.yaml"; done
  "$WTM" "$WORK/$stem.yaml" > "$WORK/$stem.err" 2>&1; echo $? > "$WORK/$stem.rc"
}
ROUTING='s|^  routing: in_solve.*|  routing: in_solve   # stated|'
NOROUTING='/^  routing: in_solve/d'
echo "=== the settings around the lakes in the solve: refused, fallen back from, or inert, and said? ==="
arm base
# REFUSED: in_solve stated
arm r_picard   "$ROUTING" 's|^  method: anderson$|  method: picard|'
arm r_newton   "$ROUTING" 's|^  method: anderson$|  method: newton|'
arm r_be       "$ROUTING" 's|^  time_integration: tr-bdf2.*|  time_integration: backward-euler|'
arm r_bdf2     "$ROUTING" 's|^  time_integration: tr-bdf2.*|  time_integration: bdf2|'
arm r_implicit "$ROUTING" 's|^    method: active_set|    method: implicit|'
arm r_taper    "$ROUTING" 's|^    surface_transition: false.*|    surface_transition: true|' 's|^  depth_ramp: line.*|  depth_ramp: curve|'
arm r_remove   "$ROUTING" 's|^  remove_after_step: false.*|  remove_after_step: true|'
arm r_infil    "$ROUTING" 's|^  infiltration_during_flow: false|  infiltration_during_flow: true|'
arm r_scaled   's|^  routing: in_solve.*|  routing: continuous|'
arm r_devlake  '/^dev:$/a\  lake_path: true'
arm r_deveva   '/^dev:$/a\  evaporation_path: true'
# ABSENT: routing absent (dev.scaled_residual removed: it is refused under another routing, above)
SCALED='/scaled_residual: true/d'
arm n_be       "$NOROUTING" "$SCALED" 's|^  time_integration: tr-bdf2.*|  time_integration: backward-euler|'
arm n_implicit "$NOROUTING" "$SCALED" 's|^    method: active_set|    method: implicit|'
arm n_taper    "$NOROUTING" "$SCALED" 's|^    surface_transition: false.*|    surface_transition: true|' 's|^  depth_ramp: line.*|  depth_ramp: curve|'
arm n_infil    "$NOROUTING" "$SCALED" 's|^  infiltration_during_flow: false|  infiltration_during_flow: true|'
arm n_remove   "$NOROUTING" "$SCALED" 's|^  remove_after_step: false.*|  remove_after_step: true|'
arm n_etiter   "$NOROUTING" "$SCALED" 's|^  et_iterated: false.*|  et_iterated: true|'
# INERT
arm i_curve    's|^  depth_ramp: line.*|  depth_ramp: curve|'
arm i_etdef    '/^  et_iterated: false/d'
arm i_ext      's|^    depth_extinction: true.*|    depth_extinction: false|'
# CONTROL for the identity: the base arm at half-year steps
render c_half 15768000 2
"$WTM" "$WORK/c_half.yaml" > "$WORK/c_half.err" 2>&1; echo $? > "$WORK/c_half.rc"
# Every arm but base, i_ext and c_half ASKS for what the model declines or resolves another way, so its config
# does not state what the run resolved to; like tests/lake_in_solve's `eti` they are set aside from the
# suite-wide check of that (lib.sh, DECLARED).
for f in "$WORK"/*.yaml; do
  case "$(basename "$f" .yaml)" in base|i_ext|c_half) ;; *) mv "$f" "$f.asked" ;; esac
done

WORK="$WORK" FIX="$FIX" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
import wtm_volume as VOL
W, FIX = os.environ["WORK"], os.environ["FIX"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
rc = lambda a: int(open(f"{W}/{a}.rc").read())
err = lambda a: open(f"{W}/{a}.err", errors="replace").read()
def resolved(a):
    p = f"{W}/{a}_prov/full_config.yaml"
    if not os.path.exists(p): return None
    m = re.search(r"^  routing: (\S+)", open(p).read(), re.M)
    return m.group(1) if m else None
snaps = lambda a: [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))]
poro = tif(f"{FIX}/inputs/rise_porosity.tif")
apart = lambda x, y: float(np.abs(VOL.volume_diff(x, y, poro, taper=True)).max())   # stored water, m: the model's own norm

# ---- REFUSED ----
IN_SOLVE_SOLVER = "surface_water.routing: in_solve needs solver.method: anderson with solver.time_integration: tr-bdf2"
refuse = {
    "r_picard":   IN_SOLVE_SOLVER + " (this run resolves to picard",
    "r_newton":   IN_SOLVE_SOLVER + " (this run resolves to newton",
    "r_be":       IN_SOLVE_SOLVER + " (this run resolves to anderson with backward-euler",
    "r_bdf2":     IN_SOLVE_SOLVER + " (this run resolves to anderson with bdf2",
    "r_implicit": "surface_water.routing: in_solve needs surface_water.collection.method: active_set (this run resolves to implicit)",
    "r_taper":    "It cannot be combined with evaporation.tapers.surface_transition: true",
    "r_infil":    "surface_water.routing: in_solve cannot take surface_water.infiltration_during_flow: true",
    "r_remove":   "surface_water.routing: in_solve cannot take surface_water.remove_after_step: true",
    "r_scaled":   "dev.scaled_residual: true is built for surface_water.routing: in_solve only",
    "r_devlake":  "dev.evaporation_path and dev.lake_path were replaced by surface_water.routing: in_solve",
    "r_deveva":   "dev.evaporation_path and dev.lake_path were replaced by surface_water.routing: in_solve",
}
got = {a: (rc(a), m in " ".join(err(a).split())) for a, m in refuse.items()}
check("REFUSED (in_solve stated with what it cannot run, and the retired keys: the run stops and names the setting)",
      all(r != 0 and said for r, said in got.values()),
      ", ".join(f"{a}: exit {r}, named {said}" for a, (r, said) in got.items()))

# ---- ABSENT ----
STATE = "config: surface_water.routing must be STATED in this config, because of "
absent = {   # the setting named, and the routing the message offers
    "n_be":       ("solver.method: anderson with time_integration: backward-euler", "continuous"),
    "n_implicit": ("surface_water.collection.method: implicit", "continuous"),
    "n_taper":    ("evaporation.tapers.surface_transition: true", "continuous"),
    "n_infil":    ("surface_water.infiltration_during_flow: true", "impulse (or off)"),
    "n_remove":   ("surface_water.remove_after_step: true", "continuous"),
    "n_etiter":   ("evaporation.et_iterated: true, stated", "continuous"),
}
ab = {a: (rc(a), STATE + why in " ".join(err(a).split()),
          f"state surface_water.routing: {way} for the FillSpillMerge coupling" in " ".join(err(a).split()),
          resolved(a)) for a, (why, way) in absent.items()}
check("ABSENT (no routing stated, with a setting in_solve cannot take: the run stops, naming the setting and the routing to state)",
      all(r != 0 and named and offered and res is None for r, named, offered, res in ab.values()),
      ", ".join(f"{a}: exit {r}, named {named}, offered the routing {offered}, resolved {res}" for a, (r, named, offered, res) in ab.items()))

# ---- INERT ----
base = snaps("base")
def same(a): s = snaps(a); return len(s) == len(base) and len(s) > 1 and max(apart(x, y) for x, y in zip(s, base)) == 0.0
warn_curve = "WARNING [evaporation.depth_ramp + surface_water.routing: in_solve]: depth_ramp: curve does nothing" in err("i_curve")
note_et = "NOTE [evaporation.et_iterated + surface_water.routing: in_solve]" in err("i_etdef") and "it is on by default" in err("i_etdef")
line_rec = re.search(r"^  depth_ramp: (\S+)", open(f"{W}/i_curve_prov/full_config.yaml").read(), re.M)
check("INERT (depth_ramp: curve, et_iterated left to its default and depth_extinction: false: the same table, bit for bit, at every report)",
      all(rc(a) == 0 for a in ("base", "i_curve", "i_etdef", "i_ext")) and same("i_curve") and same("i_etdef") and same("i_ext")
      and warn_curve and note_et and line_rec and line_rec.group(1) == "line",
      f"identical to base: curve {same('i_curve')}, et_iterated default {same('i_etdef')}, depth_extinction false {same('i_ext')}; "
      f"curve WARNING printed {warn_curve}, the run recorded depth_ramp: {line_rec.group(1) if line_rec else None}; "
      f"et_iterated NOTE printed {note_et}")

# ---- STARTUP ----
b = err("base")
m = re.search(r"land cells whose leaf differs from the hierarchy's label array: (\d+)", b)
damp = re.search(r"dev.scaled_residual: damping 1 / \(1 \+ rho\) from (\S+) to (\S+) over the solves", b)
check("STARTUP (the network's leaves are the hierarchy's labels; the run says what damping the scaled residual took)",
      m is not None and int(m.group(1)) == 0 and damp is not None and resolved("base") == "in_solve",
      f"cells whose leaf differs: {m.group(1) if m else 'NOT PRINTED'}; damping line: {damp.group(0) if damp else 'NOT PRINTED'}; "
      f"routing resolved: {resolved('base')}")

# ---- CONTROLS ----
said_any = [a for a in refuse.values() if a in " ".join(b.split())] + ([STATE] if STATE in " ".join(b.split()) else []) \
    + [w for w in ("WARNING [evaporation.depth_ramp", "[evaporation.et_iterated") if w in b]
half = snaps("c_half")
d_half = max(apart(x, y) for x, y in zip(half, base)) if len(half) == len(base) else float("inf")
check("CONTROLS (the base arm triggers none of the messages; the identity sees a change of step)",
      rc("base") == 0 and not said_any and rc("c_half") == 0 and 0.0 < d_half < float("inf"),
      f"base exit {rc('base')}, messages it printed of those above: {said_any or 'none'}; base at 1-yr against half-year steps: "
      f"{d_half:.2e} m (must not be 0)")
print("PASS: in_solve refuses by name, an absent routing beside what it cannot take is refused by name, and the ignored keys change nothing" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE SETTINGS TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE SETTINGS TESTS FAILED"; exit 1

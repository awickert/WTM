#!/usr/bin/env bash
# ASSUMES: adaptive-dt   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A STEP IN WHICH A CELL CROSSES ITS NEIGHBORS IS REJECTED UNDER ADAPTIVE STEPS, AND REPORTED UNDER FIXED ONES.
#
# WHY THIS SUITE EXISTS (Andy, 2026-12-24). Groundwater flow can bring a cell's head down to its lowest neighbor's and
# no further, but a long step from a wet start can take a steep cell far below all of them: on Corsica in one 4-yr step,
# by 136 m. The step's error estimate is a mean over the grid and need not see it. So a step is refused when a cell goes
# from above all four neighbors to below all of them, or from between them to below all and beyond evaporation's reach
# (src/neighbor_heads.hpp).
#
# The fixture: Corsica from saturation (benchmark/corsica_transient/inputs, slice `wet`), 4 yr begun with one 4-yr step,
# tests/saturated_start/config.yaml otherwise. error_tol is 100 m of water, so the ERROR NEVER REFUSES a step and only
# this rule can. Arms: adaptive on 4 ranks (a4) and 1 rank (a1); fixed, the same 4 yr in one step (fix).
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   REACHED   the first step is refused for cells of both kinds, and no step for its error. (1) the accept or reject;
#             (2) DTCROSS, and DTTRACE accepted=0 without a DTCROSS after it; (3) yes.
#   RETRIED   each refused step is next attempted at shrink times its length. (1) the reject loop's next length; (2) the
#             next DTTRACE dt; (3) yes.
#   COUNTED   every DTCROSS has its ordinary line, and the closing line gives their number. (1) AppCtx::crossing_*;
#             (2) both lines; (3) yes.
#   NO HOLES  WHERE THE MECHANISM ACTS, read without the model's own counter: no inner land cell of the final table
#             stands below all its neighbors beyond evaporation's reach. (1) the committed table; (2) the snapshot
#             raster; (3) yes. The fixed arm guards it: there the same count over the same raster is not zero.
#   REPORTED  the fixed arm's warning gives the number of those cells that the raster gives. (1) hole_cells_most;
#             (2) the closing line against the raster; (3) yes.
#   RANKS     1 and 4 ranks refuse the same steps for the same cells.
# SHOWN TO BITE 2026-12-24 (laptop): with the rule switched off in `update`, REACHED, RETRIED, COUNTED, NO HOLES
# (167 cells, by up to 136 m) and RANKS fail; with only its second part off (from between the neighbors), REACHED fails,
# and so does the unit test.
#
# Usage:  tests/neighbor_crossing/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
IN=$(readlink -f ../../benchmark/corsica_transient/inputs)
make_work crossing
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
export SHRINK=0.25 REACH=8 DT=126144000
config() {   # config <stem> <a line to add under solver.time_step> <the crossing_rule line>
  sed -e "s|@INPUTS@|$IN|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@MAXIT@|10000|" \
      -e "s|'ghost_cell_test'|'corsica'|" -e "s|'t0'|'wet'|" -e "s|type: equilibrium |type: transient |" \
      -e 's|total: "6yr"|total: "4yr"|' -e 's|report_interval: "2"|report_interval: "4yr"|' \
      -e "s|^    dt: 31536000 .*|    dt: $DT\n$2|" -e "s|error_tol: 0.001 .*|error_tol: 100|" \
      -e "s|^    crossing_rule: .*|$3|" \
      ../saturated_start/config.yaml > "$WORK/$1.yaml"
  grep -q "^    dt: $DT" "$WORK/$1.yaml" && grep -q "^    error_tol: 100" "$WORK/$1.yaml" && grep -q "'corsica'" "$WORK/$1.yaml" \
    && [ "$(grep -c '^    crossing_rule: ' "$WORK/$1.yaml")" = 1 ] && grep -qx -- "$3" "$WORK/$1.yaml" \
    || { echo "SETUP FAILED: $1"; exit 2; }
}
# The rule is a setting since 2026-12-25 (solver.time_step.crossing_rule, off by default, 40e50735): the adaptive arms
# turn it on, because it is what this suite tests. The fixed arm states the default; a fixed step never reads it, and its
# report of the cells left below their neighbors does not depend on it.
RULE_ON="    crossing_rule: true   # the rule under test (default false since 2026-12-25)"
RULE_OFF="    crossing_rule: false   # the default; a fixed step does not read it"
config a4 "" "$RULE_ON"; config a1 "" "$RULE_ON"; config fix "    mode: fixed" "$RULE_OFF"
# a fixed run reads no other key of the step controller, resolves error_tol to a transient run's 0.1, and has no step trace
sed -i -e '/^    \(grow\|shrink\|max_retries\|norm\):/d' -e 's|^    error_tol: 100|    error_tol: 0.1|' \
       -e 's|^    dt: true .*|    dt: false|' "$WORK/fix.yaml"
echo "=== a cell that crosses its neighbors: is the step refused, and does it leave no hole? ==="
"${MPIRUN:-mpirun}" -n 4 "$WTM" "$WORK/a4.yaml"  > "$WORK/a4.err"  2>&1; r4=$?
"$WTM" "$WORK/a1.yaml"                              > "$WORK/a1.err"  2>&1; r1=$?
"${MPIRUN:-mpirun}" -n 4 "$WTM" "$WORK/fix.yaml" > "$WORK/fix.err" 2>&1; rf=$?
WORK="$WORK" IN="$IN" RC="$r4 $r1 $rf" "$PY" - <<'PY'
import glob, os, re
import numpy as np, rasterio
W, IN = os.environ["WORK"], os.environ["IN"]; shrink, reach = float(os.environ["SHRINK"]), float(os.environ["REACH"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
kv = lambda l: dict(t.split("=", 1) for t in l.split()[1:] if "=" in t)
text = {a: open(f"{W}/{a}.err", errors="replace").read() for a in ("a4", "a1", "fix")}
seq = {a: [(l.split()[0], kv(l)) for l in text[a].splitlines() if l.startswith(("DTTRACE", "DTCROSS", "DTFAIL"))] for a in text}
cross = {a: [d for tag, d in seq[a] if tag == "DTCROSS"] for a in text}
raster = lambda p: rasterio.open(p).read(1).astype(float)
topo, mask = raster(f"{IN}/corsica_wet_topography.tif"), raster(f"{IN}/corsica_wet_mask.tif") > 0
def holes(arm):
    w = raster(sorted(glob.glob(f"{W}/{arm}_*_4yr.tif"))[-1]); h = topo + w
    side = lambda a: np.stack([a[:-2, 1:-1], a[2:, 1:-1], a[1:-1, :-2], a[1:-1, 2:]])
    under = side(h).min(0) - h[1:-1, 1:-1]
    at = mask[1:-1, 1:-1] & side(mask).all(0) & (w[1:-1, 1:-1] < -reach) & (under > 0)
    return int(at.sum()), float(under[at].max()) if at.any() else 0.0

check("RUNS", os.environ["RC"] == "0 0 0", f"exits {os.environ['RC']} (4 ranks, 1 rank, fixed)")
c = cross["a4"]
by_error = sum(1 for k, (tag, d) in enumerate(seq["a4"]) if tag == "DTTRACE" and d["accepted"] == "0"
               and not (k + 1 < len(seq["a4"]) and seq["a4"][k + 1][0] == "DTCROSS"))
check("REACHED", c and int(c[0]["above"]) > 0 and int(c[0]["between"]) > 0 and by_error == 0,
      f"{len(c)} step(s) refused for crossings, {by_error} for the error; the first: "
      + (f"{c[0]['above']} cells from above, {c[0]['between']} from between, by up to {float(c[0]['worst']):.3g} m" if c else "none"))
bad = []
for k, (tag, d) in enumerate(seq["a4"]):
    if tag != "DTCROSS": continue
    want = shrink * float(d["dt"]); after = float(seq["a4"][k + 1][1]["dt"]) if k + 1 < len(seq["a4"]) else 0.0
    if abs(after - want) > 1e-6 * want: bad.append((d["dt"], want, after))
check("RETRIED", c and not bad, f"{len(c)} refused step(s), each next attempted at {shrink} of its length" + (f"; NOT {bad[:3]}" if bad else ""))
said = text["a4"].count("STEP REJECTED: ")
m = re.search(r"steps rejected for cells crossing their neighbors: (\d+)", text["a4"])
check("COUNTED", c and said == len(c) and m and int(m.group(1)) == len(c), f"{said} line(s), closing count {m.group(1) if m else 'absent'}, for {len(c)}")
nf, wf = holes("fix"); na, wa = holes("a4")
check("NO HOLES", na == 0 and nf > 0, f"{na} cell(s) below every neighbor in the adaptive run's final table (by up to {wa:.3g} m); {nf} in the fixed one's ({wf:.3g} m)")
m = re.search(r"cells below every neighbor: after 1 of 1 .*?at most (\d+) cells", text["fix"], re.S)
check("REPORTED", nf > 0 and m and int(m.group(1)) == nf, f"the fixed run's closing line says {m.group(1) if m else 'nothing'}, its raster {nf}")
key = lambda a: [(d["above"], d["between"], round(float(d["dt"]))) for d in cross[a]]
check("RANKS", c and key("a4") == key("a1"), f"(from above, from between, dt) on 4 ranks {key('a4')}, on 1 {key('a1')}")
print("NEIGHBOR CROSSING: " + ("ALL PASSED" if ok else "FAILED"))
raise SystemExit(0 if ok else 1)
PY
exit $?   # make_work's EXIT trap keeps the work dir when this is not 0

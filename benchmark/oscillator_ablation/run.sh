#!/usr/bin/env bash
# STEP B of the #111 plan: WHICH SUBSYSTEM carries the corsica limit cycle?  (2026-09-24)
#
# The annual restart reproduces the cycle in 630 steps / ~6 min from the settled 20 000 yr state,
# which makes a one-at-a-time ablation affordable.  Each arm changes EXACTLY ONE key from the
# baseline and runs the same 630 years; the question per arm is whether the 24.5 m / 221 yr cycle
# at (120,63) survives, and whether the 9.9 m / 186 yr cycle at the SECOND site (98,75) does.
#
#   an arm that kills a cycle localises the mechanism to one code path;
#   all arms surviving puts it in the core groundwater discretisation, not an add-on.
#
# The baseline arm is not decoration: it re-establishes provenance.  The kept 630 yr rasters were
# written by a run whose provenance record was later OVERWRITTEN by the weekly-zoom run sharing its
# output.directory, so the baseline here is the first fully-attributable reproduction of the cycle.
#
# Outputs go to the UNTRACKED _work_111/stepB (gitignored by _work_*/); nothing here enters git.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
BASE=$ROOT/examples/island_equilibrium/_work_111/cfg_REPRO_annual_restart.yaml
WORK=$ROOT/examples/island_equilibrium/_work_111/stepB
JOBS=${JOBS:-4}
mkdir -p "$WORK"

[ -x build/wtm.x ] || { echo "no build/wtm.x"; exit 1; }
echo "binary $(ls -l build/wtm.x | awk '{print $6,$7,$8}')  HEAD $(git rev-parse --short HEAD)  dirty=$(git status --porcelain | wc -l)"

# arm|yaml path|new value    -- one key each, applied to a deep copy of the baseline
ARMS=(
  "base|solver.smoothing.storativity_surface|0.01"
  "smooth0|solver.smoothing.storativity_surface|0"
  "etwide|evaporation.et_sigmoid.logistic_width|2.0"
  "norunoff|surface_water.runoff_ratio|0"
  "nosurftaper|evaporation.tapers.surface_transition|false"
  "nodepthtaper|evaporation.tapers.depth_extinction|false"
  "secant|dev.storage_form|secant"
)

for spec in "${ARMS[@]}"; do
  IFS='|' read -r arm key val <<< "$spec"
  python3 - "$BASE" "$WORK" "$arm" "$key" "$val" <<'PY'
import sys, io, re
base, work, arm, key, val = sys.argv[1:6]
s = io.open(base, encoding="utf-8").read()
# every arm DECLARES dev.storage_form, so the secant arm differs from base in one key, not two
if "\ndev:" not in s:
    s += "\ndev:\n  storage_form: volume\n"
parts = key.split(".")
lines = s.split("\n"); depth = 0; hit = False
want = list(parts)
for i, ln in enumerate(lines):
    stripped = ln.strip()
    if not stripped or stripped.startswith("#"): continue
    ind = len(ln) - len(ln.lstrip())
    name = stripped.split(":")[0].strip()
    if ind == depth*2 and name == want[depth]:
        if depth == len(want)-1:
            lines[i] = "%s%s: %s   # STEP B ARM %s" % (" "*ind, name, val, arm)
            hit = True; break
        depth += 1
assert hit, "key %s not found in %s" % (key, base)
s = "\n".join(lines)
s = re.sub(r"(?m)^(\s*outfile_prefix:).*$", r"\1 '%s/%s_'" % (work, arm), s)
s = re.sub(r"(?m)^(\s*run_log:).*$",        r"\1 '%s/%s.txt'" % (work, arm), s)
s = re.sub(r"(?m)^(\s*directory:).*$",      r"\1 '%s/%s_prov'" % (work, arm), s)
s = re.sub(r"(?m)^(\s*save_every_n_reports:).*$", r"\1 1", s)
io.open("%s/cfg_%s.yaml" % (work, arm), "w", encoding="utf-8").write(s)
PY
done
echo "wrote $(ls "$WORK"/cfg_*.yaml | wc -l) arm configs"

run_one() {
  local arm=$1
  if "$ROOT/build/wtm.x" "$WORK/cfg_$arm.yaml" > "$WORK/$arm.stdout" 2>&1; then
    echo "$arm rc=0 rasters=$(ls "$WORK/${arm}_"*.tif 2>/dev/null | wc -l)" >> "$WORK/RC.txt"
  else
    echo "$arm rc=$? FAILED" >> "$WORK/RC.txt"
  fi
}
: > "$WORK/RC.txt"
for spec in "${ARMS[@]}"; do
  arm=${spec%%|*}
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  echo "launching $arm"; run_one "$arm" &
done
wait
echo "=== done ==="; cat "$WORK/RC.txt"

#!/usr/bin/env bash
# ASSUMES: fixed-dt, dt-invariance, conservation, mpi-identity, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# LAKE IN SOLVE: are the lakes of a landscape, followed inside the groundwater solve
# (routing: in_solve), the same lakes at every time step and on every rank count?
#
# WHY THIS SUITE EXISTS. The shipped model moves surface water with FillSpillMerge between
# solves: an instant per pass, from the state at the end of the step. With routing: in_solve the
# solve itself follows every lake through each stage, event by event (src/lake_network.hpp): a
# level reaching new ground, a lake reaching its sill and running into its neighbor, two full
# neighbors becoming one lake, a lake going over the last sill to the ocean. Nothing is handed to
# the routing. Record: benchmark/marginal_lake_evaporation/path_in_solve/README.md.
#
# The fixture (make_inputs.py): two bowls inside a rim, a saddle between them, and a channel at
# 59.2 m through the rim, so the depression that holds both has ground AT its sill. From a
# saturated start the bowls fill separately (at 4 yr they stand at different levels), become one
# lake, and reach the sill (by 8 yr). Arms: fixed steps of 4, 1 and 0.25 yr, 40 yr each, on one
# rank; the 1-yr arm again on two ranks; and the SHIPPED method at 0.25 yr as an outside check.
# Six more arms for the runoff split (below).
#
# Asserts:
#   SEES     : the fixture shows what the suite is for. At 4 yr two lakes stand at different
#              levels below the sill; at 8 yr one lake stands at the sill. The lake walks report
#              fills to a sill and merges. Without this the checks below could pass on one pond.
#   ENDS     : no lake walk ended on its event guard, and no step ended at the pass cap.
#   SAME     : the water table is the same at steps of 4, 1 and 0.25 yr, at 4 yr, 8 yr and 40 yr.
#              A 4-yr step crosses the whole filling of both bowls, so this is where timing shows.
#   SILL     : the lake's level is the sill and the ground at the sill stands at its surface. On
#              this fixture that ground does not drain, so this checks the level; that a full
#              lake WETS draining ground at its sill is pinned by a unit case
#              (src/test_lake_network.cpp, "ground at the sill of a full lake is wetted by the lake").
#   RANKS    : one rank and two ranks give the same water table.
#   OUTSIDE  : the shipped method at its finest step ends where the lake method ends.
#   CLOSES   : the water budget closes in every arm.
#
# THE SCALED RESIDUAL (dev.scaled_residual, the lake method's default since 2026-12-21). The solver
# moves each cell by a part of its residual; scaled, the residual is divided by the diagonal of the
# cell's own linearization, so that stiff cells do not limit the iteration. It multiplies every
# cell's equation by a positive number: the root must not move. The fixture above is not stiff (both
# solves take a handful of iterations), so these arms use it with its conductivity raised, from 3 m
# below ground, at 20-yr steps:
#   TAKES  : at conductivity 1e-2 m/s the unscaled solve does not converge, and the scaled one
#            does. The unscaled arm is the control: without the scaling this check has nothing to
#            show, and with the scaling broken the scaled arm fails as the unscaled one does.
#   ROOT   : at 1e-3 m/s, where both converge, with every tolerance tightened the two end on the
#            same water table.
# (A third check, CLOSER, stood here for a few hours on 2026-12-21: that at the suite's tolerances the
# scaled run ended nearer the tightly solved table than the unscaled one, 7e-04 m against 1.2e-02 m.
# That difference was not the scaling's. It was what the coupling passes left at the default
# tolerance of 1 cm, which the two runs happened to stop at differently. With the suite asking for
# 1e-06 m (config.yaml) both end within 5e-07 m of that table, and the check was removed as
# measuring something else than it said.)
#
# THE DAMPING (2026-12-21). With the scaled residual the solver takes 1 / (1 + rho) of each correction,
# rho the mean tie of a cell to its neighbors, in place of a fixed half. It changes how many iterations
# a solve takes and not its root, so it has no check of its own beyond the ones above: SAME, RANKS,
# ROOT and TAKES all run with it.
#   ETI      : evaporation.et_iterated: true does nothing with the lakes in the solve: the run is
#              the same run, bit for bit, and says so in a WARNING.
#
# THE RUNOFF SPLIT (surface_water.runoff_ratio: 0.3). With the lakes in the solve the share is
# taken out of precipitation alone (Andy, 2026-12-20; the shipped model takes it out of P - ET_eff,
# which a solve that finds evaporation along the path does not have beforehand). It never enters
# the ground of the cell it falls on: it reaches the cell's lake inside the stage, or the ocean.
#   SPLIT-NOTHING : from a saturated start the split changes NOTHING, at any report: the ground
#              sheds all its rain either way. An identity, and the check that found the split's
#              first wiring wrong (the second stage took (1 - gamma) of the runoff where the
#              scheme takes C3; the answer was 0.29 m off).
#   SPLIT-ACTS    : from a table 3 m below ground the split matters: with it the lakes are fed
#              at once while the ground fills more slowly. Without this the next checks could
#              pass on a split that does nothing.
#   SPLIT-SAME    : with the split, from the dry start, steps of 4 and 0.25 yr agree; one rank and
#              two agree; the budget closes; and the shipped method ends where the lake method ends.
#
# THE DEFAULT ROUTING (2026-12-21: in_solve, where the other settings allow it).
#   DEFAULT   : the 1-yr arm with its `routing` line removed resolves to in_solve and ends on the
#              same water table, 0 exactly. The same config with et_iterated: true STATED, which
#              belongs to the FillSpillMerge coupling, is refused, naming it (until 2026-12-24 it
#              resolved to `continuous` and said why).
#
# ADAPTIVE STEPS WITH A RUNOFF SPLIT. The runoff reaches the lakes as a rate, which is the step's
# runoff depth over the step's length; the depth is built for the step actually taken.
#   ADAPTIVE  : with adaptive steps and a runoff ratio of 0.3 the water budget closes, from a
#              saturated start and from 3 m below. The check requires that the run took steps
#              other than the configured one, or it tests nothing. (Divided by the configured
#              length, the rate was wrong by the ratio of the two: the budget was out by 34 % of
#              the recharge from the saturated start and 8 % from the dry one, and fixed steps
#              never showed it. Found 2026-12-21, on the way to making this routing the default.)
#   ADAPTIVE-NEAR : and its answer is within the error it was asked for. The arm from 3 m below
#              asks for 0.1 m (solver.time_step.error_tol); at 4, 8 and 40 yr it is compared, as
#              stored water at every land cell, with the 0.25-yr fixed arm of the same case.
#              Measured 5.2e-04 m at 4 yr and 9.0e-05 at 8 yr; with the rate wrong, 2.3e-01 and
#              1.8e-01, and the check fails. A comparison with what the run was asked for, not
#              a bound of mine. (benchmark/adaptive_in_solve has both routings and Corsica.)
#
# A RUN SPLIT IN TWO. The first stage's solve starts from a line through the starts of the last two
# steps, so the table one step back is part of what a run carries (the snapshot's table_before).
#   CONTINUES : 12 yr at 1-yr steps from 3 m below ground, unbroken, against 4 yr and then 8 yr
#              from the 4-yr snapshot: every band of the final snapshot the same, 0 exactly. An
#              identity. The split is placed where the table is still moving, and the check says
#              how far it moves afterwards: split at 20 of 40 yr, on a settled table, the same
#              check passed with the history NOT carried. With it kept in memory only (the trial
#              before this was built), split at 4 yr: 1.3e-10 m.
#
# Usage:  tests/lake_in_solve/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/twobasin_start_3m_below.tif ]] || python3 make_inputs.py >/dev/null
make_work lakeinsolve
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"

# THE CONFIG IS A FILE (#83): tests/lake_in_solve/config.yaml. The shipped arm is that file with
# the two dev switches removed and et_iterated on, which is what the shipped defaults are.
DRY="'$(readlink -f inputs)/twobasin_start_3m_below.tif'"
run_arm() { # $1 stem, $2 dt in seconds, $3 report interval in steps (one report per 4 yr), $4 ranks, $5 "shipped" or "lake",
            # $6 runoff ratio (default 0), $7 start (default saturated)
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
      -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" -e "s|@RATIO@|${6:-0}|" -e "s|@START@|${7:-saturated}|" config.yaml > "$WORK/$1.yaml"
  if [ "${5:-lake}" = shipped ]; then
    sed -i -e "s|^  routing: in_solve.*|  routing: continuous   # the FillSpillMerge coupling|" -e "/scaled_residual: true/d" -e "/lake_owners: cells/d" -e "s|et_iterated: false|et_iterated: true|" "$WORK/$1.yaml"
  fi
  if [ "$4" -gt 1 ]; then $MPIRUN -n "$4" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi \
    || { echo "RUN FAILED: $1 (dt=$2 s, $4 rank(s))"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== lake in solve: the same lakes at every step and on every rank count? ==="
run_arm dt4    126144000  1 1
run_arm dt1     31536000  4 1
run_arm dt0p25   7884000 16 1
run_arm dt1n2   31536000  4 2
run_arm shipped  7884000 16 1 shipped
# the 1-yr arm again with et_iterated asked for
sed -e "s|et_iterated: false|et_iterated: true|" -e "s|$WORK/dt1|$WORK/eti|g" "$WORK/dt1.yaml" > "$WORK/eti.yaml"
"$WTM" "$WORK/eti.yaml" > "$WORK/eti.err" 2>&1 || { echo "RUN FAILED: eti"; tail -3 "$WORK/eti.err"; exit 2; }
# This arm ASKS for what the model declines, on purpose, so its config does not state what the run
# resolved to. The suite-wide check of that (lib.sh, DECLARED) would rightly flag it; the config is
# set aside under another name so that the check covers the eleven arms that must pass it.
mv "$WORK/eti.yaml" "$WORK/eti.yaml.asked"
# the runoff-split arms
run_arm sat_rr       7884000 16 1 lake 0.3
run_arm dry          7884000 16 1 lake 0   "$DRY"
run_arm dry_rr       7884000 16 1 lake 0.3 "$DRY"
run_arm dry_rr4    126144000  1 1 lake 0.3 "$DRY"
run_arm dry_rr4n2  126144000  1 2 lake 0.3 "$DRY"
run_arm dry_rr_shp   7884000 16 1 shipped 0.3 "$DRY"
# the default-routing arms: the 1-yr arm with no routing line; and with et_iterated: true stated as well.
# Neither config states what its run resolved to, on purpose, so both are set aside from the suite-wide
# check of that, like `eti`.
sed -e "/^  routing: in_solve/d" -e "s|$WORK/dt1|$WORK/dflt|g" "$WORK/dt1.yaml" > "$WORK/dflt.yaml"
sed -e "/^  routing: in_solve/d" -e "/scaled_residual: true/d" -e "/lake_owners: cells/d" -e "s|et_iterated: false|et_iterated: true|" -e "s|$WORK/dt1|$WORK/dflt_fsm|g" "$WORK/dt1.yaml" > "$WORK/dflt_fsm.yaml"
"$WTM" "$WORK/dflt.yaml" > "$WORK/dflt.err" 2>&1 || { echo "RUN FAILED: dflt"; tail -3 "$WORK/dflt.err"; exit 2; }
"$WTM" "$WORK/dflt_fsm.yaml" > "$WORK/dflt_fsm.err" 2>&1; echo $? > "$WORK/dflt_fsm.rc"   # refused, on purpose
for a in dflt dflt_fsm; do mv "$WORK/$a.yaml" "$WORK/$a.yaml.asked"; done
# the adaptive arms: a runoff split under adaptive steps, from a saturated start and from 3 m below
for spec in "adapt_sat saturated" "adapt_dry $DRY"; do
  set -- $spec
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|31536000|" -e "s|@REPORT@|4|" \
      -e "s|@RATIO@|0.3|" -e "s|@START@|$2|" \
      -e 's|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|' \
      config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
done
# the split-run arms: 12 yr unbroken, and 4 yr then 8 yr from the 4-yr snapshot
for spec in "cont_u 12yr" "cont_a 4yr" "cont_b 8yr"; do
  set -- $spec
  start="$DRY"; [ "$1" = cont_b ] && start="'$(ls "$WORK"/cont_a_0*.tif | sort | tail -1)'"
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|31536000|" -e "s|@REPORT@|4|" \
      -e "s|@RATIO@|0.3|" -e "s|@START@|$start|" -e "s|total: \"40yr\"|total: \"$2\"|" config.yaml > "$WORK/$1.yaml"
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1 || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
done
# the scaled-residual arms: the fixture with its conductivity raised, 20-yr steps, from 3 m below
stiff_inputs() { # $1 conductivity (m/s) -> a copy of inputs/ in the work dir with that horizontal_ksat
  local d="$WORK/inputs_k$1"; mkdir -p "$d"
  for f in inputs/*; do ln -sf "$(readlink -f "$f")" "$d/$(basename "$f")"; done
  rm -f "$d/twobasin_horizontal_ksat.tif"
  "$PY" -c "
import rasterio, numpy as np
with rasterio.open('inputs/twobasin_horizontal_ksat.tif') as s: a = s.read(1); prof = s.profile
with rasterio.open('$d/twobasin_horizontal_ksat.tif', 'w', **prof) as o: o.write(np.full_like(a, $1), 1)"
  echo "$d"
}
run_stiff() { # $1 stem, $2 conductivity, $3 scaled (true|false), $4 tolerances (default|tight), $5 must (run|fail)
  local d; d=$(stiff_inputs "$2")
  sed -e "s|@INPUTS@|$d|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|630720000|" -e "s|@REPORT@|2|" \
      -e "s|@RATIO@|0|" -e "s|@START@|$DRY|" -e "s|scaled_residual: true|scaled_residual: $3|" config.yaml > "$WORK/$1.yaml"
  if [ "$4" = tight ]; then
    sed -i -e "s|water_volume_tol: 1e-08|water_volume_tol: 1e-12|" -e "s|residual_gate: 1e-05|residual_gate: 1e-10|" \
        -e "s|^    tolerance: 1e-6 |    tolerance: 1e-9 |" -e "s|^    iterations: 12 |    iterations: 80 |" "$WORK/$1.yaml"
    grep -q "water_volume_tol: 1e-12" "$WORK/$1.yaml" && grep -q "residual_gate: 1e-10" "$WORK/$1.yaml" \
      && grep -q "^    tolerance: 1e-9 " "$WORK/$1.yaml" && grep -q "^    iterations: 80 " "$WORK/$1.yaml" \
      || { echo "SETUP FAILED: $1 was not given the tight tolerances"; exit 2; }
  fi
  "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; local rc=$?
  if [ "$5" = run ] && [ $rc -ne 0 ]; then echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; fi
  echo "$rc" > "$WORK/$1.rc"
}
run_stiff k2_on    1e-2 true  default run
run_stiff k2_off   1e-2 false default fail
run_stiff k3_on_t  1e-3 true  tight   run
run_stiff k3_off_t 1e-3 false tight   run
# The unscaled arm that must not converge writes no end state, and the two tight arms are given
# tolerances config.yaml does not state; like the `eti` arm they are set aside from the suite-wide
# check that each config states what its run resolved to.
for a in k2_off k3_on_t k3_off_t; do mv "$WORK/$a.yaml" "$WORK/$a.yaml.asked"; done

# TOLERANCES, each with the measurement it was set against (2026-12-20). All are my choice.
# SAME_TOL: largest difference in stored water (m) at any land cell between an arm and the 0.25-yr
#   arm, at 4, 8 and 40 yr. Measured: see the commit that added this suite (4.6e-07 m of water
#   table, 4-yr arm at 4 yr). The shipped method on this fixture: 6.5e-01 m of water table between
#   its 4-yr and 0.25-yr steps at 4 yr.
export SAME_TOL=1e-5
# RANKS_TOL: the same, between one rank and two. DERIVED, not chosen: ten times the tolerance the
#   solver is asked for in water at each solve (solver.convergence.water_volume_tol, 1e-08 m in
#   config.yaml). Two rank counts add the same numbers in a different order, and each solve stops
#   within its tolerance, so they agree to about that tolerance and no closer. Measured 1.4e-08 m
#   (the runoff-split arms) and 1.7e-13 m (the others); with the solver's tolerances at 1e-11 the
#   first becomes 1.3e-10 m, which is what shows it is the tolerance and not a fault. A fault in
#   how ranks share lakes showed as 9e-05 m (benchmark/red_lakes, 2026-12-20). Before standing
#   water followed the plain rule the solves happened to stop far inside their tolerance (9e-14).
export RANKS_TOL=1e-7
# OUTSIDE_TOL: the shipped method at 0.25-yr steps against the lake method, at 40 yr. Measured 1.5e-09.
export OUTSIDE_TOL=1e-6
# CLOSES_TOL: |budget_residual| / recharge. Measured at most 1.2e-11.
export CLOSES_TOL=1e-8
# ROOT_TOL: the scaled and the unscaled solve, both with every tolerance tightened, at the end of the
#   run (m of stored water). Measured 4.0e-09 m of water table. A different root would show as what
#   the two are apart at the suite's own tolerances, where the unscaled solve stops early: 2.4e-02 m.
export ROOT_TOL=1e-7
# SILL_TOL: how far the lake's level may stand from the sill (m). Measured 7.6e-07, which is the
#   smoothing of the storage law at the surface (storativity_surface 0.01).
export SILL_TOL=1e-5
# NOTHING_TOL: saturated start, ratio 0.3 against ratio 0, any report (m of stored water). DERIVED like
#   RANKS_TOL, not chosen: ten times the tolerance each solve is asked for in water (water_volume_tol,
#   1e-08). The two runs differ in a term that is zero here, so they are the same equations solved
#   twice, and agree to about the solver's tolerance. Measured 1.05e-09 with the scaled residual, the
#   default since 2026-12-21 (4.3e-14 without it, where these easy solves happened to stop far inside
#   their tolerance; the bound was then a fixed 1e-9 of mine). With the first wiring of the split: 2.9e-01.
export NOTHING_TOL=1e-7
# ACTS_MIN: dry start, ratio 0.3 against ratio 0 at 4 yr must differ by MORE than this (m of stored water).
#   Measured 3.9e-01 (1.5 m of water table).
export ACTS_MIN=0.1
# SPLIT_SAME_TOL: dry start with the split, 4-yr against 0.25-yr steps, at 4, 8 and 40 yr (m of stored water).
#   Measured 3.3e-03 at 4 yr (1.3e-02 m of water table). This is the time error of the groundwater filling
#   from 3 m below ground in one 4-yr step, not of the lakes: in water table it falls to 4.2e-03, 1.6e-03 and
#   1.3e-04 m at 2, 1 and 0.25-yr steps (each against 0.125 yr).
export SPLIT_SAME_TOL=2e-2
WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
from wtm_log import RunLog
import wtm_volume as VOL
W = os.environ["WORK"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
mask = tif("inputs/twobasin_t0_mask.tif") > 0
topo = tif("inputs/twobasin_t0_topography.tif")
poro = tif("inputs/twobasin_porosity.tif")
# Two water tables are compared as STORED WATER (m of water at each cell), the model's own norm.
apart = lambda a, b: float(np.abs(VOL.volume_diff(a, b, poro, taper=True))[mask].max())
SILL = 59.2
lake_arms = ["dt4", "dt1", "dt0p25", "dt1n2"]
split_arms = ["sat_rr", "dry", "dry_rr", "dry_rr4", "dry_rr4n2"]
snap = {a: [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))] for a in lake_arms + split_arms + ["shipped", "dry_rr_shp", "eti"]}
check("(every arm wrote its 11 reports)", all(len(v) == 11 for v in snap.values()), ", ".join(f"{a}: {len(v)}" for a, v in snap.items()))
if not ok: sys.exit(1)
ref = snap["dt0p25"]
level = lambda f, j, i: float(topo[j, i] + f[j, i])
A4, B4 = level(ref[1], 9, 6), level(ref[1], 9, 13)
A8, B8 = level(ref[2], 9, 6), level(ref[2], 9, 13)
said = {a: re.search(r"lakes in the solve: (\d+) lake walks; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+); "
                     r"walks that ran out of their event guard: (\d+)", open(f"{W}/{a}.err", errors="replace").read()) for a in lake_arms}
check("SEES (two lakes at 4 yr, one at the sill at 8 yr; fills to a sill and merges are reported)",
      B4 - A4 > 0.5 and B4 < SILL - 0.5 and abs(A8 - SILL) < 1e-5 and abs(B8 - SILL) < 1e-5
      and all(m and int(m.group(3)) > 0 and int(m.group(4)) > 0 for m in said.values()),
      f"levels at 4 yr: A {A4:.3f} m, B {B4:.3f} m; at 8 yr: A {A8:.3f} m, B {B8:.3f} m (sill {SILL} m); "
      + ", ".join(f"{a}: {m.group(3)} fills, {m.group(4)} merges" if m else f"{a}: NO REPORT" for a, m in said.items()))
capped = {a: re.search(r"coupling passes: (\d+) of", open(f"{W}/{a}.err", errors="replace").read()) for a in lake_arms}
check("ENDS (no lake walk ended on its guard; no step ended at the pass cap)",
      all(m and int(m.group(6)) == 0 for m in said.values()) and all(c is None for c in capped.values()),
      ", ".join(f"{a}: {m.group(1)} walks, {m.group(6)} ran out, {c.group(1) if c else 0} steps at the cap" if m else f"{a}: NO REPORT"
                for (a, m), c in zip(said.items(), capped.values())))
tol = float(os.environ["SAME_TOL"])
worst = {a: max(apart(snap[a][k], ref[k]) for k in (1, 2, 10)) for a in ("dt4", "dt1")}
check("SAME (the same water table at steps of 4, 1 and 0.25 yr, at 4, 8 and 40 yr)", all(v < tol for v in worst.values()),
      ", ".join(f"{a} vs dt0p25: {v:.2e} m" for a, v in worst.items()) + f" (tol SAME_TOL={tol})")
end = snap["dt1"][10]
chan = [(9, 15), (9, 16), (9, 17)]
lake = mask & (end > 1e-3)
check("SILL (ground at the sill stands at its surface; the lake's level is the sill)",
      all(abs(topo[j, i] - SILL) < 1e-4 and abs(end[j, i]) < 1e-6 for j, i in chan) and lake.sum() >= 40
      and float(np.abs((topo + end)[lake] - SILL).max()) < float(os.environ["SILL_TOL"]),
      "water table at the three sill cells: " + ", ".join(f"{end[j, i]:.2e}" for j, i in chan)
      + f" m; {int(lake.sum())} ponded cells, level within {float(np.abs((topo + end)[lake] - SILL).max()):.1e} m of the sill")
rtol = float(os.environ["RANKS_TOL"])
rk = max(apart(snap["dt1n2"][k], snap["dt1"][k]) for k in range(11))
otol = float(os.environ["OUTSIDE_TOL"])
check("RANKS (one rank and two give the same water table, at every report)", rk < rtol, f"largest difference {rk:.2e} m (tol RANKS_TOL={rtol})")
out = apart(snap["shipped"][10], ref[10])
mid = apart(snap["shipped"][1], ref[1])
check("OUTSIDE (the shipped method at 0.25-yr steps ends where the lake method ends)", out < otol,
      f"at 40 yr {out:.2e} m (tol OUTSIDE_TOL={otol}); for the record, at 4 yr, mid-filling, the two are {mid:.2e} m apart")
eti = max(apart(x, y) for x, y in zip(snap["eti"], snap["dt1"]))
warned = "WARNING [evaporation.et_iterated + surface_water.routing: in_solve]" in open(f"{W}/eti.err", errors="replace").read()
check("ETI (et_iterated: true changes nothing, and the run says so)", eti == 0.0 and warned,
      f"largest difference from the same run with it off: {eti:.1e} m; warning printed: {warned}")
# ---- the runoff split ----
nothing = max(apart(x, y) for x, y in zip(snap["sat_rr"], ref))
check("SPLIT-NOTHING (from a saturated start the split changes nothing, at any report)", nothing < float(os.environ["NOTHING_TOL"]),
      f"largest difference {nothing:.2e} m (tol NOTHING_TOL={os.environ['NOTHING_TOL']})")
acts = apart(snap["dry_rr"][1], snap["dry"][1])
check("SPLIT-ACTS (from 3 m below ground the split changes the answer at 4 yr)", acts > float(os.environ["ACTS_MIN"]),
      f"ratio 0.3 against ratio 0: {acts:.2e} m (must exceed ACTS_MIN={os.environ['ACTS_MIN']})")
sst = float(os.environ["SPLIT_SAME_TOL"])
ss = max(apart(snap["dry_rr4"][k], snap["dry_rr"][k]) for k in (1, 2, 10))
srk = max(apart(x, y) for x, y in zip(snap["dry_rr4n2"], snap["dry_rr4"]))
sout = apart(snap["dry_rr_shp"][10], snap["dry_rr"][10])
said_s = {a: re.search(r"walks that ran out of their event guard: (\d+)", open(f"{W}/{a}.err", errors="replace").read()) for a in split_arms}
check("SPLIT-SAME (with the split: steps agree, ranks agree, no walk ran out, the shipped method ends in the same place)",
      ss < sst and srk < rtol and sout < otol and all(m and int(m.group(1)) == 0 for m in said_s.values()),
      f"4-yr against 0.25-yr steps {ss:.2e} m (tol SPLIT_SAME_TOL={sst}); one rank against two {srk:.2e} m; "
      f"shipped against lake at 40 yr {sout:.2e} m; walks that ran out: " + ", ".join(m.group(1) if m else "NO REPORT" for m in said_s.values()))
ctol = float(os.environ["CLOSES_TOL"])
res = {}
for a in lake_arms + split_arms:
    L = RunLog(f"{W}/{a}.txt"); res[a] = L.last("budget_residual") / L.last("total_recharge_added")
check("CLOSES (the water budget closes)", all(abs(v) < ctol for v in res.values()),
      ", ".join(f"{a}: {v:.2e}" for a, v in res.items()) + f" (tol CLOSES_TOL={ctol})")
# ---- the scaled residual ----
def end(a): return tif(sorted(glob.glob(f"{W}/{a}_0*.tif"))[-1])
def its(a): return sum(int(x) for x in re.findall(r"iterations = (\d+)", open(f"{W}/{a}.err", errors="replace").read()))
rc = {a: int(open(f"{W}/{a}.rc").read()) for a in ("k2_on", "k2_off")}
said = "not converge" in open(f"{W}/k2_off.err", errors="replace").read()
check("TAKES (a stiff 20-yr step: the unscaled solve does not converge, the scaled one does)",
      rc["k2_on"] == 0 and rc["k2_off"] != 0 and said,
      f"conductivity 1e-2 m/s: scaled exit {rc['k2_on']} after {its('k2_on')} iterations; unscaled exit {rc['k2_off']} after "
      f"{its('k2_off')}, and says it did not converge: {said}")
rtol_root = float(os.environ["ROOT_TOL"])
root = apart(end("k3_on_t"), end("k3_off_t"))
check("ROOT (solved tightly, the scaled and the unscaled solve end on the same water table)", root < rtol_root,
      f"conductivity 1e-3 m/s: {root:.2e} m of stored water apart (tol ROOT_TOL={rtol_root}); the table spans "
      f"{end('k3_on_t')[mask].min():.1f} to {end('k3_on_t')[mask].max():.1f} m")
# ---- the default routing ----
def resolved(a):
    m = re.search(r"^  routing: (\S+)", open(f"{W}/{a}_prov/full_config.yaml").read(), re.M)
    return m.group(1) if m else None
same_as_stated = apart(end("dflt"), end("dt1"))
refused = int(open(f"{W}/dflt_fsm.rc").read()) != 0 and \
    "surface_water.routing must be STATED in this config, because of evaporation.et_iterated: true, stated" in \
    " ".join(open(f"{W}/dflt_fsm.err", errors="replace").read().split())
check("DEFAULT (no routing stated: in_solve, and the same answer; with et_iterated: true stated: refused, naming it)",
      resolved("dflt") == "in_solve" and same_as_stated == 0.0 and refused,
      f"no routing stated resolves to {resolved('dflt')}, {same_as_stated:.1e} m from the arm that states it; with "
      f"et_iterated: true stated the run is refused and names it: {refused}")
# ---- adaptive steps with a runoff split ----
ares, took = {}, {}
for a in ("adapt_sat", "adapt_dry"):
    L = RunLog(f"{W}/{a}.txt"); ares[a] = L.last("budget_residual") / L.last("total_recharge_added")
    took[a] = [(int(n), int(m)) for n, m in re.findall(r"adaptive dt: (\d+) steps \(\d+ rejected\) to cover \S+ s \(fixed would be (\d+)\)",
                                                        open(f"{W}/{a}.err", errors="replace").read())]
other = all(any(n != m for n, m in took[a]) for a in took)
asked = float(re.search(r"^    error_tol: (\S+)", open(f"{W}/adapt_dry.yaml").read(), re.M).group(1))
adry = [tif(f) for f in sorted(glob.glob(f"{W}/adapt_dry_0*.tif"))]
near = {k: apart(adry[k], snap["dry_rr"][k]) for k in (1, 2, 10)} if len(adry) == len(snap["dry_rr"]) else {0: float("inf")}
check("ADAPTIVE-NEAR (adaptive steps: within the error asked for of the 0.25-yr fixed arm, at 4, 8 and 40 yr)",
      max(near.values()) < asked,
      ", ".join(f"report {k}: {v:.2e}" for k, v in near.items()) + f" m of stored water (asked for error_tol={asked})")
check("ADAPTIVE (adaptive steps with a runoff split: the water budget closes)",
      all(abs(v) < ctol for v in ares.values()) and other,
      ", ".join(f"{a}: {v:.2e}" for a, v in ares.items()) + f" (tol CLOSES_TOL={ctol}); the runs took steps other than the "
      f"configured one: {other} (reports with another count of steps: " + ", ".join(f"{a} {sum(n != m for n, m in took[a])} of {len(took[a])}" for a in took) + ")")
# ---- a run split in two ----
def last(a): return rasterio.open(sorted(glob.glob(f"{W}/{a}_0*.tif"))[-1])
u, b, a = last("cont_u"), last("cont_b"), last("cont_a")
names = [u.descriptions[k] for k in range(u.count)]
worst = max(np.abs(u.read(k).astype(float) - b.read(k).astype(float)).max() for k in range(1, u.count + 1)) if u.count == b.count else float("inf")
moved = np.abs(a.read(1).astype(float) - u.read(1).astype(float))[mask].max()
check("CONTINUES (12 yr unbroken against 4 yr and then 8 yr from the snapshot: every band the same)",
      worst == 0.0 and "table_before" in names and moved > 1.0,
      f"largest difference in any of {u.count} bands {worst:.2e}; the snapshot carries table_before: {'table_before' in names}; "
      f"the table moves {moved:.2f} m after the split (it must move, or nothing is tested)")
print("PASS: the lakes followed in the solve are the same at every step and rank count" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE TESTS FAILED"; exit 1

#!/bin/bash
# COUPLING CONVERGENCE: impulse and continuous must agree in the dt -> 0 limit.
#
# WHY THIS EXISTS. surface_water.fsm_coupling picks HOW FillSpillMerge's result reaches the
# groundwater solve: `impulse` overwrites the step baseline with the post-FSM table, `continuous`
# carries FSM's per-cell volume change into the next step's recharge. These are two DISCRETISATIONS
# OF THE SAME PHYSICS -- instantaneous routing -- so they must converge to the same answer as the
# step shrinks. Nothing asserted that. It was assumed.
#
# It is worth asserting because the assumption was WRONG for a while and nobody noticed. The comment
# that justified making `continuous` the default recorded the symptom without recognising it:
#     "the gap GROWS with refinement instead of vanishing, because it is a difference in the physics
#      encoded, not a timing artifact"
# The growth was real. The reading was not: it was a DEFECT, not encoded physics. Under `continuous`
# the active-set obstacle was destroying water that the FSM delta was separately moving -- a double
# removal, fixed in 19ee097.
#
# SHOWN TO BITE, which is the only reason to trust it. Reverting 19ee097 and re-running, the gap
# GROWS on every column instead of shrinking:
#     stored_volume     3.771e-01 -> 4.711e-01 -> 5.168e-01   (x0.80, x0.91)
#     evap_removed      2.835e-02 -> 4.692e-02 -> 5.623e-02   (x0.60, x0.83)
#     surface_removed   2.456e+00 -> 2.656e+00 -> 2.756e+00   (x0.92, x0.96)
#     ocean_outflow     8.813e-02 -> 1.393e-01 -> 1.670e-01   (x0.63, x0.83)
# i.e. this test reproduces the exact signature the old comment recorded, and fails on it.
#
# What it does NOT catch, so nobody assumes otherwise: the rech_dt_scale double-scaling of the FSM
# delta (fixed in 69a0d0c) is INERT here by construction. Every arm is fixed-dt, so rech_dt_scale is
# exactly 1 and the bug cannot express itself. Re-introducing it changes nothing in this test --
# verified, not assumed. Catching that one needs a VARIABLE-dt arm; tests/dt_invariance and
# tests/budget_closure cover it.
#
# WHAT IT ASSERTS, and what it deliberately does not:
#   1. CONSERVATION  -- every run closes its own exact budget identity. This is the claim the model
#                       OWES, and it is asserted for BOTH couplings here because tests/dt_invariance
#                       is now scoped to impulse.
#   2. NON-VACUOUS   -- the couplings must actually DIFFER at the coarsest step, or convergence is
#                       trivially satisfied by two identical runs and this test proves nothing.
#   3. CONVERGES     -- the gap must shrink MONOTONICALLY under refinement, on every column. Stated
#                       without a rate, because a rate would be a number invented to fit.
#   4. FIRST ORDER   -- on the two LARGEST gaps (stored_volume, evap_removed) the gap must shrink by
#                       at least 1.5x per halving. Measured 2.58/2.58 and 2.15/1.77, so 1.5 carries
#                       margin. Not applied to the small-gap columns: ocean_outflow's first ratio is
#                       1.33, which is convergence but not a clean first order, and asserting 1.5
#                       there would be asserting more than the data shows.
#
# Usage:  tests/coupling_convergence/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }

FSMDIR=$(readlink -f ../fsm_consistency)
MLDIR=$(readlink -f ../multilake)
CASDIR=$(readlink -f ../fsm_cascade)
for d in "$FSMDIR" "$MLDIR" "$CASDIR"; do
    [[ -d "$d/inputs" ]] || ( cd "$d" && python3 make_inputs.py >/dev/null )
done
make_work cconv
PY="${PY:-python3}"
export OMP_NUM_THREADS=1

# THE CONFIG IS A FILE NOW (#83): tests/coupling_convergence/config.yaml. Every setting the run
# resolves to is stated there, and tests/config_identity.py enforces it (this suite is on
# unconditional since #79 Phase 5).
#
# collection.method: active_set is stated there as LOAD-BEARING: under `explicit`, continuous YIELDS
# to impulse, so every pair below would compare a run with itself and the convergence orders would be
# measuring nothing.
mkcfg() { # $1 stem, $2 routing, $3 dt, $4 report_interval, $5 inputs, $6 region   (ALL REQUIRED)
    local rt="${2:?mkcfg needs a routing: impulse or continuous -- it is the subject}"
    local dt="${3:?mkcfg needs a dt}"
    local ri="${4:?mkcfg needs a report_interval: it scales inversely with dt}"
    local inp="${5:?mkcfg needs an inputs dir}"
    local rg="${6:?mkcfg needs a region}"
    sed -e "s|@INPUTS@|$inp|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" \
        -e "s|@ROUTING@|$rt|g" -e "s|@ITERS@|$(coupling_iters_for "$rt")|g" -e "s|@DT@|$dt|g" -e "s|@REPORT@|$ri|g" -e "s|@REGION@|$rg|g" \
        config.yaml > "$WORK/$1.yaml"
}

echo "=== coupling convergence: impulse and continuous must agree as dt -> 0 ==="
echo "WTM binary: $WTM"
echo

# FIXED dt on every arm -- adaptive_dt is pinned false above. This is a refinement study, so the step
# has to be the thing being varied, not something the controller chooses. (An omitted adaptive_dt
# resolves to `auto` -> TRUE, which is how tests/dt_invariance lost its fixed-dt control arm.)
# THREE FIXTURES, because one was not enough. The original evidence for this default came entirely
# from `lake`, which is built around a filling depression -- the most favourable case for the coupling
# to matter, as task #43 itself flagged. Measured at a matched 8 yr, the coupling gap is 40-55x SMALLER
# on the other two, even though fsm_cascade moves NINE TIMES more surface water than lake does:
#     fixture       evap gap    stored gap   surface water moved (/recharge)
#     lake          5.428e-02   4.477e-02    9.760e-02
#     multilake     9.935e-04   1.008e-03    8.088e-02
#     cascade       1.345e-03   0.000e+00    8.505e-01
# So the size of the effect is NOT set by how much water FSM routes. It is specific to starting with a
# water table above the surface over a plateau, which is what `lake` does and the others do not.
fail=0
export WTM_COVERAGE_LOG="${WTM_COVERAGE_LOG:-$WORK/coverage.txt}"
for fixture in "lake:$FSMDIR/inputs:fsm_test" "multilake:$MLDIR/inputs:multilake" "cascade:$CASDIR/inputs:fsm_cascade"; do
IFS=: read -r fxname fxinp fxregion <<<"$fixture"
for spec in "1yr:31536000:2" "05yr:15768000:4" "025yr:7884000:8"; do
    IFS=: read -r tag dt ri <<<"$spec"
    for cp in impulse continuous; do
        stem="${fxname}_${tag}_${cp}"
        mkcfg "$stem" "$cp" "$dt" "$ri" "$fxinp" "$fxregion"; rm -f "$WORK/$stem.txt"
        if ! WTM_COVERAGE_TAG="coupling_convergence/$stem" "$WTM" "$WORK/$stem.yaml" \
                > "$WORK/$stem.log" 2>&1; then
            echo "  FAIL  RUN FAILED: $stem"; tail -3 "$WORK/$stem.log" | sed 's/^/        /'; fail=1
        # This suite's ENTIRE subject is the difference between the two couplings. If one silently
        # resolved to the other -- which the model does do, and announces, when the collector is
        # `explicit` -- every pair below would compare a run with itself and the convergence orders
        # would agree perfectly while measuring nothing (#24). Check against the fingerprint the model
        # writes, not against the config we think we wrote.
        elif ! expect_resolved "$WTM_COVERAGE_LOG" "coupling=$cp" >/dev/null 2>&1; then   # its own message is redundant with the one below
            echo "  FAIL  $stem asked for coupling=$cp but the run resolved otherwise:"
            command grep '^coverage ' "$WTM_COVERAGE_LOG" | tail -1 | sed 's/^/        /'
            fail=1
        fi
    done
done; done
[[ $fail -eq 0 ]] || { echo "COUPLING CONVERGENCE: FAILED (a run did not complete)"; exit 1; }

# PROMOTED 2026-09-22. These three were Python locals on ONE line inside the heredoc below, so
# #121's sweep could not see them and nine assertions printed bare literals no override could
# reach -- the single largest block of unlinked rows in the 2026-09-22 full run.
#
# SPREAD: 0   measured 2026-09-22 by repeat run after promotion.
# DERIVED, ONE-SIDED: worst |exact residual|/recharge measured 3.732e-12 .. 5.461e-08 across the
#   fixture x step grid, so the BINDING arm carries ~18x and the loosest ~2.7e5. The bound is sized
#   on the worst arm deliberately: the residual is a property of fixture AND step size, and this
#   suite exists to watch it shrink rather than to pin any one value.
CONSERVE_TOL="${CONSERVE_TOL:-1e-6}"
# SPREAD: 0   measured 2026-09-22 by repeat run after promotion.
# DERIVED, ONE-SIDED bite guard: the two couplings must still DIFFER at each step, or the
#   convergence claim is comparing a run with itself. The degenerate value is exactly 0.
GAP_MIN="${GAP_MIN:-1e-2}"
# SPREAD: 0   measured 2026-09-22 by repeat run after promotion.
# DERIVED, ONE-SIDED: first order in dt means the gap should shrink by 2x when dt halves. The bound
#   is 1.5x and NOT 2x, because the observed rate is contaminated by the O(dt^2) part of the error
#   at the coarse end -- demanding the asymptotic factor exactly would fail a correctly first-order
#   scheme. 1.5 admits first order while excluding a scheme that has stopped converging (1.0).
RATE_MIN="${RATE_MIN:-1.5}"
# IDENT_TOL: DERIVED, not chosen: ten times the tolerance each solve is asked for in water
# (solver.convergence.water_volume_tol in config.yaml, 1e-08), the same rule as RANKS_TOL in
# tests/lake_in_solve. The two couplings no longer agree to the bit on a spill-dominated fixture: the
# stored-volume gap on cascade reads 5.5e-13 of recharge (0 before 419c76e, which hands
# FillSpillMerge's change to the solve as a source, so continuous now reaches the sills through a
# solve whose tolerance is finite). What "identical" can mean is "to what the solves were asked for".
# Measured: 5.5e-13 in the main build, 5.0e-11 at the worst commit since 419c76e; the smallest real
# gap in this suite is 1e-3.
WVT=$(sed -n 's/^ *water_volume_tol: *\([0-9.eE+-]*\).*/\1/p' config.yaml | head -1)
[ -n "$WVT" ] || { echo "ERROR: could not read solver.convergence.water_volume_tol from config.yaml"; exit 1; }
IDENT_TOL="${IDENT_TOL:-$("${PY:-python3}" -c "print(10.0 * float('$WVT'))")}"
# SETTLED has NO bound of its own. Under `continuous` the recharge grid is debited by what the passes
# skimmed (3374ad7), so the accepted pass's solve has little left to shed, and column 12 holds only
# what the passes had not yet retired; under `impulse` the same column holds the whole of what was
# shed. So at every step length continuous must leave LESS in it than impulse sheds: a comparison of
# two measured numbers. If the grid stopped taking the skim, continuous would shed it in the solve
# as impulse does and the two would be alike. Measured, continuous against impulse, at 1, 0.5 and
# 0.25 yr: lake 1.7e-04 / 9.6e-02, 8.4e-05 / 1.0e-01, 2.0e-04 / 1.0e-01; cascade 2.0e-07 / 8.4e-01,
# 6.4e-07 / 8.4e-01, 6.8e-06 / 8.4e-01; multilake 2.9e-02 / 8.1e-02, 8.1e-03 / 6.8e-02,
# 6.9e-04 / 6.4e-02. (The agent that diagnosed this proposed a fixed 5e-3 at the finest step.)
CONSERVE_TOL="$CONSERVE_TOL" GAP_MIN="$GAP_MIN" RATE_MIN="$RATE_MIN" IDENT_TOL="$IDENT_TOL" \
  WORK="$WORK" TESTS="$(readlink -f ..)" "$PY" - <<'PYX' || fail=1
import os, sys
W = os.environ["WORK"]
TAGS = ["1yr", "05yr", "025yr"]                       # each half the previous
# COLUMNS BY NAME. This map used to be hand-written 0-based indices with the column number baked into
# each label, so a column inserted upstream would have shifted every entry onto its neighbour AND left
# the label confidently wrong. Built from the header the run wrote; tests/log_schema pins that header.
import glob
sys.path.insert(0, os.environ["TESTS"])
import wtm_log as LOG
I = LOG.index_map(sorted(glob.glob(f"{W}/*.txt"))[0])
NAME = {I[n]: f"{I[n] + 1} {lbl}" for n, lbl in
        (("total_loss_to_ocean", "loss_to_ocean"), ("total_surface_removed", "surface_removed"),
         ("total_ocean_outflow", "ocean_outflow"), ("stored_volume", "stored_volume"),
         ("total_evap_removed", "evap_removed"))}
RECH_COL, RESID_COL = I["total_recharge_added"], I["exact_budget_residual"]
TOL_CONSERVE = float(os.environ["CONSERVE_TOL"])   # derivations sit beside the shell defaults
MIN_GAP      = float(os.environ["GAP_MIN"])
MIN_RATE     = float(os.environ["RATE_MIN"])
IDENT_TOL    = float(os.environ["IDENT_TOL"])
# The exact budget identity does NOT close on multilake at the coarsest step: 1.802e-05 of recharge,
# BIT-IDENTICAL under both couplings, collapsing to 4.8e-10 when dt halves and 8.2e-11 at dt/4. It is
# therefore a property of that fixture at that step size, NOT of the coupling -- which is why this
# test found it and tests/budget_closure (a different fixture) never did. Held, not hidden. Task #52.
# WAS {("multilake", "1yr"): 1e-6} -- #52's arm, held as an expected failure. IT CLOSES NOW.
# Measured 2026-09-11: worst |exact residual|/recharge 1.735e-10 against the plain TOL_CONSERVE of
# 1e-6, a margin of ~5800x rather than a value scraping under a floor. The xfail guard reported it by
# failing on an UNEXPECTED PASS, which is what that guard is for. Promoted to a plain check.
XFAIL_CONSERVE = {}

# WHAT EACH FIXTURE IS ASKED TO SHOW. Deliberately different, because the fixtures behave
# differently and asserting one policy on all three would either be vacuous on two of them or
# claim a trend the data does not show on the third. Every number below is measured.
#
#   lake       the coupling MATTERS here (gap ~5e-2) and converges first order. Full policy.
#   cascade    spill-dominated. evap/surface_removed converge cleanly (x2.00, x1.97); storage and
#              ocean outflow are EXACTLY equal under both couplings, because the sills set them.
#   multilake  the gap is SMALL (~1e-3) and does NOT converge over this range (x0.91, x1.24). It is
#              held to a BOUND, not a trend. That non-convergence is an open observation, not a
#              known-good behaviour -- see task #48.
#
# COLUMN 12 (surface_removed, index 11) IS NOT COMPARED ACROSS THE COUPLINGS, because it does not
# count the same thing in the two (measured 2026-12-21, lake, 8 steps of 1 yr). Under impulse it is
# every step's skim, booked where the solve sheds it: 1.329e9 summed, equal step by step to what
# FillSpillMerge is handed (FSMLEDGER runoff_in 2.076e8, 2.026e8, 1.885e8, ...). Under continuous the
# grid is debited by that skim (3374ad7: recharge = recharge - skim + FSM), so the accepted pass sheds
# next to nothing: 2.3e6 summed, while FillSpillMerge is handed the same water (2.034e8, 1.897e8,
# 1.815e8, ... per step). The water moved is the same; one column counts it and the other does not.
# Comparing them asked a gross count against a net one, and the gap is a constant offset (cascade:
# 0.84 of recharge at every dt), which no refinement can shrink. What each coupling owes instead is
# asserted below: impulse DOES shed (non-vacuous), continuous leaves almost nothing for the accepted
# solve to shed (settled).
POLICY = {
    "lake":      {"nonvacuous": [13, 17], "converge": [13, 17, 12], "rate": [13, 17],
                  "shed": [11]},
    "cascade":   {"identical":  {13: IDENT_TOL, 12: 0.0}, "converge": [17], "rate": [17],
                  "shed": [11]},
    "multilake": {"bounded":    ([13, 17, 12], 5e-3), "shed": [11]},
}

# THE TABLE'S WATER, as this suite has always read it. Since 2026-12-24 the run log's stored_volume is the table
# of record's water plus what the table's leveling sent over a sill and the next step's solve will shed
# (water_in_transit): water owed to the next step, which only `continuous` has, because only it delivers
# FillSpillMerge's change one step late. This suite compares where the two couplings put the water on the table
# ("the sills set this"), so it takes the transit back out and reads what it read before. Measured on cascade
# (job 11066724): with the transit left in, IDENTICAL read 1.565e-07 of recharge, against 5.5e-13 before.
STORED, TRANSIT = I["stored_volume"], I.get("water_in_transit")
def last(stem):
    rows = [[float(x) for x in l.split()] for l in open(f"{W}/{stem}.txt")
            if l.split() and l.split()[0].isdigit() and len(l.split()) >= 23]
    if rows and TRANSIT is not None: rows[-1][STORED] -= rows[-1][TRANSIT]
    return rows[-1] if rows else None

fail = 0
for fx, pol in POLICY.items():
    runs = {(t, c): last(f"{fx}_{t}_{c}") for t in TAGS for c in ("impulse", "continuous")}
    if any(v is None for v in runs.values()):
        print(f"  FAIL  {fx}: a run produced no data rows"); fail = 1; continue
    print(f"-- fixture: {fx} --")

    # CONSERVATION -- both couplings, every step size, every fixture. The claim the model owes.
    # Reported PER STEP SIZE, not as a single worst-case, because on multilake it is the COARSEST
    # step that misbehaves and a single number would hide which.
    for t in TAGS:
        w = max(abs(runs[(t, c)][RESID_COL]) / (abs(runs[(t, c)][RECH_COL]) or 1.0) for c in ("impulse", "continuous"))
        xf = XFAIL_CONSERVE.get((fx, t))
        if xf is None:
            ok = w < TOL_CONSERVE
            fail |= not ok
            print(f"  {'PASS' if ok else 'FAIL'}  CONSERVATION  {t:<6} worst |exact residual|/recharge "
                  f"{w:.3e}  (tol CONSERVE_TOL={TOL_CONSERVE:.0e})")
        else:
            # Held as an EXPECTED failure with a floor, so it keeps a regression test rather than
            # being tuned away -- and so the suite FAILS the day it starts closing, which means the
            # defect is fixed and this arm must be promoted.
            still = w > xf
            fail |= not still
            print(f"  {'xfail' if still else 'FAIL '}   CONSERVATION  {t:<6} |exact residual|/recharge "
                  f"{w:.3e} -- KNOWN, task #52" +
                  ("" if still else f"  <-- NOW CLOSES (below {xf:.0e}): promote this arm"))

    gap = {c: [abs(runs[(t, 'impulse')][c] - runs[(t, 'continuous')][c]) /
               (abs(runs[(t, 'impulse')][RECH_COL]) or 1.0) for t in TAGS] for c in NAME}

    for c in pol.get("nonvacuous", []):
        ok = gap[c][0] > MIN_GAP
        fail |= not ok
        print(f"  {'PASS' if ok else 'FAIL'}  NON-VACUOUS   {NAME[c]:<20} gap at the coarsest dt "
              f"{gap[c][0]:.3e}  (min GAP_MIN={MIN_GAP:.0e}) -- else the couplings stopped differing here")

    for c, tol in pol.get("identical", {}).items():
        ok = max(gap[c]) <= tol
        fail |= not ok
        how = "EXACTLY" if tol == 0.0 else f"to {tol:.0e} of recharge"
        print(f"  {'PASS' if ok else 'FAIL'}  IDENTICAL     {NAME[c]:<20} both couplings agree {how} "
              f"at every dt (worst {max(gap[c]):.3e}) -- the sills set this, not the coupling")

    # SHED: the column the couplings count differently (see POLICY). Impulse must shed, or this
    # fixture no longer exercises the surface count at all; continuous must leave the accepted
    # pass little to shed once its passes have retired the skim, at the finest step.
    for c in pol.get("shed", []):
        imp = abs(runs[(TAGS[0], "impulse")][c]) / (abs(runs[(TAGS[0], "impulse")][RECH_COL]) or 1.0)
        ok = imp > MIN_GAP
        fail |= not ok
        print(f"  {'PASS' if ok else 'FAIL'}  SHED          {NAME[c]:<20} impulse sheds {imp:.3e} of "
              f"recharge at the coarsest dt  (min GAP_MIN={MIN_GAP:.0e}) -- else this column no longer shows the skim")
        frac = lambda tag, cpl: abs(runs[(tag, cpl)][c]) / (abs(runs[(tag, cpl)][RECH_COL]) or 1.0)
        pairs = [(frac(t, "continuous"), frac(t, "impulse")) for t in TAGS]
        ok = all(cn < im for cn, im in pairs)
        fail |= not ok
        print(f"  {'PASS' if ok else 'FAIL'}  SETTLED       {NAME[c]:<20} continuous leaves less than impulse sheds at every dt: "
              + ", ".join(f"{cn:.1e} < {im:.1e}" for cn, im in pairs) + "  -- the grid took the skim")

    for c in pol.get("converge", []):
        g = gap[c]
        ok = g[0] > g[1] > g[2]
        fail |= not ok
        print(f"  {'PASS' if ok else 'FAIL'}  CONVERGES     {NAME[c]:<20} "
              f"{g[0]:.3e} -> {g[1]:.3e} -> {g[2]:.3e}  (x{g[0]/g[1]:.2f}, x{g[1]/g[2]:.2f})")

    for c in pol.get("rate", []):
        g = gap[c]
        r1, r2 = g[0] / g[1], g[1] / g[2]
        ok = r1 >= MIN_RATE and r2 >= MIN_RATE
        fail |= not ok
        # THE BOUNDED VALUE GOES LAST. Written with the two ratios after the bound the parser found
        # no number before it at all and could not read the line; written with both before it, the
        # largest- and nearest-number rules disagree (2.15 vs 1.77). Only the worst ratio is
        # compared, so only the worst ratio precedes the bound.
        print(f"  {'PASS' if ok else 'FAIL'}  FIRST ORDER   {NAME[c]:<20} worst shrink per halving "
              f"{min(r1, r2):.2f}x (min RATE_MIN={MIN_RATE}) -- ratios x{r1:.2f}, x{r2:.2f}")

    if "bounded" in pol:
        cols, bound = pol["bounded"]
        for c in cols:
            g = gap[c]
            ok = max(g) < bound
            fail |= not ok
            print(f"  {'PASS' if ok else 'FAIL'}  BOUNDED       {NAME[c]:<20} "
                  f"{g[0]:.3e} -> {g[1]:.3e} -> {g[2]:.3e}  (worst < {bound:.0e}; NOT asserted to "
                  f"converge -- it does not, over this range)")
    print()

print("COUPLING CONVERGENCE: " + ("ALL PASSED" if not fail else "FAILED"))
sys.exit(1 if fail else 0)
PYX
# `exit $?` stood here and always exited 0: after `python ... || fail=1` the status in $? is that of
# the assignment, not of the checks (the same defect as tests/budget_step_ledger, found 2026-12-21).
exit "$fail"

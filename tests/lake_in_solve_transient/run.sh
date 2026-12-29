#!/usr/bin/env bash
# ASSUMES: run-type-equivalence, conservation, adaptive-dt, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# A TRANSIENT RUN WITH THE LAKES IN THE SOLVE: under model: fully_coupled, is a transient run with fixed inputs the
# equilibrium run, and does a run whose topography moves rebuild its lakes and keep its budget?
#
# WHY THIS SUITE EXISTS. tests/transient_fixed_inputs asks this of model: sequentially_coupled. Under the fully coupled model the
# per-report update of the inputs rebuilds the depression hierarchy and with it the lake network the solve runs the
# extended FSM on (WTM.cpp), and no fully coupled run in the tree was transient.
#
# The fixture and config are tests/transient_fixed_inputs' (tests/golden's transient fixture, a pit that moves from
# time ta to tb, adaptive steps, 8 yr), read and not changed, turned over per run to model: fully_coupled by
# tests/to_model.py, which drops the sequentially coupled model's own keys and states the fully coupled model's three. Arms:
#   trans_fixed   run.type transient, time_end = time_start: no input changes in time
#   equil         run.type equilibrium from the same starting table (named by its path)
#   trans_moving  run.type transient, the pit moving from ta to tb, adaptive steps (the config's); again on 4 ranks
#                 (trans_moving4)
#   moving_fx     the same at fixed 1-yr steps; again on 4 ranks (moving_fx4)
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   SAME    : trans_fixed and equil end on the same water table (stored water at every cell).
#   MOVES   : the guard. The network is built again at every report in both transient arms (the line "lakes in the
#             solve: N leaf depressions with M cells ..." is printed at each build); with the pit moving the
#             hierarchy it is built from is not the same at every build (the line differs), with the inputs fixed it
#             is; and the moving arm ends far from the fixed one. (1) the network built from the hierarchy; (2) the
#             line printed from it; (3) yes. The line counts leaves and cells, which this fixture's moving pit keeps,
#             so it is the whole line that is compared: it ends with a fingerprint of the network (every node, and
#             every leaf's cells in filling order with their ground: HierarchyCounts, src/extended_fsm_from_hierarchy.hpp),
#             which a pit that moves changes. (Until 2026-12-29 the builds were told apart by the line's count of
#             repeated entries in the hierarchy's lists, 106, 107 and 123 on this fixture, which went with those lists.)
#   CLOSES  : the budget closes on the transient arms, per report and at the end (with the pit moving to
#             tests/transient_fixed_inputs' bound, which is set for the moving pit); every step's ledger closes;
#             nothing DROPPED; no call of the extended FSM ran out.
#   RANKS   : the moving arm ends on the same table on 4 ranks as on 1, at fixed steps and with adaptive steps;
#             with adaptive steps it takes the same accepted steps (DTCOST, one line per accepted step).
#   ACROSS  : WHERE THE MECHANISM ACTS. With adaptive steps, the step taken across each move of the pit (the
#             first full solve after the network is built from another hierarchy) is accepted above the
#             controller's floor, the cells the extended FSM answers for are in the estimate's second part
#             (ncpl > 0), and the part that may reject the step (eint) is under the tolerance. (1) the
#             controller's verdict and the estimate's split; (2) DTTRACE accepted, dt, ncpl, eint; (3) yes.
#
# THE FAULT THIS SUITE FOUND, REPAIRED (2026-12-24; benchmark/minneopa/results.txt, 55). With adaptive steps the
# moving arm stopped at its first report after the pit had moved: "adaptive dt: step REJECTED at the floor --
# dt = 315.36 s ... The step error 0.71429 exceeds solver.time_step.error_tol 0.5". The table carried across the
# move holds, per cell, the water of the old ground: 10 m standing on the old pit, raised 2.5 m, and none on the
# new one, lowered 2.5 m. Inside the first instant of the next step the extended FSM levels the joined lake at about
# 100 m, so 32 cells jump about 2.5 m at any step length (dev 1.76 m at each, rms over 196 land cells 0.71429 at
# every dt from 4.7e+07 s down to 315 s), and the estimate charged that to the part that rejects. The cells the
# extended FSM answers for now form the estimate's second part, which withholds growth and does not reject. Was
# carried as an expected failure (KNOWN MOVING) until then.
#
#   PASSES ACROSS: WHERE THE PASS RULE ACTS (2026-12-25). Under the fully coupled model a step's second pass is decided by its
#             first pass's own exchange: the largest change of the recharge grid at one cell that pass 1 made,
#             against the grid the step was built with, by the test that stops the passes (WTM.cpp,
#             exchange_settled). At the step across each move of the pit, on every arm and rank count, pass 1 is
#             measured after a full solve, the step is decided by it (one pass when the change is under
#             surface_water.coupling.tolerance, more when it is not), and 1 rank and 4 decide alike. (1) pass 1's
#             change of the recharge grid and the decision on it; (2) COUPLINGPASS pass=1 and the step's later
#             passes; (3) yes. THE EXCHANGE THERE IS NOT ABOVE THE TOLERANCE, which this check was first written
#             to guard (2026-12-25, job 11076259): a full first pass changes the grid by 0 to 7.1e-14 m at the
#             step across each move. The 1.18e-02 m that 4 ranks' second pass found there before was found after a
#             LOOSE first pass (DTTRACE loose=1), which is not what a full pass finds. The above-the-tolerance
#             side of the rule is asserted in tests/lake_in_solve_ranks (PASS RULE), where it acts.
#   PASSES  : the moving arms take the same passes on 4 ranks as on 1, step by step. Not by rounding: every decision
#             is taken on a pass-1 change printed here against the tolerance, eleven orders of magnitude below it.
#   SETTLED AT ONE PASS: every step whose first pass was a full solve with a change under the tolerance is
#             accepted at that pass (COUPLINGACCEPT passes=1), on 1 rank and on 4; and there are such steps on
#             every arm (the guard). (1) the stop at pass 1; (2) COUPLINGPASS pass=1 and COUPLINGACCEPT; (3) yes.
#   LINKS   : on 4 ranks, the water received across rank links is the water sent at every step (LINKTRACE).
#
# THE FAULT THESE REPLACE (KNOWN PASSES, carried 2026-12-24 to 2026-12-25). With adaptive steps the moving arm took
# the same accepted steps on 4 ranks as on 1 and ended on the same table, but not the same coupling passes (18
# against 16 on job 11068228): whether a step iterated was decided before it, by any owed water at all from the step
# before (coupling_carrier_is_nonzero, a test against exact zero), and after the first step 16 cells held 1.42e-14 m
# of owed water on 1 rank and none on 4 (after the second, the other way round; WTM_ESTDUMP, job 11068437). So at the
# step across the first move 4 ranks iterated (its second pass moved the grid by 1.18e-02 m at one cell) and 1 rank
# did not. The pass counts are printed as information here, not asserted (see PASSES ACROSS for what is asserted).
#
# SHOWN TO BITE 2026-12-24, on Agate, by breaks put one at a time into a throwaway build of the same commit, never
# committed (each switched on by an environment variable, WTM_BITE_*). Without a break the build passes.
#   evaporation booked x(1 + 1e-5): CLOSES fails (1.6e-06 with the inputs fixed; every step's ledger 3.3e-06; the
#     moving arms' 3.3e-06 is under their bound of 1e-4), job 11057680.
#   the repair reverted (the build of master dea17d66): trans_moving stops at the floor, so the suite stops with
#     RUN FAILED (results.txt, 55).
#   NOT SHOWN TO BITE here: SAME and RANKS (no break that parts the run types or the ranks on this one-unit fixture
#   was built). MOVES is a guard: the arm with the inputs fixed builds 5 networks of 1 kind (job 11057668), so a
#   pit that did not move would fail it.
#
# Usage:  tests/lake_in_solve_transient/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
INPUTS=$(readlink -f ../golden/inputs); TF=$(readlink -f ../transient_fixed_inputs)
[[ -f "$INPUTS/transient_test_ta_topography.tif" ]] || (cd ../golden && python3 make_transient_inputs.py >/dev/null)
make_work lakeinsolvetrans
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
FIXED='s|^    mode: adaptive.*|    mode: fixed   # this arm: fixed 1-yr steps|'
run_arm() { # $1 stem, $2 run type, $3 initial water table, $4 time_end, $5 ranks, $6 adaptive|fixed
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@RUNTYPE@|$2|" -e "s|@IWT@|$3|" -e "s|@TEND@|$4|" \
      -e "s|^  rank_cut: equal.*|  rank_cut: work   # the default, as in every suite of the lakes in the solve (tests/CONFIG_BASELINE.md)|" \
      -e "s|^    budget: false|    budget: true   # the per-step ledger, read by CLOSES|" \
      -e "s|^    dt: false|    dt: true   # the step trace, read by ACROSS and RANKS|" "$TF/config.yaml" \
    | python3 ../to_model.py fully_coupled \
        "surface_water.coupling.tolerance_share=0.1   # the default (tests/CONFIG_BASELINE.md): a share of the accuracy the run asks for" \
        "dev.lake_owners=cells   # the default" "dev.lake_clocks_from=58   # the default" "dev.scaled_residual=true   # the default" > "$WORK/$1.yaml" || exit 2
  if [ "$6" = fixed ]; then   # the controller's keys go with the controller
    sed -i -e "$FIXED" -e '/^    dt_min:/,/^                        # See benchmark/d' -e '/^    grow:/d' -e '/^    shrink:/d' \
           -e 's|^    dt: true   # the step trace.*|    dt: false   # the step trace is the controller'"'"'s, and a fixed step has none|' \
           -e 's|^    error_tol: 0.5.*|    error_tol: 0.1   # the value resolved under mode: fixed; no controller branch runs|' \
           -e '/^    max_retries:/d' -e '/^    norm:/d' "$WORK/$1.yaml"
  fi
  grep -q "^model: fully_coupled" "$WORK/$1.yaml" && grep -q "^  lake_owners: cells" "$WORK/$1.yaml" && grep -q "^  rank_cut: work" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  if [ "$5" -gt 1 ]; then $MPIRUN -n "$5" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi
  echo $? > "$WORK/$1.rc"
}
must() { run_arm "$@"; [ "$(cat "$WORK/$1.rc")" = 0 ] || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }; }
echo "=== a transient run with the lakes in the solve: fixed inputs the equilibrium run; a moving pit rebuilt and conserved? ==="
must    trans_fixed  transient   supplied ta 1 adaptive
must    equil        equilibrium "'$INPUTS/transient_test_ta_wtd.tif'" ta 1 adaptive
must    trans_moving transient   supplied tb 1 adaptive
must    trans_moving4 transient  supplied tb 4 adaptive
must    moving_fx    transient   supplied tb 1 fixed
must    moving_fx4   transient   supplied tb 4 fixed

# TOLERANCES (proposals), measured 2026-12-24 (Agate, job 11057429). SAME_TOL: tests/transient_fixed_inputs' (measured
# 0.0). CLOSES_TOL: tests/lake_in_solve's, at the end and per report, inputs fixed (3.9e-10). MOVING_CLOSES_TOL:
# tests/transient_fixed_inputs' CLOSES_TOL, with the pit moving (2.4e-07; the coupling there measured 4.8e-08).
# RESID_TOL, STATE_EPS_MAX: tests/budget_step_ledger's (1.8e-09, 0 eps). RANKS_TOL: tests/lake_in_solve_ranks' (9.0e-10).
# LINKS_TOL: tests/lake_in_solve_ranks' (the model's LINK_ROUNDING).
export SAME_TOL=1e-9 CLOSES_TOL=1e-8 MOVING_CLOSES_TOL=1e-4 RESID_TOL=1e-6 STATE_EPS_MAX=1048576 RANKS_TOL=1e-7 LINKS_TOL=1e-12
INPUTS="$INPUTS" WORK="$WORK" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
from wtm_log import RunLog
import wtm_volume as VOL
W, I = os.environ["WORK"], os.environ["INPUTS"]
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def tif(path):
    with rasterio.open(path) as s: return s.read(1).astype(np.float64)
final = lambda stem: tif(VOL.latest_output(f"{W}/{stem}_"))
mask = tif(f"{I}/transient_test_ta_mask.tif") > 0
poro = tif(f"{I}/transient_test_porosity.tif")
apart = lambda a, b: float(np.abs(VOL.volume_diff(a, b, poro, taper=True))[mask].max())
arms = ["trans_fixed", "equil", "trans_moving", "trans_moving4", "moving_fx", "moving_fx4"]
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
d = apart(final("trans_fixed"), final("equil"))
st = float(os.environ["SAME_TOL"])
check("SAME (fixed inputs: transient and equilibrium end on the same water table)", d < st, f"{d:.2e} m of stored water (tol SAME_TOL={st})")
NET = re.compile(r"lakes in the solve: (\d+) leaf depressions with (\d+) cells, (\d+) depressions formed by merging")
LINE = re.compile(r"lakes in the solve: \d+ leaf depressions with .*")
builds = {a: LINE.findall(err[a]) for a in arms}
far = apart(final("moving_fx"), final("trans_fixed"))
check("MOVES (the network is built at every report; from another hierarchy each time only when the pit moves; the moving arm ends elsewhere)",
      len(builds["moving_fx"]) > 1 and len(set(builds["moving_fx"])) > 1 and len(set(builds["trans_moving"])) > 1
      and len(set(builds["trans_fixed"])) == 1 and far > 1.0,
      f"builds: inputs fixed {len(builds['trans_fixed'])} ({len(set(builds['trans_fixed']))} different), pit moving {len(builds['moving_fx'])} "
      f"({len(set(builds['moving_fx']))} different); the moving arm ends {far:.2f} m of water from the fixed one")
ct, rs, se = float(os.environ["CLOSES_TOL"]), float(os.environ["RESID_TOL"]), float(os.environ["STATE_EPS_MAX"])
mct = float(os.environ["MOVING_CLOSES_TOL"])
EPS = sys.float_info.epsilon
cyc, res, sta = {}, 0.0, 0.0
for a in ("trans_fixed", "trans_moving", "trans_moving4", "moving_fx", "moving_fx4"):
    L = RunLog(f"{W}/{a}.txt"); R, B = L.col("total_recharge_added"), L.col("budget_residual")
    cyc[a] = max([abs(B[-1]) / R[-1]] + [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))])
    for l in err[a].splitlines():
        if l.startswith("BUDGETTRACE"):
            x = {k: float(v) for k, v in (t.split("=") for t in l.split()[1:])}
            res = max(res, abs(x["d_resid"]) / abs(x["d_rech"])); sta = max(sta, abs(x["d_stor_acc"] - x["d_stor_state"]) / abs(x["d_rech"]) / EPS)
EFSM = re.compile(r"calls that ran out of their event guard: (\d+)")
ran = [int(m) for a in arms for m in EFSM.findall(err[a])]
check("CLOSES (both transient arms: every report and the end; every step's ledger; nothing DROPPED; no call of the extended FSM ran out)",
      cyc["trans_fixed"] < ct and all(cyc[a] < mct for a in ("trans_moving", "trans_moving4", "moving_fx", "moving_fx4")) and res < rs and sta < se and not any("DROPPED" in e for e in err.values()) and ran and max(ran) == 0
      and all("BUDGETTRACE" in err[a] for a in arms),
      ", ".join(f"{a}: {v:.1e}" for a, v in cyc.items()) + f" (tol CLOSES_TOL={ct} fixed, MOVING_CLOSES_TOL={mct} moving); steps: |d_resid|/d_rech {res:.1e} (tol {rs}), "
      f"|acc - state| {sta:.3g} eps (tol {se:.3g}); BUDGETTRACE lines read: {sum(e.count('BUDGETTRACE') for e in err.values())}")
rt = float(os.environ["RANKS_TOL"])
def kv(l): return {k: float(v) for k, v in (t.split("=", 1) for t in l.split()[1:] if "=" in t)}
STEP = re.compile(r"DTTRACE .*")   # searched, not matched: a progress bar on stderr may share the line
trace = {a: [kv(m.group(0)) for m in STEP.finditer(err[a])] for a in ("trans_moving", "trans_moving4")}
steps = {a: [kv(m.group(0))["dt"] for m in re.finditer(r"DTCOST [^\n]*", err[a])] for a in ("trans_moving", "trans_moving4")}   # one per accepted step
same_steps = len(steps["trans_moving"]) == len(steps["trans_moving4"]) > 0 and all(
    abs(x - y) <= 1e-9 * y for x, y in zip(steps["trans_moving4"], steps["trans_moving"]))
rk = {"fixed": apart(final("moving_fx4"), final("moving_fx")), "adaptive": apart(final("trans_moving4"), final("trans_moving"))}
check("RANKS (the moving arm: 4 ranks end on the 1-rank table, at fixed steps and with adaptive steps; adaptive: the same accepted steps)",
      all(v < rt for v in rk.values()) and same_steps,
      ", ".join(f"{k}: {v:.1e} m" for k, v in rk.items()) + f" (tol RANKS_TOL={rt}); adaptive: {len(steps['trans_moving4'])} accepted steps "
      f"on 4 ranks against {len(steps['trans_moving'])}, the same lengths: {same_steps}")
# ---- PASSES ACROSS and SETTLED AT ONE PASS (the pass rule; see the header) ----
moving = ("trans_moving", "trans_moving4", "moving_fx", "moving_fx4")
# The coupling tolerance each arm ran with, in m of water: the share's resolution, as the run printed it.
ctol = {a: float(re.search(r"= ([0-9.eE+-]+) m of water at one cell, the coupling tolerance", err[a]).group(1)) for a in moving}
EV = re.compile(r"lakes in the solve: \d+ leaf depressions with [^\n]*|BUDGETTRACE step=\d+|COUPLINGPASS [^\n]*|COUPLINGACCEPT [^\n]*")
across_steps, pass1, later, accept = {}, {}, {}, {}
for a in moving:
    done, net, xs, p1, p2, acc = 0, None, [], {}, set(), {}
    for m in EV.finditer(err[a]):
        l = m.group(0)
        if l.startswith("lakes"):
            if net is not None and l != net: xs.append(done + 1)   # the next step solved is the step across the move
            net = l
        elif l.startswith("BUDGETTRACE"): done = int(l.split("=")[1])
        else:
            x = kv(l)
            if l.startswith("COUPLINGACCEPT"): acc[int(x["step"])] = int(x["passes"])
            elif int(x["pass"]) == 1: p1[int(x["step"])] = x   # the last attempt's first pass
            else: p2.add(int(x["step"]))
    across_steps[a], pass1[a], later[a], accept[a] = xs, p1, p2, acc
def across_detail(a):
    return ", ".join(f"step {n}: pass-1 change " + (f"{pass1[a][n]['max_cell_change']:.3e}" if n in pass1[a] else "NOT MEASURED")
                     + f", {'iterated' if n in later[a] else 'ONE PASS'}" for n in across_steps[a])
decided = lambda a, n: n in pass1[a] and pass1[a][n]["full_solve"] == 1 and (n in later[a]) == (pass1[a][n]["max_cell_change"] >= ctol[a])
alike = all(across_steps[x] == across_steps[y] and all((n in later[x]) == (n in later[y]) for n in across_steps[x])
            for x, y in (("trans_moving", "trans_moving4"), ("moving_fx", "moving_fx4")))
check("PASSES ACROSS (at the step across each move of the pit, pass 1 is a full solve and measured, the step is decided by its change against the coupling tolerance, and 1 rank and 4 decide alike)",
      all(across_steps[a] and all(decided(a, n) for n in across_steps[a]) for a in moving) and alike,
      "; ".join(f"{a} (tol {ctol[a]:g}): {across_detail(a)}" for a in moving) + f"; 1 rank and 4 alike: {alike}")
settled = {a: [n for n, x in pass1[a].items() if x["full_solve"] == 1 and x["max_cell_change"] < ctol[a]] for a in moving}
check("SETTLED AT ONE PASS (every step whose first pass was full and changed the grid by less than the tolerance is accepted at that pass; there are such steps on every arm)",
      all(settled[a] and all(accept[a].get(n) == 1 for n in settled[a]) for a in moving),
      "; ".join(f"{a}: {len(settled[a])} such steps, accepted at one pass {sum(accept[a].get(n) == 1 for n in settled[a])}, "
                f"largest pass-1 change accepted {max([pass1[a][n]['max_cell_change'] for n in settled[a]], default=0):.3e}" for a in moving))
LT = float(os.environ["LINKS_TOL"])
link_apart = {}
for a in ("trans_moving4", "moving_fx4"):
    rows = [kv(l) for l in err[a].splitlines() if l.startswith("LINKTRACE")]
    link_apart[a] = (len(rows), max([abs(r["sent"] - r["received"]) / r["sent"] for r in rows if r["sent"] > 0], default=0.0))
check("LINKS (4 ranks: the water received across rank links is the water sent, at every step)",
      all(n > 0 and v <= LT for n, v in link_apart.values()),
      ", ".join(f"{a}: {n} steps, largest |sent - received| / sent {v:.1e}" for a, (n, v) in link_apart.items()) + f" (tol LINKS_TOL={LT})")
same_passes = all(accept[x] and accept[x] == accept[y] for x, y in (("trans_moving", "trans_moving4"), ("moving_fx", "moving_fx4")))
check("PASSES (the moving arms: the same coupling passes, step by step, on 4 ranks as on 1)", same_passes,
      "; ".join(f"{a}: {len(accept[a])} steps, {sum(accept[a].values())} passes, by step {' '.join(f'{n}:{p}' for n, p in sorted(accept[a].items()))}, "
                f"largest pass-1 change {max([x['max_cell_change'] for x in pass1[a].values()], default=float('nan')):.3e} m (tol {ctol[a]:g})" for a in moving))
# ACROSS: the first full solve after each build of the network from another hierarchy than the one before it
dt_min, across, prev = 315.36, [], None
for m in re.finditer(r"lakes in the solve: \d+ leaf depressions with [^\n]*|DTTRACE [^\n]*", err["trans_moving"]):
    l = m.group(0)
    if l.startswith("lakes"):
        if prev is not None and l != prev: across.append(None)   # a move: the next full solve is the step across it
        prev = l
    elif across and across[-1] is None:
        x = kv(l)
        if x["loose"] == 0: across[-1] = x
crossed = [x for x in across if x is not None]
check("ACROSS (adaptive steps: the step across each move is accepted above the floor, the extended FSM's cells in the second part, the other part under the tolerance)",
      len(across) >= 2 and len(crossed) == len(across)
      and all(x["accepted"] == 1 and x["dt"] > dt_min and x["ncpl"] > 0 and x["eint"] < x["tol"] for x in crossed),
      f"{len(across)} moves; " + "; ".join(f"dt {x['dt']:.4g} s accepted {int(x['accepted'])}, second part {int(x['ncpl'])} of {int(x['nest'])} cells "
                                            f"est {x['ecpl']:.3g}, other part {x['eint']:.3g} (tol {x['tol']:g})" for x in crossed))
print("PASS: a transient run with the lakes in the solve is the equilibrium run when nothing moves, and keeps its books when the pit moves" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE TRANSIENT TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE TRANSIENT TESTS FAILED"; exit 1

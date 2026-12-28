#!/usr/bin/env bash
# ASSUMES: adaptive-dt, rank-invariance, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# THE ADAPTIVE CONTROLLER WITH THE LAKES IN THE SOLVE: with model: fully_coupled and adaptive steps (the default
# pair), does the controller take the same steps on 1 and 4 ranks, and keep its step size across a report?
#
# WHY THIS SUITE EXISTS. tests/xrank_adaptive and tests/report_boundary_dt ask these of the FillSpillMerge
# coupling. Under the fully coupled model the error estimate no longer leaves out the cells FillSpillMerge changed, and the
# extended FSM is inside every evaluation, so the step sequence across ranks is a fresh claim there.
#
# The fixture: tests/lake_in_solve_ranks' (a field of pits in chains filling and spilling, lake units and
# overflow links that cross ranks), its config, with adaptive steps as tests/lake_in_solve states them and
# the trace of every step (output.trace: dt). Arms, 12 yr each, one report per 2 yr: 1 rank; 2, 4 and 6 ranks
# under the default cut (work); 4 ranks under PETSc's equal cut; 4 ranks with the lake units given out by
# catchment; and 1 rank with a single report.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   TOOK     : the controller changed the step (accepted steps of more than one size), or nothing is tested.
#   SEQUENCE : the accepted steps are the same on every rank count and cut as on 1 rank: the same number of
#              passes (DTTRACE lines), and each accepted step's size within SEQ_TOL. (1) the controller's dt;
#              (2) the DTTRACE lines the loop prints from it; (3) yes.
#   ESTIMATE : each full solve's error estimate (est, and its parts eint and ecpl) is the 1-rank one: the
#              difference within SEQ_TOL of the larger of the estimate and the step tolerance (an estimate far
#              below the tolerance decides nothing, and is compared at the tolerance's scale). A full solve is
#              where the estimate rejects a step or sizes the next one; a loose pass only asks for a full one
#              and is reported, not held. (1) the estimate the controller reads; (2) DTTRACE est/eint/ecpl,
#              printed from it; (3) yes.
#   SPLIT    : WHERE THE MECHANISM ACTS. The estimate splits the land cells into a part that may reject a step
#              and a part that may only withhold growth; that split is the same set on every rank count, at
#              every full solve. (1) the split; (2) DTTRACE nest (all cells) and ncpl (the second part), its
#              sizes; (3) the counts of the set, not the set: a count that agrees could hide two sets of one
#              size, a count that differs cannot hide anything.
#   AGREE    : and the final water table is the same, to RANKS_TOL (tests/lake_in_solve_ranks').
#   BOOKS    : and the budget's columns are the same at every report (tests/lake_in_solve_ranks' BOOKS): the table
#              alone does not show water lost on its way between ranks into a lake that is full.
#   CARRIES  : after a step cut short at a report end, the next step is the size the controller asked for
#              before the cut (or the report's length). (1) the carried size; (2) DTCARRY and DTTRACE; (3) yes.
#   SURFACE  : at error_tol 0.01, a coupling pass hands the next NOTHING, on 1 and 4 ranks: the placement is 0.0 at
#              every cell of every pass that another follows, and the recharge grid the next pass solves with is the
#              one the step was built with, its change at every pass 0.0 at every cell. EXACTLY ZERO, no tolerance:
#              since 99d05143 (2026-12-25) and 6d0bc210 (2026-12-26) the fully coupled model's coupling (couple_from_the_solve,
#              WTM.cpp) routes nothing between passes, writes the placement as zeros, and leaves the grid as built,
#              so both are copies of zero and of the same doubles. A change that puts any water between passes
#              again, however little, fails here. The passes handed on are the same on 1 and 4 ranks, and at least
#              one is (the guard: the first step's loose pass is followed by a full one).
#              (1) the placement (g_flow.P) and the recharge grid (rech_source); (2) WTM_PLACEMENT_DUMP, printed
#              from the first, and COUPLINGPASS max_cell_change (output.trace.budget), recharge_grid_residual's
#              largest change of the second at one cell; (3) yes, both.
#              UNTIL 2026-12-26 this compared the water handed on between 1 and 4 ranks, to 1e-8 m: a cell's yield
#              climbs to 1 inside the last solver.smoothing.storativity_surface below ground and meets standing
#              water without a jump; until 2026-12-24 it jumped there from (1 + porosity) / 2 to 1, the solve's
#              scaling jumped with it, and rounding decided on which side a cell at the surface fell (1.22e-02 m
#              apart on master before the taper, 2.56e-13 m with it). With nothing handed on there is nothing to
#              part; AGREE and BOOKS hold the ranks' answer.
#   STEPS    : six reports cost at most STEPS_PER_CUT more steps per extra report than one report.
#
# THE FAULT THIS SUITE FOUND, REPAIRED (2026-12-24; benchmark/minneopa/results.txt, 55). Until then the estimate
# differed between 1 and 4 ranks by up to 1.1e-01 (relative), its integrator part by 3.0e-01, with the solution
# the same to 2e-10: the split of the cells was made by the coupling's running total over the step's passes, and a
# loose pass, whose iterate differs between rank counts by up to 0.138 m, had put 7.06e-09 m at 56 lake cells on
# 1 rank and 2.26e-10 m on 4, either side of the 1e-9 m bound (200 cells in the second part against 144). The
# cells the extended FSM answers for now form that part (src/transient_groundwater.cpp, the estimate). Was carried as
# an expected failure (KNOWN ESTIMATE) until then.
#
# SHOWN TO BITE 2026-12-24, on Agate, by breaks put one at a time into a throwaway build of the same commit, never
# committed (each switched on by an environment variable, WTM_BITE_*). Without a break the build passes.
#   what a rank receives over an overflow link x0.9: BOOKS fails (3.2e-02 by cells, 8.7e-03 by catchment), job
#     11057726. SEQUENCE and AGREE do not: the lakes that receive across the links are full, and the steps and the
#     table come out the same (which is why BOOKS was added). The estimate moved further apart then (1.9e-01).
#   ESTIMATE and SPLIT, with the repair reverted (the build of master dea17d66): BEFORE THE REPAIR column below.
#   SURFACE as rewritten 2026-12-26 (exact zeros), on Agate: the build of checks-zero ab971fd1 passes it (job 11266541:
#     cells placed 0; 40 and 40 passes measured, the grid moved at 0). With a hand-off of 1e-9 m between passes, a
#     thousandth of the coupling tolerance (the placement set to 1e-9 m at every land cell in couple_from_the_solve
#     and added to the recharge grid; WTM_BITE_HANDOFF in a throwaway build) it fails: 1828 cells placed, the grid
#     moved at 80 of 80 passes by 1.000e-09 m (job 11266543), while AGREE and BOOKS do not see it (0.0e+00). Without
#     the variable that build gives the clean build's table bit for bit (job 11266545).
#   NOT SHOWN TO BITE here: CARRIES and STEPS (no break of the carry was built; tests/report_boundary_dt bites the
#   same checks under the coupling), TOOK (a guard).
#
# Usage:  tests/lake_in_solve_adaptive/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
CH=$(readlink -f ../lake_in_solve_ranks)
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
make_work lakeadaptive
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    max_retries: 15\n    norm: rms|'
TOL_LINE=""; SHARE_LINE=""             # the SURFACE arms state their own error_tol; the others keep the fixture's
run_arm() { # $1 stem, $2 ranks, $3 dev.lake_owners, $4 report interval in nominal 1-yr steps, $5 parallel.rank_cut
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|$3|" -e "s|@CUT@|${5:-work}|" \
      -e "s|^  report_interval: \"2\".*|  report_interval: \"$4\"|" -e "$ADAPT" -e "$TOL_LINE" -e "$SHARE_LINE" \
      -e "s|^    dt: false|    dt: true   # LOAD-BEARING: DTTRACE and DTCARRY are what this suite reads|" "$CH/config.yaml" > "$WORK/$1.yaml"
  grep -q "^    dt: true" "$WORK/$1.yaml" && grep -q "^    mode: adaptive" "$WORK/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
  if [ "$2" -gt 1 ]; then $MPIRUN -n "$2" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== the adaptive controller with the lakes in the solve: the same steps on every rank count, and carried across a report? ==="
run_arm a1   1 cells     2
run_arm a2   2 cells     2
run_arm a4   4 cells     2
run_arm a4e  4 cells     2  equal
run_arm a4c  4 catchment 2
run_arm a6   6 cells     2
run_arm one  1 cells     12
TOL_LINE='s|^    error_tol: .*|    error_tol: 0.01   # LOAD-BEARING: where the rank counts parted most before the taper|'
SHARE_LINE='s|^    tolerance_share: .*|    tolerance_share: 1e-4   # x error_tol (0.01 m) = 1e-6 m of water, as the fixture asks for|'
for n in 1 4; do
  export WTM_PLACEMENT_DUMP="$WORK/s$n.placed"; run_arm s$n $n cells 2
  grep -q "^    error_tol: 0.01 " "$WORK/s$n.yaml" && grep -q "^    tolerance_share: 1e-4 " "$WORK/s$n.yaml" || { echo "SETUP FAILED: s$n"; exit 2; }
done
unset WTM_PLACEMENT_DUMP

# TOLERANCES (proposals). SEQ_TOL: tests/xrank_adaptive's relative bound on each step's size and estimate. RANKS_TOL:
# tests/lake_in_solve_ranks'. STEPS_PER_CUT: tests/report_boundary_dt's. Measured 2026-12-24 (Agate, job 11057020): dt 0.0,
# AGREE 0.0 m, CARRIES 0.0, STEPS 4 extra over 5 extra reports. ESTIMATE and SPLIT: see MEASURED below the checks.
export SEQ_TOL=1e-4 RANKS_TOL=1e-7 STEPS_PER_CUT=2 REPORT_SECONDS=63072000 BOOKS_TOL=1e-9
# SURFACE has no tolerance: it asks for exact zeros (see the header). SURFACE_TOL, 1e-8 m, was its bound on the
# difference between 1 and 4 ranks until 2026-12-26.
WORK="$WORK" CH="$CH" "$PY" - <<'PY'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
import wtm_volume as VOL
W, CH = os.environ["WORK"], os.environ["CH"]
ARMS = ("a2", "a4", "a4e", "a4c", "a6")   # each against a1
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}")
    ok = ok and bool(cond)
def lines(a): return open(f"{W}/{a}.err", errors="replace").read().splitlines()
def kv(l): return {k: v for k, v in (t.split("=", 1) for t in l.split()[1:] if "=" in t)}
def trace(a):   # every pass, in order; searched, not matched: a progress bar on stderr may share the line
    return [{k: float(v) for k, v in kv(m.group(0)).items()} for m in re.finditer(r"DTTRACE [^\n]*", open(f"{W}/{a}.err", errors="replace").read())]
def accepted(a): return [x for x in trace(a) if x["accepted"] == 1]
seq = {a: accepted(a) for a in ("a1",) + ARMS + ("one",)}
passes = {a: trace(a) for a in ("a1",) + ARMS}
sizes = sorted(set(round(s["dt"]) for s in seq["a1"]))
check("TOOK (the controller changed the step)", len(seq["a1"]) > 0 and len(sizes) > 1,
      f"{len(seq['a1'])} accepted steps on 1 rank, of {len(sizes)} sizes from {sizes[0] if sizes else 0} to {sizes[-1] if sizes else 0} s")
tol = float(os.environ["SEQ_TOL"])
def worst(a, k):
    return max((abs(x[k] - y[k]) / abs(y[k]) for x, y in zip(seq[a], seq["a1"]) if y[k] != 0), default=float("inf"))
same_n = {a: len(seq[a]) == len(seq["a1"]) and len(passes[a]) == len(passes["a1"]) for a in ARMS}
check("SEQUENCE (2, 4 and 6 ranks, the equal cut and the catchment owners take the 1-rank steps)",
      all(same_n.values()) and all(worst(a, "dt") < tol for a in ARMS),
      ", ".join(f"{a}: {len(seq[a])} steps ({len(passes[a])} passes) against {len(seq['a1'])} ({len(passes['a1'])}), dt {worst(a, 'dt'):.1e}"
                for a in ARMS) + f" (tol SEQ_TOL={tol})")
def est_worst(a, full):   # worst |difference| / max(|1-rank value|, step tolerance) of est, eint, ecpl over the paired passes
    w = [0.0, 0.0, 0.0]
    for x, y in zip(passes[a], passes["a1"]):
        if (y["loose"] == 0) != full: continue
        for k, q in enumerate(("est", "eint", "ecpl")):
            w[k] = max(w[k], abs(x[q] - y[q]) / max(abs(y[q]), y["tol"]))
    return w
full = {a: est_worst(a, True) for a in ARMS}
check("ESTIMATE (every full solve's estimate and its two parts are the 1-rank ones)",
      all(same_n.values()) and all(max(w) < tol for w in full.values()),
      ", ".join(f"{a}: est {w[0]:.1e}, eint {w[1]:.1e}, ecpl {w[2]:.1e}" for a, w in full.items())
      + f" (|difference| / max(|estimate|, error_tol); tol SEQ_TOL={tol})")
split = {a: sum(1 for x, y in zip(passes[a], passes["a1"]) if y["loose"] == 0 and (x["nest"], x["ncpl"]) != (y["nest"], y["ncpl"]))
         for a in ARMS}
nfull = sum(1 for y in passes["a1"] if y["loose"] == 0)
check("SPLIT (at every full solve the estimate's two parts hold as many cells on every rank count as on 1)",
      all(same_n.values()) and all(v == 0 for v in split.values()) and nfull > 0,
      ", ".join(f"{a}: {v} of {nfull} full solves differ" for a, v in split.items())
      + f"; second part on 1 rank from {min(int(y['ncpl']) for y in passes['a1'] if y['loose'] == 0)} to "
      f"{max(int(y['ncpl']) for y in passes['a1'] if y['loose'] == 0)} of {int(passes['a1'][0]['nest'])} cells")
loose = {a: est_worst(a, False) for a in ARMS}
print("  note  the loose passes, not held (they only ask for a full solve): "
      + ", ".join(f"{a}: est {w[0]:.1e}, eint {w[1]:.1e}, ecpl {w[2]:.1e}" for a, w in loose.items()))
def tif(p):
    with rasterio.open(p) as s: return s.read(1).astype(np.float64)
land = tif(f"{CH}/inputs/chains_t0_mask.tif") > 0; poro = tif(f"{CH}/inputs/chains_porosity.tif")
last = lambda a: tif(sorted(glob.glob(f"{W}/{a}_0*.tif"))[-1])
rt = float(os.environ["RANKS_TOL"])
agree = {a: float(np.abs(VOL.volume_diff(last(a), last("a1"), poro, taper=True))[land].max()) for a in ARMS}
check("AGREE (the final table on every rank count and cut is the 1-rank table)", all(v < rt for v in agree.values()),
      ", ".join(f"{a}: {v:.1e} m" for a, v in agree.items()) + f" (tol RANKS_TOL={rt})")
sys.path.insert(0, "..")
from wtm_log import RunLog
btol = float(os.environ["BOOKS_TOL"])
cols = ["total_recharge_added", "total_evap_removed", "total_loss_to_ocean", "total_ocean_outflow", "stored_volume"]
L1 = RunLog(f"{W}/a1.txt")
books = {a: max(abs(x - y) / max(abs(y), 1.0) for c in cols for x, y in zip(RunLog(f"{W}/{a}.txt").col(c), L1.col(c))) for a in ARMS}
check("BOOKS (the budget's columns are the same on every rank count and cut as on 1 rank, at every report)", all(v < btol for v in books.values()),
      ", ".join(f"{a}: {v:.1e}" for a, v in books.items()) + f" (tol BOOKS_TOL={btol})")
carries, pending = [], None
for l in lines("a1"):
    m = re.search(r"DTCARRY cut_dt=(\S+) controller_next=(\S+) carried=(\S+)", l)
    if m:
        pending = dict(cut=float(m[1]), carried=float(m[3]), nxt=None); carries.append(pending); continue
    m = re.match(r"DTTRACE dt=(\S+)", l)
    if m and pending is not None:
        pending["nxt"] = float(m[1]); pending = None
rep = float(os.environ["REPORT_SECONDS"])
followed = [c for c in carries if c["nxt"] is not None]
w = max((abs(c["nxt"] - min(c["carried"], rep)) / c["carried"] for c in followed), default=float("inf"))
check("CARRIES (the step after a cut at a report end is the size asked for before it)",
      len(followed) >= 2 and w < 1e-9,
      f"{len(carries)} cuts, {len(followed)} followed by a step; max |next - asked-for| / asked-for {w:.1e}")
def placed(a):   # [((step, pass), placement at every cell)] of every pass that another follows
    return [(tuple(t[1:3]), np.array(t[3:], dtype=float)) for t in (l.split() for l in open(f"{W}/{a}.placed"))]
def grid_moves(a):   # COUPLINGPASS max_cell_change of every pass measured: the recharge grid's largest change at one cell
    return [float(m[1]) for m in re.finditer(r"COUPLINGPASS step=\d+ pass=\d+ full_solve=\d max_cell_change=(\S+)",
                                             open(f"{W}/{a}.err", errors="replace").read())]
S1, S4 = placed("s1"), placed("s4")
G1, G4 = grid_moves("s1"), grid_moves("s4")
paired = len(S1) > 0 and [k for k, _ in S1] == [k for k, _ in S4]
nonzero = sum(int(np.count_nonzero(x)) for _, x in S1 + S4)
most = max((float(np.abs(x).max()) for _, x in S1 + S4), default=0.0)
moved = [g for g in G1 + G4 if g != 0.0]
check("SURFACE (error_tol 0.01: a pass hands the next nothing, on 1 and 4 ranks: no placement, the recharge grid as built)",
      paired and nonzero == 0 and len(G1) > 0 and len(G4) > 0 and not moved,
      f"{len(S1)} and {len(S4)} passes handed on, {'the same' if paired else 'DIFFERENT'} passes (at least one); cells placed "
      f"{nonzero}, largest placement {most:.3e} m; {len(G1)} and {len(G4)} passes measured, of which the recharge grid moved at "
      f"{len(moved)} (largest {max(moved, default=0.0):.3e} m at one cell); all must be exactly 0")
per = float(os.environ["STEPS_PER_CUT"])
s1, s6 = len(seq["one"]), len(seq["a1"])
check("STEPS (six reports cost few extra steps against one)", s6 - s1 <= per * 5,
      f"one report: {s1} steps; six reports: {s6}; {s6 - s1} extra over 5 extra reports (allowed STEPS_PER_CUT={per:g} each)")
print("PASS: the controller takes the same steps on every rank count and carries its step across a report" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE ADAPTIVE TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE ADAPTIVE TESTS FAILED"; exit 1

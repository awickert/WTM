#!/usr/bin/env bash
# ASSUMES: fixed-dt, rank-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# LAKES IN THE SOLVE ACROSS RANKS: with model: fully_coupled, is the answer the same on 1, 2, 3, 4 and 6
# ranks, with the lake units given to ranks by cells or by catchment (dev.lake_owners), and with the grid
# cut equally, by land or by work (parallel.rank_cut), where lake units and the overflow links between
# them really cross the ranks?
#
# WHY THIS SUITE EXISTS. The extended FSM runs on each lake unit (lakes that can merge) on one rank, and what a unit
# sends over its sill into a unit on another rank is passed on after each level (src/extended_fsm_parts.hpp,
# exchange). tests/lake_in_solve compares 1 and 2 ranks on a landscape of ONE unit, so no unit has ever
# been sent water by another rank in a test, and dev.lake_owners: catchment had no test at any level.
#
# The fixture (make_inputs.py): 34 x 34 cells, a field of pits on a plane falling to the south, an ocean
# bay in the south-east corner, precipitation above evaporation. From 3 m below ground the ground fills,
# the pits fill (by about 8 yr) and spill one into the next and to the ocean; 12 yr at fixed 1-yr steps,
# one report per 2 yr.
#
# FIXED STEPS, ON PURPOSE. With adaptive steps another cut of the grid can change the number of steps the
# controller takes (benchmark/minneopa/results.txt, section 47: 17 steps against 18 on one fixture), and
# then two rank counts differ by the time error, millimeters, which says nothing about the exchange. With
# fixed steps the ranks solve the same equations, and differ by how far each solve stops within its
# tolerance.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether
# they are one object:
#   CROSSES : the fixture is a test of the exchange: several units (at least 5), and on every rank count
#             and setting compared at least one unit lies on more than one rank and at least one overflow
#             link crosses ranks; catchment owners run the extended FSM on another share of the lake cells at home than
#             cells owners do; the land and work cuts are other rectangles than the equal one. (1) the
#             partition (ExtendedFsmParts::build); (2) the lines the run prints from it; (3) yes.
#   SEES    : lakes fill to a sill and spill (fills and merges reported), and the table still moves while
#             the arms are compared (ponded cells grow between reports).
#   RANKS   : every arm's water table equals the 1-rank table at every report, as stored water at every
#             land cell. (1) the extended FSM's levels and the series each unit hands across a link; (2) the
#             snapshots, downstream of both; (3) NO: the table is downstream of the exchange. A wrong
#             exchange moves the table of every unit below the link, so this catches it, but it cannot
#             say which link, and where the receiving lake is already full it does not see it at all
#             (below). LINKS reads the exchange itself.
#   BOOKS   : the budget's columns are the same on every rank count: recharge, evaporation, the ocean
#             loss (whose share taken by the solve over the surface is a per-rank partial, reduced in
#             PrintValues, irf.cpp), the Darcy outflow and the stored volume. (1) the reduced accumulators;
#             (2) the run log; (3) yes.
#   LEDGER  : on every arm every step's ledger closes and storage accumulated equals storage from the
#             state; the budget closes at every report; nothing is DROPPED; no call of the extended FSM ran out of
#             its guard.
#   STORED  : at every report of every arm, the run log's stored volume (the table of record and what its
#             leveling sent over a sill, ArrayPack::water_in_transit) is the solve's stored water and the water
#             the coupling owes the next step (REPORTTRACE). (1) the leveling and water_in_transit; (2) the run
#             log and REPORTTRACE; (3) yes: two counts of the model's water, made from rank 0's table and from
#             the distributed state.
#   LINKS   : at every accepted step of every arm, the water received across rank links equals the water
#             sent, as many records were received as sent, and the run's closing line is the sum of its
#             steps; water does cross on every arm with more than one rank, and none on 1 rank. (1) the
#             records the extended FSM hands the exchange and the records the exchange hands back, which the
#             extended FSM takes as its feeds (src/lake_link_tally.hpp); (2) LINKTRACE, the two read with one definition
#             (LakeSent::volume) and summed over the ranks; (3) yes: the two counts are made at the two ends
#             of the exchange, so a record lost or changed on the way parts them.
#   LINKS ALIKE: arms whose overflow links crossing ranks are the same set (the run prints the set as one number at
#             every rebuild; ExtendedFsmParts::links_fingerprint) hand the same water across them at every step, to the
#             BOOKS tolerance; at least one pair of arms must share their links (a guard). Before the set was
#             printed, the water sent at every step agreed between n3 and n6 to 4.5e-13 and between n4land and
#             n4work to 4.0e-13 (2026-12-24, job 11059995), and between no other two arms.
#   PASS RULE: WHERE THE COUPLING'S PASS RULE ACTS, AND THAT NOTHING IS HANDED BETWEEN PASSES (2026-12-26). The rule
#             (WTM.cpp, exchange_settled) takes another pass while a pass changes the recharge grid at some cell by
#             surface_water.coupling.tolerance or more. Since 99d05143 (2026-12-25) and 6d0bc210 (2026-12-26) the
#             fully coupled model's coupling (couple_from_the_solve) hands nothing between passes and leaves the grid as the
#             step built it, so on every arm: every pass's change of the grid is 0.0 at every cell, EXACTLY (copies
#             of the same doubles; no tolerance), and a change that puts any water between passes again, however
#             little, fails here; a step whose first pass was a full solve is accepted at that pass; a step whose
#             first pass was loose (the first of a run, with no earlier first pass to forecast from) takes exactly
#             one more, the full solve it asks for; no step takes more than two; every step's first pass is
#             measured (the guard: 12 a run); and every arm takes the same passes as 1 rank, step by step.
#             (1) every pass's change of the grid and the decision on it; (2) COUPLINGPASS (max_cell_change,
#             full_solve) and COUPLINGACCEPT; (3) yes.
#             Until 2026-12-26 it asked that both kinds of first pass occur, one at or above the tolerance that
#             iterated and a full one below it accepted at one pass: with nothing handed on no first pass is above
#             (job 11253517: "0 above (iterated 0), 11 below" on every arm).
#
# SHOWN TO BITE 2026-12-24, on Agate (job 11056526), by breaks put one at a time into a throwaway build of the
# same commit, never committed (each switched on by an environment variable, WTM_BITE_*), and by changes of
# input or expectation in a copy of this suite. Without a break the build passes the suite as the real one does.
#   what a rank receives over an overflow link x0.9 (src/extended_fsm_parts.hpp, exchange): BOOKS fails on every arm
#     (1.7e-02 to 3.4e-02) and LEDGER fails (3.4e-02 of a step's recharge); RANKS fails on the catchment, land
#     and work arms (1.4e-03 m) but NOT on 2, 3, 4 and 6 ranks by cells (2.4e-13 m): there the table does not
#     show a tenth of the water crossing the links. The table is downstream of the exchange (RANKS, (3) above);
#     BOOKS is what sees it on every arm.
#   LINKS, shown to bite by the same break 2026-12-24 (job 11059451, rank-link-water at 35bb23af with the bite patch
#     in a throwaway build): it fails on EVERY arm, 1.0e-01 of the water sent at the worst step on each, including
#     2, 3, 4 and 6 ranks by cells, where RANKS was blind (2.4e-13 m). Without the break (job 11059450) the largest
#     |sent - received| / sent at any step is 2.1e-16.
#   the leveling's spill left out of the stored volume again (the repair of 2026-12-24 reverted, WTM_BITE_TRANSIT;
#     job 11066723): STORED fails (9.5e-08 of a report's recharge) and LEDGER fails on REPORT_TOL (worst report
#     9.5e-08); without the break the same build passes (STORED 7.5e-13, worst report 3.2e-12).
#   PASS RULE as rewritten 2026-12-26 (exact zeros): the build of checks-zero ab971fd1 passes it on every arm (job
#     11266541: the grid moved at 0 passes; 11 full first passes accepted at one pass, 1 loose one followed by one
#     more). With a hand-off of 1e-9 m between passes, a thousandth of the coupling tolerance (WTM_BITE_HANDOFF in a
#     throwaway build; tests/lake_in_solve_adaptive's header), it fails on every arm: the grid moved at 13 of 13
#     passes by 1.000e-09 m, though every step takes the passes it took without it (job 11266543). The rule of
#     2026-12-25, which read the passes, would not have seen it.
#
# Usage:  tests/lake_in_solve_ranks/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/chains_start_3m_below.tif ]] || python3 make_inputs.py >/dev/null
make_work lakeranks
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"

# THE CONFIG IS A FILE (#83): tests/lake_in_solve_ranks/config.yaml.
run_arm() { # $1 stem, $2 ranks, $3 dev.lake_owners, $4 parallel.rank_cut
  sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@OWNERS@|$3|" -e "s|@CUT@|$4|" \
      config.yaml > "$WORK/$1.yaml"
  if [ "$2" -gt 1 ]; then $MPIRUN -n "$2" "$WTM" "$WORK/$1.yaml" "${RTOL[@]}" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" "${RTOL[@]}" > "$WORK/$1.err" 2>&1; fi \
    || { echo "RUN FAILED: $1 ($2 ranks, $3, $4)"; tail -3 "$WORK/$1.err"; exit 2; }
  grep -q "rtol=${RTOL[1]})" "$WORK/$1.err" || { echo "SETUP FAILED: $1 was not given snes_rtol"; exit 2; }
}
# SNES_RTOL (2026-12-26). LEDGER's REPORT_TOL (1e-10 of a report's recharge) is a test of the books, and a report's
# residual also holds what the solves leave unconverged. The solves end on PETSc's own residual test, snes_rtol (1e-8 by
# default, set by no key; tests/serial_recharge). Until 2026-12-25 the serial FillSpillMerge made every step take more
# passes, each a solve from the last one's iterate, and a report closed to 3.2e-12; without it (99d05143) a step is one
# or two solves, and the filling reports closed to +9.9e-11, -1.8e-10 and +2.8e-11, the same on every arm (Agate job
# 11255894). At snes_rtol 1e-12 the worst report is 8.4e-12 and the worst step 1.8e-11 (job 11256565): what is left is
# the books'. So the arms are solved to 1e-12 and REPORT_TOL stays able to see a fault of the books (8.8e-08 before the
# repair of 2026-12-24, below). A proposal.
RTOL=(-snes_rtol 1e-12)
echo "=== lakes in the solve across ranks: the same answer however the lakes and the grid are shared out? ==="
run_arm n1     1 cells     equal
run_arm n2     2 cells     equal
run_arm n3     3 cells     equal
run_arm n4     4 cells     equal
run_arm n6     6 cells     equal
run_arm n3c    3 catchment equal
run_arm n4c    4 catchment equal
run_arm n4land 4 cells     land
run_arm n4work 4 cells     work

# TOLERANCES (proposals).
# RANKS_TOL: largest difference in stored water (m) at any land cell, any report, between an arm and 1 rank.
#   DERIVED as tests/lake_in_solve derives its RANKS_TOL: ten times the water each solve is asked to meet
#   (solver.convergence.water_volume_tol, 1e-08 m). Measured 2.4e-13 (2026-12-24, Agate).
export RANKS_TOL=1e-7
# BOOKS_TOL: relative difference of each budget column between an arm and 1 rank (benchmark/mass_balance_test.sh
#   uses 1e-9 for its two columns). Measured 1.7e-12 (2026-12-24, Agate).
export BOOKS_TOL=1e-9
# RESID_TOL, STATE_EPS_MAX: tests/budget_step_ledger's. Measured 7.4e-12 and 36.5 eps.
# CLOSES_TOL: |budget_residual| / recharge at the end of the run (tests/lake_in_solve's). Measured 3.9e-13.
# REPORT_TOL: the same for each report's change. Measured 3.2e-12 (2026-12-24, Agate, job 11066266). Before
#   the repair of 2026-12-24 it was 8.8e-08 on every arm, at one report: budget_residual +6253.50 m3 at 8 yr and back
#   at 10 yr. The water owed to the next step (6253.49 m3) stood on a lake at its sill in the table of record, the
#   table's leveling sent it to the ocean unbooked, and the next step's solve shed it again, booked (job 11065766).
#   The run log's stored volume now counts what the leveling sent over (water_in_transit). PROPOSAL: 1e-10.
# STORED_TOL: |stored_volume - (the solve's stored water + the water owed to it)| / the report's recharge, at every
#   report (STORED below). Measured 7.6e-13 (job 11066266, read off the run log and
#   REPORTTRACE after the run). PROPOSAL: 1e-10.
export RESID_TOL=1e-6 STATE_EPS_MAX=1048576 CLOSES_TOL=1e-8 REPORT_TOL=1e-10 STORED_TOL=1e-10
# LINKS_TOL: |sent - received| / sent across rank links at any step (LINKTRACE), the model's own LINK_ROUNDING (WTM.cpp).
#   The two are sums over the ranks of the same records' volumes, added in other orders. Measured 2.1e-16 (2026-12-24,
#   Agate, job 11059450; 0 on five of the eight arms).
export LINKS_TOL=1e-12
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
land = tif("inputs/chains_t0_mask.tif") > 0
poro = tif("inputs/chains_porosity.tif")
arms = ["n1", "n2", "n3", "n4", "n6", "n3c", "n4c", "n4land", "n4work"]
snap = {a: [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))] for a in arms}
check("(every arm wrote its 7 reports)", all(len(v) == 7 for v in snap.values()), ", ".join(f"{a}: {len(v)}" for a, v in snap.items()))
if not ok: sys.exit(1)
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
UNITS = re.compile(r"lakes in the solve: (\d+) units of lakes, each run on the rank that holds it; (\d+) lie on more than one rank; "
                   r"(\d+) overflow links cross ranks, in (\d+) levels")
HOME = re.compile(r"lakes in the solve: units given to ranks by (\w+) \(dev.lake_owners\); (\d+) of (\d+) lake cells are followed on the rank")
CUT = re.compile(r"rank cut: (\w+) \(parallel.rank_cut\): (\d+) columns by (\d+) rows of rectangles;.*; widths([ \d]+); heights([ \d]+)")
EFSM = re.compile(r"lakes in the solve: (\d+) extended FSM calls; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+); "
                  r"calls that ran out of their event guard: (\d+)")
units = {a: [tuple(map(int, m)) for m in UNITS.findall(err[a])] for a in arms}
home = {a: HOME.findall(err[a]) for a in arms}
cut = {a: CUT.search(err[a]) for a in arms}
efsm = {a: EFSM.search(err[a]) for a in arms}
if not all(units.values()) or not all(home.values()) or not all(cut.values()) or not all(efsm.values()):
    check("(every arm printed its partition, its cut and its lake report)", False,
          ", ".join(a for a in arms if not (units[a] and home[a] and cut[a] and efsm[a]))); sys.exit(1)

# ---- CROSSES ----
many = [a for a in arms if a != "n1"]
least = {a: (min(u[0] for u in units[a]), min(u[1] for u in units[a]), min(u[2] for u in units[a])) for a in arms}
at_home = {a: int(home[a][-1][1]) for a in arms}
shape = {a: (cut[a].group(2), cut[a].group(3), cut[a].group(4).split(), cut[a].group(5).split()) for a in arms}
check("CROSSES (several units; on every rank count a unit lies on more than one rank and a link crosses ranks; "
      "the owners and the cuts compared are really other)",
      least["n1"][0] >= 5 and all(least[a][1] >= 1 and least[a][2] >= 1 for a in many)
      and at_home["n4c"] != at_home["n4"] and at_home["n3c"] != at_home["n3"]
      and shape["n4land"] != shape["n4"] and shape["n4work"] != shape["n4"],
      f"units {least['n1'][0]}; on more than one rank / links crossing (fewest over the run's rebuilds): "
      + ", ".join(f"{a} {least[a][1]}/{least[a][2]}" for a in many)
      + f"; lake cells followed at home: n3 {at_home['n3']}, n3c {at_home['n3c']}, n4 {at_home['n4']}, n4c {at_home['n4c']}; "
      + "cuts (columns x rows, widths; heights): " + ", ".join(f"{a} {s[0]}x{s[1]} {' '.join(s[2])}; {' '.join(s[3])}" for a, s in shape.items() if a.startswith("n4")))

# ---- SEES ----
ponded = [int((f[land] > 1e-3).sum()) for f in snap["n1"]]
check("SEES (lakes fill to a sill and spill; the table still moves while the arms are compared)",
      all(int(efsm[a].group(3)) > 0 and int(efsm[a].group(4)) > 0 for a in arms) and ponded[1] < ponded[2] < ponded[3],
      f"fills to a sill {int(efsm['n1'].group(3))}, merges {int(efsm['n1'].group(4))} (1 rank); ponded cells per report: {ponded}")

# ---- RANKS ----
rtol = float(os.environ["RANKS_TOL"])
apart = {a: [float(np.abs(VOL.volume_diff(x, y, poro, taper=True))[land].max()) for x, y in zip(snap[a], snap["n1"])] for a in many}
check("RANKS (every rank count, owner and cut gives the 1-rank water table, at every report)",
      all(max(v) < rtol for v in apart.values()),
      ", ".join(f"{a}: {max(v):.1e}" for a, v in apart.items()) + f" m of stored water (tol RANKS_TOL={rtol})")

# ---- BOOKS ----
btol = float(os.environ["BOOKS_TOL"])
cols = ["total_recharge_added", "total_evap_removed", "total_loss_to_ocean", "total_ocean_outflow", "stored_volume"]
L1 = RunLog(f"{W}/n1.txt")
books = {}
for a in many:
    La = RunLog(f"{W}/{a}.txt")
    books[a] = max(abs(x - y) / max(abs(y), 1.0) for c in cols for x, y in zip(La.col(c), L1.col(c)))
ocean = L1.last("total_loss_to_ocean")
check("BOOKS (recharge, evaporation, ocean loss, Darcy outflow and stored volume are the same on every rank count)",
      all(v < btol for v in books.values()) and ocean > 0.0,
      ", ".join(f"{a}: {v:.1e}" for a, v in books.items()) + f" (largest relative difference over {len(cols)} columns and every report; "
      f"tol BOOKS_TOL={btol}); the ocean loss is not empty: {ocean:.3e} m3 (1 rank)")

# ---- LEDGER ----
EPS = sys.float_info.epsilon
rt, se, ct, pt = (float(os.environ[k]) for k in ("RESID_TOL", "STATE_EPS_MAX", "CLOSES_TOL", "REPORT_TOL"))
def trace(a):
    rows = [dict(kv.split("=") for kv in l.split()[1:]) for l in err[a].splitlines() if l.startswith("BUDGETTRACE")]
    return [{k: float(v) for k, v in d.items()} for d in rows]
bt = {a: trace(a) for a in arms}
res = max(abs(d["d_resid"]) / abs(d["d_rech"]) for a in arms for d in bt[a])
sta = max(abs(d["d_stor_acc"] - d["d_stor_state"]) / abs(d["d_rech"]) / EPS for a in arms for d in bt[a])
cum = per = 0.0
for a in arms:
    L = RunLog(f"{W}/{a}.txt"); R, B = L.col("total_recharge_added"), L.col("budget_residual")
    cum = max(cum, abs(B[-1]) / R[-1])
    per = max([per] + [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))])
dropped = [a for a in arms if "DROPPED" in err[a]]
ranout = sum(int(efsm[a].group(6)) for a in arms)
# ---- STORED ----
# The run log's stored volume is the model's water at every report: the solve's own state and the water the
# coupling owes the next step (REPORTTRACE, from the distributed state), against the table of record plus what
# its leveling sent over a sill (the run log, from rank 0's table; ArrayPack::water_in_transit). Two counts of
# one quantity, made apart. (1) the table's leveling and water_in_transit; (2) stored_volume and REPORTTRACE;
# (3) yes: an identity between the two ends of the mechanism.
# Found ANYWHERE in a line: on more than one rank another rank's output can land at the start of rank 0's line
# ("t Done time = REPORTTRACE ...", n4c, job 11066266), and a reader that wants it at the start loses that report
# and pairs every later one with the wrong row. Keyed by the report's number, and every report must be there.
REPORT = re.compile(r"REPORTTRACE (report=\d+(?: [a-z_]+=[-+.0-9e]+)+)")
def reports(a):
    rows = {}
    for m in REPORT.finditer(err[a]):
        d = {k: float(v) for k, v in (kv.split("=") for kv in m.group(1).split())}
        rows[int(d["report"])] = d
    return [rows[k] for k in sorted(rows)] if sorted(rows) == list(range(len(rows))) else []
stt = float(os.environ["STORED_TOL"])
stored_apart = 0.0
for a in arms:
    L = RunLog(f"{W}/{a}.txt"); S, R = L.col("stored_volume"), L.col("total_recharge_added")
    rt_ = reports(a)
    if len(rt_) != len(S): stored_apart = float("inf"); break
    for k, d in enumerate(rt_):
        # The land alone on both sides (wtm::in_the_books, src/across.hpp). Until 2026-12-26 the run log's stored volume
        # was summed over every place of the raster, and this side added the sea's part (stored_log_ocean) to match.
        model = d["stored_solve_land"] + d["handoff"]
        stored_apart = max(stored_apart, abs(S[k] - model) / abs(R[k] - (R[k - 1] if k else 0.0)))
check("STORED (every arm, every report: the run log's stored volume is the solve's water and the water owed to it)",
      stored_apart < stt, f"largest |stored_volume - (solve + owed)| / the report's recharge {stored_apart:.1e} (tol STORED_TOL={stt})")
check("LEDGER (every arm: every step and every report closes; storage accumulated == from the state; nothing DROPPED; no call of the extended FSM ran out)",
      all(len(bt[a]) == 12 for a in arms) and res < rt and sta < se and cum < ct and per < pt and not dropped and ranout == 0,
      f"{sum(len(v) for v in bt.values())} steps: worst |d_resid|/d_rech {res:.1e} (tol {rt}); |acc - state| {sta:.3g} eps (tol {se:.3g}); "
      f"budget_residual / recharge: cumulative {cum:.1e} (tol CLOSES_TOL={ct}), worst report {per:.1e} (tol REPORT_TOL={pt}); "
      f"DROPPED in: {dropped or 'none'}; ran out: {ranout}")
# ---- LINKS ----
# The water handed across rank links, counted where it was sent and where it was received (LINKTRACE, every accepted
# step; and the end of the run's line).
ltol = float(os.environ["LINKS_TOL"])
def links(a):
    rows = [dict(kv.split("=") for kv in l.split()[1:]) for l in err[a].splitlines() if l.startswith("LINKTRACE")]
    return [{k: float(v) for k, v in d.items()} for d in rows]
lt = {a: links(a) for a in arms}
RUN = re.compile(r"water handed across rank links over (\d+) accepted step\(s\): (\S+) m3 sent, (\S+) m3 received")
run_line = {a: RUN.search(err[a]) for a in arms}
link_apart = {a: max([abs(d["sent"] - d["received"]) / d["sent"] if d["sent"] > 0 else abs(d["received"]) for d in lt[a]] + [0.0]) for a in arms}
count_same = all(d["links"] == d["links_received"] for a in arms for d in lt[a])
water = {a: sum(d["sent"] for d in lt[a]) for a in arms}
said = {a: (float(run_line[a].group(2)), float(run_line[a].group(3))) if run_line[a] else None for a in arms}
sums_said = all(said[a] is not None and abs(said[a][0] - water[a]) <= 1e-11 * max(water[a], 1.0)
                and abs(said[a][1] - sum(d["received"] for d in lt[a])) <= 1e-11 * max(water[a], 1.0) for a in arms)
check("LINKS (every step: the water received across rank links is the water sent, record for record; the run's line is the "
      "sum of its steps; the tally sees water wherever links cross and none on 1 rank)",
      all(len(lt[a]) == 12 for a in arms) and all(v <= ltol for v in link_apart.values()) and count_same and sums_said
      and all(water[a] > 0.0 for a in many) and water["n1"] == 0.0
      and not any("differed from the water sent" in err[a] for a in arms),
      ", ".join(f"{a}: {link_apart[a]:.1e}" for a in many) + f" (largest |sent - received| / sent at any step; tol LINKS_TOL={ltol}); "
      f"records sent == received at every step: {count_same}; the run's line == the sum of its steps: {sums_said}; "
      "water sent over the run (m3): " + ", ".join(f"{a} {water[a]:.4e}" for a in arms))
# ---- LINKS ALIKE ----
# Arms that cut the landscape differently but have the same overflow links crossing ranks (the run prints them as one
# number at every rebuild of the network) hand the same water across them, step by step.
FP = re.compile(r"the overflow links that cross ranks, as one number \(the same links give the same number on any rank count\): (\w+)")
fp = {a: tuple(FP.findall(err[a])) for a in many}
pairs = [(x, y) for i, x in enumerate(many) for y in many[i + 1:] if fp[x] and fp[x] == fp[y]]
alike = {f"{x}~{y}": max([abs(p["sent"] - q["sent"]) / p["sent"] for p, q in zip(lt[x], lt[y]) if p["sent"] > 0] + [0.0]) for x, y in pairs}
check("LINKS ALIKE (arms with the same links crossing ranks hand the same water across them at every step)",
      all(fp.values()) and len(pairs) >= 1 and all(v < btol for v in alike.values()),
      (", ".join(f"{k}: {v:.1e}" for k, v in alike.items()) or "no two arms share their links")
      + f" (largest relative difference in the water sent at any step; tol BOOKS_TOL={btol})")
# ---- PASS RULE ----
ctol = {a: float(re.search(r"= ([0-9.eE+-]+) m of water at one cell, the coupling tolerance", err[a]).group(1)) for a in arms}
def kvf(l): return {k: float(v) for k, v in (t.split("=", 1) for t in l.split()[1:] if "=" in t)}
first, acc, moved = {}, {}, {}
for a in arms:
    first[a], acc[a], moved[a] = {}, {}, []
    for m in re.finditer(r"COUPLINGPASS [^\n]*|COUPLINGACCEPT [^\n]*", err[a]):
        x = kvf(m.group(0))
        if m.group(0).startswith("COUPLINGACCEPT"): acc[a][int(x["step"])] = int(x["passes"]); continue
        if x["max_cell_change"] != 0.0: moved[a].append(x["max_cell_change"])
        if x["pass"] == 1: first[a][int(x["step"])] = x   # fixed steps: no rejected attempt
full1 = {a: [n for n, x in first[a].items() if x["full_solve"] == 1] for a in arms}
loose1 = {a: [n for n, x in first[a].items() if x["full_solve"] == 0] for a in arms}
check("PASS RULE (every arm: no pass changes the recharge grid at any cell, exactly; a full first pass is accepted at one pass, a "
      "loose one takes exactly one more; no step takes more than two; every step's first pass measured; the passes are 1 rank's)",
      all(not moved[a] and len(first[a]) == 12 and all(acc[a].get(n) == 1 for n in full1[a])
          and all(acc[a].get(n) == 2 for n in loose1[a]) and max(acc[a].values(), default=0) <= 2
          and acc[a] == acc["n1"] for a in arms),
      f"tol {ctol['n1']:g}; " + ", ".join(f"{a}: grid moved at {len(moved[a])} passes (largest {max(moved[a], default=0.0):.3e} m), "
                                         f"first passes {len(first[a])}: {len(full1[a])} full (one pass "
                                         f"{sum(acc[a].get(n) == 1 for n in full1[a])}), {len(loose1[a])} loose (two passes "
                                         f"{sum(acc[a].get(n) == 2 for n in loose1[a])}), passes {sum(acc[a].values())}" for a in arms)
      + "; the grid's change must be exactly 0")
print("PASS: the lakes in the solve give the same answer however they and the grid are shared among the ranks" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE RANKS TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE RANKS TESTS FAILED"; exit 1

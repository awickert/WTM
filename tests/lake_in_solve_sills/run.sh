#!/usr/bin/env bash
# ASSUMES: fixed-dt, rank-invariance, conservation, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# KNOWN SILLS, IN THE SOLVE: with model: fully_coupled, does a chain of lakes and a nested depression fill to
# the sills the topography gives, on 1 rank and on 4?
#
# WHY THIS SUITE EXISTS. tests/fsm_cascade and tests/fsm_fullness ask this of the FillSpillMerge coupling,
# with a tolerance of 0.2 m. Under the fully coupled model a lake that spills stands at its sill up to the smoothing of the
# storage law at the surface (tests/lake_in_solve, SILL: 7.6e-07 m), so the level can be held far closer.
#
# Fixtures, read and not changed: tests/fsm_cascade's (pit A spills over a 97 m sill into basin B, which
# spills over 95 m to the ocean; wetter over A) and tests/fsm_fullness's (two pits at 90 m in a basin at
# 95 m, which spills over 97 m to the ocean: two leaf depressions and the one they form). Both from their
# supplied start, at fixed 1-yr steps, 120 and 100 yr, one report per 20 yr, on 1 rank and on 4. The config
# is tests/lake_in_solve_evaporation's.
#
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they
# are one object:
#   SILLS  : every lake ends at the level at which a flood from its pit first reaches the ocean, worked out
#            from the topography alone (the lowest level whose flood from the pit touches a cell beside the
#            ocean): A 97 m and B 95 m on the cascade, both pits 97 m on the nested basin. (1) the level the
#            extended FSM leaves; (2) topography + water table at each pit; (3) yes.
#   SEES   : the extended FSM reports fills to a sill and merges; the nested fixture's network has 2 leaf
#            depressions and 1 formed by merging (the startup line); the lakes spill (the ocean loss grows).
#   STILL  : the last two reports hold the same water.
#   RANKS  : 4 ranks give the 1-rank table at every report.
#   LEDGER : every step closes, storage accumulated == storage from the state, every report closes, nothing
#            DROPPED, no call of the extended FSM ran out.
#
# SHOWN TO BITE 2026-12-24, on Agate (job 11056809), by breaks put one at a time into a throwaway build of the same
# commit, never committed (each switched on by an environment variable, WTM_BITE_*):
#   open-water evaporation x10 in the lake network: SILLS fails (basin B stays at its floor, 88 m: 7.0 m).
#   what a rank receives over an overflow link x0.9: LEDGER fails (6.1e-02); RANKS does not, because the lake
#     that receives it (basin B) is full and the table does not show what it is sent.
#
# Usage:  tests/lake_in_solve_sills/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
EV=$(readlink -f ../lake_in_solve_evaporation); CA=$(readlink -f ../fsm_cascade); FU=$(readlink -f ../fsm_fullness)
[[ -f "$CA/inputs/fsm_cascade_t0_starting_wt.tif" ]] || ( cd "$CA" && python3 make_inputs.py >/dev/null )
[[ -f "$FU/inputs/fsm_fullness_t0_starting_wt.tif" ]] || ( cd "$FU" && python3 make_inputs.py >/dev/null )
make_work lakesills
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
run_arm() { # $1 stem, $2 inputs dir, $3 region, $4 total, $5 ranks
  sed -e "s|@INPUTS@|$2|g" -e "s|@REGION@|$3|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "s|@DT@|31536000|" \
      -e "s|@REPORT@|20|" -e "s|@TOTAL@|$4|" -e "s|@START@|supplied|" "$EV/config.yaml" > "$WORK/$1.yaml"
  if [ "$5" -gt 1 ]; then $MPIRUN -n "$5" "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1
  else "$WTM" "$WORK/$1.yaml" > "$WORK/$1.err" 2>&1; fi || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.err"; exit 2; }
}
echo "=== known sills, in the solve: does each lake fill to the sill its topography gives? ==="
run_arm casc_n1 "$CA/inputs" fsm_cascade  120yr 1
run_arm casc_n4 "$CA/inputs" fsm_cascade  120yr 4
run_arm full_n1 "$FU/inputs" fsm_fullness 100yr 1
run_arm full_n4 "$FU/inputs" fsm_fullness 100yr 4

# TOLERANCES (proposals). SILL_TOL: tests/lake_in_solve's (the smoothing of the storage law at the surface,
# measured there 7.6e-07 m). STILL_TOL: m of stored water. RANKS_TOL: tests/lake_in_solve's derived bound.
# RESID_TOL, STATE_EPS_MAX: tests/budget_step_ledger's; CLOSES_TOL: tests/lake_in_solve's. Measured 2026-12-24 (Agate,
# job 11056781): SILLS 0.0 m, STILL 0.0, RANKS 0.0, 1.7e-12, 66.8 eps, 7.6e-13.
export SILL_TOL=1e-5 STILL_TOL=1e-8 RANKS_TOL=1e-7 RESID_TOL=1e-6 STATE_EPS_MAX=1048576 CLOSES_TOL=1e-8
WORK="$WORK" CA="$CA" FU="$FU" "$PY" - <<'PY'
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
NB8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
def to_ocean(z, land, pit):
    """The lowest ground elevation s such that the flood from `pit` through land below s + 1e-6 reaches a cell beside the ocean."""
    ny, nx = z.shape
    for s in np.unique(z[land]):
        if s < z[pit]: continue
        seen = np.zeros_like(land); seen[pit] = True; stack = [pit]
        while stack:
            j, i = stack.pop()
            for dj, di in NB8:
                jj, ii = j + dj, i + di
                if not (0 <= jj < ny and 0 <= ii < nx): continue
                if not land[jj, ii]: return float(s)            # beside the ocean
                if not seen[jj, ii] and z[jj, ii] < s + 1e-6:
                    seen[jj, ii] = True; stack.append((jj, ii))
    return float("inf")
fx = {"casc": (os.environ["CA"] + "/inputs", "fsm_cascade"), "full": (os.environ["FU"] + "/inputs", "fsm_fullness")}
arms = ["casc_n1", "casc_n4", "full_n1", "full_n4"]
err = {a: open(f"{W}/{a}.err", errors="replace").read() for a in arms}
snap = {a: [tif(f) for f in sorted(glob.glob(f"{W}/{a}_0*.tif"))] for a in arms}
geo = {}
for k, (d, r) in fx.items():
    z = tif(f"{d}/{r}_t0_topography.tif"); land = tif(f"{d}/{r}_t0_mask.tif") > 0; poro = tif(f"{d}/{r}_porosity.tif")
    # a cell of each pit's flat floor, as tests/fsm_cascade/make_inputs.py and tests/fsm_fullness/make_inputs.py lay them out
    pits = {"casc": [(7, 15), (20, 15)], "full": [(11, 7), (11, 15)]}[k]
    geo[k] = (z, land, poro, pits, [to_ocean(z, land, p) for p in pits])
# ---- SILLS ----
st = float(os.environ["SILL_TOL"])
miss, lv = {}, {}
for a in arms:
    z, land, poro, pits, want = geo[a[:4]]
    lv[a] = [float(z[p] + snap[a][-1][p]) for p in pits]
    miss[a] = max(abs(x - w) for x, w in zip(lv[a], want))
check("SILLS (each lake ends at the level at which a flood from its pit first reaches the ocean, from the topography alone)",
      all(v < st for v in miss.values()) and geo["casc"][4][0] != geo["casc"][4][1],
      ", ".join(f"{a}: {' / '.join(f'{x:.6f}' for x in lv[a])} m" for a in arms)
      + f"; expected cascade {' / '.join(f'{w:.3f}' for w in geo['casc'][4])}, nested {' / '.join(f'{w:.3f}' for w in geo['full'][4])} m; "
      f"largest miss {max(miss.values()):.1e} m (tol SILL_TOL={st})")
# ---- SEES ----
EFSM = re.compile(r"lakes in the solve: (\d+) extended FSM calls; events (\d+), lakes filling to a sill (\d+), merges (\d+), splits (\d+); "
                  r"calls that ran out of their event guard: (\d+)")
NET = re.compile(r"lakes in the solve: (\d+) leaf depressions with (\d+) cells, (\d+) depressions formed by merging")
efsm = {a: EFSM.search(err[a]) for a in arms}
net = {a: NET.search(err[a]) for a in arms}
spill = {a: RunLog(f"{W}/{a}.txt").col("total_loss_to_ocean") for a in arms}
check("SEES (fills to a sill reported, merges on the nested basin; its network: 2 leaves and 1 formed by merging; the lakes spill)",
      all(efsm[a] and int(efsm[a].group(3)) > 0 for a in arms) and all(int(efsm[a].group(4)) > 0 for a in ("full_n1", "full_n4"))
      and all(net[a] and (int(net[a].group(1)), int(net[a].group(3))) == (2, 1) for a in ("full_n1", "full_n4"))
      and all(s[-1] > s[-2] > 0 for s in spill.values()),
      ", ".join(f"{a}: {efsm[a].group(3)} fills, {efsm[a].group(4)} merges, network {net[a].group(1)} leaves / {net[a].group(3)} merged"
                if efsm[a] and net[a] else f"{a}: NO REPORT" for a in arms))
# ---- STILL, RANKS ----
sl, rt = float(os.environ["STILL_TOL"]), float(os.environ["RANKS_TOL"])
still = {a: float(np.abs(VOL.volume_diff(snap[a][-1], snap[a][-2], geo[a[:4]][2], taper=True))[geo[a[:4]][1]].max()) for a in arms}
check("STILL (the last two reports hold the same water)", all(v < sl for v in still.values()),
      ", ".join(f"{a}: {v:.1e} m" for a, v in still.items()) + f" (tol STILL_TOL={sl})")
rk = {k: max(float(np.abs(VOL.volume_diff(x, y, geo[k][2], taper=True))[geo[k][1]].max()) for x, y in zip(snap[f"{k}_n4"], snap[f"{k}_n1"])) for k in fx}
units = {a: re.findall(r"(\d+) units of lakes, each run on the rank that holds it; (\d+) lie on more than one rank; (\d+) overflow links cross ranks", err[a])
         for a in ("casc_n4", "full_n4")}
check("RANKS (4 ranks give the 1-rank table at every report)", all(v < rt for v in rk.values()),
      ", ".join(f"{k}: {v:.1e} m" for k, v in rk.items()) + f" (tol RANKS_TOL={rt}); on 4 ranks units / split / links crossing: "
      + ", ".join(f"{a} {units[a][-1] if units[a] else 'none'}" for a in units))
# ---- LEDGER ----
EPS = sys.float_info.epsilon
rs, se, ct = float(os.environ["RESID_TOL"]), float(os.environ["STATE_EPS_MAX"]), float(os.environ["CLOSES_TOL"])
bt = {a: [{k: float(v) for k, v in (kv.split("=") for kv in l.split()[1:])} for l in err[a].splitlines() if l.startswith("BUDGETTRACE")] for a in arms}
res = max(abs(d["d_resid"]) / abs(d["d_rech"]) for a in arms for d in bt[a])
sta = max(abs(d["d_stor_acc"] - d["d_stor_state"]) / abs(d["d_rech"]) / EPS for a in arms for d in bt[a])
cyc = 0.0
for a in arms:
    L = RunLog(f"{W}/{a}.txt"); R, B = L.col("total_recharge_added"), L.col("budget_residual")
    cyc = max([cyc, abs(B[-1]) / R[-1]] + [abs(b1 - b0) / abs(r1 - r0) for (r0, b0), (r1, b1) in zip(zip([0.0] + R[:-1], [0.0] + B[:-1]), zip(R, B))])
dropped = [a for a in arms if "DROPPED" in err[a]]
check("LEDGER (every step and report closes; storage accumulated == from the state; nothing DROPPED; no call of the extended FSM ran out)",
      res < rs and sta < se and cyc < ct and not dropped and all(efsm[a] and int(efsm[a].group(6)) == 0 for a in arms),
      f"worst |d_resid|/d_rech {res:.1e} (tol {rs}); |acc - state| {sta:.3g} eps (tol {se:.3g}); budget_residual per report "
      f"or cumulative {cyc:.1e} (tol {ct}); DROPPED in: {dropped or 'none'}")
print("PASS: the lakes in the solve fill to the sills their topography gives" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
asserts=$?
[ "$asserts" -eq 0 ] && { echo "LAKE IN SOLVE SILLS TESTS PASSED"; exit 0; }
echo "LAKE IN SOLVE SILLS TESTS FAILED"; exit 1

#!/usr/bin/env python3
"""WHY IS THE TIME MODEL'S EQUILIBRIUM ON bowl_spilling_flat_sill NOT UNIQUE? (branch svspill-diagnose, 2026-12-27)

    diag.py <wtm.x> <work> <region> [--eq TOL] [--starts A,B,C,D] [--from DIR] [--report YR]

Run from tests/bvp_equals_equilibrium (inputs made; make_L.py beside this makes bowl_spilling_flat_sill_et<tag>
regions). (bowl_spilling_flat_sill was svspill until 2026-12-26, then svspill_noet.) The four starts of
steady-stage2's nonunique.py (A saturated; B A's answer with the north half of the rim rows lowered 0.3 m; C the rim
raised to its ground; D every land cell 2 m below min(A, 0)), each to the equilibrium stop TOL (default the suite's
tight 1e-8 m a 10,000-yr report), each with WTM_TRACE_GIVE set, so that each run leaves its last extended-FSM call's
give to the ground at the lake's level (src/extended_fsm.hpp, lake_give_trace_path).

--from DIR: take each start's table from DIR's answer of the same name (a continuation: the same run, longer or with a
tighter stop) instead of building it from A.

Printed for each run: its status; the lake (GIVELAKE: regime, level, R, the ground's lack, room, s); every cell of the
ground at its level (inflow, lack, give, give - lack, the path's rate inflow + give - E, and the stage's own change of
stored water over its length); the identity R - sum(A lack) and s; and max |h - h_A| over the land and the rim.
Rates in m/yr (the files' rates are per unit of the stage's time; the factor is read from the precipitation, 0.3 m/yr).
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import rasterio

sys.path.insert(0, os.getcwd())
import compare as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("wtm")
ap.add_argument("work")
ap.add_argument("region")
ap.add_argument("--eq", type=float, default=C.LEVELS["tight"]["eq"])
ap.add_argument("--wvt", type=float, default=C.LEVELS["tight"]["wvt"])
ap.add_argument("--starts", default="A,B,C,D")
ap.add_argument("--from", dest="frm", default="")
ap.add_argument("--report", default="")
ap.add_argument("--precip", type=float, default=0.3)
ap.add_argument("--report-only", action="store_true", help="read the runs already in <work>; run nothing")
ap.add_argument("--rim-by-ground", action="store_true",
                help="the rim the starts B and C perturb is every land cell at the full lake's level (12 m), not only those A leaves "
                     "below their ground: where A holds the rim at its ground (the flat held at the level), B and C still differ from A")
a = ap.parse_args()

work = os.path.abspath(a.work)
os.makedirs(work, exist_ok=True)
inputs = os.path.join(os.getcwd(), "inputs")
tok = dict(INPUTS=inputs, WORK=work, REGION=a.region)
z, mask, phi, area = C.grid(inputs, a.region)
land = mask == 1
ny, nx = z.shape
with rasterio.open(f"{inputs}/{a.region}_t0_topography.tif") as s:
    prof = s.profile
prof.update(dtype="float64")
print(f"REGION {a.region} eq={a.eq:g} wvt={a.wvt:g} report={a.report or 'config'} from={a.frm or '-'} grid {ny}x{nx}", flush=True)


def run(stem, start=None):
    if a.report_only:
        out = C.last_raster(f"{work}/{stem}_")
        return rasterio.open(out).read(1).astype(float) if out else None
    st = {"run.equilibrium_stop.tol": a.eq, "solver.convergence.water_volume_tol": a.wvt}
    if a.report:
        st["time.report_interval"] = a.report
    if start is not None:
        p = f"{work}/{stem}_start.tif"
        with rasterio.open(p, "w", **prof) as d:
            d.write(start, 1)
        st["run.initial_water_table"] = p
    C.emit("config_eq.yaml", f"{work}/{stem}.yaml", dict(tok, STEM=stem), st)
    env = dict(os.environ, WTM_TRACE_GIVE=f"{work}/{stem}.give")
    t0 = time.time()
    with open(f"{work}/{stem}.log", "w") as f:
        rc = subprocess.call([a.wtm, f"{work}/{stem}.yaml"], stdout=f, stderr=subprocess.STDOUT, env=env)
    out = C.last_raster(f"{work}/{stem}_")
    print(f"RUN {stem} rc={rc} wall={time.time() - t0:.1f}s out={out}", flush=True)
    return rasterio.open(out).read(1).astype(float) if (rc == 0 and out) else None


def kv(line):
    t = line.split()
    return t[0], dict(x.split("=", 1) for x in t[1:])


def report_give(stem, w):
    path = f"{work}/{stem}.give"
    if not os.path.exists(path):
        print(f"GIVE {stem}: no trace file")
        return
    lakes, cells, call = [], [], {}
    for line in open(path):
        tag, d = kv(line)
        if tag == "GIVECALL":
            call = d
        elif tag == "GIVELAKE":
            lakes.append(d)
        elif tag == "GIVECELL":
            cells.append(d)
    tau = float(call["tau"])
    prec = [float(c["precip"]) for c in cells if float(c["precip"]) > 0]
    f = a.precip / prec[0] if prec else float("nan")   # per unit time -> m/yr
    print(f"GIVE {stem}: last call {call['call']}, tau {tau:.6e} (stage), {len(lakes)} lakes with a ground above the water; "
          f"rate factor to m/yr {f:.6e}")
    for L in lakes:
        k = L["k"]
        R, lack, room, s = (float(L[x]) for x in ("R", "lack", "room_area", "s"))
        print(f"  LAKE k={k} regime={L['regime']} mg={L['mg']} gs={L['gs']} ng={L['ng']} ground_z={float(L['ground_z']):.9f} "
              f"sill={float(L['sill']):.9f} level={float(L['level']):.12f} to_ocean={float(L['to_ocean']):.6e} m3")
        print(f"       R={R:.12e} (gas {float(L['gas']):.3e}) lack={lack:.12e} m3/t  R-lack={R - lack:.6e} m3/t "
              f"(R-lack)/R={(R - lack) / R if R else float('nan'):.3e}  room_area={room:.6e} m2  "
              f"s={s * f if s == s else float('nan'):.6e} m/yr  giving={float(L['giving']):.12e}")
        print("       cell (r,c)   z           w(m)        inflow     lack       give       give-lack  path dV/dt  stage dV/dt  (m/yr; dV/dt in m of water/yr)  pin held")
        for c in (x for x in cells if x["k"] == k):
            ci = int(c["c"])
            zz = float(c["z"])
            # WHICH CELL: the dump's index is the model's own order, not the raster's; the cell is found as the one of
            # the ground (z = 12) whose table gives the dump's stored water: below the taper, S - surf = phi w.
            west = (float(c["S_minus_surf"]) + 0.75 * 0.01 / 2.0) / 0.25   # (surf: the taper's bend, storativity_surface 0.01)
            ok = False
            if w is not None:
                cand = np.argwhere(land & (np.abs(z - zz) < 1e-9))
                dd = [abs(w[r, q] - west) for r, q in cand]
                r_, cc = (int(v) for v in cand[int(np.argmin(dd))])
                ok = min(dd) < 1e-6 and west < -0.02
            inflow, lk, g = float(c["inflow"]), float(c["lack"]), float(c["give"])
            met, defi = float(c["met"]), float(c["deficit"])
            if defi != 0.0:
                pathr = float("nan")   # (a deficit: the ramp acts; not evaluated here)
            else:
                pathr = inflow + g - met
            sd = (float(c["stored_end"]) - float(c["stored0"])) / tau
            ww = w[r_, cc] if ok else west
            print(f"       {('(%d,%d)' % (r_, cc)) if ok else 'c=' + str(ci):11s} {zz:.6f} {ww: .6f} {inflow * f: .4e} {lk * f: .4e} "
                  f"{g * f: .4e} {(g - lk) * f: .3e} {pathr * f: .3e} {sd * f: .3e}  {c['pin']} {c['held']}")


starts = a.starts.replace(":", ",").split(",")   # (A:B:C as well: sbatch --export splits on commas)
W = {}
if a.frm:
    for nm in starts:
        p = C.last_raster(f"{os.path.abspath(a.frm)}/{nm}_")
        w0 = rasterio.open(p).read(1).astype(float)
        W[nm] = run(nm, w0)
        if W[nm] is not None:
            d0 = np.abs(W[nm] - w0)
            print(f"MOVED {nm}: max |h - h_from| over the land {d0[land].max():.6e} m (from {p})", flush=True)
else:
    W["A"] = run("A")
    wA = W["A"]
    rim = land & (np.abs(z - 12.0) < 1e-9) & ((wA < -1e-6) | a.rim_by_ground)
    northrows = sorted(set(r for r, _ in np.argwhere(rim)))
    northrows = northrows[: max(1, len(northrows) // 2)]
    sel = rim & np.isin(np.arange(ny)[:, None] * np.ones_like(z, dtype=int), northrows)
    wB = wA.copy(); wB[sel] -= 0.3
    wC = wA.copy(); wC[rim] = 0.0
    wD = wA.copy(); wD[land] = np.minimum(wA[land], 0.0) - 2.0
    for nm, st in (("B", wB), ("C", wC), ("D", wD)):
        if nm in starts:
            W[nm] = run(nm, st)
ref = next(iter(W.values()))
rim = land & (np.abs(z - 12.0) < 1e-9) & ((ref < -1e-6) | a.rim_by_ground)
print("RIM cells (row,col):", [tuple(int(v) for v in x) for x in np.argwhere(rim)])
for nm, w in W.items():
    report_give(nm, w)
    if w is not None:
        print(f"  rim w_{nm}: {' '.join(f'{x:.9f}' for x in w[rim])}")
names = [n for n in W if W[n] is not None]
for i, n1 in enumerate(names):
    for n2 in names[i + 1:]:
        d = np.abs(W[n1] - W[n2])
        print(f"CMP {n1}-{n2}: max |dh| land {d[land].max():.6e} m, rim {d[rim].max():.6e} m, off rim {d[land & ~rim].max():.6e} m, "
              f"cells over 1 mm {int((d[land] > 1e-3).sum())}")

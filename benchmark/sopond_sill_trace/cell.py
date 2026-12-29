#!/usr/bin/env python3
"""sopond, the bowl's west sill cell (row 5, column 9): the two models' settled tables there, and the cell's groundwater
budget face by face in each (branch sopond-sill-trace, 2026-12-29).

    cell.py <inputs dir> <out dir> <fully coupled stem> <sequentially coupled stem> [--s WIDTH] [--steps-per-year N]
            [--region NAME] [--row R --col C] [--int-out DIR] [--brief]

Reads the LAST written table of each stem (<out>/<stem>_*.tif, the table of record) and, where the run wrote it, the
sequentially coupled run's table after its groundwater solve (<stem>_postgw_*.tif). Every definition is
printed above its numbers.

The Darcy port is that of benchmark/flat_at_level_checks/flat_sill_budget.py (src/face_flux.hpp: harmonic mean of the
two sides' T; T the piecewise Fan form; fdepth = max(200 / (1 + 150 slope), 2); G of src/grid_geometry.cpp). Where the
fully coupled run left a give trace (<stem>.give), the port is checked against the model's own inflow for the cell.

THE TWO LAWS OF STORED WATER (per unit area, w the table against the ground, phi the porosity, s the surface width):
    solve, sequentially coupled   V_q(w) = ( w (1 + phi) + sqrt(w^2 + s^2) (1 - phi) ) / 2        (storedVolume, the smoothed corner)
    solve, fully coupled          V_t(w) = phi min(w, 0) + (1 - phi) clip(w + s, 0, s)^2 / (2 s) + max(w, 0)   (g_surface_taper)
    FillSpillMerge                V_f(w) = w if w > 0 else phi w                                   (the sharp corner; src/WTM.cpp fsm_volume)
V_q is zero at w = -s (1 - phi) / (2 sqrt(phi)); V_f is zero at w = 0.
"""
import argparse
import glob
import os

import numpy as np
import rasterio

ap = argparse.ArgumentParser()
ap.add_argument("inputs"); ap.add_argument("out"); ap.add_argument("int_stem"); ap.add_argument("sep_stem")
ap.add_argument("--s", type=float, default=0.01, help="solver.smoothing.storativity_surface of the runs (m)")
ap.add_argument("--steps-per-year", type=float, default=4.0)
ap.add_argument("--region", default="sopond")
ap.add_argument("--row", type=int, default=5); ap.add_argument("--col", type=int, default=9)
ap.add_argument("--int-out", default="", help="the fully coupled stem's directory, where it is not <out dir>")
ap.add_argument("--brief", action="store_true", help="one line: the cell in the two tables, the difference, and (5)'s prediction")
a = ap.parse_args()
R, s, r0, c0 = a.region, a.s, a.row, a.col
YEAR, EARTH = 31536000.0, 6371000.0


def rd(p):
    with rasterio.open(p) as d:
        return d.read(1).astype(np.float64), d.transform


def last(stem, post=False):
    where = a.int_out if (a.int_out and stem == a.int_stem) else a.out
    f = sorted(glob.glob(f"{where}/{stem}_{'postgw_' if post else ''}0*.tif"))
    return (rd(f[-1])[0], os.path.basename(f[-1])) if f else (None, None)


z, tr = rd(f"{a.inputs}/{R}_t0_topography.tif")
mask = rd(f"{a.inputs}/{R}_t0_mask.tif")[0]
slope = rd(f"{a.inputs}/{R}_t0_slope.tif")[0]
ksat = rd(f"{a.inputs}/{R}_horizontal_ksat.tif")[0]
phi = rd(f"{a.inputs}/{R}_porosity.tif")[0]
precip = rd(f"{a.inputs}/{R}_t0_precipitation.tif")[0]
ny, nx = z.shape
land = mask == 1
lat_line = np.radians(tr.f - np.arange(ny + 1) * tr.a)
dy = EARTH * np.radians(tr.a)
dx_line = EARTH * np.radians(tr.a) * np.cos(lat_line)
dx_row = 0.5 * (dx_line[:-1] + dx_line[1:])
area = (dx_row * dy)[:, None] * np.ones((1, nx))
G_ew, G_jp1, G_jm1 = dy / dx_row, dx_line[1:] / dy, dx_line[:-1] / dy
fdepth = np.maximum(200.0 / (1.0 + 150.0 * slope), 2.0)


def Vq(w, p): return 0.5 * (w * (1 + p) + np.sqrt(w * w + s * s) * (1 - p))
def Vt(w, p): return p * np.minimum(w, 0) + (1 - p) * np.clip(w + s, 0, s) ** 2 / (2 * s) + np.maximum(w, 0)
def Vf(w, p): return np.where(w > 0, w, p * w)


def T(wv, f, k):
    if wv < -1.5:
        return f * k * np.exp((wv + 1.5) / f)
    if wv > 0:
        return k * (1.5 + f)
    return k * (wv + 1.5 + f)


def faces(w, r, c):
    """water LEAVING (r, c) through each face, m/yr over the cell: west, east, north (row - 1), south (row + 1)"""
    h = z + w
    Tc = lambda rr, cc: T(w[rr, cc], fdepth[rr, cc], ksat[rr, cc])
    def out(rr, cc, G):
        if mask[rr, cc] not in (1, 2):
            return 0.0   # the closed outline
        hf = z[rr, cc] if mask[rr, cc] == 2 else h[rr, cc]
        return 2.0 / (1.0 / Tc(r, c) + 1.0 / Tc(rr, cc)) * G * (h[r, c] - hf) * YEAR / area[r, c]
    return out(r, c - 1, G_ew[r]), out(r, c + 1, G_ew[r]), out(r - 1, c, G_jm1[r]), out(r + 1, c, G_jp1[r])


wi, fi = last(a.int_stem)
ws, fs = last(a.sep_stem)
wp, fp = last(a.sep_stem, post=True)
p = phi[r0, c0]
if a.brief:
    d = np.abs(Vt(ws, phi) - Vt(wi, phi)); d[~land] = 0
    rm, cm = divmod(int(np.argmax(d)), nx)
    wl = wp if wp is not None else ws          # the table the cell's loss is taken from
    P = -(precip[r0, c0] - sum(faces(wl, r0, c0))) / a.steps_per_year
    pred = float("nan")
    if P > 0:
        V, lo, hi = Vq(-P / p, p) + P, -1.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if Vq(mid, p) < V else (lo, mid)
        pred = lo
    print(f"BRIEF {a.int_stem:9s} {a.sep_stem:9s} s={s:<6g} steps/yr={a.steps_per_year:<5g} w_fully={wi[r0, c0]: .9e} w_seq_record={ws[r0, c0]: .9e} "
          f"w_seq_solve={(wp[r0, c0] if wp is not None else float('nan')): .9e} -0.75s={-s * (1 - p) / (2 * np.sqrt(p)): .4e} "
          f"P_port={P: .6e} w_predicted={pred: .9e} dVt_cell={d[r0, c0]:.6e} dVt_max={d.max():.6e} at ({rm},{cm})")
    raise SystemExit(0)
print(f"INPUTS {a.inputs} region {R}; grid {ny} x {nx}; surface width s = {s} m; {a.steps_per_year:g} steps a year")
print(f"TABLES fully coupled {fi}; sequentially coupled {fs}; sequentially coupled after its groundwater solve {fp}")
print(f"CELL (row {r0}, column {c0}): ground {z[r0, c0]:.6f} m, porosity {p}, area {area[r0, c0]:.4f} m2, fdepth {fdepth[r0, c0]:.4f} m, "
      f"precipitation {precip[r0, c0]:.6f} m/yr")
print(f"     ground of its neighbors: west {z[r0, c0 - 1]:.6f}, east {z[r0, c0 + 1]:.6f}, north {z[r0 - 1, c0]:.6f}, south {z[r0 + 1, c0]:.6f} m")

d = np.abs(Vt(ws, phi) - Vt(wi, phi)); d[~land] = 0
rm, cm = divmod(int(np.argmax(d)), nx)
print("\n(1) THE DIFFERENCE, as tests/sequential_outlet measures it: |V_t(sequentially coupled) - V_t(fully coupled)| at each land cell, m of stored water")
print(f"    largest {d.max():.6e} m at row {rm}, column {cm}; at the cell {d[r0, c0]:.6e} m; median over the land {np.median(d[land]):.3e} m; "
      f"cells over 1e-6 m: {int((d > 1e-6).sum())} of {int(land.sum())}")
order = np.argsort(d, axis=None)[::-1][:8]
print("    the eight largest: " + "; ".join(f"({i // nx},{i % nx}) {d.flat[i]:.3e}" for i in order))
print("\n(2) THE TABLE AT THE CELL AND BESIDE IT, m against the ground (and the head, m)")
print("    cell        ground      fully coupled w (head)          sequentially coupled w (head)      seq. after its solve w")
for rr, cc, name in ((r0, c0, "the cell"), (r0, c0 - 1, "west"), (r0, c0 + 1, "east"), (r0 - 1, c0, "north"), (r0 + 1, c0, "south")):
    post = f"{wp[rr, cc]: .9e}" if wp is not None else "(not written)"
    print(f"    {name:9s} {z[rr, cc]:10.6f}  {wi[rr, cc]: .9e} ({z[rr, cc] + wi[rr, cc]:.9f})  {ws[rr, cc]: .9e} ({z[rr, cc] + ws[rr, cc]:.9f})  {post}")
w0 = -s * (1 - p) / (2 * np.sqrt(p))
print("\n(3) THE CELL'S STORED WATER IN EACH LAW, m")
print(f"    fully coupled table        w = {wi[r0, c0]: .9e}: V_t = {Vt(wi[r0, c0], p): .6e}  V_q = {Vq(wi[r0, c0], p): .6e}  V_f = {float(Vf(wi[r0, c0], p)): .6e}")
print(f"    sequentially coupled table w = {ws[r0, c0]: .9e}: V_t = {Vt(ws[r0, c0], p): .6e}  V_q = {Vq(ws[r0, c0], p): .6e}  V_f = {float(Vf(ws[r0, c0], p)): .6e}")
print(f"    the table at which V_q is zero, -s (1 - phi) / (2 sqrt(phi)) = {w0:.9e} m; the sequentially coupled table stands {ws[r0, c0] - w0:.3e} m above it")

print("\n(4) THE CELL'S GROUNDWATER, FACE BY FACE (the port; water LEAVING, m/yr over the cell), and rain less the sum:")
print("    what the cell must be GIVEN from above (lake, sheet or FillSpillMerge) to stand still, m/yr")
print("    table                         west        east        north       south       sum         rain - sum (m/yr)   per step (m)")
rows = [("fully coupled", wi), ("sequentially coupled, record", ws)] + ([("sequentially coupled, after solve", wp)] if wp is not None else [])
need = {}
for name, w in rows:
    f = faces(w, r0, c0)
    need[name] = precip[r0, c0] - sum(f)
    print(f"    {name:28s} {f[0]: .6f}  {f[1]: .6f}  {f[2]: .6f}  {f[3]: .6f}  {sum(f): .6f}  {need[name]: .6f}           {need[name] / a.steps_per_year: .6e}")
gp = f"{a.out}/{a.int_stem}.give"
if os.path.exists(gp):
    best = None
    for line in open(gp):
        t = line.split()
        if t and t[0] == "GIVECELL":
            g = dict(x.split("=", 1) for x in t[1:])
            if abs(float(g["z"]) - z[r0, c0]) < 1e-5 and abs(float(g["area"]) - area[r0, c0]) < 1e-6 * area[r0, c0]:
                best = g
    if best:
        print(f"    the fully coupled model's own give trace for the cell (last extended-FSM call; rates x year, m/yr): inflow {float(best['inflow']) * YEAR:.6f} "
              f"(the port's rain - sum: {need['fully coupled']:.6f}), lack {float(best['lack']) * YEAR:.6f}, give {float(best['give']) * YEAR:.6f}, "
              f"held {best['held']}, wet {best['wet']}, S - surf {float(best['S_minus_surf']):.3e} m")
    else:
        print("    (the give trace holds no cell of this ground and area)")

print("\n(5) WHAT THE SHARP CORNER AGAINST THE SMOOTHED ONE PREDICTS FOR THE SEQUENTIALLY COUPLED CELL (a hypothesis, checked here against the table)")
print("    If, each step, FillSpillMerge fills the cell from its table without the step's placement (b, below the ground) to its")
print("    ground, it places P = V_f(0) - V_f(b) = -phi b; the solve, which adds what it is given, ends the step at V_q(w) = V_q(b) + P.")
print("    With P the water the cell loses to the ground in a step (rain - sum above, sign turned, over the steps a year):")
for name in [n for n in need if n.startswith("seq")]:
    P = -need[name] / a.steps_per_year
    if P <= 0:
        print(f"    from '{name}': the cell gains ({-P:.3e} m a step): no prediction")
        continue
    b = -P / p
    V = Vq(b, p) + P
    lo, hi = -1.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if Vq(mid, p) < V else (lo, mid)
    print(f"    from '{name}': P = {P:.6e} m, b = {b:.6e} m, V_q(b) + P = {V:.6e} m, so w = {lo:.9e} m "
          f"(the run's table after its solve: {wp[r0, c0] if wp is not None else float('nan'):.9e}; of record: {ws[r0, c0]:.9e})")

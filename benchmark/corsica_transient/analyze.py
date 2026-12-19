#!/usr/bin/env python3
"""Corsica transient test: analyze.py <work dir>. Reads what run.sh wrote.
Arms: fix1 (fixed 1-yr steps), fix5 (fixed 5-yr steps), adapt (adaptive). Legs: 1 = wet -> dry over
300 yr, 2 = dry -> wet over the next 300 yr. Tables saved every 10 yr.
Per run, from the run log's last row: steps, rejects, passes, exact budget residual / recharge;
the worst exact budget residual / recharge at any report; wall time (three arms side by side).
Then, at every saved time, fix5 and adapt against fix1 over land (the wet slice's mask == 1):
max |difference| in m of water table and the number of cells over 1 cm; and for fix1 the number of
ponded land cells (wtd > 0) and the standing water summed over them (m, cell depths added).
Printed for every 50 yr; the worst over all saves is given at the end.
Then a close-up of the saves after each start (leg 1 at 0 yr, leg 2 at 300 yr), and for each arm
the largest change over the last 10 yr of leg 1 beside the first 10 yr of leg 2: a run that
continues smoothly shows the same size on both sides.
The starting table is band 1 of the restart file that run.sh's `settle` run wrote."""
import sys, os, glob, numpy as np, rasterio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import wtm_log
W = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
land = rasterio.open(os.path.join(here, "inputs", "corsica_wet_mask.tif")).read(1) == 1
start = rasterio.open(glob.glob(f"{W}/settle/e_restart_*.tif")[0]).read(1)
print(f"land cells {land.sum()}")
def series(arm, leg):
    return [rasterio.open(f).read(1) for f in sorted(glob.glob(f"{W}/{arm}_leg{leg}/e_0*.tif"))]   # the snapshots, not the restart file
S = {}
for arm in ("fix1", "fix5", "adapt"):
    for leg in (1, 2):
        L = wtm_log.read_log(f"{W}/{arm}_leg{leg}.txt")
        r = np.array(L.col("exact_budget_residual")) / np.array(L.col("total_recharge_added"))
        wall = [l.split()[1] for l in open(f"{W}/{arm}_leg{leg}.time") if l.startswith("WALL")][-1]
        S[arm, leg] = series(arm, leg)
        print(f"{arm:5s} leg {leg}: wall {wall:>7s} s, steps {L.last('solves_done'):.0f}, rejects {L.last('rejects_done'):.0f}, "
              f"passes {L.last('coupling_passes_total'):.0f}, budget at end {r[-1]:+.2e}, worst at any report {np.abs(r).max():.2e}, saves {len(S[arm, leg])}")
worst = {"fix5": (0, 0, 0), "adapt": (0, 0, 0)}
print("\n  t_yr | fix5 - fix1: max m, cells > 1 cm | adapt - fix1: max m, cells > 1 cm | fix1: ponded cells, standing water (m)")
for leg in (1, 2):
    n = min(len(S[a, leg]) for a in ("fix1", "fix5", "adapt"))
    for k in range(n):
        t = (leg - 1) * 300 + 10 * k
        ref = S["fix1", leg][k]; row = []
        for a in ("fix5", "adapt"):
            d = np.abs(S[a, leg][k] - ref)[land]
            row.append((d.max(), int((d > 0.01).sum())))
            if d.max() > worst[a][0]: worst[a] = (d.max(), int((d > 0.01).sum()), t)
        if t % 50 == 0:
            p = (ref > 0) & land
            print(f"  {t:4d} | {row[0][0]:.3e} {row[0][1]:5d} | {row[1][0]:.3e} {row[1][1]:5d} | {int(p.sum()):4d} {ref[p].sum():10.3f}")
for a in ("fix5", "adapt"):
    print(f"worst over all saves, {a} against fix1: {worst[a][0]:.3e} m ({worst[a][1]} cells > 1 cm) at {worst[a][2]} yr")
for a in ("fix1", "fix5", "adapt"):
    d = np.abs(S[a, 2][-1] - start)[land]
    print(f"{a}: table at 600 yr against the starting table: max {d.max():.3e} m, median {np.median(d):.3e} m, cells > 1 cm {(d > 0.01).sum()}")
d = (S["fix1", 1][-1] - start)[land]
print(f"fix1: table at 300 yr (driest) minus the starting table: min {d.min():.3f} m, median {np.median(d):.3e} m, cells lower by more than 1 cm {(d < -0.01).sum()}")

print("\n# Close-up of the first saves after each start (0 yr: leg 1; 300 yr: leg 2), against fix1 at the same time.")
for leg in (1, 2):
    for k in (1, 2, 3, 5, 8):
        t = (leg - 1) * 300 + 10 * k; ref = S["fix1", leg][k]; out = []
        for a in ("fix5", "adapt"):
            d = np.where(land, np.abs(S[a, leg][k] - ref), 0.0); i = np.unravel_index(d.argmax(), d.shape)
            out.append(f"{a}: max {d.max():.3e} m at ({i[0]},{i[1]}), > 1 cm {int((d > 0.01).sum())}, > 1 m {int((d > 1).sum())}")
        print(f"t = {t:3d} yr | " + " | ".join(out))
for a in ("fix1", "fix5", "adapt"):
    before = np.abs(S[a, 1][-1] - S[a, 1][-2])[land].max(); after = np.abs(S[a, 2][1] - S[a, 2][0])[land].max()
    print(f"{a}: change over the last 10 yr of leg 1: max {before:.3e} m; over the first 10 yr of leg 2: max {after:.3e} m")

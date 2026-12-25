#!/usr/bin/env python3
"""The map of what reaches the outlet at equilibrium, against the HUC-10 and the DEM watershed.

Reads spill_at_equilibrium.py's spill_joint.npz (one grid for both boxes). Over a hillshade: the DEM run's cells whose
water reaches the outlet at equilibrium (light), its cells whose water ends in a lake below its sill (orange), its standing
water (blue), the HUC-10 run's cells that reach the outlet outside the DEM inputs (hatched gray); the HUC-10's outline in
black, the DEM watershed's (every depression full) in gray and dashed; the outlet. The largest patches where the HUC-10 and
the DEM watershed part are named with their areas, from the same arrays.

Usage: spill_map.py <spill_joint.npz> <map.png>
"""
import math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap

J = np.load(sys.argv[1])
MAP = sys.argv[2]
CPD = int(J["cpd"])
W, E, S, N = (int(v) for v in J["box"])
LAT0 = 0.5 * (44.02 + 44.18)                                # make_inputs.py's
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(LAT0))
km2 = dx * dy / 1e6
z, huc, dem = J["z"], J["huc"], J["dem"]
cd, ch, sd = J["contrib_dem"], J["contrib_huc"], J["standing_dem"]
ny, nx = z.shape
west, east, south, north = W / CPD, E / CPD, S / CPD, N / CPD
lon = west + (np.arange(nx) + 0.5) / CPD
lat = north - (np.arange(ny) + 0.5) / CPD

plt.rcParams.update({"axes.labelweight": "bold", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
shade = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(z, nan=np.nanmean(z)), vert_exag=5, dx=dx, dy=dy)
shade = np.ma.masked_where(np.isnan(z), shade)
fig, ax = plt.subplots(figsize=(12, 6.0), constrained_layout=True)
ext = (west, east, south, north)
ax.imshow(shade, cmap="gray", extent=ext, vmin=-0.3, vmax=1.3, interpolation="nearest")
cls = np.where(dem & sd, 3, np.where(dem & cd, 1, np.where(dem & ~cd, 2, 0))).astype(float)
ax.imshow(np.ma.masked_equal(cls, 0), cmap=ListedColormap(["#b8e186", "#e66101", "#2166ac"]), vmin=1, vmax=3, alpha=0.7,
          extent=ext, interpolation="nearest")
lobe = huc & ~dem
ax.contourf(lon, lat, (lobe & ch).astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
ax.contour(lon, lat, huc.astype(float), levels=[0.5], colors="k", linewidths=2.4)
ax.contour(lon, lat, dem.astype(float), levels=[0.5], colors="0.35", linewidths=2.2, linestyles="--")
oy, ox = (int(v) for v in J["outlet"])
ax.plot(lon[ox], lat[oy], "o", ms=9, mfc="w", mec="k", mew=2)
ax.annotate("outlet", (lon[ox], lat[oy]), xytext=(-10, 8), textcoords="offset points", fontweight="bold", ha="right",
            va="bottom", bbox=dict(fc="w", ec="none", alpha=0.85, pad=1))

def patch(lab, i):
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argsort(sizes)[::-1][i]) + 1
    p = lab == k
    ys, xs = np.nonzero(p)
    return p, ys.mean(), xs.mean()
box = dict(fc="w", ec="none", alpha=0.85, pad=1.5)
for lab, i, name, off, which in ((J["dem_only"], 0, "western upland", (0, 60), cd), (J["dem_only"], 1, "eastern patch", (-30, -70), cd),
                                 (J["huc_only"], 0, "southern lobe", (-150, -10), ch)):
    p, r, c = patch(lab, i)
    run = "DEM run" if which is cd else "HUC-10 run, closed outline"
    ax.annotate(f"{name}: {p.sum() * km2:.1f} km$^2$\n{(p & which).sum() * km2:.1f} km$^2$ reach the outlet\n({run})",
                (lon[int(round(c))], lat[int(round(r))]), xytext=off, textcoords="offset points", ha="center",
                va="bottom" if off[1] > 0 else "top", fontweight="bold", fontsize=10, bbox=box,
                arrowprops=dict(arrowstyle="-", lw=1.4, color="k"))
ax.text(0.5, -0.16, "black: HUC-10      gray dashed: DEM watershed, every depression full\n"
        "green: reaches the outlet at equilibrium      orange: ends in a lake below its sill      blue: standing water\n"
        "hatched: reaches the outlet in the HUC-10 run (not in the DEM inputs)",
        transform=ax.transAxes, fontweight="bold", fontsize=9, ha="center", va="top")
ax.set_xlim(west, east)
ax.set_ylim(south, north)
ax.set_aspect(1.0 / math.cos(math.radians(LAT0)))
ax.set_xlabel("Longitude [°E]")
ax.set_ylabel("Latitude [°N]")
try:
    sys.path.insert(0, os.path.expanduser("~/.claude/skills/wickert-figures/scripts"))
    from figcheck import check_figure
    check_figure(fig)
except ImportError:
    pass
fig.savefig(MAP, dpi=150)
print(f"wrote {MAP}")

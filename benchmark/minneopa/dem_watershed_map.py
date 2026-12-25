#!/usr/bin/env python3
"""The map of the outlet's DEM watershed against the HUC-10, over a hillshade.

The HUC-10's outline in black, the DEM watershed's (every depression full, the model's routing) in gray and dashed,
the cells in the HUC-10 alone shaded orange and those in the DEM watershed alone green, and the outlet. Both sets of
inputs are on one grid of cells; the map covers both boxes, the ground taken from either (they are the same raster
where they overlap). The largest patch of each kind is named on the map.

Usage: dem_watershed_map.py <map.png>   (reads inputs_3600_basin_outlet and inputs_3600_dem_outlet beside it)
"""
import math, os, sys
import numpy as np, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
CPD, MAP = 3600, sys.argv[1]
LAT0 = 0.5 * (44.02 + 44.18)                                # make_inputs.py's

def read(name):
    d = os.path.join(HERE, name)
    with rasterio.open(os.path.join(d, "minneopa_t0_topography.tif")) as s:
        z, t = s.read(1).astype(float), s.transform
    with rasterio.open(os.path.join(d, "minneopa_t0_mask.tif")) as s:
        m = s.read(1)
    return z, m, round(t.c * CPD), round(t.f * CPD)          # west and north edges in whole cells
zh, mh, wh, nh = read("inputs_3600_basin_outlet")
zd, md, wd, nd = read("inputs_3600_dem_outlet")
W, N = min(wh, wd), max(nh, nd)
E = max(wh + zh.shape[1], wd + zd.shape[1])
S = min(nh - zh.shape[0], nd - zd.shape[0])
ny, nx = N - S, E - W
z = np.full((ny, nx), np.nan)
huc, dem = np.zeros((ny, nx), bool), np.zeros((ny, nx), bool)
for zz, mm, w, n, sel in ((zh, mh, wh, nh, huc), (zd, md, wd, nd, dem)):
    r, c = N - n, w - W
    z[r:r + zz.shape[0], c:c + zz.shape[1]] = zz
    sel[r:r + zz.shape[0], c:c + zz.shape[1]] = mm == 1
(oy,), (ox,) = np.nonzero(md == 2)
oy, ox = oy + N - nd, ox + wd - W
only_huc, only_dem = huc & ~dem, dem & ~huc
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(LAT0))
km2 = dx * dy / 1e6
both = (huc & dem).sum()
print(f"map: {ny} x {nx} cells; HUC-10 {huc.sum() * km2:.2f} km^2, DEM watershed {dem.sum() * km2:.2f} km^2, in both "
      f"{both * km2:.2f}, HUC-10 only {only_huc.sum() * km2:.2f}, DEM only {only_dem.sum() * km2:.2f}, IoU {both / (huc | dem).sum():.4f}")

def largest(where):
    lab, k = ndimage.label(where, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:]
    i = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == i)
    return ys.mean(), xs.mean(), sizes[i - 1] * km2

west, east, south, north = W / CPD, E / CPD, S / CPD, N / CPD
lon = west + (np.arange(nx) + 0.5) / CPD
lat = north - (np.arange(ny) + 0.5) / CPD
plt.rcParams.update({"axes.labelweight": "bold", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
shade = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(z, nan=np.nanmean(z)), vert_exag=5, dx=dx, dy=dy)
shade = np.ma.masked_where(np.isnan(z), shade)
fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
ext = (west, east, south, north)
ax.imshow(shade, cmap="gray", extent=ext, vmin=-0.3, vmax=1.3, interpolation="nearest")
diff = np.where(only_huc, 1, np.where(only_dem, 2, 0)).astype(float)
ax.imshow(np.ma.masked_equal(diff, 0), cmap=ListedColormap(["#e66101", "#1a9850"]), vmin=1, vmax=2, alpha=0.75,
          extent=ext, interpolation="nearest")
ax.contour(lon, lat, huc.astype(float), levels=[0.5], colors="k", linewidths=2.4)
ax.contour(lon, lat, dem.astype(float), levels=[0.5], colors="0.45", linewidths=2.2, linestyles="--")
ax.plot(lon[ox], lat[oy], "o", ms=9, mfc="w", mec="k", mew=2)
ax.annotate("outlet", (lon[ox], lat[oy]), xytext=(-10, 8), textcoords="offset points", fontweight="bold", ha="right",
            va="bottom", bbox=dict(fc="w", ec="none", alpha=0.85, pad=1))
for where, name, off in ((only_huc, "HUC-10 only", (95, -20)), (only_dem, "DEM watershed only", (0, 28))):
    r, c, a = largest(where)
    ax.annotate(f"{name}\n{a:.1f} km$^2$", (lon[int(round(c))], lat[int(round(r))]), xytext=off, textcoords="offset points",
                ha="center", va="top" if off[1] < 0 else "bottom", fontweight="bold",
                bbox=dict(fc="w", ec="none", alpha=0.85, pad=1), arrowprops=dict(arrowstyle="-", lw=1.4, color="k"))
ax.text(0.995, 0.02, "black: HUC-10      gray dashed: DEM watershed, every depression full\n"
        "orange: HUC-10 only      green: DEM watershed only", transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right",
        bbox=dict(fc="w", ec="none", alpha=0.85, pad=2))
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

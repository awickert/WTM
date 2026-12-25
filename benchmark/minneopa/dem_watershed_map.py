#!/usr/bin/env python3
"""The map of the outlet's DEM watershed against the HUC-10, over a hillshade (dem_watershed.py made the watershed).

The HUC-10's outline in black, the DEM watershed's in gray and dashed, the cells in the HUC-10 alone shaded orange and
those in the DEM watershed alone green, and the outlet. The largest patch of each kind is named on the map.

Usage: dem_watershed_map.py <cells per degree> <watershed_<cpd>.tif> <map.png>
"""
import math, os, sys
import numpy as np, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
CPD, SHED, MAP = int(sys.argv[1]), sys.argv[2], sys.argv[3]
INPUTS = os.path.join(HERE, f"inputs_{CPD}_basin_outlet")
WEST, EAST, SOUTH, NORTH = -94.43, -94.07, 44.02, 44.18     # make_inputs.py
with rasterio.open(os.path.join(INPUTS, "minneopa_t0_topography.tif")) as s:
    z = s.read(1).astype(float)
with rasterio.open(os.path.join(INPUTS, "minneopa_t0_mask.tif")) as s:
    mask = s.read(1)
with rasterio.open(SHED) as s:
    dem = s.read(1) > 0
ny, nx = z.shape
(oy,), (ox,) = np.nonzero(mask == 2)
huc = mask == 1
only_huc, only_dem = huc & ~dem, dem & ~huc
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(0.5 * (SOUTH + NORTH)))
km2 = dx * dy / 1e6

def largest(where):
    lab, k = ndimage.label(where, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:]
    i = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == i)
    return ys.mean(), xs.mean(), sizes[i - 1] * km2

plt.rcParams.update({"axes.labelweight": "bold", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
ext = (WEST, EAST, SOUTH, NORTH)
shade = LightSource(azdeg=315, altdeg=45).hillshade(z, vert_exag=5, dx=dx, dy=dy)
fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
ax.imshow(shade, cmap="gray", extent=ext, vmin=-0.3, vmax=1.3, interpolation="nearest")
diff = np.where(only_huc, 1, np.where(only_dem, 2, 0)).astype(float)
ax.imshow(np.ma.masked_equal(diff, 0), cmap=ListedColormap(["#e66101", "#1a9850"]), vmin=1, vmax=2, alpha=0.8,
          extent=ext, interpolation="nearest")
lon = WEST + (np.arange(nx) + 0.5) / CPD
lat = NORTH - (np.arange(ny) + 0.5) / CPD
ax.contour(lon, lat, huc.astype(float), levels=[0.5], colors="k", linewidths=2.4)
ax.contour(lon, lat, dem.astype(float), levels=[0.5], colors="0.6", linewidths=2.0, linestyles=(0, (4, 2)))
olon, olat = lon[ox], lat[oy]
ax.plot(olon, olat, "o", ms=9, mfc="w", mec="k", mew=2)
ax.annotate("outlet", (olon, olat), xytext=(14, 4), textcoords="offset points", fontweight="bold", va="bottom",
            bbox=dict(fc="w", ec="none", alpha=0.85, pad=1))
for where, name, off in ((only_huc, "HUC-10 only", (-60, -45)), (only_dem, "DEM only", (60, -45))):
    if where.any():
        r, c, a = largest(where)
        ax.annotate(f"{name}\n{a:.2f} km$^2$", (WEST + (c + 0.5) / CPD, NORTH - (r + 0.5) / CPD), xytext=off,
                    textcoords="offset points", ha="center", va="top", fontweight="bold",
                    bbox=dict(fc="w", ec="none", alpha=0.85, pad=1), arrowprops=dict(arrowstyle="-", lw=1.4, color="k"))
ax.text(0.01, 0.02, "black: HUC-10 outline    gray dashed: DEM watershed, the model's routing\n"
        "orange: in the HUC-10 alone    green: in the DEM watershed alone", transform=ax.transAxes, fontweight="bold",
        fontsize=9, bbox=dict(fc="w", ec="none", alpha=0.85, pad=2))
ax.set_xlim(WEST, EAST)
ax.set_ylim(SOUTH, NORTH)
ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (SOUTH + NORTH))))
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

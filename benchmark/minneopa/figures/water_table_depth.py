#!/usr/bin/env python3
"""Map of the settled water table on the Minneopa Creek HUC-10, as depth relative to the ground surface.

Usage: water_table_depth.py <snapshot.tif> <inputs directory> <out stem>
Colors: Crameri's `vik` (Scientific colour maps), reversed, centered on the ground surface: blue where water
stands above the ground, red to brown where the water table lies below it. The color limits are a choice
(plus and minus 4 m); values beyond them take the end colors, and the bar's arrows say so.
"""
import math, os, sys
import numpy as np, rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm

sys.path.insert(0, os.path.expanduser("~/.claude/skills/wickert-figures/scripts"))
try:
    from figstyle import use_style
    from figcheck import check_figure
except ImportError:
    use_style = lambda: None
    check_figure = None

snap, inputs, stem = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = 4.0   # m
with rasterio.open(snap) as s:
    wtd = s.read(1).astype(float); T = s.transform
mask = rasterio.open(os.path.join(inputs, "minneopa_t0_mask.tif")).read(1) > 0
ny, nx = wtd.shape
lat = T.f + 0.5 * ny * T.e
dy = math.radians(abs(T.e)) * 6371.0            # km a row
dx = math.radians(T.a) * 6371.0 * math.cos(math.radians(lat))
rows, cols = np.where(mask)
r0, r1, c0, c1 = rows.min() - 8, rows.max() + 9, cols.min() - 8, cols.max() + 9
w = np.where(mask, wtd, np.nan)[r0:r1, c0:c1]
m = mask[r0:r1, c0:c1]
extent = [0.0, (c1 - c0) * dx, 0.0, (r1 - r0) * dy]

use_style()
vik = np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vik.txt"))
cmap = ListedColormap(vik[::-1]); cmap.set_bad("1.0")
fig, ax = plt.subplots(figsize=(10.0, 5.2), constrained_layout=True)
im = ax.imshow(w, cmap=cmap, norm=TwoSlopeNorm(vmin=-LIMIT, vcenter=0.0, vmax=LIMIT), extent=extent, interpolation="nearest")
ax.contour(np.linspace(extent[0], extent[1], m.shape[1]), np.linspace(extent[3], extent[2], m.shape[0]), m.astype(float), levels=[0.5], colors="k", linewidths=1.2)
ax.set_aspect("equal")
ax.set_xlabel("Distance east [km]", fontweight="bold")
ax.set_ylabel("Distance north [km]", fontweight="bold")
cb = fig.colorbar(im, ax=ax, extend="both", shrink=0.86, pad=0.02, ticks=[-4, -3, -2, -1, 0, 1, 2, 3, 4])
cb.set_label("Water table above ground surface [m]", fontweight="bold")
if check_figure is not None:
    check_figure(fig)
fig.savefig(stem + ".png", dpi=220); fig.savefig(stem + ".pdf")
x = wtd[mask]
print(f"{snap}: {int(mask.sum())} land cells; water table relative to ground: min {x.min():.2f}, median {np.median(x):.3f}, max {x.max():.2f} m; "
      f"beyond the color limits of +/-{LIMIT:g} m: {int((x < -LIMIT).sum())} cells below, {int((x > LIMIT).sum())} above")

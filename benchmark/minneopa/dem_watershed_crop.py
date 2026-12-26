#!/usr/bin/env python3
"""The box of the dem inputs: the widened box (dem_watershed_widen.py) cut to the closed watershed and a margin.

The watershed is found again on the cut box, by watershed_of_outlet.x as before, and must be the same cells to the last
one: the margin is wide enough only if cutting changes nothing. Writes, for make_inputs.py ... dem, in <outdir>:
  topography_dem_<cpd>.tif  the cut box's ground (the inputs' own where it overlaps make_inputs.py's box)
  watershed_dem_<cpd>.tif   1 in the watershed; its tags give the outlet's row and column on the cut box
<cpd> is the widened box's cells per degree, read from its grid (3600 for about 30 m).

Usage: dem_watershed_crop.py <tool> <widened dir> <margin in cells> <outdir>
"""
import os, subprocess, sys
import numpy as np, rasterio
from rasterio.windows import Window

TOOL, WIDE, MARGIN, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with rasterio.open(os.path.join(WIDE, "watershed.tif")) as s:
    shed = s.read(1) > 0
    tags = s.tags()
    CPD = int(round(1.0 / s.transform.a))   # the grid of the widened box (dem_watershed_widen.py --cpd)
oy, ox = int(tags["outlet_row"]), int(tags["outlet_column"])
ys, xs = np.nonzero(shed)
y0, y1 = ys.min() - MARGIN, ys.max() + MARGIN + 1
x0, x1 = xs.min() - MARGIN, xs.max() + MARGIN + 1
ny, nx = shed.shape
if y0 < 0 or x0 < 0 or y1 > ny or x1 > nx:
    raise SystemExit(f"the widened box has no margin of {MARGIN} cells around the watershed")
win = Window(x0, y0, x1 - x0, y1 - y0)
os.makedirs(os.path.join(OUT, "tool"), exist_ok=True)
with rasterio.open(os.path.join(WIDE, "topography.tif")) as s:
    z = s.read(1, window=win)
    profile = s.profile
    profile.update(width=x1 - x0, height=y1 - y0, transform=s.window_transform(win))
topo = os.path.join(OUT, f"topography_dem_{CPD}.tif")
with rasterio.open(topo, "w", **profile) as d:
    d.write(z, 1)
t = profile["transform"]
print(f"cut: rows {y0}-{y1 - 1}, columns {x0}-{x1 - 1} of the widened box, {y1 - y0} x {x1 - x0} cells, west {t.c:.10f}, "
      f"north {t.f:.10f}; margin {MARGIN} cells beyond the watershed")
r = subprocess.run([TOOL, topo, str(oy - y0), str(ox - x0), os.path.join(OUT, "tool")], capture_output=True, text=True)
print(r.stdout.replace("\x1b[2K", ""), end="")
print(f"watershed_of_outlet.x: exit {r.returncode} {r.stderr.strip()}")
cut = np.fromfile(os.path.join(OUT, "tool", "leaves_by.u8"), dtype=np.uint8).reshape(y1 - y0, x1 - x0) == 3
before = shed[y0:y1, x0:x1]
print(f"the watershed on the cut box: {int(cut.sum())} cells; on the widened box {int(shed.sum())}; differing cells "
      f"{int((cut != before).sum())}")
if (cut != before).any() or cut.sum() != shed.sum():
    raise SystemExit("cutting the box changed the watershed: widen the margin")
profile.update(dtype="uint8", nodata=None)
with rasterio.open(os.path.join(OUT, f"watershed_dem_{CPD}.tif"), "w", **profile) as d:
    d.write(cut.astype(np.uint8), 1)
    d.update_tags(outlet_row=oy - y0, outlet_column=ox - x0, made_by="benchmark/minneopa/dem_watershed_crop.py",
                  from_box=WIDE, rows=f"{y0}-{y1 - 1}", columns=f"{x0}-{x1 - 1}")
print(f"wrote {OUT}/topography_dem_{CPD}.tif and watershed_dem_{CPD}.tif")

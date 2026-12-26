#!/usr/bin/env python3
"""Test: make_inputs.py puts each cell's ground where its rasters say the cell is, at every cells-per-degree.

  python3 test_make_inputs_grid.py           the test, on the make_inputs.py beside it
  python3 test_make_inputs_grid.py --bites   the same test on make_inputs.py as it was before the grid was fixed
                                             (git f7599727), which must fail at 360 and 120 and pass at 600

What it holds, and where it reads. A synthetic 1 m "tile" (in degrees, 1/7200-degree cells, laid on the cell edges of
every grid tested) carries ground that is a plane in longitude and latitude, z = 1000 (lat - 44) + 100 (lon + 94.5) m,
so the average over any cell made of whole tile cells is the plane at the cell's center. make_inputs.py runs on it
(gdalwarp from the path, or GDALBIN) in a copy of the tree, and the test reads the topography it WRITES:
  grid       the cells are 1/cpd degree, the grid's northwest corner is the box's (-94.43 E, 44.18 N), and it covers
             the whole box (minneopa_box.py)
  in place   at every cell the written ground is the plane at the center the raster's own transform gives that cell,
             to 1 mm. This is the identity the bug broke: the ground stood where gdalwarp put it, the raster said
             another place.
Cells per degree: 600 (the box is whole cells; the old code was right), 360 and 120 (it is not; the old code
stretched round(0.36 cpd) x round(0.16 cpd) cells over the box and labeled them as 1/cpd-degree cells from its
southwest corner).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import rasterio
from rasterio.transform import from_origin

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CPDS = (600, 360, 120)
FINE = 7200                                       # the tile's cells per degree: every grid tested is whole tile cells
T_WEST, T_NORTH, T_NX, T_NY = -94.44, 44.20, 2880, 1440   # the tile: -94.44 to -94.04 E, 44.00 to 44.20 N


def plane(lon, lat):
    return 1000.0 * (lat - 44.0) + 100.0 * (lon + 94.5)


def build_tree(tmp, script_text):
    """A copy of the tree's two directories make_inputs.py needs, with script_text as make_inputs.py."""
    m = os.path.join(tmp, "benchmark", "minneopa")
    os.makedirs(m)
    os.makedirs(os.path.join(tmp, "tests"))
    shutil.copy(os.path.join(ROOT, "tests", "wtm_testgrid.py"), os.path.join(tmp, "tests"))
    if os.path.exists(os.path.join(HERE, "minneopa_box.py")):
        shutil.copy(os.path.join(HERE, "minneopa_box.py"), m)
    with open(os.path.join(m, "make_inputs.py"), "w") as f:
        f.write(script_text)
    data = os.path.join(tmp, "data")
    tiles = os.path.join(data, "3DEP_1m_MN_RiverEast_B23")
    os.makedirs(tiles)
    lon = T_WEST + (np.arange(T_NX) + 0.5) / FINE
    lat = T_NORTH - (np.arange(T_NY) + 0.5) / FINE
    z = plane(lon[None, :], lat[:, None]).astype(np.float32)
    with rasterio.open(os.path.join(tiles, "tile.tif"), "w", driver="GTiff", height=T_NY, width=T_NX, count=1,
                       dtype="float32", crs="EPSG:4326", transform=from_origin(T_WEST, T_NORTH, 1 / FINE, 1 / FINE)) as d:
        d.write(z, 1)
    huc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[-94.40, 44.04], [-94.10, 44.04], [-94.10, 44.16], [-94.40, 44.16], [-94.40, 44.04]]]}}]}
    with open(os.path.join(data, "huc10_0702000709.geojson"), "w") as f:
        json.dump(huc, f)
    return m, data


def check(script_text):
    """{cpd: [failures]} for make_inputs.py given as text."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        m, data = build_tree(tmp, script_text)
        for cpd in CPDS:
            fails = []
            r = subprocess.run([sys.executable, os.path.join(m, "make_inputs.py"), str(cpd)], capture_output=True, text=True,
                               env=dict(os.environ, MINNEOPA_DATA=data))
            if r.returncode:
                out[cpd] = [f"make_inputs.py exit {r.returncode}: {r.stderr.strip()[-300:]}"]
                continue
            with rasterio.open(os.path.join(m, f"inputs_{cpd}_1m", "minneopa_t0_topography.tif")) as s:
                z, t = s.read(1).astype(np.float64), s.transform
            ny, nx = z.shape
            if abs(t.a - 1 / cpd) > 1e-12 or abs(t.e + 1 / cpd) > 1e-12:
                fails.append(f"cells {t.a!r} by {-t.e!r} degree, not 1/{cpd}")
            if abs(t.c + 94.43) > 1e-9 or abs(t.f - 44.18) > 1e-9:
                fails.append(f"northwest corner {t.c!r} E {t.f!r} N, not the box's -94.43 E 44.18 N")
            south, east = t.f + ny * t.e, t.c + nx * t.a
            if south > 44.02 + 1e-9 or east < -94.07 - 1e-9:
                fails.append(f"the grid ends at {south!r} N, {east!r} E, inside the box (44.02 N, -94.07 E)")
            lon = t.c + (np.arange(nx) + 0.5) * t.a
            lat = t.f + (np.arange(ny) + 0.5) * t.e
            d = np.abs(z - plane(lon[None, :], lat[:, None]))
            if d.max() > 1e-3:
                fails.append(f"the ground is not where the raster places it: |written - plane at the cell's center| median "
                             f"{np.median(d):.4f} m, largest {d.max():.4f} m ({ny} x {nx} cells)")
            out[cpd] = fails
            print(f"  {cpd:4d} cells per degree: {ny} x {nx} cells, northwest corner {t.c:.6f} E {t.f:.6f} N, south edge "
                  f"{south:.6f}, east edge {east:.6f}; |written - plane| largest {d.max():.2e} m: "
                  f"{'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return out


def main():
    if "--bites" in sys.argv:
        old = subprocess.run(["git", "-C", ROOT, "show", "f7599727:benchmark/minneopa/make_inputs.py"], capture_output=True,
                             text=True, check=True).stdout
        print("BITE: make_inputs.py before the fix (f7599727); 360 and 120 must fail, 600 must pass")
        res = check(old)
        ok = bool(res[360]) and bool(res[120]) and not res[600]
        print("BITE " + ("BITES: the test fails where the old grid was wrong, and only there" if ok else "DOES NOT BITE"))
        return 0 if ok else 1
    print("make_inputs.py grid test")
    with open(os.path.join(HERE, "make_inputs.py")) as f:
        res = check(f.read())
    bad = [c for c in CPDS if res[c]]
    print("PASS" if not bad else f"FAIL at {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

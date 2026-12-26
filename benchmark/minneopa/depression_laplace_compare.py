#!/usr/bin/env python3
"""HOW FAR EACH START IS FROM THE SETTLED TABLE, and the settled tables against the saturated run (depression Laplace,
2026-12-26). Every table is the model's wtd (depth relative to the ground, positive upwards; > 0 standing water).
  the settled table: the last report of a run (<stem>_0*yr.tif); the reference REF (default fine_sat_r1).
  TABLE lines: each run's settled table minus REF's on the land: median and max of |difference|, cells over 1 mm, 1 cm.
  START lines: each start (start_<variant>.tif from depression_laplace.py, or another raster named with --start
      stem=path) minus REF's settled table: d > 0 the start is too high, d < 0 too low. On all land and by class:
      the settled state (lake: wtd > 0; at the ground: -0.01 < wtd <= 0; shallow -1 to -0.01; -5 to -1; deeper than -5 m),
      whether a full depression floods the cell (flooded.tif), and whether its upstream area is >= 1 km^2. Per class: cells,
      median d, 5th and 95th percentiles, the share too high by more than 0.1 m and too low by more than 0.1 m (0.1 m: a
      PROPOSAL). Written as diff_<stem>.tif (start minus settled, 0 off the land) for maps.
  VOLUME: water held against saturated, sum over land of area * (wtd if wtd > 0, else porosity * wtd), porosity at the
      surface (no change with depth); negative = lacking.
  HELD: the model's water held, benchmark/fdepth_scale/minneopa_water_held.py's V(wtd) with the surface taper L 0.01
      (smoothing.storativity_surface of these configs) and its cell areas, summed over the land: each start's against
      REF's settled table (start minus settled; negative = the start holds less), and each settled table's.
    python3 depression_laplace_compare.py --runs <dir> --starts <dir> --inputs <dir> [--ref fine_sat_r1] [--start stem=path ...]
"""
import argparse, glob, os
import numpy as np, rasterio
sys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fdepth_scale")
import sys
sys.path.insert(0, sys_path)
from minneopa_water_held import V as held_V, areas as held_areas
L_TAPER = 0.01

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--starts", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--ref", default="fine_sat_r1")
ap.add_argument("--start", action="append", default=[])
a = ap.parse_args()
read = lambda p: rasterio.open(p).read(1).astype(np.float64)
with rasterio.open(os.path.join(a.inputs, "minneopa_t0_mask.tif")) as s:
    land, t, prof = s.read(1) == 1, s.transform, s.profile
por = read(os.path.join(a.inputs, "minneopa_porosity.tif"))
R = 6371000.0
lat = t.f + (np.arange(land.shape[0]) + 0.5) * t.e
area = np.repeat((R * np.radians(abs(t.a)) * np.cos(np.radians(lat)) * R * np.radians(abs(t.e)))[:, None], land.shape[1], 1)
last = lambda stem: sorted(glob.glob(f"{a.runs}/{stem}_0*yr.tif"))[-1]
vol = lambda w: (area * np.where(w > 0, w, por * w))[land].sum()
ref = read(last(a.ref))
A_held = held_areas(t, land.shape)
held = lambda w: float((held_V(w, por, L_TAPER) * A_held)[land].sum())
H_ref = held(ref)
print(f"HELD reference {a.ref} settled: {H_ref:.6e} m^3")
print(f"COMPARE reference {last(a.ref)}; land {land.sum()} cells; its water against saturated {vol(ref):.4e} m^3")
stems = sorted({os.path.basename(p).rsplit("_", 2)[0] for p in glob.glob(f"{a.runs}/*_0*yr.tif")} - {a.ref})
for stem in stems:
    w = read(last(stem))
    d = np.abs(w - ref)[land]
    print(f"COMPARE TABLE {stem} against {a.ref}: median {np.median(d):.3e} m, max {d.max():.3e} m, over 1 mm {(d > 1e-3).sum()}, "
          f"over 1 cm {(d > 1e-2).sum()}; its water against saturated {vol(w):.4e} m^3 ({os.path.basename(last(stem))})")
    print(f"HELD {stem} settled: {held(w):.6e} m^3, minus {a.ref}'s settled {held(w) - H_ref:+.4e} m^3")
fl = read(os.path.join(a.starts, "flooded.tif")) > 0.5
up = read(os.path.join(a.starts, "upstream_area_km2.tif")) >= 1.0
classes = [("all land", land), ("settled lake (wtd>0)", land & (ref > 0)), ("settled at ground (-0.01,0]", land & (ref <= 0) & (ref > -0.01)),
           ("settled -1 to -0.01", land & (ref <= -0.01) & (ref > -1)), ("settled -5 to -1", land & (ref <= -1) & (ref > -5)),
           ("settled below -5", land & (ref <= -5)), ("in a full depression", land & fl), ("not in a full depression", land & ~fl),
           ("upstream area >= 1 km2", land & up), ("upstream area < 1 km2", land & ~up)]
starts = [(os.path.basename(p)[6:-4], p) for p in sorted(glob.glob(os.path.join(a.starts, "start_*.tif")))]
starts += [tuple(s.split("=", 1)) for s in a.start]
starts += [("saturated", None)]
for stem, path in starts:
    s0 = np.zeros(land.shape) if path is None else read(path)
    d = np.where(land, s0 - ref, 0.0)
    print(f"HELD START {stem}: {held(s0):.6e} m^3, minus {a.ref}'s settled {held(s0) - H_ref:+.4e} m^3 "
          f"({(held(s0) - H_ref) / A_held[land].sum():+.4f} m over the land)")
    print(f"COMPARE START {stem} ({path}) minus the settled {a.ref}; water against saturated {vol(s0):.4e} m^3 (settled {vol(ref):.4e})")
    for name, m in classes:
        if not m.any():
            print(f"    {name:28s} cells 0")
            continue
        x = d[m]
        p5, p50, p95 = np.percentile(x, [5, 50, 95])
        print(f"    {name:28s} cells {m.sum():7d}  median {p50:+8.3f}  p5 {p5:+8.3f}  p95 {p95:+8.3f}  "
              f"too high >0.1 m {np.mean(x > 0.1):6.3f}  too low <-0.1 m {np.mean(x < -0.1):6.3f}")
    p = dict(prof)
    p.update(dtype="float32", nodata=None, count=1, compress="deflate")
    with rasterio.open(os.path.join(a.runs, f"diff_{stem}.tif"), "w", **p) as o:
        o.write(d.astype("float32"), 1)

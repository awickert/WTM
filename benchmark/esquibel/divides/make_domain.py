#!/usr/bin/env python3
"""make_domain.py : stage an Esquibel domain whose land is the WHOLE drainage basins only (see map_basins.py).

Every raster of ../domain is copied to ../domain_divides, with two changes and no others:
  mask             1 only on land in a whole basin (whole.tif == 1); everything else 0.
  horizontal_ksat  0 on every OUTSIDE cell = the ring (masked, ground exactly 0.0) and the land of cut basins.
                   Real ocean cells keep their value.
Why ksat: the model takes a masked neighbor as ocean at head 0 and conducts through the harmonic mean of the
two cells' transmissivities. An outside cell with zero conductivity therefore passes no groundwater: a no-flow
edge along the divide, with no code change. Ground elevations are untouched, so surface water that tops a
divide still leaves over it. The padded originals in ../domain are not modified.
"""
import glob, os, shutil, numpy as np, rasterio
src, dst = "../domain", "../domain_divides"; os.makedirs(dst, exist_ok=True)
whole = rasterio.open("whole.tif").read(1)
z = rasterio.open(f"{src}/Esquibel_010000_topography.tif").read(1); m0 = rasterio.open(f"{src}/Esquibel_010000_mask.tif").read(1) > 0
ring = (~m0) & (z == 0.0); outside = ring | (whole == 2)
for f in sorted(glob.glob(f"{src}/Esquibel_*.tif")):
    b = os.path.basename(f)
    if b == "Esquibel_010000_mask.tif" or b == "Esquibel_horizontal_ksat.tif":
        with rasterio.open(f) as r: a = r.read(1); prof = r.profile
        a = np.where(whole == 1, 1, 0).astype(a.dtype) if "mask" in b else np.where(outside, 0, a).astype(a.dtype)
        with rasterio.open(f"{dst}/{b}", "w", **prof) as w: w.write(a, 1)
    else:
        shutil.copy2(f, f"{dst}/{b}")
print(f"land {int(m0.sum())} -> {int((whole == 1).sum())}; outside cells {int(outside.sum())} (ring {int(ring.sum())}, cut-basin land {int((whole == 2).sum())}); real ocean {int((~m0 & ~ring).sum())}")
nb = np.zeros_like(outside); nb[1:] |= outside[:-1]; nb[:-1] |= outside[1:]; nb[:, 1:] |= outside[:, :-1]; nb[:, :-1] |= outside[:, 1:]
e = (whole == 1) & nb; print(f"land cells on the no-flow edge (an outside 4-neighbor): {int(e.sum())}; their ground (m): median {np.median(z[e]):.1f}, max {z[e].max():.1f}")

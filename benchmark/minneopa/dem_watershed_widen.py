#!/usr/bin/env python3
"""The Minneopa outlet's DEM watershed on a box larger than make_inputs.py's, widened until the watershed closes.

Andy, 2026-12-25: "Broaden the box to recompute a better HUC10." With every depression full, the watershed of the
outlet runs out of make_inputs.py's box (-94.43 to -94.07 E, 44.02 to 44.18 N) to the west. This makes the topography of
a box larger by whole cells on each side, on the same grid, and finds the watershed on it by the model's routing
(benchmark/region_partition/watershed_of_outlet.x):

  ELEVATION   the USGS 3DEP 1 m tiles of project MN_RiverEast_B23 (the project of make_inputs.py's tiles; more of them
              from the TNM API, the query kept beside them; asked again 2026-12-26, the same 45 tiles for the widest
              box, other projects only on its edge tiles, older and not used), stitched with gdalbuildvrt and averaged
              onto the grid with gdalwarp as make_inputs.py does it, with the same flags: each cell the average of the
              1 m cells in it (-ovr NONE -et 0). With --overview=3, the mosaic's fourth overview, as make_inputs.py's
              old inputs (the boxes of 2026-12-25 took gdalwarp's own choice under wtmtest's PROJ_NETWORK=ON; whether
              this rebuilds them is not checked).
  THE OVERLAP with make_inputs.py's box is the outlet inputs' own topography (inputs_3600_basin_outlet_1m, or without
              _1m for --overview=3), copied, so the cells the inputs have keep their values to the bit. Under -et 0
              the warp of a larger box gives them again to within 3.1e-05 m (Agate job 11223802), where the old warp
              (default -et, PROJ_NETWORK on) put them up to 1.29 m apart. How far the warp and the copy part on the ring around the old box is printed.
  THE WATERSHED  every cell of the box with ground land, the outlet an exit at its own ground, the box's border and the
              cells beyond the lidar a coast. A watershed within one cell of either is not closed: they cut it.

Prints the watershed's area, its intersection over union with the HUC-10, and which sides of the box it reaches.

Usage: dem_watershed_widen.py <tool> <outdir> <cells west> <cells east> <cells south> <cells north> <tile dir> [...]
       [--overview=<n | AUTO>] [--cpd=<cells per degree>]; GDALBIN names the GDAL tools (agate_dem_true_average.sbatch: the module's, in its own
       environment)
Writes <outdir>/topography.tif, <outdir>/tool/, and <outdir>/watershed.tif (1 in the watershed) with the box's offsets in
its tags.
"""
import glob, math, os, subprocess, sys
import numpy as np, rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
# --overview=<n | AUTO>: the old warp, overview n of the mosaic (or gdalwarp's own choice, AUTO) under the default
# transform; --overview=3 is the overview that the inputs made before 2026-12-26 averaged, under their names; the outlet
# inputs made with it give the outlet and the overlap's ground
OVR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--overview=")), None)
sys.argv = [a for a in sys.argv if not a.startswith("--overview=")]
WARP = ["-ovr", "NONE", "-et", "0"] if OVR is None else [] if OVR == "AUTO" else ["-ovr", OVR]
TAG = "_1m" if OVR is None else "" if OVR == "3" else f"_ovr{OVR}"   # make_inputs.py's names
# --cpd=<n>: the grid, in cells per degree (default 3600, about 30 m); the cells west, east, south and north are of it, and
# the outlet and the overlap's ground come from inputs_<n>_basin_outlet (make_inputs.py <n> outlet)
CPD = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cpd=")), 3600))
sys.argv = [a for a in sys.argv if not a.startswith("--cpd=")]
TOOL, OUT = sys.argv[1], sys.argv[2]
CW, CE, CS, CN = map(int, sys.argv[3:7])
TILEDIRS = sys.argv[7:]
WEST, EAST, SOUTH, NORTH = -94.43, -94.07, 44.02, 44.18     # make_inputs.py
NX0, NY0 = int(round((EAST - WEST) * CPD)), int(round((NORTH - SOUTH) * CPD))   # make_inputs.py's box: 1296 x 576 at 3600
W, E = WEST - CW / CPD, EAST + CE / CPD
S, N = SOUTH - CS / CPD, NORTH + CN / CPD
nx, ny = NX0 + CW + CE, NY0 + CS + CN
INPUTS = os.path.join(HERE, f"inputs_{CPD}_basin_outlet" + TAG)   # the outlet, and the ground of the overlap
os.makedirs(os.path.join(OUT, "tool"), exist_ok=True)
print(f"box: {W:.6f} to {E:.6f} E, {S:.6f} to {N:.6f} N, {ny} x {nx} cells; make_inputs.py's box at row {CN}, column {CW}")

tifs = sorted(t for d in TILEDIRS for t in glob.glob(os.path.join(d, "*.tif")))
print(f"tiles: {len(tifs)} in {', '.join(TILEDIRS)}; gdalwarp {' '.join(WARP) or '(its own choice of overview)'} -r average; "
      f"outlet and overlap from {os.path.basename(INPUTS)}")
vrt, warped = os.path.join(OUT, "mosaic_1m.vrt"), os.path.join(OUT, f"dem_{CPD}_box.tif")
BIN = os.environ.get("GDALBIN", "")   # the GDAL to use (agate_dem_watershed_widen.sbatch: the module's, not conda's)
subprocess.run([os.path.join(BIN, "gdalbuildvrt"), "-q", "-overwrite", vrt] + tifs, check=True)
subprocess.run([os.path.join(BIN, "gdalwarp"), "-q", "-overwrite"] + WARP + ["-t_srs", "EPSG:4326", "-te", f"{W:.10f}", f"{S:.10f}", f"{E:.10f}", f"{N:.10f}",
                "-ts", str(nx), str(ny), "-r", "average", "-ot", "Float32", "-dstnodata", "-9999", "-multi", "-wo", "NUM_THREADS=8",
                "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", vrt, warped], check=True)   # make_inputs.py's flags
with rasterio.open(warped) as s:
    z = s.read(1)
    profile = s.profile
    t = s.transform
assert z.shape == (ny, nx) and abs(t.c - W) < 1e-9 and abs(t.f - N) < 1e-9 and abs(t.a - 1 / CPD) < 1e-12, (z.shape, t)
with rasterio.open(os.path.join(INPUTS, "minneopa_t0_topography.tif")) as s:
    z0 = s.read(1)
    m0 = rasterio.open(os.path.join(INPUTS, "minneopa_t0_mask.tif")).read(1)
over = z[CN:CN + NY0, CW:CW + NX0]
d = np.abs(over.astype(np.float64) - z0)
ring = np.zeros_like(d, bool)
ring[0], ring[-1], ring[:, 0], ring[:, -1] = True, True, True, True
print(f"the warp against the inputs where they overlap: {int((d > 0).sum())} of {d.size} cells differ, median {np.median(d):.3e} m, "
      f"largest {d.max():.3e} m; on the overlap's outer ring, where the copy meets the warp: median {np.median(d[ring]):.3e}, "
      f"largest {d[ring].max():.3e} m")
missing = z == -9999
print(f"cells without ground (beyond the lidar; sea to watershed_of_outlet.x): {int(missing.sum())}", end="")
if missing.any():
    ys, xs = np.nonzero(missing)
    print(f", rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()}; in make_inputs.py's box "
          f"{int(missing[CN:CN + NY0, CW:CW + NX0].sum())}")
else:
    print()
z[CN:CN + NY0, CW:CW + NX0] = z0
assert (z[CN:CN + NY0, CW:CW + NX0] == z0).all()
topo = os.path.join(OUT, "topography.tif")
profile.update(nodata=-9999.0)
with rasterio.open(topo, "w", **profile) as dst:
    dst.write(z, 1)

(oy,), (ox,) = np.nonzero(m0 == 2)
oy, ox = oy + CN, ox + CW
r = subprocess.run([TOOL, topo, str(oy), str(ox), os.path.join(OUT, "tool")], capture_output=True, text=True)
print(r.stdout.replace("\x1b[2K", ""), end="")
print(f"watershed_of_outlet.x: exit {r.returncode} {r.stderr.strip()}")
by = np.fromfile(os.path.join(OUT, "tool", "leaves_by.u8"), dtype=np.uint8).reshape(ny, nx)
shed = by == 3
huc = np.zeros((ny, nx), bool)
huc[CN:CN + NY0, CW:CW + NX0] = m0 == 1
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(0.5 * (SOUTH + NORTH)))
km2 = dx * dy / 1e6        # make_inputs.py's cell area, one for every row
both = (shed & huc).sum()
sides = {"north": int(shed[:2].sum()), "south": int(shed[-2:].sum()), "west": int(shed[:, :2].sum()), "east": int(shed[:, -2:].sum())}
ys, xs = np.nonzero(shed)
print(f"WIDENED BOX W{CW} E{CE} S{CS} N{CN}: watershed {int(shed.sum())} cells = {shed.sum() * km2:.2f} km^2 "
      f"({shed.sum() / huc.sum():.3f} of the HUC-10's {huc.sum() * km2:.2f}); in both {int(both)} ({both * km2:.2f}), HUC-10 only "
      f"{int((huc & ~shed).sum())} ({(huc & ~shed).sum() * km2:.2f}), DEM only {int((shed & ~huc).sum())} ({(shed & ~huc).sum() * km2:.2f}); "
      f"IoU {both / (shed | huc).sum():.4f}; rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()}; "
      f"cells within one cell of the border: {sides}; {'CLOSED' if r.returncode == 0 else 'NOT CLOSED (watershed_of_outlet.x exit ' + str(r.returncode) + ')'}")
profile.update(dtype="uint8", count=1, nodata=None)
with rasterio.open(os.path.join(OUT, "watershed.tif"), "w", **profile) as dst:
    dst.write(shed.astype(np.uint8), 1)
    dst.update_tags(outlet_row=int(oy), outlet_column=int(ox), cells_west=CW, cells_east=CE, cells_south=CS, cells_north=CN,
                    made_by="benchmark/minneopa/dem_watershed_widen.py")

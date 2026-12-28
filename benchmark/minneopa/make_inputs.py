#!/usr/bin/env python3
"""Inputs for benchmark/minneopa: the Minneopa Creek HUC-10 (0702000709, 220.81 km^2, Blue Earth County, Minnesota).

Andy, 2026-12-22: a test of the updated model (model: fully_coupled) "that will be most useful" for Uma Ashrani's
doctoral work, from the 1 m lidar, downsampled; data-driven precipitation and evaporation; approximations are fine.

ELEVATION. The twelve USGS 3DEP 1 m tiles of project MN_RiverEast_B23 (published 2026-01-20) that cover the
watershed's box, found with the TNM API (the query's answer is kept beside the tiles; asked again 2026-12-26, it is
still the newest 1 m project there), stitched with gdalbuildvrt and brought onto a latitude-longitude grid with
gdalwarp, each cell the AVERAGE of the 1 m cells in it. The tiles are cloud-optimized GeoTIFFs with overviews, so the
warp takes -ovr NONE (the 1 m cells, not an overview) and -et 0 (the exact transform at every cell, so that a cell
does not depend on the box warped). gdalwarp's average (GDAL 3.12, alg/gdalwarpkernel.cpp) weights each 1 m cell by
its share of the box that the cell's upper-left and lower-right corners span in the tiles' grid: partial 1 m cells
count by their area, but that box is not quite the cell, which UTM zone 15's grid convergence turns by about a degree
here. Against the plain mean of the 1 m cells whose centers each cell holds (check_true_average.py, Agate job
11223802) it differs by a median of 1.9 mm, a 99th percentile of 6.3 cm, and at most 0.39 m. GDAL must run with its
own PROJ data and PROJ_NETWORK off: with the network on, it moves UTM 15N to EPSG:4326 by another transformation,
about 0.2 m away (agate_dem_true_average.sbatch). Rasters and inputs made this way carry _1m in their names.
Until 2026-12-26 the inputs averaged the mosaic's fourth overview (about 16 m cells), which gdalwarp chose by itself;
--overview=3 rebuilds them to the byte under their old names, and the 1 m average differs from them by a median of
5.4 cm and up to 9.66 m on the HUC-10's box.
The model takes latitude-longitude grids only, so the cells are square in degrees: at 44.1 N a cell of
1/cpd degrees is 111,195/cpd m north-south and 0.718 of that east-west. The grid hangs from the box's northwest corner
and its cells are exactly 1/cpd degree at every cpd; where the box is not a whole number of cells (360 or 120 cells per
degree), the grid takes the next whole cell to the east and south (minneopa_box.py, which says why). Lakes are the lidar's water surfaces:
the model takes a lake's surface for ground.

THE EDGE. The land of the model is the HUC-10 polygon (USGS Watershed Boundary Dataset, the WBD map service).
Everything else is masked and given zero conductivity, as in benchmark/red_lakes: no groundwater crosses the
divide; ground elevations are untouched, so surface water that reaches the mouth leaves over it.
With `basin` the outside has no data in the mask instead, and the ground conducts everywhere: the edge of the
watershed is then a catchment boundary to the model, which a run on a list of cells needs (make_config.sh, regions).
With `outlet` (which implies `basin`) one cell outside is an outlet (2 in the mask): of the land cells beside the
outside, the lowest, and of the cells outside beside it, the lowest. Its own ground is then a fixed water level, and the
rest of the outline is closed to surface water too (src/study_area.hpp).
With `dem` (which implies `outlet`, and the same outlet) the land is the outlet's watershed from the DEM in place of the
HUC-10: the cells whose water leaves by that outlet under the model's own routing and depression hierarchy, every
depression full. That watershed runs far beyond this box to the west, so its box is larger: more tiles of the same
project, the box widened until the watershed closes (dem_watershed_widen.py) and cut to it with a margin
(dem_watershed_crop.py), on the same grid of cells. Its ground (<data>/dem_watershed_1m/topography_dem_<cells per
degree>.tif; dem_watershed/ for --overview=3) is the HUC-10 inputs' own wherever the two boxes overlap, and the
watershed is read beside it (watershed_dem_<cells per degree>.tif). Every other input is made as for `outlet`, on that
box. agate_dem_true_average.sbatch makes it all from the tiles.

CLIMATE, uniform over the watershed, from the ERA5 reanalysis at 44.11 N 94.25 W, 1991 to 2020 (Open-Meteo
archive API, fetched 2026-12-22):
  precipitation            0.8910 m/yr   the 30-yr mean
  open-water evaporation   0.9573 m/yr   the 30-yr mean of the FAO-56 reference evapotranspiration, taken as
                                         the open-water rate (an approximation)
  land evapotranspiration  0.6407 m/yr   NOT a measurement: Budyko's curve from the two numbers above,
                                         ET = P sqrt(phi tanh(1/phi) (1 - exp(-phi))), phi = 0.9573/0.8910
  winter temperature       -7.44 C       the December to February mean
GROUND, uniform and only of the right order (not data): conductivity 1e-5 m/s, porosity 0.25. Slope is the
grid's own, as a tangent, for the model's e-folding depth.

Usage: make_inputs.py <cells per degree> [directory of the 1 m tiles] [basin | outlet | dem] [--overview=<n | AUTO>]
Writes inputs_<cells per degree>_1m, inputs_<cells per degree>_basin_1m, inputs_<cells per degree>_basin_outlet_1m, or
inputs_<cells per degree>_dem_outlet_1m; with --overview=3 the same names without _1m, with another overview _ovr<n>.
The data are in /home/awickert/models/WTM-data/minneopa, or where MINNEOPA_DATA says; GDALBIN names the GDAL tools.
"""
import json, math, os, subprocess, sys
import numpy as np, rasterio
from rasterio import features
from rasterio.transform import from_origin

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from wtm_testgrid import write_tif as _write_tif  # noqa: E402
import minneopa_box  # noqa: E402

# --overview=<n | AUTO>: the old warp, overview n of the mosaic (or gdalwarp's own choice, AUTO) under the default
# transform; --overview=3 is the overview that the inputs made before 2026-12-26 averaged, under their names
OVR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--overview=")), None)
sys.argv = [a for a in sys.argv if not a.startswith("--overview=")]
WARP = ["-ovr", "NONE", "-et", "0"] if OVR is None else [] if OVR == "AUTO" else ["-ovr", OVR]
TAG = "_1m" if OVR is None else "" if OVR == "3" else f"_ovr{OVR}"   # in the names of the rasters and inputs made
DEM = sys.argv[-1] == "dem"
OUTLET = DEM or sys.argv[-1] == "outlet"
BASIN = OUTLET or sys.argv[-1] == "basin"
if BASIN:
    sys.argv.pop()
CPD = int(sys.argv[1])
DATA = os.environ.get("MINNEOPA_DATA", "/home/awickert/models/WTM-data/minneopa")
TILES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "3DEP_1m_MN_RiverEast_B23")
HUC = os.path.join(DATA, "huc10_0702000709.geojson")
WEST, EAST, SOUTH, NORTH, nx, ny = minneopa_box.grid(CPD)   # the polygon's box, padded, in whole cells from its NW corner
REGION = "minneopa"
OUTDIR = os.path.join(HERE, f"inputs_{CPD}" + ("_dem" if DEM else "_basin" if BASIN else "") + ("_outlet" if OUTLET else "") + TAG)
SHED = os.path.join(DATA, "dem_watershed" + TAG)   # dem: the DEM watershed's box and land, from the same warp
BIN = os.environ.get("GDALBIN", "")                # the GDAL to use, if not the first on the path
os.makedirs(OUTDIR, exist_ok=True)
P, OPEN = 0.8910, 0.9573
phi = OPEN / P
LAND = P * math.sqrt(phi * math.tanh(1.0 / phi) * (1.0 - math.exp(-phi)))
WINTER = -7.44

LAT0 = minneopa_box.LAT0   # the latitude of the cells' east-west size, the HUC-10 box's middle in every form
if DEM:   # the box of the DEM watershed, on the same grid of cells
    with rasterio.open(os.path.join(SHED, f"topography_dem_{CPD}.tif")) as s:
        z = s.read(1).astype(np.float32)
        WEST, NORTH = s.transform.c, s.transform.f
    ny, nx = z.shape
    SOUTH, EAST = NORTH - ny / CPD, WEST + nx / CPD
    print(f"the DEM watershed's box: {WEST:.6f} to {EAST:.6f} E, {SOUTH:.6f} to {NORTH:.6f} N, {ny} x {nx} cells")
vrt = os.path.join(DATA, "mosaic_1m.vrt")
if DEM:
    pass
elif not os.path.exists(vrt):
    tifs = sorted(os.path.join(TILES, f) for f in os.listdir(TILES) if f.endswith(".tif"))
    subprocess.run([os.path.join(BIN, "gdalbuildvrt"), "-q", vrt] + tifs, check=True)
dem = os.path.join(DATA, f"dem_{CPD}{TAG}.tif")
if not DEM and not os.path.exists(dem):
    subprocess.run([os.path.join(BIN, "gdalwarp"), "-q"] + WARP + ["-t_srs", "EPSG:4326", "-te", str(WEST), str(SOUTH), str(EAST), str(NORTH),
                    "-ts", str(nx), str(ny), "-r", "average", "-ot", "Float32", "-dstnodata", "-9999", "-multi", "-wo", "NUM_THREADS=8",
                    "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", vrt, dem], check=True)
    print(f"warped {dem}: gdalwarp {' '.join(WARP) or '(its own choice of overview)'} -r average")
if not DEM:
    with rasterio.open(dem) as s:
        z = s.read(1).astype(np.float32)
assert z.shape == (ny, nx)
poly = json.load(open(HUC))["features"][0]["geometry"]
inside = features.rasterize([(poly, 1)], out_shape=(ny, nx), transform=from_origin(WEST, NORTH, 1.0 / CPD, 1.0 / CPD), fill=0, dtype="uint8") > 0
missing = z == -9999
if (missing & inside).any():
    raise SystemExit(f"{int((missing & inside).sum())} cells of the watershed have no elevation")
z[missing] = np.float32(z[~missing].max())      # outside the watershed and outside the tiles: masked anyway
mask = inside.astype(np.float32)
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0.0
dy = math.radians(1.0 / CPD) * 6371000.0
dx = dy * math.cos(math.radians(LAT0))
gy, gx = np.gradient(z.astype(np.float64), dy, dx)
slope = np.hypot(gx, gy).astype(np.float32)

def write(name, data):
    _write_tif(os.path.join(OUTDIR, f"{REGION}_{name}.tif"), data, CPD, SOUTH, western_edge=WEST, dtype="float32")
def full(v):
    return np.full((ny, nx), v, dtype=np.float32)

out_mask = np.where(mask > 0, 1.0, -9999.0) if BASIN else mask
if OUTLET:
    land = mask > 0
    beside = lambda y, x: [(y + dy, x + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
                           if 0 <= y + dy < ny and 0 <= x + dx < nx and not land[y + dy, x + dx]]
    edge = [(z[y, x], y, x) for y, x in zip(*np.nonzero(land)) if beside(y, x)]
    _, ey, ex = min(edge)
    oy, ox = min(beside(ey, ex), key=lambda p: z[p])
    if DEM:   # the land is the outlet's watershed from the DEM, made for this outlet
        with rasterio.open(os.path.join(SHED, f"watershed_dem_{CPD}.tif")) as s:
            shed = s.read(1) > 0
            made_for = (int(s.tags()["outlet_row"]), int(s.tags()["outlet_column"]))
        if made_for != (oy, ox) or shed[oy, ox]:
            raise SystemExit(f"the DEM watershed was made for the outlet at row {made_for[0]}, column {made_for[1]}, not this one")
        if shed[:2].any() or shed[-2:].any() or shed[:, :2].any() or shed[:, -2:].any():
            raise SystemExit("the DEM watershed reaches the border of the box")
        mask = shed.astype(np.float32)
        out_mask = np.where(shed, 1.0, -9999.0)
    out_mask[oy, ox] = 2.0
    print(f"outlet at row {oy}, column {ox}, ground {z[oy, ox]:.3f} m, beside the lowest land cell at the outline, row {ey}, "
          f"column {ex}, ground {z[ey, ex]:.3f} m")
write("t0_topography", z)
write("t0_mask", out_mask)
if BASIN:
    with rasterio.open(os.path.join(OUTDIR, f"{REGION}_t0_mask.tif"), "r+") as s:
        s.nodata = -9999.0
write("t0_slope", slope)
write("t0_precipitation", full(P))
write("t0_evaporation", full(LAND))
write("t0_open_water_evaporation", full(OPEN))
write("t0_winter_temperature", full(WINTER))
write("t0_runoff_ratio", full(0.0))
write("horizontal_ksat", full(1e-5) if BASIN else np.where(mask > 0, 1e-5, 0.0).astype(np.float32))
write("porosity", full(0.25))
land = mask > 0
if DEM:
    print(f"the DEM watershed: {int(land.sum())} land cells, {int((land & inside).sum())} of them in the HUC-10, "
          f"{int((land & ~inside).sum())} outside it; {int((inside & ~land).sum())} cells of the HUC-10 are not in it")
print(f"wrote {OUTDIR}: {ny} x {nx} cells of {dy:.2f} m by {dx:.2f} m; {int(land.sum())} land cells = {land.sum() * dx * dy / 1e6:.2f} km^2 "
      f"(the HUC-10 is 220.81)")
print(f"elevation on land {z[land].min():.2f} to {z[land].max():.2f} m, median {np.median(z[land]):.2f}; slope median {np.median(slope[land]):.4f}, "
      f"99th percentile {np.percentile(slope[land], 99):.3f}")
print(f"precipitation {P:.4f}, land evapotranspiration {LAND:.4f}, open water {OPEN:.4f} m/yr; winter {WINTER} C")

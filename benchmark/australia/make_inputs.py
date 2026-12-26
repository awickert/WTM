#!/usr/bin/env python3
"""Inputs for an Australia run of the WTM: the continent and Tasmania, from GEBCO_2026 at 15 arc-seconds.

Andy, 2026-12-26: "obtain the continent of Australia in the new 15 arc-second Gebco DEM. This will be our next
target after we finish with Minneopa Creek." The layers follow Callaghan et al. (2025, GMD 18:1463-1486,
Appendix E), which made them for North America at 30 arc-seconds, except where said. The sources, their
versions and checksums are in <data>/SOURCES.md and <data>/raw/DOWNLOADS.tsv (download.sh fetches them).

THE GRID. Latitude-longitude, square cells of 1/cpd degree, on GEBCO's own cell edges: cpd must divide 240
(240 is GEBCO's 15 arc-seconds; 120 and 60 the coarser grids for the coarse-to-fine tests). THE BOX is 112 to
154 E and 44 to 10 S: the mainland from Steep Point (113.2 E) to Cape Byron (153.6 E) and from Cape York
(10.7 S) to Tasmania (43.6 S), with ocean on every side. Its north edge leaves out the mainland of New Guinea
and the Torres Strait islands north of 10 S (Saibai, Boigu, Dauan, Mabuiag, Mer). Two corners of the box
still hold land of other countries: Timor, Rote and Sawu (Indonesia, Timor-Leste) in the northwest and the
tip of Papua New Guinea's southeast peninsula with the Louisiade islands in the northeast. Each 8-connected
piece of land that lies wholly inside FOREIGN below is made ocean; the run prints each piece it removed.

TOPOGRAPHY. Each cell is the mean of the GEBCO_2026 cells in it (cpd = 240: the GEBCO cell itself), as
Callaghan et al. averaged four 15" cells into each 30" cell. GEBCO's elevation over Australian land is its
land compilation; lakes stand at their surface (Lake Eyre's salt floor at about -15 m).

MASK (1 land, 0 ocean). Callaghan et al., E3: a cell below sea level (topography < 0) is ocean if it belongs
to a connected body of such cells that reaches the edge of the box; every other cell is land. Land below sea
level that the sea does not reach, Lake Eyre (Kati Thanda) above all, stays land. Connection here is through
the 8 neighbors, as the depression hierarchy routes water. Then the foreign land above is made ocean and the
outer ring of cells is set to ocean (it is ocean already; the run says if it was not).

SLOPE. The tangent of the steepest slope of the model's own topography, by centered differences, with the
east-west cell width of each row's latitude. It sets only the e-folding depth (Callaghan et al., E2).

PRECIPITATION AND LAND EVAPOTRANSPIRATION, m/yr: TerraClimate (Abatzoglou et al., 2018), the mean annual sum of
the monthly ppt and aet over PERIOD (Callaghan et al. used 1981-2010, of version 1.0 at 1/24 degree; version
1.1, at 1/30 degree, is what the University of Idaho serves now). OPEN-WATER EVAPORATION, m/yr: the layer
Callaghan et al. used, Penman (1948) with Hersbach's (2011) wave roughness, from TerraClimate 1958-1970
(Wickert, 2020), 2.5 arc-minutes, stored in m/s and multiplied here by 365.25 days. WINTER TEMPERATURE, C:
ERA5 monthly 2 m temperature, the June-to-August mean (the southern winter; Callaghan et al. took December to
February in the north) over 1979-2018, carried to each cell's elevation from ERA5's own with a lapse rate of
5 C/km (Callaghan et al., E7). All four are land-only or coarse fields: the cells without data are filled
from the nearest cell with data, and the field is then interpolated BILINEARLY to the cell centers (Callaghan
et al. used a bivariate spline).

HORIZONTAL CONDUCTIVITY (m/s) AND POROSITY: the hybrid STATSGO/FAO top-layer soil texture of WRF/Noah at 30
arc-seconds (FAO at 5 arc-minutes outside the US), each texture given the values of Clapp and Hornberger
(1978) as Dingman (2002, Table 6-1) gives them (Callaghan et al., E8 and E9). Silt, organic material and
bedrock are not in that table; Callaghan et al. chose them from Earle (2015) and Fan et al. (2007), and their
numbers are not published: TEXTURE below marks those rows. Water (14) takes the nearest land texture.
Coarser than 120 cpd, the conductivity of a cell is the geometric mean of its 30" cells and the porosity the
arithmetic mean; at 240 cpd each 30" cell is split into four.

RUNOFF RATIO (Callaghan et al., E10; Andy chose it 2026-12-26): the potential runoff coefficient of the WetSpa
model (Liu and De Smedt, 2004), C = C0 + (1 - C0) S / (S + S0), with S the slope in percent (the slope layer
times 100), and C0 (the coefficient at near-zero slope, the "< 0.5 %" row of WetSpa's table) and S0 (the slope
constant) chosen by soil texture, each the mean of WetSpa's forest and grass values, since the model knows no
land cover. Their values are WetSpa's tables as Mahmoud and Alazba (2015, PLoS ONE, Tables 2 and 3) and
Suleimany (2020, Polytechnic J., Tables 1 and 2) reproduce them, the two agreeing (raw/runoff_ratio_tables/).
Callaghan et al. say "averaged the values for forest and grass"; this takes that as the mean of C0 and the mean
of S0, not the mean of the two C. C0 and S0 are made on the 30" texture grid like the conductivity, and
coarser than 120 cpd are the arithmetic mean of a cell's 30" cells; C is then made with the cell's own slope.
The model takes the share C of a cell's positive recharge as runoff (src/irf.cpp), under the config's
surface_water.runoff_ratio: raster. NO VERTICAL CONDUCTIVITY: infiltration is off, as theirs was (E12).

Usage: make_inputs.py <cells per degree> [--layers topography,mask,...] [--period 1981-2010] [--data DIR]
Writes <data>/derived/inputs_<cpd>/australia_t0_<layer>.tif and australia_{horizontal_ksat,porosity}.tif;
io.region: australia, io.time_start: t0. --layers mask makes the topography and the mask only (light: the
laptop can do it); the full set at 240 cpd is for Agate (several GB of memory).
"""
import argparse
import glob
import math
import os
import subprocess
import sys

import numpy as np
import rasterio
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from wtm_testgrid import make_transform  # noqa: E402

WEST, EAST, SOUTH, NORTH = 112.0, 154.0, -44.0, -10.0
FOREIGN = {   # boxes (west, east, south, north) where land is another country's; no Australian land in either
    "Timor, Rote, Sawu": (112.0, 129.5, -11.6, -10.0),
    "Papua New Guinea, southeast peninsula and Louisiades": (145.0, 154.0, -12.0, -10.0),
}
REGION = "australia"
R_EARTH = 6371000.0
LAPSE = -5.0e-3           # C per m, Callaghan et al. E7
YEAR_S = 365.25 * 86400.0
# texture (WRF/Noah STAS 16 categories): (name, horizontal_ksat m/s, porosity). Clapp and Hornberger (1978)
# via Dingman (2002) Table 6-1, cm/s / 100. None: not in that table, a DECISION (see the docstring).
TEXTURE = {
    1: ("sand", 1.76e-4, 0.395),
    2: ("loamy sand", 1.56e-4, 0.410),
    3: ("sandy loam", 3.47e-5, 0.435),
    4: ("silt loam", 7.20e-6, 0.485),
    5: ("silt", None, None),
    6: ("loam", 6.95e-6, 0.451),
    7: ("sandy clay loam", 6.30e-6, 0.420),
    8: ("silty clay loam", 1.70e-6, 0.477),
    9: ("clay loam", 2.45e-6, 0.476),
    10: ("sandy clay", 2.17e-6, 0.426),
    11: ("silty clay", 1.03e-6, 0.492),
    12: ("clay", 1.28e-6, 0.482),
    13: ("organic material", None, None),
    14: ("water", None, None),
    15: ("bedrock", None, None),
    16: ("other (land ice)", None, None),
}
# WetSpa (Liu and De Smedt, 2004), by texture: C0, the potential runoff coefficient of the slope class "< 0.5 %",
# and S0, the slope constant (%), each as (forest, grass); Mahmoud and Alazba (2015) Tables 2 and 3, Suleimany
# (2020) Tables 1 and 2. Keys are the STAS categories of TEXTURE.
WETSPA = {
    1: ((0.03, 0.13), (0.680, 0.580)),    # sand
    2: ((0.07, 0.17), (0.650, 0.551)),    # loamy sand
    3: ((0.10, 0.20), (0.620, 0.522)),    # sandy loam
    6: ((0.13, 0.23), (0.590, 0.493)),    # loam
    4: ((0.17, 0.27), (0.560, 0.464)),    # silt loam
    5: ((0.20, 0.30), (0.530, 0.435)),    # silt
    7: ((0.23, 0.33), (0.500, 0.405)),    # sandy clay loam
    9: ((0.27, 0.37), (0.470, 0.376)),    # clay loam
    8: ((0.30, 0.40), (0.440, 0.347)),    # silty clay loam
    10: ((0.33, 0.43), (0.410, 0.318)),   # sandy clay
    11: ((0.37, 0.47), (0.380, 0.289)),   # silty clay
    12: ((0.40, 0.50), (0.350, 0.260)),   # clay
}

ap = argparse.ArgumentParser()
ap.add_argument("cpd", type=int)
ap.add_argument("--layers", default="all")
ap.add_argument("--period", default="1981-2010")
ap.add_argument("--data", default=os.environ.get("AUSTRALIA_DATA", "/media/awickert/wakpa/WTM-australia-data"))
a = ap.parse_args()
CPD = a.cpd
if 240 % CPD:
    raise SystemExit(f"cells per degree must divide 240 (GEBCO's 15 arc-seconds); {CPD} does not")
FAC = 240 // CPD
RAW, DER = os.path.join(a.data, "raw"), os.path.join(a.data, "derived")
OUT = os.path.join(DER, f"inputs_{CPD}")
os.makedirs(OUT, exist_ok=True)
ny, nx = int(round((NORTH - SOUTH) * CPD)), int(round((EAST - WEST) * CPD))
lat_c = NORTH - (np.arange(ny) + 0.5) / CPD           # cell centers, row 0 north
lon_c = WEST + (np.arange(nx) + 0.5) / CPD
transform = make_transform(CPD, SOUTH, ny, WEST)


def write(name, data, nodata=None):
    path = os.path.join(OUT, f"{REGION}_{name}.tif")
    with rasterio.open(path, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float32", crs="EPSG:4326",
                       transform=transform, nodata=nodata, compress="deflate", tiled=True, predictor=3,
                       bigtiff="if_safer") as dst:
        dst.write(np.asarray(data, dtype=np.float32), 1)
    print(f"wrote {path}")


def gebco_subset(var, tif):
    """The box out of the global GEBCO_2026 netCDF (unzipped beside the zip), as GeoTIFF, by gdal_translate."""
    if os.path.exists(tif):
        return
    nc = {"elevation": "GEBCO_2026.nc", "tid": "GEBCO_2026_TID.nc"}[var]
    src = os.path.join(RAW, "gebco_2026", "unzipped", nc)
    if not os.path.exists(src):
        raise SystemExit(f"{src} is missing: unzip {'GEBCO_2026.zip' if var == 'elevation' else 'gebco_2026_tid.zip'} "
                         f"into {os.path.dirname(src)}")
    subprocess.run(["gdal_translate", "-q", "-projwin", str(WEST), str(NORTH), str(EAST), str(SOUTH),
                    "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", f"NETCDF:{src}:{var}", tif], check=True)


def block_mean(z, f):
    if f == 1:
        return z.astype(np.float32)
    return z.reshape(z.shape[0] // f, f, z.shape[1] // f, f).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def fill_nearest(v):
    """Each cell without data takes the value of the nearest cell with data (in index space)."""
    bad = ~np.isfinite(v)
    if not bad.any():
        return v
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return v[tuple(idx)]


def bilinear(src, src_lat, src_lon):
    """src on a regular grid of cell centers src_lat (either order) x src_lon (ascending), to this grid's centers.
    Separable: along longitude, then along latitude. The target must lie inside the source's centers."""
    if src_lat[0] > src_lat[-1]:
        src, src_lat = src[::-1], src_lat[::-1]

    def weights(x, xs):
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        w = (x - xs[i]) / (xs[i + 1] - xs[i])
        if (w < -1e-9).any() or (w > 1 + 1e-9).any():
            raise SystemExit("the source grid does not cover the box")
        return i, w.astype(np.float64)
    i, w = weights(lon_c, src_lon)
    t = src[:, i] * (1 - w) + src[:, i + 1] * w                     # (source rows, nx)
    j, v = weights(lat_c, src_lat)
    return (t[j] * (1 - v)[:, None] + t[j + 1] * v[:, None]).astype(np.float32)


# ---------------------------------------------------------------- topography and mask
tif = os.path.join(DER, "gebco_2026_australia_240.tif")
gebco_subset("elevation", tif)
with rasterio.open(tif) as s:
    g = s.read(1)
    t = s.transform
    if abs(t.c - WEST) > 1e-9 or abs(t.f - NORTH) > 1e-9 or abs(t.a - 1 / 240) > 1e-12 or g.shape != (ny * FAC, nx * FAC):
        raise SystemExit(f"the GEBCO subset is not on the expected grid: {t}, {g.shape}")
z = block_mean(g, FAC)
del g
below = z < 0
lab, _ = ndimage.label(below, structure=np.ones((3, 3)))
edge_labels = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
ocean = np.isin(lab, edge_labels[edge_labels > 0])
del lab
land = ~ocean
print(f"land below sea level that the sea does not reach (kept as land): {int((below & land).sum())} cells, "
      f"lowest {float(z[below & land].min()) if (below & land).any() else float('nan'):.2f} m")
lab, n = ndimage.label(land, structure=np.ones((3, 3)))
objs = ndimage.find_objects(lab)
for name, (w, e, s_, n_) in FOREIGN.items():
    c0, c1 = int(round((w - WEST) * CPD)), int(round((e - WEST) * CPD))
    r0, r1 = int(round((NORTH - n_) * CPD)), int(round((NORTH - s_) * CPD))
    removed = 0
    for k in np.unique(lab[r0:r1, c0:c1]):
        if k == 0:
            continue
        sl = objs[k - 1]
        if sl[0].start >= r0 and sl[0].stop <= r1 and sl[1].start >= c0 and sl[1].stop <= c1:
            piece = lab[sl] == k
            land[sl][piece] = False
            removed += int(piece.sum())
        else:
            print(f"  NOTE: a piece of land reaches into the box of {name} and out of it; kept ({int((lab == k).sum())} cells)")
    print(f"foreign land made ocean, {name}: {removed} cells")
del lab
ring = np.zeros_like(land)
ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
if (land & ring).any():
    print(f"NOTE: {int((land & ring).sum())} land cells on the outer ring, made ocean")
land &= ~ring
mask = land.astype(np.float32)
nland = int(land.sum())
dlat = math.radians(1.0 / CPD) * R_EARTH
area = float((land.sum(axis=1) * dlat * dlat * np.cos(np.radians(lat_c))).sum()) / 1e6
print(f"{CPD} cells per degree: {ny} rows x {nx} columns = {ny * nx} cells, {nland} land cells "
      f"({100.0 * nland / (ny * nx):.1f} %), {area:.0f} km^2 of land")
print(f"elevation on land {z[land].min():.1f} to {z[land].max():.1f} m, median {np.median(z[land]):.1f}")
write("t0_topography", z)
write("t0_mask", mask)
layers = {"topography", "mask"} if a.layers == "mask" else None

# ---------------------------------------------------------------- slope
if layers is None or "slope" in layers:
    zz = np.where(land, z, np.maximum(z, 0.0)).astype(np.float64)
    gy = np.gradient(zz, axis=0) / dlat
    gx = np.gradient(zz, axis=1) / (dlat * np.cos(np.radians(lat_c)))[:, None]
    slope = np.hypot(gx, gy).astype(np.float32)
    del zz, gx, gy
    print(f"slope on land: median {np.median(slope[land]):.5f}, 99th percentile {np.percentile(slope[land], 99):.4f}")
    write("t0_slope", slope)   # kept: the runoff ratio uses it

# ---------------------------------------------------------------- TerraClimate precipitation and evapotranspiration
if layers is None:
    import netCDF4
    y0, y1 = (int(v) for v in a.period.split("-"))
    for var, name in (("ppt", "precipitation"), ("aet", "evaporation")):
        acc, years = None, 0
        for y in range(y0, y1 + 1):
            with netCDF4.Dataset(os.path.join(RAW, "terraclimate_v1.1", f"TerraClimate_{var}_{y}_australia.nc")) as d:
                v = d[var][:]
                if v.shape[0] != 12:
                    raise SystemExit(f"TerraClimate {var} {y} has {v.shape[0]} months")
                annual = v.sum(axis=0).filled(np.nan).astype(np.float64)
                tlat, tlon = d["lat"][:].astype(np.float64), d["lon"][:].astype(np.float64)
            acc = annual if acc is None else acc + annual
            years += 1
        field = fill_nearest(acc / years / 1000.0)                    # mm per year -> m per year
        out = bilinear(field, tlat, tlon)
        print(f"{name} (TerraClimate v1.1 {var}, {y0}-{y1}, {years} years) on land: {out[land].min():.4f} to "
              f"{out[land].max():.4f} m/yr, median {np.median(out[land]):.4f}")
        write(f"t0_{name}", out)

    # ------------------------------------------------------------ open-water evaporation
    with netCDF4.Dataset(os.path.join(RAW, "open_water_evaporation", "evaporation_002p5_arcmin.nc")) as d:
        olat, olon = d["lat"][:].astype(np.float64), d["lon"][:].astype(np.float64)
        rows = np.nonzero((olat > SOUTH - 1) & (olat < NORTH + 1))[0]
        cols = np.nonzero((olon > WEST - 1) & (olon < EAST + 1))[0]
        v = d["value"][rows.min():rows.max() + 1, cols.min():cols.max() + 1].filled(np.nan).astype(np.float64)
    # the file's coordinates are float32: put them back on the 2.5' grid they were made on
    olat = np.round((olat[rows.min():rows.max() + 1] - 1 / 48) * 24) / 24 + 1 / 48
    olon = np.round((olon[cols.min():cols.max() + 1] - 1 / 48) * 24) / 24 + 1 / 48
    v[~np.isfinite(v) | (np.abs(v) > 1e30)] = np.nan
    out = bilinear(fill_nearest(v * YEAR_S), olat, olon)
    print(f"open-water evaporation on land: {out[land].min():.4f} to {out[land].max():.4f} m/yr, median {np.median(out[land]):.4f}")
    write("t0_open_water_evaporation", out)

    # ------------------------------------------------------------ winter temperature
    tsum, years = None, 0
    for y in range(1979, 2019):
        f = glob.glob(os.path.join(RAW, "era5_monthly", f"e5.moda.an.sfc.128_167_2t.ll025sc.{y}010100_{y}120100.nc"))[0]
        with netCDF4.Dataset(f) as d:
            elat, elon = d["latitude"][:].astype(np.float64), d["longitude"][:].astype(np.float64)
            rows = np.nonzero((elat > SOUTH - 1) & (elat < NORTH + 1))[0]
            cols = np.nonzero((elon > WEST - 1) & (elon < EAST + 1))[0]
            jja = d["VAR_2T"][5:8, rows.min():rows.max() + 1, cols.min():cols.max() + 1].mean(axis=0) - 273.15
        tsum = jja if tsum is None else tsum + jja
        years += 1
    elat, elon = elat[rows.min():rows.max() + 1], elon[cols.min():cols.max() + 1]
    with netCDF4.Dataset(glob.glob(os.path.join(RAW, "era5_monthly", "e5.oper.invariant.128_129_z.*.nc"))[0]) as d:
        zs = d["Z"][0, rows.min():rows.max() + 1, cols.min():cols.max() + 1] / 9.80665
    t_era = bilinear(np.asarray(tsum / years, dtype=np.float64), elat, elon)
    z_era = bilinear(np.asarray(zs, dtype=np.float64), elat, elon)
    out = (t_era + LAPSE * (np.where(land, z, np.maximum(z, 0.0)) - z_era)).astype(np.float32)
    print(f"winter (JJA) temperature, ERA5 1979-2018 ({years} years), lapse {LAPSE * 1000:.0f} C/km, on land: "
          f"{out[land].min():.2f} to {out[land].max():.2f} C, median {np.median(out[land]):.2f}; "
          f"{int((out[land] < -5).sum())} land cells below -5 C (where the e-folding depth shortens)")
    write("t0_winter_temperature", out)

    # ------------------------------------------------------------ conductivity and porosity from soil texture
    sd = os.path.join(DER, "soiltype_top_30s_australia.tif")
    with rasterio.open(sd) as s:   # made by soil_texture.py from the WPS tiles, on the 120-cpd grid of the box
        tex = s.read(1)
        if tex.shape != (int(round((NORTH - SOUTH) * 120)), int(round((EAST - WEST) * 120))):
            raise SystemExit(f"{sd} is not the 30-arc-second grid of the box")
    present = {int(k): int(c) for k, c in zip(*np.unique(tex, return_counts=True))}
    print("soil textures in the box (30\" cells): " + ", ".join(f"{k} {TEXTURE.get(k, ('?',))[0]} {c}" for k, c in present.items()))
    water = tex == 14
    if water.any():   # water takes the nearest land texture
        idx = ndimage.distance_transform_edt(water | (tex == 0), return_distances=False, return_indices=True)
        tex = tex[tuple(idx)]
    k = np.full(tex.shape, np.nan)
    p = np.full(tex.shape, np.nan)
    c0 = np.full(tex.shape, np.nan)
    s0 = np.full(tex.shape, np.nan)
    for c, (nm, kv, pv) in TEXTURE.items():
        if kv is not None:
            k[tex == c], p[tex == c] = kv, pv
        if c in WETSPA:
            c0[tex == c], s0[tex == c] = np.mean(WETSPA[c][0]), np.mean(WETSPA[c][1])
    if not np.isfinite(k).all():
        miss = sorted(set(np.unique(tex[~np.isfinite(k)]).tolist()))
        raise SystemExit("textures without values in TEXTURE (a decision for Andy): " +
                         ", ".join(f"{c} {TEXTURE.get(c, ('?',))[0]}" for c in miss))
    if CPD >= 120:
        r = CPD // 120
        k, p = np.repeat(np.repeat(k, r, 0), r, 1), np.repeat(np.repeat(p, r, 0), r, 1)
        c0, s0 = np.repeat(np.repeat(c0, r, 0), r, 1), np.repeat(np.repeat(s0, r, 0), r, 1)
    else:
        f = 120 // CPD
        k = np.exp(block_mean(np.log(k), f).astype(np.float64))
        p = block_mean(p, f)
        c0, s0 = block_mean(c0, f), block_mean(s0, f)
    s_pct = 100.0 * slope.astype(np.float64)
    rr = (c0 + (1.0 - c0) * s_pct / (s_pct + s0)).astype(np.float32)
    print(f"runoff ratio (WetSpa, forest and grass averaged) on land: {rr[land].min():.4f} to {rr[land].max():.4f}, "
          f"median {np.median(rr[land]):.4f}; C0 {c0[land].min():.3f} to {c0[land].max():.3f}, "
          f"S0 {s0[land].min():.4f} to {s0[land].max():.4f} %")
    write("t0_runoff_ratio", rr)
    print(f"horizontal_ksat on land: {k[land].min():.3g} to {k[land].max():.3g} m/s, median {np.median(k[land]):.3g}; "
          f"porosity {p[land].min():.3f} to {p[land].max():.3f}")
    write("horizontal_ksat", k)
    write("porosity", p)

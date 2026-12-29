#!/usr/bin/env python3
"""Fixtures for tests/bvp_equals_equilibrium: landscapes on which the time-stepping model, run to equilibrium, and
the boundary-value solve (BVP) (run.type: bvp) must give the same water table.

Every fixture is a small lat-lon grid (EPSG:4326, tests/wtm_testgrid.py). Unless a line below says otherwise: cells of
1/1000 degree from 45 N (about 79 m east-west, 111 m north-south), the ocean in the westernmost column (mask 0), the
ground rising to the east, precipitation 0.3 m/yr, no evaporation, ksat 1e-5 m/s, porosity 0.25, the slope raster the
ground's own gradient (so fdepth = 200 / (1 + 150 slope)), winter temperature 0 (no frost factor).

NAMES. Each fixture is named for what it is: its landscape (plane, bowl, two_bowls) and what sets it apart. Until
2026-12-27 the names began with "sv" (svdeep, svspill, ...; CHANGELOG lists old -> new), and the Agate jobs cited
below ran under those names.

GROUNDWATER ONLY (no closed depression; run with surface_water.routing: off unless the case says lakes):
  plane_deep_table     ground rising 1 m a cell, ksat 1e-4: the table stands below the ground everywhere. Nothing is
                       pinned.
  plane_seepage_face   ground rising 0.2 m a cell: the table reaches the ground over the upper part (a seepage face).
  plane_land_et        ground rising 0.3 m a cell, ksat 3e-5, evaporation 0.2 m/yr: the table is within the
                       extinction depth (8 m) over part of the plane, so the depth ramp of the land evaporation acts.
                       With a runoff ratio (the config states it) the recharge is (1 - r) P.
  plane_ksat_step      plane_seepage_face's plane with a STEP in ksat (west half 3e-5, east half 3e-6) and a step in
                       the slope raster (0.002 and 0.05, so fdepth about 154 m and 23 m), and evaporation 0.1 m/yr on
                       the east half.
  plane_unequal_cells  LATITUDE-LONGITUDE CELLS OF UNEQUAL AREA: 0.05 degree cells, 40 rows from 60 N (cos lat from
                       0.500 to 0.469), the ocean along the SOUTH row, the ground rising 4 m a row to the north and
                       0.5 m a column to the east; ksat 2e-3. The water flows across rows whose widths and areas differ.
  plane_outlet         plane_seepage_face's plane raised 4 m, with ksat 1e-4, the west column an OUTLET (mask 2, a
                       fixed head at its own ground) instead of the ocean, its ground 3 m below the plane's line (a
                       valley). With the outlet ON the plane's line the saturated table is the answer (every cell at
                       its ground, the aquifer carrying the ground's slope and the rest seeping out): measured so on
                       Agate job 11259020, a case that could not tell the two models apart. An outlet is taken only
                       where the surface water is routed, not with surface_water.routing: off (src/study_area.cpp),
                       so this one runs with the lakes; it has no closed depression, so no lake forms.

LAKES (model: fully_coupled with its lakes, the extended FSM):
  bowl_open_water_et   plane_deep_table's plane at 0.2 m a cell with a round bowl 6 m deep sunk in it, open-water
                       evaporation 1.5 m/yr and land evaporation 0.1 m/yr: the lake settles below its sill, at the
                       level its budget sets.
  bowl_land_et         the same bowl with land evaporation 0.1 m/yr and no open-water evaporation. Its west rim is a
                       column of cells whose ground is the sill level (12.0 m). Without evaporation the lake fills to
                       that sill and spills (bowl_spilling_flat_sill), and there the time model's equilibrium is NOT
                       UNIQUE: four starts settled up to 0.16 m apart, all at the rim (Agate jobs 11269040, 0.163 m;
                       11330012, 0.162 m). With the land evaporation (Andy approved it, 2026-12-26) the lake settles
                       at 11.096 m, 0.9 m below its sill, and four starts agree to 2.2e-09 m (job 11330012). Under the
                       rule on master the land rate is met from the rain at any depth while it is below P
                       (wtm::land_rate), so what removes the ambiguity is the lake leaving its sill, not a depth
                       dependence: at 0.01 and 0.02 m/yr the lake still spills and the starts still differ by 0.157
                       and 0.155 m (job 11330012).
  bowl_spilling_flat_sill  the same bowl with NO evaporation (bowl_land_et as it was before its land evaporation):
                       the lake fills to its sill (12.0 m), its rim column at the lake's level. Here the time
                       model's equilibrium was not unique (four starts 1.616424e-01 m apart, job 11330012;
                       benchmark/BVP_DESIGN.md); since 2026-12-28 (flat-at-level) it is unique (4.968133e-10 m, job
                       11442341): the lake stands at the rim's ground and feeds the rim, which rests below its
                       ground, one even sheet. The one fixture that tests a lake giving to its level ground: the
                       BVP given the lake's level and that give must equal the time run (the case
                       bowl_spilling_flat_sill_atground_sheet; run.sh's header).
  bowl_spilling_tilted the same bowl with NO evaporation, on a plane tilted 0.013 m a row to the north: the lake
                       spills, and one sill cell stands at the full lake's level.
  bowl_shelf           a bowl whose rim carries a flat shelf at the sill's own elevation, no evaporation: the full lake
                       stands on the shelf at no depth ("a lake at a flat at its own level").
  two_bowls            two bowls of different depth on one plane, open-water evaporation 1.0 m/yr: two lakes.
  bowl_unequal_cells   bowl_open_water_et on plane_unequal_cells's grid of unequal cells (the bowl in the middle of the
                       0.05-degree grid).

Regenerate with:  python3 make_inputs.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wtm_testgrid import write_tif  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
os.makedirs(OUT, exist_ok=True)
EARTH = 6371000.0


def write(region, topo, mask, *, cpd=1000.0, south=45.0, precip=0.3, evap=0.0, owe=0.0, ksat=1e-5, slope=None):
    ny, nx = topo.shape
    if slope is None:   # the ground's own gradient, from cell centers, in m/m
        lat = np.radians(south + (ny - 1 - np.arange(ny) + 0.5) / cpd)
        dx = EARTH * np.radians(1.0 / cpd) * np.cos(lat)[:, None]
        dy = EARTH * np.radians(1.0 / cpd)
        gy, gx = np.gradient(topo.astype(float))
        slope = np.hypot(gx / dx, gy / dy)
    def full(v):
        return np.broadcast_to(np.asarray(v, dtype=np.float32), topo.shape).astype(np.float32)
    topo = np.where(mask == 0, 0.0, topo)
    for name, a in {"t0_topography": topo, "t0_mask": mask, "t0_slope": slope, "t0_precipitation": full(precip),
                    "t0_evaporation": full(evap), "t0_open_water_evaporation": full(owe),
                    "t0_winter_temperature": full(0.0), "horizontal_ksat": full(ksat), "porosity": full(0.25)}.items():
        write_tif(os.path.join(OUT, f"{region}_{name}.tif"), np.asarray(a, dtype=np.float32), cpd, south, dtype="float32")


def plane(ny, nx, rise_east, rise_north=0.0, base=1.0):
    j, i = np.mgrid[0:ny, 0:nx].astype(float)
    return base + rise_east * i + rise_north * (ny - 1 - j), j, i


def coast_west(ny, nx):
    m = np.ones((ny, nx), np.float32)
    m[:, 0] = 0
    return m


def bowl(j, i, at, radius, depth):
    r2 = ((j - at[0]) ** 2 + (i - at[1]) ** 2) / radius ** 2
    return depth * np.clip(1.0 - r2, 0.0, None)


NY, NX = 9, 30
z, j, i = plane(NY, NX, 1.0)
write("plane_deep_table", z, coast_west(NY, NX), ksat=1e-4)
z, j, i = plane(NY, NX, 0.2)
write("plane_seepage_face", z, coast_west(NY, NX))
zseep = z
# AN OWNER MAP FOR 4 RANKS under parallel.layout: regions, of shapes no rectangle cut makes: blocks of 4 columns by 3
# rows dealt round the ranks, -1 off the land.
own = ((i // 4 + j // 3) % 4).astype(np.int32)
own[coast_west(NY, NX) == 0] = -1
write_tif(os.path.join(OUT, "plane_seepage_face_owner4.tif"), own, 1000.0, 45.0, dtype="int32")
z, j, i = plane(NY, NX, 0.3)
write("plane_land_et", z, coast_west(NY, NX), ksat=3e-5, evap=0.2)
ksat = np.where(i < NX // 2, 3e-5, 3e-6)
slope = np.where(i < NX // 2, 0.002, 0.05)
evap = np.where(i < NX // 2, 0.0, 0.1)
write("plane_ksat_step", zseep, coast_west(NY, NX), ksat=ksat, slope=slope, evap=evap)
m = np.ones((NY, NX), np.float32)
m[:, 0] = 2
zout = zseep + 4.0
zout[:, 0] = zseep[:, 0] + 1.0   # 3 m below the plane's line
write("plane_outlet", zout, m, ksat=1e-4)

LLY, LLX = 40, 12
zll, jl, il = plane(LLY, LLX, 0.5, rise_north=4.0)
mll = np.ones((LLY, LLX), np.float32)
mll[-1, :] = 0
write("plane_unequal_cells", zll, mll, cpd=20.0, south=60.0, ksat=2e-3)

# LAKES. The bowls sit in a plane rising 0.2 m a cell; a bowl 6 m deep of radius 5 cells closes a depression whose
# sill is on its west (downhill) side.
NYL, NXL = 15, 30
z, j, i = plane(NYL, NXL, 0.2, base=10.0)
zb = z - bowl(j, i, (7, 15), 5.0, 6.0)
write("bowl_open_water_et", zb, coast_west(NYL, NXL), evap=0.1, owe=1.5)
write("bowl_land_et", zb, coast_west(NYL, NXL), evap=0.1)   # land evaporation: see bowl_land_et in the docstring
write("bowl_spilling_flat_sill", zb, coast_west(NYL, NXL))  # the lake at its flat sill: see the docstring
# THE SAME BOWL, SPILLING, ON A TILTED PLANE (0.013 m a row to the north, as tests/landscapes does it), with no
# evaporation: no two neighbors stand level, so only the one sill cell has the ground at the full lake's level. On
# bowl_spilling_flat_sill the bowl's west rim is a column of cells all at the sill's level.
zt_, jt_, it_ = plane(NYL, NXL, 0.2, rise_north=0.013, base=10.0)
write("bowl_spilling_tilted", zt_ - bowl(jt_, it_, (7, 15), 5.0, 6.0), coast_west(NYL, NXL))
# THE SHELF: every cell of the bowl's rim ring (between radius 3.5 and 5) that lies below the sill is raised to the
# sill exactly, so that the full lake stands on a flat at its own level.
r = np.hypot(j - 7, i - 15)
inside = r < 5.0
rim_ring = (r >= 5.0) & (r < 6.0)
sill = float(np.min(zb[rim_ring]))
zf = zb.copy()
shelf = inside & (r >= 3.5) & (zf < sill)
zf[shelf] = sill
write("bowl_shelf", zf.astype(np.float32), coast_west(NYL, NXL))
zt = z - bowl(j, i, (7, 9), 4.0, 4.0) - bowl(j, i, (7, 21), 4.0, 7.0)
write("two_bowls", zt, coast_west(NYL, NXL), evap=0.1, owe=1.0)
zll2, jl2, il2 = plane(LLY, LLX, 0.5, rise_north=4.0)
zllb = zll2 - bowl(jl2, il2, (20, 6), 4.0, 30.0)
write("bowl_unequal_cells", zllb, mll, cpd=20.0, south=60.0, ksat=2e-3, evap=0.1, owe=1.5)
print("wrote", OUT, "-- plane_deep_table plane_seepage_face plane_land_et plane_ksat_step plane_unequal_cells "
      "plane_outlet bowl_open_water_et bowl_land_et bowl_spilling_flat_sill bowl_spilling_tilted bowl_shelf two_bowls "
      "bowl_unequal_cells")
print(f"bowl_shelf: sill {sill:.6f} m, {int(shelf.sum())} shelf cells")

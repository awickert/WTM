#!/usr/bin/env python3
"""THE TIME-STEPPING MODEL AT EQUILIBRIUM AGAINST THE BVP SOLVE, case by case (tests/bvp_equals_equilibrium).

    compare.py <wtm.x> <work dir> [--cases a,b,..] [--level tight|mid|loose|all] [--mpirun CMD]

For each case (CASES below): one equilibrium run (model: fully_coupled, config_eq.yaml) and one BVP (model: bvp, config_bvp.yaml) with the
same physics, then the two answers side by side:
  TABLE    the two tables in WATER VOLUME, over the land cells (mask 1): median and largest |V(wtd_eq) - V(wtd_st)|
           (tests/wtm_volume.volume_diff, the fully coupled model's storage law), the largest over the cells the BVP
           run does not hold at a lake level, and the head difference beside them (median_head, max_head)
  HELD     the water held, sum over the land of storedVolume(wtd) x cell area, the same function on both tables
           (tests/wtm_volume.py, the fully coupled model's storage law), and their difference
  BOOKS    with no lake: the time run's last report (the run log's sums, last row less the one before), as m3/yr, against the BVP budget: groundwater to the sea and
           outlets (total_ocean_outflow against the BVP's outflow of the cells not held), surface water out
           (total_loss_to_ocean + total_loss_over_boundary against the seepage), and evaporation
The tolerances (LEVELS) form a ladder: the equilibrium stop, the time run's per-solve water tolerance and the BVP
solve's tolerance are tightened together, and a gap that is noise falls with them while a defect stays where it is.

One line a case and level is printed, "SSE <case> <level> key=value ...", and run.sh judges the tight level.
"""
import argparse
import glob
import os
import re
import shlex
import subprocess
import sys
import time

import numpy as np
import rasterio
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wtm_volume as VOL  # noqa: E402

# The fully coupled model's storage law as the runs use it: the taper (g_surface_taper) over the top
# solver.smoothing.storativity_surface of ground, 0.01 m in both configs.
SMOOTH = 0.01
from wtm_log import read_log  # noqa: E402

YEAR = 31536000.0
# THE WIDTH OF "AT ITS GROUND" WHEN A LAKE MAP IS MADE FROM A SETTLED RUN, m: a settled cell whose table is within this
# of its ground counts as AT its ground (raster:atground). 1e-6 m, accepted by Andy 2026-12-29; it must exceed the
# solver's scatter at a full cell, measured up to 1.472e-08 m (benchmark/BVP_DESIGN.md, section 10: cells the settled
# Minneopa run keeps at their ground rest that far below it). It was 1e-9 m until then, a proposal sized on this
# suite's fixtures alone: the time run leaves a lake's cells at its own level at |wtd| of 1e-14 to 7e-13 m, either
# side of 0 (bowl_shelf, Agate job 11259020), and the BVP's hold rule (level >= ground) is exact, so without a margin
# those cells fall out of the hold by rounding alone.
# ONE DEFINITION: benchmark/bvp_lakeshore_limit/lakeshore.py imports this name for its own lake maps.
AT_GROUND = 1e-6
EARTH = 6371000.0

# THE LADDER. eq: run.equilibrium_stop.tol (m of water a report, the worst cell); wvt: solver.convergence.
# water_volume_tol; share: bvp.tolerance_share.
LEVELS = {
    "loose": dict(eq=1e-4, wvt=1e-8, share=1e-4),
    "mid":   dict(eq=1e-6, wvt=1e-10, share=1e-6),
    "tight": dict(eq=1e-8, wvt=1e-12, share=1e-9),
}

# THE CASES. region: inputs/<region>_*; lakes: whether the model follows lakes (False: surface_water.routing: off);
# bvp_lakes: what the BVP holds (ground; spill; full; raster:wet = the settled cells with water above the
# ground; raster:atground = every settled cell at or above it, to within AT_GROUND, held at max(table, ground)); set: dotted keys set in BOTH configs; ranks.
CASES = [
    # GROUNDWATER ONLY
    dict(name="deep",                          region="plane_deep_table", lakes=False, bvp_lakes="ground"),
    dict(name="seep",                          region="plane_seepage_face", lakes=False, bvp_lakes="ground"),
    dict(name="et_runoff",                     region="plane_land_et", lakes=False, bvp_lakes="ground",
         set={"surface_water.runoff_ratio": 0.3, "surface_water.runoff_ratio_of": "precipitation"}),
    dict(name="hetero",                        region="plane_ksat_step", lakes=False, bvp_lakes="ground"),
    dict(name="latlon",                        region="plane_unequal_cells", lakes=False, bvp_lakes="ground"),
    dict(name="seep_lakes",                    region="plane_seepage_face", lakes=True,  bvp_lakes="ground"),
    dict(name="outlet",                        region="plane_outlet", lakes=True,  bvp_lakes="ground"),
    dict(name="seep_edge",                     region="plane_seepage_face", lakes=False, bvp_lakes="ground",
         set={"boundaries.land": "catchment_boundary"}),
    dict(name="seep_edge_r4",                  region="plane_seepage_face", lakes=False, bvp_lakes="ground", ranks=4,
         set={"boundaries.land": "catchment_boundary"}),
    dict(name="seep_cells",                    region="plane_seepage_face", lakes=False, bvp_lakes="ground",
         set={"boundaries.land": "catchment_boundary", "parallel.layout": "regions"}),
    dict(name="seep_cells_r4",                 region="plane_seepage_face", lakes=False, bvp_lakes="ground", ranks=4,
         set={"boundaries.land": "catchment_boundary", "parallel.layout": "regions",
              "parallel.owner_map": "@INPUTS@/plane_seepage_face_owner4.tif"}),
    # LAKES. raster:wet only where no cell of a lake has its ground at the lake's level: such a cell settles within
    # 1e-12 m of its ground, on either side, so whether "wet" holds it is rounding. Measured (Agate job 11266661):
    # the spilling bowl on the tilted plane given its wet cells agreed to 2.3e-06 and 3.7e-10 m at the loose and mid
    # levels and differed by 2.195 m at the tight one; bowl_shelf likewise (1.029 m). Those two cases were taken out;
    # raster:atground and full hold those cells.
    dict(name="bowl_open_water_et_wet",        region="bowl_open_water_et", lakes=True, bvp_lakes="raster:wet"),
    dict(name="bowl_open_water_et_atground",   region="bowl_open_water_et", lakes=True, bvp_lakes="raster:atground"),
    # bowl_land_et (land ET 0.1 m/yr) settles 0.9 m below its sill, so only its wet arm: spill and full would prescribe
    # a level, 12.0 m, that this lake does not reach (9.043e-01 m apart, job 11331119)
    dict(name="bowl_land_et_wet",              region="bowl_land_et", lakes=True, bvp_lakes="raster:wet"),
    # THE LAKE AT A FLAT SILL (make_inputs.py, bowl_spilling_flat_sill: its rim column at the lake's level). The time
    # run's rest there: the lake at its level ground, giving every cell of that ground that is not full one even sheet
    # (branch flat-at-level). The BVP has no lake budget, so what a lake hands the ground from above must be GIVEN to
    # it, as the lake's level is: sheet=True holds the settled cells at or above their ground (raster:atground) and adds
    # the time run's own give (its give trace, WTM_TRACE_GIVE) to the precipitation of the cells of the level ground it
    # left below their surface (sheet_inputs). Then the two are one problem again, and held to GAP_TOL like every case.
    # (The arms that held that ground at the lake's level, bvp_lakes spill and full, were retired 2026-12-29: run.sh's
    # header.)
    dict(name="bowl_spilling_flat_sill_atground_sheet", region="bowl_spilling_flat_sill", lakes=True,
         bvp_lakes="raster:atground", sheet=True),
    dict(name="bowl_spilling_tilted_atground", region="bowl_spilling_tilted", lakes=True, bvp_lakes="raster:atground"),
    dict(name="bowl_spilling_tilted_spill",    region="bowl_spilling_tilted", lakes=True, bvp_lakes="spill"),
    dict(name="bowl_shelf_atground",           region="bowl_shelf", lakes=True, bvp_lakes="raster:atground"),
    dict(name="bowl_shelf_full",               region="bowl_shelf", lakes=True, bvp_lakes="full"),
    dict(name="two_bowls_wet",                 region="two_bowls", lakes=True, bvp_lakes="raster:wet"),
    dict(name="bowl_unequal_cells_wet",        region="bowl_unequal_cells", lakes=True, bvp_lakes="raster:wet"),
]


def set_key(cfg, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.setdefault(k, {})
    cfg[keys[-1]] = value


def drop_key(cfg, dotted):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.get(k, {})
    cfg.pop(keys[-1], None)


def emit(template, path, tokens, settings, drops=()):
    txt = open(os.path.join(HERE, template)).read()
    for k, v in tokens.items():
        txt = txt.replace(f"@{k}@", v)
    cfg = yaml.safe_load(txt)
    for k, v in settings.items():
        set_key(cfg, k, v.replace("@INPUTS@", tokens["INPUTS"]) if isinstance(v, str) else v)
    for k in drops:
        drop_key(cfg, k)
    # The template's OPTIONAL markers (tests/config_identity.py) are comments, which a YAML round trip drops: they are
    # carried over by hand. routing: off is written bare, as a config states it (a quoted 'off' is compared as the
    # string with the run's resolved false).
    optional = "".join(l + "\n" for l in txt.splitlines() if l.startswith("# OPTIONAL:") or l.startswith("#   ("))
    body = yaml.safe_dump(cfg, sort_keys=False).replace("routing: 'off'", "routing: off")
    with open(path, "w") as f:
        f.write(optional + body)


def run(cmd, log, env=None):
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return rc, time.time() - t0


def sheet_inputs(work, stem, inputs, region, w_eq, z, land, phi):
    """THE LAKE'S GIVE AS RECHARGE (a case with sheet=True). From the time run's give trace (<stem>_eq.give: the last
    call of the extended FSM, at the settled state; src/extended_fsm.hpp, lake_give_trace_path): every cell of the
    ground at a lake's level that is below its surface and is given water (GIVECELL: pin 0, held 0, give > 0). A copy
    of the inputs is made in <work>/<stem>_inputs with the precipitation of those cells raised by their give (m/yr), and
    its path returned with the count, the largest give and how well the cells were found.
    WHICH CELL: the trace's index is the model's own order, so a cell is found as
    benchmark/bowl_spilling_diagnose/diag.py finds it: among the land cells with the trace cell's ground, the one whose
    stored water in the settled table is the trace's stored_end, and not yet found by another trace cell (two cells
    of a ground that mirror each other hold the same water to the run's tolerance: at the loose level trace cells 67
    and 69 both found (6,10), Agate job 11506292; they are then given one each, and their gives are the same sheet).
    The worst match is returned and printed.
    ONLY WHERE THE LAND EVAPORATION IS ZERO on those cells: the BVP's evaporation is min(L, R) + (L - R)+ a(V) of the
    recharge R (benchmark/BVP_DESIGN.md, section 1), so water added through the precipitation would be met by L where
    L > 0, which the time run does not do with a lake's give. Refused otherwise."""
    year = 31536000.0
    V = VOL.stored_volume(w_eq, phi, smoothing=SMOOTH, taper=True)
    with rasterio.open(f"{inputs}/{region}_t0_precipitation.tif") as s:
        precip, prof = s.read(1).astype(np.float64), s.profile
    evap = rasterio.open(f"{inputs}/{region}_t0_evaporation.tif").read(1)
    taken, worst, most = {}, 0.0, 0.0
    for line in open(f"{work}/{stem}_eq.give"):
        t = line.split()
        if not t or t[0] != "GIVECELL":
            continue
        d = dict(x.split("=", 1) for x in t[1:])
        if d["made"] != "1" or d["pin"] != "0" or d["held"] != "0" or not float(d["give"]) > 0.0:
            continue
        cand = [(int(r), int(q)) for r, q in np.argwhere(land & (np.abs(z - float(d["z"])) < 1e-6)) if (int(r), int(q)) not in taken]
        if not cand:
            raise RuntimeError(f"sheet: no land cell left with the ground {d['z']} of trace cell {d['c']}")
        err = [abs(V[r, q] - float(d["stored_end"])) for r, q in cand]
        r, q = cand[int(np.argmin(err))]
        if evap[r, q] != 0.0:
            raise RuntimeError(f"sheet: cell ({r},{q}) has land evaporation {evap[r, q]}; the give cannot be carried by its precipitation")
        taken[(r, q)] = d["c"]
        worst = max(worst, min(err))
        most = max(most, float(d["give"]) * year)
        precip[r, q] += float(d["give"]) * year
    out = f"{work}/{stem}_inputs"
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{inputs}/{region}_*"):
        dst = os.path.join(out, os.path.basename(f))
        if os.path.lexists(dst):
            os.remove(dst)
        if not f.endswith("_t0_precipitation.tif"):
            os.symlink(f, dst)
    with rasterio.open(f"{out}/{region}_t0_precipitation.tif", "w", **prof) as d:
        d.write(precip.astype(prof["dtype"]), 1)
    return out, len(taken), most, worst


def last_raster(prefix):
    f = sorted(glob.glob(prefix + "0*.tif"))
    return f[-1] if f else None


def grid(inputs, region):
    with rasterio.open(f"{inputs}/{region}_t0_topography.tif") as d:
        z = d.read(1).astype(float)
        t = d.transform
    mask = rasterio.open(f"{inputs}/{region}_t0_mask.tif").read(1)
    phi = rasterio.open(f"{inputs}/{region}_porosity.tif").read(1).astype(float)
    ny, nx = z.shape
    pix = t.a
    north = t.f
    lat = np.radians(north - (np.arange(ny) + 0.5) * pix)
    dy = EARTH * np.radians(pix)
    area = (EARTH * np.radians(pix) * np.cos(lat))[:, None] * dy * np.ones((1, nx))
    return z, mask, phi, area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wtm")
    ap.add_argument("work")
    ap.add_argument("--cases", default="")
    ap.add_argument("--level", default="tight")
    ap.add_argument("--mpirun", default=os.environ.get("MPIRUN", "mpirun"))
    a = ap.parse_args()
    inputs = os.path.join(HERE, "inputs")
    want = [c for c in CASES if not a.cases or c["name"] in a.cases.split(",")]
    levels = list(LEVELS) if a.level == "all" else a.level.split(",")
    os.makedirs(a.work, exist_ok=True)
    for lv in levels:
        L = LEVELS[lv]
        for c in want:
            one(a, inputs, c, lv, L)


def one(a, inputs, c, lv, L):
    stem = f"{c['name']}_{lv}"
    ranks = c.get("ranks", 1)
    launch = [a.wtm] if ranks == 1 else shlex.split(a.mpirun) + ["-n", str(ranks), a.wtm]
    tok = dict(INPUTS=inputs, WORK=a.work, REGION=c["region"])
    common = dict(c.get("set", {}))
    drops_eq, drops_st = [], []
    if not c["lakes"]:
        common["surface_water.routing"] = "off"
        # What a run with no lakes resolves its coupling to (one pass; the tolerance as stated), stated so that the
        # config declares everything its run resolves to (tests/lib.sh, DECLARED).
        common["surface_water.coupling.iterations"] = 1
        drops_st.append("surface_water.coupling")
    # THE TIME RUN
    eq_settings = dict(common)
    eq_settings.update({"run.equilibrium_stop.tol": L["eq"], "solver.convergence.water_volume_tol": L["wvt"]})
    emit("config_eq.yaml", f"{a.work}/{stem}_eq.yaml", dict(tok, STEM=f"{stem}_eq"), eq_settings, drops_eq)
    env = None
    if c.get("sheet"):   # the give trace of the run's last call (its settled state); the appending form is not wanted
        env = dict(os.environ, WTM_TRACE_GIVE=f"{a.work}/{stem}_eq.give")
        env.pop("WTM_TRACE_GIVE_APPEND", None)
    rc, wall_eq = run(launch + [f"{a.work}/{stem}_eq.yaml"], f"{a.work}/{stem}_eq.log", env)
    if rc != 0:
        print(f"SSE {c['name']} {lv} status=EQ_FAILED log={a.work}/{stem}_eq.log", flush=True)
        return
    eq_out = last_raster(f"{a.work}/{stem}_eq_")
    z, mask, phi, area = grid(inputs, c["region"])
    land = mask == 1
    w_eq = rasterio.open(eq_out).read(1).astype(float)
    # THE BVP RUN, given what the time run settled to where it holds lakes
    lakes = c["bvp_lakes"]
    if lakes.startswith("raster:"):
        kind = lakes.split(":")[1]
        held = land & ((w_eq > 0.0) if kind == "wet" else (w_eq >= -AT_GROUND))
        level = np.where(held, z + np.maximum(w_eq, 0.0), -9999.0)
        lp = f"{a.work}/{stem}_levels.tif"
        with rasterio.open(f"{inputs}/{c['region']}_t0_topography.tif") as src:
            prof = src.profile
        prof.update(dtype="float64")
        with rasterio.open(lp, "w", **prof) as d:
            d.write(level, 1)
        lakes_value = "raster:" + lp
    else:
        lakes_value = lakes
    st_settings = dict(common)
    st_settings.update({"bvp.lakes": lakes_value, "bvp.tolerance_share": L["share"]})
    tok_st, sheet_said = dict(tok, STEM=f"{stem}_st"), ""
    if c.get("sheet"):   # the BVP reads its inputs from a copy whose precipitation carries the lake's give
        try:
            src_dir, n_sheet, most, worst = sheet_inputs(a.work, stem, inputs, c["region"], w_eq, z, land, phi)
        except (RuntimeError, OSError) as e:
            print(f"SSE {c['name']} {lv} status=SHEET_FAILED why={str(e).replace(' ', '_')}", flush=True)
            return
        if n_sheet == 0:   # no cell is given a sheet: the case would test raster:atground alone, under a name that says more
            print(f"SSE {c['name']} {lv} status=NO_SHEET", flush=True)
            return
        tok_st["INPUTS"] = src_dir
        sheet_said = f"sheet_cells={n_sheet} sheet_max={most:.9e} sheet_match={worst:.3e} "
    emit("config_bvp.yaml", f"{a.work}/{stem}_st.yaml", tok_st, st_settings, drops_st)
    rc, wall_st = run(launch + [f"{a.work}/{stem}_st.yaml"], f"{a.work}/{stem}_st.log")
    if rc != 0:
        print(f"SSE {c['name']} {lv} status=BVP_FAILED log={a.work}/{stem}_st.log", flush=True)
        return
    w_st = rasterio.open(last_raster(f"{a.work}/{stem}_st_")).read(1).astype(float)
    st_log = open(f"{a.work}/{stem}_st.log", errors="replace").read()
    eq_log = open(f"{a.work}/{stem}_eq.log", errors="replace").read()
    # THE TABLE
    # JUDGED IN WATER (tests/lint_norms.sh, #61): the per-cell difference of stored water, m. The head difference is
    # printed beside it (median_head, max_head) and not judged.
    d = VOL.volume_diff(w_eq, w_st, phi, smoothing=SMOOTH, taper=True)[land]
    dh = np.abs(w_eq - w_st)[land]
    held_st = np.zeros_like(land)   # the cells the BVP holds at a lake level
    if lakes != "ground":
        if lakes.startswith("raster:"):
            lev = rasterio.open(lakes_value[7:]).read(1)
            held_st = land & (lev >= z)
        else:
            held_st = land & (w_st > 0.0)   # spill / full: the held cells are those the answer puts under water
    free = land & ~held_st
    dfree = VOL.volume_diff(w_eq, w_st, phi, smoothing=SMOOTH, taper=True)[free]
    sign = (w_eq - w_st)[land]
    # THE WATER HELD
    v_eq = float((VOL.stored_volume(w_eq, phi, smoothing=SMOOTH, taper=True) * area)[land].sum())
    v_st = float((VOL.stored_volume(w_st, phi, smoothing=SMOOTH, taper=True) * area)[land].sum())
    # THE BOOKS
    books = ""
    m = re.search(r"bvp budget \(m3/yr\): recharge ([-0-9.e+]+); evaporation ([-0-9.e+]+); seepage at the ground "
                  r"([-0-9.e+]+); net groundwater outflow of the cells not held ([-0-9.e+]+); net groundwater outflow "
                  r"of the held cells ([-0-9.e+]+); .*?\(([-0-9.e+]+) of the recharge\)", st_log)
    rl = read_log(f"{a.work}/{stem}_eq.txt")
    per = float(re.search(r'report_interval: "?(\d+)', open(f"{a.work}/{stem}_eq.yaml").read()).group(1))
    if m:
        s_rech, s_evap, s_seep, s_out, s_held, s_clos = (float(x) for x in m.groups())
        # The run log's columns are SUMS from the start of the run: the last report's own water is the last row less
        # the one before it. The groundwater out is net of what crosses the raster's edge inwards
        # (boundary_inflow_gw), as the BVP budget's net outflow is.
        def rate(*names):
            return sum(rl.col(n)[-1] - rl.col(n)[-2] for n in names) / per
        e_gw = rate("total_ocean_outflow") - rate("boundary_inflow_gw")
        # Surface water out, less the runoff ratio's share, which leaves at once and never reaches the ground; the
        # BVP's seepage is only what the ground sheds (runoff_ratio 0.3 on plane_land_et: 0.3/0.7 of the recharge
        # apart without this, Agate job 11259020).
        e_sw = rate("total_loss_to_ocean", "total_loss_over_boundary") - rate("runoff_to_surface")
        e_ev = rate("total_evap_removed")
        e_re = rate("recharge_direct")
        books = (f"rech_eq={e_re:.9e} rech_st={s_rech:.9e} gwout_eq={e_gw:.9e} gwout_st={s_out:.9e} "
                 f"swout_eq={e_sw:.9e} seep_st={s_seep:.9e} evap_eq={e_ev:.9e} evap_st={s_evap:.9e} "
                 f"heldout_st={s_held:.9e} closure_st={s_clos:.3e}")
    ev = re.findall(r"residual evaluations: (\d+) made", eq_log)
    sm = re.search(r"^bvp: (\S+) after (\d+) iterations", st_log, re.M)
    pins = re.findall(r"^BVPITER .*? pinned=(\d+) held=(\d+)", st_log, re.M)
    print(f"SSE {c['name']} {lv} status=RAN ranks={ranks} land={int(land.sum())} held={int(held_st.sum())} "
          f"median={np.median(d):.3e} max={d.max():.3e} max_free={dfree.max() if dfree.size else 0.0:.3e} "
          f"over1mm={int((d > 1e-3).sum())} median_head={np.median(dh):.3e} max_head={dh.max():.3e} eq_minus_st_min={sign.min():.3e} eq_minus_st_max={sign.max():.3e} "
          f"held_eq={v_eq:.9e} held_st={v_st:.9e} held_reldiff={(v_eq - v_st) / v_st:.3e} {books} "
          f"eq_evals={ev[-1] if ev else 'NA'} bvp={sm.group(1) if sm else 'NA'} bvp_its={sm.group(2) if sm else 'NA'} "
          f"pinned_st={pins[-1][0] if pins else 'NA'} held_by_st={pins[-1][1] if pins else 'NA'} {sheet_said}"
          f"wall_eq={wall_eq:.1f} wall_st={wall_st:.1f}", flush=True)


if __name__ == "__main__":
    main()

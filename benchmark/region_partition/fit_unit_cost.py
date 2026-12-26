#!/usr/bin/env python3
"""A UNIT'S COST FROM THE DEPRESSION HIERARCHY ALONE: THE FIT BEHIND suggest_ranks.py's GUESS (2026-12-26; Andy: "we
are going to encounter landscapes that might take 6 months to properly run. If you're able to make the estimation
within a few time steps, great. But otherwise, a good guess is better than nothing.").

For each landscape given (a network from hierarchy_export.x, its mask, and a ONE-rank run with output.trace.timing),
each unit's measured seconds per evaluation (UNITWORK seconds / RANKTIME evaluations) is set beside what the hierarchy
says of it, and several forms are fitted by least squares:
  lakes        s = a lakes                     (the guess before 2026-12-26)
  lakes+1      s = a + b lakes
  shape        s = a + b lakes + c cells + d leaves + e depth
  upstream     shape + f up_land + g indegree
  power        log s = log a + b log lakes + c log cells + d log(1 + depth) + e log up_land   (Duan's smearing back)
  square       s = a lakes + b lakes^2
  ldepth       s = a lakes + b lakes depth
  path         s = a lakes + b path
  lakes_up     s = a lakes + b up_land
  square_up    s = a lakes + b lakes^2 + c up_land
  square_flux  s = a lakes + b lakes^2 + c up_water
  square_up_flux  s = a lakes + b lakes^2 + c up_land + d up_water
With --pool NAME NAME ..., each form is also fitted on those landscapes' units together (fitted_on "pool"), with the
cell constants their mean; --fitset LABEL=NAME+NAME+... does the same under LABEL, as often as given.
where cells are the unit's lake cells, leaves its leaf depressions, depth its deepest merge tree (parent steps, leaf to
unit top), path the sum over its lakes of their parent steps to the unit's top, up_land the land cells of the unit and
of every unit upstream of it in partition.py's overflow forest (each unit's downstream unit the lowest-numbered one it
spills into; cell_units' land given to units), up_water the same sum over those land cells of P - ET (m/yr: the
precipitation raster less the evaporation raster of the run's inputs, given as PRECIP_TIF and EVAP_TIF; the water the
climate puts on the land that drains through the unit, by cells: up_land times P - ET averaged over that land), and
indegree the units that spill into it directly. Then, for each form fitted on each landscape (or fit set) and applied
to each landscape:
  R2           of the units' seconds (raw), and of their logs
  sum          the predicted sum of the units' seconds over the measured
  chain        the longest chain of predicted unit seconds through the overflow (bottom_level), over the measured C
  curve K      suggest_ranks.py's predicted time per evaluation at K ranks with these unit seconds and the cell
               constants of the fitting landscape, over the same tool's curve from the measured UNITWORK
With --measured NAME=RUN.out[,RUN.out...] (runs on several ranks of the same landscape) the slowest rank's residual
per evaluation (RANKTIME residual / evaluations) is printed beside the curves.

Usage:
  python3 fit_unit_cost.py --landscape NAME=NETWORK,MASK,ONERANK_OUT[,PRECIP_TIF,EVAP_TIF] [...]
                           [--measured NAME=K:RUN.out,...] [--ranks 1 8 16] [--pool NAME ...] [--fitset LABEL=A+B ...]
"""

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402

FORMS = ("lakes", "lakes+1", "shape", "upstream", "power", "square", "ldepth", "path", "lakes_up", "square_up",
         "square_flux", "square_up_flux")


def unit_features(L, pet=None):
    """Per lake unit, what the hierarchy says of it (see the header); with `pet` (P - ET by cell, m/yr), up_water."""
    nl = L["nunits"]
    units = L["units"]
    f = {"lakes": np.array([u["nodes"] for u in units], float),
         "leaves": np.array([u["leaves"] for u in units], float),
         "cells": np.array([u["cells"] for u in units], float),
         "depth": np.array([S.merge_depth(L, u) for u in range(nl)], float),
         "land": L["pc"][:nl].astype(float)}
    # path: the sum over a unit's lakes (nodes) of their parent steps to the unit's top
    unit, parent = L["nodes"]["unit"], L["nodes"]["parent"]
    path = np.zeros(nl)
    for k in range(len(unit)):
        u = unit[k]
        if u < 0 or u >= nl:
            continue
        d, j = 0, k
        while parent[j] >= 0 and unit[parent[j]] == u:
            j = parent[j]; d += 1
        path[u] += d
    f["path"] = path
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    pairs = set(zip(lf[keep].tolist(), lt[keep].tolist()))
    ins = [[] for _ in range(nl)]
    for a, b in pairs:
        ins[b].append(a)
    f["indegree"] = np.array([len(v) for v in ins], float)
    f["up_land"] = up_land(L)
    if pet is not None:
        f["up_water"] = up_land(L, pet)
    return f


def read_pet(L, precip_tif, evap_tif):
    """P - ET by cell, m/yr: the precipitation raster less the evaporation raster (the inputs' potential rate, before
    the model's own evaporation formula); land cells only matter."""
    import rasterio
    out = []
    for path in (precip_tif, evap_tif):
        with rasterio.open(path) as src:
            a = src.read(1).astype(np.float64)
        if a.shape != L["land"].shape:
            raise SystemExit(f"{path}: {a.shape} is not the network's grid {L['land'].shape}")
        out.append(a)
    return out[0] - out[1]


def up_land(L, per_cell=None):
    """Each lake unit's land cells (or, with `per_cell`, the sum of it over them) and those of every unit upstream of it
    in partition.py's overflow forest (a unit's downstream unit the lowest-numbered one it spills into, P.unit_graph):
    one pass, children before parents."""
    nl = L["nunits"]
    down, _ = P.unit_graph(L["units"], nl)
    if per_cell is None:
        up = L["pc"][:nl].astype(float).copy()
    else:
        land = L["land"]
        up = np.bincount(L["unit"][land], weights=per_cell[land], minlength=L["nall"])[:nl].astype(float)
    order, _ = P.unit_order(down)
    for u in order:
        if down[u] >= 0:
            up[down[u]] += up[u]
    return up


def design(f, form):
    n = len(f["lakes"])
    one = np.ones(n)
    if form == "lakes":
        return np.column_stack([f["lakes"]])
    if form == "lakes+1":
        return np.column_stack([one, f["lakes"]])
    if form == "shape":
        return np.column_stack([one, f["lakes"], f["cells"], f["leaves"], f["depth"]])
    if form == "upstream":
        return np.column_stack([one, f["lakes"], f["cells"], f["leaves"], f["depth"], f["up_land"], f["indegree"]])
    if form == "power":
        return np.column_stack([one, np.log(f["lakes"]), np.log(f["cells"]), np.log1p(f["depth"]), np.log(f["up_land"])])
    if form == "square":
        return np.column_stack([f["lakes"], f["lakes"] ** 2])
    if form == "ldepth":
        return np.column_stack([f["lakes"], f["lakes"] * f["depth"]])
    if form == "path":
        return np.column_stack([f["lakes"], f["path"]])
    if form == "lakes_up":
        return np.column_stack([f["lakes"], f["up_land"]])
    if form == "square_up":
        return np.column_stack([f["lakes"], f["lakes"] ** 2, f["up_land"]])
    if form == "square_flux":
        return np.column_stack([f["lakes"], f["lakes"] ** 2, f["up_water"]])
    if form == "square_up_flux":
        return np.column_stack([f["lakes"], f["lakes"] ** 2, f["up_land"], f["up_water"]])
    raise ValueError(form)


def fit(f, s, form):
    X = design(f, form)
    if form == "power":
        pos = s > 0
        X, y = X[pos], np.log(s[pos])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        smear = float(np.mean(np.exp(y - X @ b)))
        return b, smear
    b, *_ = np.linalg.lstsq(X, s, rcond=None)
    return b, 1.0


def predict(f, form, coef):
    b, smear = coef
    X = design(f, form)
    if form == "power":
        return smear * np.exp(X @ b)
    return np.maximum(X @ b, 0.0)


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2)


def cell_constants(L, uw):
    """The cell constants of a one-rank run, as suggest_ranks.py defines them, seconds per evaluation."""
    o = L["onerank"]
    E = o["evaluations"]
    land = float(L["land"].sum())
    lake = float(sum(u["cells"] for u in L["units"]))
    sec = L["chain_w"].sum()
    return dict(land=o["cells"] / E / land, lake_in=o["lake_in"] / E / lake, setup=(o["efsm"] - sec) / E / lake,
                out=(o["lake_out"] + o["lake_resid"]) / E / lake, out_share=o["lake_out"] / (o["lake_out"] + o["lake_resid"]))


def write_guess(L, s_unit, c, path):
    """A one-rank UNITWORK file (evaluations 1) with these unit seconds and these cell constants."""
    lake = sum(u["cells"] for u in L["units"])
    land = int(L["land"].sum())
    with open(path, "w") as fh:
        for u, r in enumerate(L["units"]):
            fh.write(f"UNITWORK rank=0 unit={r['onerank']} level=0 lakes={r['nodes']} leaves={r['leaves']} "
                     f"cells={r['cells']} turns=0 events=0 seconds={s_unit[u]:.12f} shed_writes=0\n")
        out = c["out"] * lake
        fh.write(f"RANKTIME rank=0 of=1 evaluations=1 residual=0 cells={c['land'] * land:.12f} "
                 f"lake_in={c['lake_in'] * lake:.12f} efsm={s_unit.sum() + c['setup'] * lake:.12f} exchange=0 "
                 f"lake_out={out * c['out_share']:.12f} lake_resid={out * (1 - c['out_share']):.12f} damping_wait=0 "
                 f"rest=0 lake_units={len(L['units'])} lake_cells={lake} grid_cells={land} land_cells={land}\n")


def run_suggest(net, mask, uw, ranks):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S.main(["--network", net, "--mask", mask, "--unitwork", uw, "--ranks", *map(str, ranks)])
    out = {}
    for line in buf.getvalue().splitlines():
        p = line.split()
        if line.startswith("CURVE") and p[1].isdigit():
            out[int(p[1])] = float(p[2])
        if "chain C" in line:
            out["W"] = float(line.split("work W ")[1].split()[0])
            out["P"] = float(re.split(r"before the (?:units|walk) P ", line)[1].split()[0])   # suggest_ranks.py said `before the walk P` until 2026-12-26
            out["C"] = float(line.split("chain C ")[1].split()[0])
    return out


def slowest_residual(path):
    rt = P.read_ranktime(path)
    return max(v["residual"] / v["evaluations"] for v in rt.values()) * 1e3, len(rt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--landscape", nargs="+", required=True, help="NAME=NETWORK,MASK,ONERANK_OUT")
    ap.add_argument("--measured", nargs="*", default=[], help="NAME=RUN.out,RUN.out (runs on several ranks)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--forms", nargs="+", default=list(FORMS))
    ap.add_argument("--pool", nargs="*", default=[], help="landscapes whose units are also fitted together")
    ap.add_argument("--fitset", nargs="*", default=[], help="LABEL=NAME+NAME+...: also fitted together, as LABEL")
    ap.add_argument("--csv", help="write each unit's features and seconds here (one file per landscape: CSV_NAME.tsv)")
    args = ap.parse_args(argv)
    land = {}
    for spec in args.landscape:
        name, rest = spec.split("=", 1)
        net, mask, uw, *climate = rest.split(",")
        with contextlib.redirect_stdout(io.StringIO()):
            L = P.build(argparse.Namespace(network=net, mask=mask, unitwork=uw, name=name))
        pet = read_pet(L, *climate) if climate else None
        E = L["onerank"]["evaluations"]
        s = L["chain_w"] / E
        work, _, _ = P.read_unitwork(uw)
        f = unit_features(L, pet)
        c = cell_constants(L, uw)
        # the measured events and turns by unit (a diagnostic: not known before a run)
        ev = np.array([0.0] * L["nunits"]); tu = ev.copy()
        with open(uw) as fh:
            byidx = {}
            for line in fh:
                if line.startswith(("EFSMUNIT rank=", "UNITWORK rank=")):   # EFSMUNIT since 2026-12-26
                    kv = dict(q.split("=") for q in line.split()[1:])
                    byidx[int(kv["unit"])] = (float(kv.get("events", 0)), float(kv.get("turns", 0)))
        for u, r in enumerate(L["units"]):
            ev[u], tu[u] = byidx[r["onerank"]]
        land[name] = dict(L=L, s=s, f=f, c=c, net=net, mask=mask, uw=uw, E=E, events=ev / E, turns=tu / E, pet=pet)
        print(f"LANDSCAPE {name}: {uw}, {E:.0f} evaluations, {L['nunits']} units, units' seconds per evaluation "
              f"{1e3 * s.sum():.3f} ms; cell constants (s per evaluation): land {c['land']:.4e}, lake in "
              f"{c['lake_in']:.4e}, efsm setup {c['setup']:.4e}, out {c['out']:.4e} (lake_out share {c['out_share']:.3f})")
        print(f"  units: lakes median {np.median(f['lakes']):.0f} max {f['lakes'].max():.0f}; cells median "
              f"{np.median(f['cells']):.0f} max {f['cells'].max():.0f}; depth max {f['depth'].max():.0f}; up_land max "
              f"{f['up_land'].max():.0f}" + (f"; P - ET on land mean {pet[L['land']].mean():.6f} m/yr, min "
                                             f"{pet[L['land']].min():.6f}, max {pet[L['land']].max():.6f}" if pet is not None else ""))
        print(f"  diagnostic (measured, not hierarchy): R2 of seconds on events alone (through 0) "
              f"{r2(s, ev / E * np.dot(ev / E, s) / np.dot(ev / E, ev / E)):.3f}, on turns alone "
              f"{r2(s, tu / E * np.dot(tu / E, s) / np.dot(tu / E, tu / E)):.3f}; correlation of seconds with lakes "
              f"{np.corrcoef(s, f['lakes'])[0, 1]:.3f}, cells {np.corrcoef(s, f['cells'])[0, 1]:.3f}, depth "
              f"{np.corrcoef(s, f['depth'])[0, 1]:.3f}, up_land {np.corrcoef(s, f['up_land'])[0, 1]:.3f}, events "
              f"{np.corrcoef(s, ev)[0, 1]:.3f}")
        if args.csv:
            with open(f"{args.csv}_{name}.tsv", "w") as fh:
                keys = list(f)
                fh.write("unit\t" + "\t".join(keys) + "\tseconds_per_eval\tevents_per_eval\tturns_per_eval\n")
                for u in range(L["nunits"]):
                    fh.write(f"{u}\t" + "\t".join(f"{f[k][u]:.6g}" for k in keys) +
                             f"\t{s[u]:.6e}\t{ev[u] / E:.4f}\t{tu[u] / E:.4f}\n")
    meas = {}
    for spec in args.measured:
        name, rest = spec.split("=", 1)
        for item in rest.split(","):
            K, path = item.split(":", 1)
            meas.setdefault(name, {})[int(K)] = slowest_residual(path)[0]
    tmp = tempfile.mkdtemp()
    ref = {}
    for name, d in land.items():
        ref[name] = run_suggest(d["net"], d["mask"], d["uw"], args.ranks)
        m = meas.get(name, {})
        print(f"REFERENCE {name}: the tool on the measured UNITWORK: W {ref[name]['W']:.3f} P {ref[name]['P']:.3f} "
              f"C {ref[name]['C']:.3f} ms; curve " + ", ".join(f"K={K} {ref[name][K]:.3f}" for K in args.ranks) +
              ("; measured slowest rank's residual " + ", ".join(f"K={K} {v:.3f}" for K, v in sorted(m.items())) if m else ""))
    print("FIT  form       fitted_on  applied_to  coefficients")
    coefs = {}
    sources = list(land)
    sets = dict(spec.split("=", 1) for spec in args.fitset)
    sets = {k: v.split("+") for k, v in sets.items()}
    if args.pool:
        sets["pool"] = args.pool
    pooled = {}
    for label, names in sets.items():
        sources.append(label)
        keys = set.intersection(*(set(land[n]["f"]) for n in names))
        pooled[label] = {"f": {k: np.concatenate([land[n]["f"][k] for n in names]) for k in keys},
                         "s": np.concatenate([land[n]["s"] for n in names]),
                         "c": {k: float(np.mean([land[n]["c"][k] for n in names])) for k in land[names[0]]["c"]}}
        c = pooled[label]["c"]
        print(f"POOL {label} = {' '.join(names)}: mean cell constants land {c['land']:.4e}, lake in {c['lake_in']:.4e}, "
              f"efsm setup {c['setup']:.4e}, out {c['out']:.4e} (lake_out share {c['out_share']:.3f})")
    src_data = lambda n: pooled[n] if n in pooled else land[n]  # noqa: E731
    for form in args.forms:
        for src in sources:
            coefs[(form, src)] = fit(src_data(src)["f"], src_data(src)["s"], form)
            b, sm = coefs[(form, src)]
            print(f"FIT  {form:10s} {src:10s} {'-':10s}  " + " ".join(f"{v:.6e}" for v in b) + (f" smear {sm:.4f}" if form == "power" else ""))
    print("TEST form       fitted_on  applied_to  R2_raw  R2_log  sum/meas  chain_ms  chain/meas  meas_chain_path/meas  "
          + "  ".join(f"curve{K}_ms  /tool  /run" for K in args.ranks if K > 1))
    for form in args.forms:
        for src in sources:
            for dst, d in land.items():
                pred = predict(d["f"], form, coefs[(form, src)])
                s = d["s"]
                pos = s > 0
                r2l = r2(np.log(s[pos]), np.log(np.maximum(pred[pos], 1e-12)))
                path_m = S.chain_path(d["L"], s)
                path_p = S.chain_path(d["L"], pred)
                Cp = float(pred[path_p].sum())
                Cm = float(s[path_m].sum())
                uw = os.path.join(tmp, f"{form}_{src}_{dst}.txt")
                write_guess(d["L"], pred, src_data(src)["c"], uw)
                cur = run_suggest(d["net"], d["mask"], uw, args.ranks)
                m = meas.get(dst, {})
                cols = []
                for K in args.ranks:
                    if K == 1:
                        continue
                    run = f"{cur[K] / m[K]:.3f}" if K in m else "-"
                    cols.append(f"{cur[K]:9.3f} {cur[K] / ref[dst][K]:6.3f} {run:>5s}")
                print(f"TEST {form:10s} {src:10s} {dst:10s}  {r2(s, pred):6.3f}  {r2l:6.3f}  {pred.sum() / s.sum():8.3f}  "
                      f"{1e3 * Cp:8.3f}  {Cp / Cm:10.3f}  {float(pred[path_m].sum()) / Cm:20.3f}  " + "  ".join(cols))
    # suggest_ranks.py's guess as it stands (its constants and guess_unit_seconds), as one more row, for each landscape
    for dst, d in land.items():
        c_now = dict(land=S.C_LAND, lake_in=S.C_IN, setup=S.C_SETUP, out=S.C_OUT, out_share=S.OUT_SHARE)
        pred = S.guess_unit_seconds(d["L"], d.get("pet"))
        uw = os.path.join(tmp, f"guess_{dst}.txt")
        write_guess(d["L"], pred, c_now, uw)
        cur = run_suggest(d["net"], d["mask"], uw, args.ranks)
        Cm = float(d["s"][S.chain_path(d["L"], d["s"])].sum())
        m = meas.get(dst, {})
        print(f"GUESS suggest_ranks.py's guess on {dst}: W {cur['W']:.3f} P {cur['P']:.3f} C {cur['C']:.3f} ms (chain/meas "
              f"{1e-3 * cur['C'] / Cm:.3f}); " + ", ".join(f"K={K} {cur[K]:.3f} (/tool {cur[K] / ref[dst][K]:.3f}"
                                                         + (f", /run {cur[K] / m[K]:.3f})" if K in m else ")") for K in args.ranks))


if __name__ == "__main__":
    main()

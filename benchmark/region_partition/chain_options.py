#!/usr/bin/env python3
"""THE CHAIN FLOOR'S OPTIONS, EACH AS AN UPPER BOUND FROM THE ONE-RANK SECONDS (2026-12-26, the chain floor).

The extended FSM as a pipe (chain_wait.pipe: partition.evaluation_pipe's rules, the model's priority by lakes) on the owner
maps given, from a one-rank run's UNITWORK and RANKTIME (partition.evaluation_path's parts: a rank's cells, lake
fields in and the extended FSM outside the units before its units; lake_out and lake_resid after), with a hand-off of `lat`
seconds on every record that crosses to another rank. The latest rank's end, ms per evaluation, for:
  base            as measured on one rank
  clocks T        per-lake clocks only in units of T lakes or more: a unit's seconds times its ratio clocks/turns from
                  a one-rank lake-clocks run of each (e.g. Agate job 11228470, the DEM watershed, dbaafa7f, turns and clocks),
                  matched by (lakes, cells); a unit of T lakes or more with no match takes RATIO_UNMATCHED (A PROPOSAL,
                  stated where it is printed). Units below T unchanged.
  split m         the chain's largest unit's seconds / m: an ideal split over m ranks with no cost (a bound, not a design)
  chain on one    the chain's units from its largest unit down all run by the rank of that unit (cells unchanged)
  small free      the chain's units of LAKES_SMALL lakes or fewer at the median seconds of the units of one lake
                  with no unit upstream (what a pass-through of a long inflow would cost if it cost no more than a
                  unit fed by nothing; a bound)
Usage:
  chain_options.py --network DIR --mask TIF --unitwork ONE_RANK_OUT --owner TIF ... [--clocks OLD_OUT NEW_OUT]
"""
import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402
from chain_table import owners, unitwork_rows  # noqa: E402
from chain_wait import pipe  # noqa: E402

RATIO_UNMATCHED = 0.594   # PROPOSAL: the best ratio measured (HUC-10 unit 1222, 257 lakes), for a larger unit with no match
LAKES_SMALL = 5           # PROPOSAL: "small" chain units for the pass-through bound


def model(L, K, co, uo_all, sec, lat, rates=None, pr_key_rule="lakes"):
    """The latest rank's end of the extended FSM (seconds over the run). `rates` (from a run on several ranks, rates_of):
    a rank's start of units = c_cells x its land cells + c_head x the lake cells of the units it runs, its part after
    its units = c_end x those lake cells; else partition.evaluation_path's parts of the one-rank run."""
    nl = L["nunits"]
    uo = uo_all[:nl]
    if rates:
        land_r = np.bincount(co[L["land"]], minlength=K).astype(float)
        lake_r = np.bincount(uo, weights=L["cells_u"], minlength=K)
        t0 = rates["c_cells"] * land_r + rates["c_head"] * lake_r
        after = rates["c_end"] * lake_r
    else:
        base = P.evaluation_path(L, K, uo_all, co)
        lake_r = np.bincount(uo, weights=L["lake_w"] - L["chain_w"], minlength=K)
        t0 = base["cells"] + base["lake_in"] + lake_r
        after = base["lake_out"] + base["lake_resid"]
    lev = P.unit_levels(uo_all, L["link_from"], L["link_to"], nl)
    place = P.local_unit_order(L, uo_all, lev)
    pr = P.unit_priority(L, pr_key_rule)
    key = lambda u: (-pr[u], place[u])
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    outs = [[] for _ in range(nl)]
    need0 = np.zeros(nl, dtype=np.int64)
    for f, t in sorted(set(zip(lf[keep].tolist(), lt[keep].tolist()))):
        outs[f].append(t); need0[t] += 1
    start, finish, end, arrive, last_from = pipe(L, uo, sec, t0, after, key, outs, need0, lat, K)
    return float(end.max()), t0, end


def rates_of(L, run, tif, E1):
    """From a run on several ranks (RANKTIME, EFSMTIME, EFSMUNIT; WALKTIME and UNITWORK before 2026-12-26) on owner map `tif`: the rates of rates_of's model,
    fitted as sums over ranks (seconds per cell, scaled to the one-rank run's evaluations E1), and every unit's
    seconds in that run (matched by rank and the rank's own index), scaled likewise. Returns (rates, sec, measured
    end of the extended FSM by rank, K, co, uo_all)."""
    from chain_wait import lines
    K, co, uo_all = owners(L, tif)
    nl = L["nunits"]
    uo = uo_all[:nl]
    rt, wt = lines(run, "RANKTIME"), lines(run, "EFSMTIME", "WALKTIME")
    E = rt[0]["evaluations"]
    f = E1 / E
    land_r = np.bincount(co[L["land"]], minlength=K).astype(float)
    lake_r = np.bincount(uo, weights=L["cells_u"], minlength=K)
    cells = sum(rt[r]["cells"] for r in range(K))
    head = sum(rt[r]["lake_in"] + wt[r]["setup"] + wt[r]["start"] + wt[r]["standing"] + wt[r]["shedding"] for r in range(K))
    end = sum(wt[r]["end"] for r in range(K))
    rates = dict(c_cells=f * cells / land_r.sum(), c_head=f * head / lake_r.sum(), c_end=f * end / lake_r.sum())
    lev = P.unit_levels(uo_all, L["link_from"], L["link_to"], nl)
    place = P.local_unit_order(L, uo_all, lev)
    rw = unitwork_rows(run)
    sec = np.zeros(nl)
    for u in range(nl):
        sec[u] = f * rw[(int(uo[u]), int(place[u]))]["seconds"]
    meas = np.array([f * (rt[r]["cells"] + rt[r]["lake_in"] + rt[r]["efsm"] + rt[r]["exchange"]) for r in range(K)])
    return rates, sec, meas, K, co, uo_all


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", required=True)
    ap.add_argument("--owner", nargs="+", required=True)
    ap.add_argument("--clocks", nargs=2, metavar=("OLD_OUT", "NEW_OUT"))
    ap.add_argument("--run", nargs=2, metavar=("OUT", "OWNER_TIF"), help="a run on several ranks: its rates and unit seconds")
    ap.add_argument("--lat", type=float, nargs="+", default=[0.0])
    ap.add_argument("--thresholds", type=int, nargs="+", default=[30, 58, 120, 250])
    args = ap.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.unitwork, name="opt"))
    E = L["onerank"]["evaluations"]
    nl = L["nunits"]
    sec0 = L["chain_w"].copy()
    rates = None
    if args.run:
        rates, sec0, meas, Kr, cor, uor = rates_of(L, args.run[0], args.run[1], E)
        e0, _, endr = model(L, Kr, cor, uor, sec0, 0.0, rates)
        print(f"RATES from {args.run[0]}: per evaluation and cell, ms: cells {1e3 * rates['c_cells'] / E:.3e}, head (lake_in and "
              f"the extended FSM before its units) {1e3 * rates['c_head'] / E:.3e}, after the units {1e3 * rates['c_end'] / E:.3e}; units' "
              f"seconds from that run. Check on its own owners, lat 0: latest end {1e3 * e0 / E:.3f} ms against measured "
              f"{1e3 * meas.max() / E:.3f}; corr over ranks {np.corrcoef(endr, meas)[0, 1]:.3f}")
    lakes = np.array([r["nodes"] for r in L["units"]])
    cells = np.array([r["cells"] for r in L["units"]])
    chain = S.chain_path(L, L["chain_w"])   # the one-rank chain
    big = chain[int(np.argmax(sec0[chain]))]
    print(f"BASE one-rank run: {E:.0f} evaluations; chain {len(chain)} units {1e3 * sec0[chain].sum() / E:.3f} ms; its largest "
          f"unit {big} ({lakes[big]} lakes) {1e3 * sec0[big] / E:.3f} ms")
    scen = [("base", sec0, None)]
    if args.clocks:
        o, n = unitwork_rows(args.clocks[0]), unitwork_rows(args.clocks[1])
        ratio = {}
        for k in o:
            a, b = o[k], n[k]
            key = (int(a["lakes"]), int(a["cells"]))
            if a["seconds"] > 0:
                ratio.setdefault(key, []).append(b["seconds"] / a["seconds"])
        for T in args.thresholds:
            s = sec0.copy()
            matched = unmatched = 0
            for u in np.flatnonzero(lakes >= T):
                r = ratio.get((int(lakes[u]), int(cells[u])))
                if r:
                    s[u] *= float(np.mean(r)); matched += 1
                else:
                    s[u] *= RATIO_UNMATCHED; unmatched += 1
            print(f"CLOCKS T {T}: units of {T} lakes or more {matched + unmatched} ({matched} matched to the clocks run by lakes and "
                  f"cells, {unmatched} at {RATIO_UNMATCHED}); all units {1e3 * sec0.sum() / E:.3f} -> {1e3 * s.sum() / E:.3f} ms, "
                  f"chain {1e3 * sec0[chain].sum() / E:.3f} -> {1e3 * s[chain].sum() / E:.3f} ms; on the chain: "
                  + ", ".join(f"{u} ({lakes[u]} lakes) x{s[u] / sec0[u]:.3f}" for u in chain if s[u] != sec0[u]))
            scen.append((f"clocks T{T}", s, None))
    for m in (2, 4):
        s = sec0.copy(); s[big] /= m
        scen.append((f"split {m}", s, None))
    one_lake_free = (lakes == 1)
    lf, lt = L["link_from"], L["link_to"]
    has_up = np.zeros(nl, dtype=bool)
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    has_up[lt[keep]] = True
    base_small = float(np.median(sec0[one_lake_free & ~has_up]))
    s = sec0.copy()
    small = [u for u in chain if lakes[u] <= LAKES_SMALL]
    s[small] = np.minimum(s[small], base_small)
    print(f"SMALL chain units of {LAKES_SMALL} lakes or fewer: {len(small)}, {1e3 * sec0[small].sum() / E:.3f} ms; each brought to "
          f"the median of the one-lake units fed by no unit, {1e3 * base_small / E:.4f} ms: {1e3 * s[small].sum() / E:.3f} ms")
    scen.append(("small free", s, None))
    print("OPTION  scenario           ranks  lat_us  end_ms  (base end_ms at this lat)  head of the big unit's rank ms")
    for tif in args.owner:
        K, co, uo_all = owners(L, tif)
        for lat in args.lat:
            b, t0, _ = model(L, K, co, uo_all, sec0, lat * E, rates)
            for name, s, _ in scen:
                e, _, _ = model(L, K, co, uo_all, s, lat * E, rates)
                print(f"OPTION  {name:<18} {K:5d} {1e6 * lat:7.1f} {1e3 * e / E:7.3f}  ({1e3 * b / E:.3f})  {1e3 * t0[uo_all[big]] / E:.3f}")
            # the chain from its largest unit down on that unit's rank
            uo2 = uo_all.copy()
            i = chain.index(big)
            uo2[chain[i:]] = uo_all[big]
            e, _, _ = model(L, K, co, uo2, sec0, lat * E, rates)
            cr = sum(uo2[a] != uo2[c] for a, c in zip(chain[:-1], chain[1:]))
            print(f"OPTION  {'chain on one':<18} {K:5d} {1e6 * lat:7.1f} {1e3 * e / E:7.3f}  ({1e3 * b / E:.3f})  crossings {cr}")


if __name__ == "__main__":
    main()

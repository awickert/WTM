#!/usr/bin/env python3
"""THE CHAIN, UNIT BY UNIT (2026-12-26, item 3 of Andy's pre-timing list: the chain floor).

The longest chain of overflow among the depression-hierarchy units, by the units' own seconds of a one-rank run
(suggest_ranks.chain_path on UNITWORK), printed upstream first with, for each unit on it: its index in the exported
network and on one rank, its seconds over the run and in ms per evaluation, its share of the chain, its lakes
(nodes), leaves, lake cells, merge depth (suggest_ranks.merge_depth), the events and turns of the one-rank run, and
the rank that walks it under each owner map given (partition.lake_owner_by_cells, the model's rule), with a mark
where the chain crosses to another rank. Then how concentrated the chain's time is.

With --run OUT --owner TIF (a run on several ranks with output.trace.timing, on that owner map), the run's own
UNITWORK seconds of the chain's units, matched by (rank, the rank's own index) through partition.local_unit_order,
checked by (lakes, leaves, cells).

Usage:
  python3 chain_table.py --network DIR --mask TIF --unitwork ONE_RANK_OUT [--owner TIF ...] [--run OUT --runowner TIF]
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


def unitwork_rows(path):
    """{(rank, unit): {field: value}} of the EFSMUNIT lines (UNITWORK in runs before 2026-12-26)."""
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(("EFSMUNIT rank=", "UNITWORK rank=")):
                kv = dict(q.split("=") for q in line.split()[1:])
                out[(int(kv["rank"]), int(kv["unit"]))] = {k: float(v) for k, v in kv.items()}
    return out


def owners(L, tif):
    import rasterio
    with rasterio.open(tif) as src:
        own = src.read(1).astype(np.int64)
    co = np.where(L["land"], own, -1)
    K = int(co.max()) + 1
    return K, co, P.lake_owner_by_cells(L, K, co)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", required=True, help="a ONE-rank run with output.trace.timing")
    ap.add_argument("--owner", nargs="*", default=[], help="owner maps: the rank that walks each chain unit")
    ap.add_argument("--run", help="a run on several ranks with output.trace.timing")
    ap.add_argument("--runowner", help="the owner map of --run")
    args = ap.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.unitwork, name="chain"))
    E = L["onerank"]["evaluations"]
    sec = L["chain_w"]
    path = S.chain_path(L, sec)
    C = float(sec[path].sum())
    one = unitwork_rows(args.unitwork)
    owns = [(os.path.basename(t),) + owners(L, t) for t in args.owner]
    run = None
    if args.run:
        K, co, uo = owners(L, args.runowner)
        lev = P.unit_levels(uo, L["link_from"], L["link_to"], L["nunits"])
        place = P.local_unit_order(L, uo, lev)
        rw = unitwork_rows(args.run)
        Er = max(float(v) for v in [l.split("evaluations=")[1].split()[0] for l in open(args.run, errors="replace")
                                    if l.startswith("RANKTIME rank=")])
        run = (uo, place, rw, Er)
    print(f"CHAIN of {len(path)} units, {C:.3f} s over {E:.0f} evaluations = {1e3 * C / E:.3f} ms per evaluation; "
          f"all units' own seconds {sec.sum():.3f} s ({1e3 * sec.sum() / E:.3f} ms)")
    head = "CHAINROW  pos  unit onerank    sec   ms/eval  share  cum   lakes leaves  cells depth    events     turns"
    for name, K, *_ in owns:
        head += f"  r{K:<3}"
    if run:
        head += "  run_ms  run/one"
    print(head)
    cum = 0.0
    prev = [None] * len(owns)
    for i, u in enumerate(path):
        r = L["units"][u]
        w = one[(0, r["onerank"])]
        cum += sec[u]
        line = (f"CHAINROW {i:4d} {u:5d} {r['onerank']:7d} {sec[u]:7.3f} {1e3 * sec[u] / E:8.4f} {sec[u] / C:6.3f} {cum / C:5.3f} "
                f"{r['nodes']:6d} {r['leaves']:6d} {r['cells']:6d} {S.merge_depth(L, u):5d} {w['events']:9.0f} {w['turns']:9.0f}")
        for j, (name, K, co, uo) in enumerate(owns):
            o = int(uo[u])
            line += f"  {o:3d}{'*' if prev[j] is not None and prev[j] != o else ' '}"
            prev[j] = o
        if run:
            uo_r, place, rw, Er = run
            q = rw.get((int(uo_r[u]), int(place[u])))
            ok = q is not None and (q["lakes"], q["leaves"], q["cells"]) == (r["nodes"], r["leaves"], r["cells"])
            line += (f"  {1e3 * q['seconds'] / Er:6.4f}  {q['seconds'] / sec[u]:6.3f}" if ok else "  (no match)")
        print(line)
    s = np.sort(sec[path])[::-1]
    cs = np.cumsum(s) / C
    print("CONCENTRATION the chain's units by their seconds, largest first: "
          + ", ".join(f"top {n}: {cs[n - 1]:.3f}" for n in (1, 2, 3, 5, 10, 20) if n <= len(s)))
    print(f"CONCENTRATION units needed for half the chain {int(np.searchsorted(cs, 0.5)) + 1}, for 80 % "
          f"{int(np.searchsorted(cs, 0.8)) + 1}, for 90 % {int(np.searchsorted(cs, 0.9)) + 1}; units under 0.01 ms per "
          f"evaluation {int((s / E < 1e-5).sum())} holding {s[s / E < 1e-5].sum() / C:.3f} of the chain")
    for name, K, co, uo in owns:
        cr = sum(uo[a] != uo[b] for a, b in zip(path[:-1], path[1:]))
        ranks = []
        for u in path:
            if not ranks or ranks[-1][0] != uo[u]:
                ranks.append([int(uo[u]), 0.0, 0])
            ranks[-1][1] += sec[u]; ranks[-1][2] += 1
        print(f"OWNERS {name}: {K} ranks, crossings on the chain {cr}; the chain's stretches (rank: units, ms per evaluation): "
              + "; ".join(f"{a}: {n}, {1e3 * b / E:.3f}" for a, b, n in ranks))


if __name__ == "__main__":
    main()

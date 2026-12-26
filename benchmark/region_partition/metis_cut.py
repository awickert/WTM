#!/usr/bin/env python3
"""THE CUT BY METIS, BESIDE partition.py's REGIONS (2026-12-25; Andy: "See if you can learn how to use a better method
to improve the rank balancing"). Outside the model: it reads partition.py's inputs and writes owner maps.

The graph is partition.py's pieces (items_for: a unit, or a leaf of a unit larger than half a rank's land, with its land
attached), a vertex each; an edge between two pieces is their shared boundary in cell edges, plus LINK_WEIGHT for every
overflow link between them, so that METIS (k-way, Karypis and Kumar) keeps linked pieces together where it can. Vertex
weights: --ncon 1, the land cells; --ncon 2, the land cells and the lake work (METIS's multi-constraint partitioning,
each constraint balanced to ufactor). Each piece then goes to its part; the extended FSM runs on a unit where most
of its lake cells lie, as the model does. The owner maps are written as <name>_metis_<K>.tif, and each is given the PATH line of
partition.py's evaluation_pipe. LINK_WEIGHT, the ufactor and the seed are PROPOSALS. Needs pymetis (pip install pymetis).

Usage:
  python3 metis_cut.py --network DIR --mask TIF --unitwork OUT --ranks 4 8 16 64 [--ncon 1] [--out DIR] [--name N]
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402

LINK_WEIGHT = 20   # PROPOSAL: an overflow link counts as this many cell edges of boundary


def metis_owner(L, K, ncon=1, ufactor=50, seed=1):
    import pymetis
    p, l, adj, deg, cell_item, unit_item, nsplit = P.items_for(L, K, 0.5)
    n = len(p)
    W = [dict(a) for a in adj]
    for f, t in zip(L["link_from"], L["link_to"]):
        a, b = int(unit_item[f]), int(unit_item[t])
        if a != b and a >= 0 and b >= 0:
            W[a][b] = W[a].get(b, 0) + LINK_WEIGHT
            W[b][a] = W[b].get(a, 0) + LINK_WEIGHT
    xadj, adjncy, ew = [0], [], []
    for i in range(n):
        for j, w in sorted(W[i].items()):
            adjncy.append(j); ew.append(int(w))
        xadj.append(len(adjncy))
    if ncon == 1:
        vw = np.maximum(p, 1).astype(int).tolist()
    else:
        vw = np.stack([np.maximum(p, 1).astype(int), (l * 1e3 / max(l.mean(), 1e-12)).astype(int)], axis=1).ravel().tolist()
    cut, parts = pymetis.part_graph(K, adjacency=pymetis.CSRAdjacency(xadj, adjncy), eweights=ew, vweights=vw,
                                    options=pymetis.Options(ufactor=ufactor, seed=seed), recursive=False)
    parts = np.asarray(parts, dtype=np.int64)
    cell_owner = np.where(cell_item >= 0, parts[np.maximum(cell_item, 0)], -1)
    unit_owner = parts[unit_item]
    return unit_owner, cell_owner, cut


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", required=True)
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 64])
    ap.add_argument("--ncon", type=int, choices=(1, 2), default=1)
    ap.add_argument("--priority", choices=P.PRIORITIES, default="lakes")
    ap.add_argument("--out")
    ap.add_argument("--name", default="landscape")
    args = ap.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.unitwork, name=args.name))
    args.model = "pipe"
    for K in args.ranks:
        uo, co, cut = metis_owner(L, K, args.ncon)
        d = P.describe(f"metis ncon{args.ncon}", K, L["land"], co, L["unit"], uo, L["lake_w"], L["link_from"], L["link_to"],
                       L["lake_cell"], chain_w=L["chain_w"])
        print(P.summary_line(d, L["lake_name"]) + f" | METIS edge cut {cut}")
        print(P.path_line(f"metis K={K}", P.evaluate(L, K, P.lake_owner_by_cells(L, K, co), co, args)))
        if args.out:
            P.write_owner(args, L, K, co, uo, "metis")


if __name__ == "__main__":
    main()

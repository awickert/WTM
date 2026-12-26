#!/usr/bin/env python3
"""THE CHAIN'S SECONDS IN SEVERAL RUNS, ON ONE CHAIN (2026-12-26, branch efsm-clocks).

The chain of overflow among the depression-hierarchy units is fixed once, from a ONE-rank run (`--base`: suggest_ranks.
chain_path on its own EFSMUNIT seconds, as chain_table.py finds it). Then, for each run given (`--run OUT[:OWNER_TIF]`,
an owner map for a run on several ranks, none for one rank), the EFSMUNIT seconds of that same chain's units are summed,
matched as chain_table.py matches them: on one rank by the unit's index there, on several by (rank, the rank's own index)
through partition.local_unit_order, and in both checked by (lakes, leaves, cells). Printed for each run: its evaluations
(the most of any rank), the chain's seconds and ms per evaluation, the seconds of the chain's largest unit (by nodes) and
of every unit, and how many chain units were matched. A unit that does not match is said, not dropped in silence.

Usage:
  python3 chain_sum.py --network DIR --mask TIF --base ONE_RANK_OUT --run OUT[:OWNER_TIF] [--run ...]
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chain_table as T  # noqa: E402
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--base", required=True, help="a ONE-rank run with output.trace.timing: it fixes the chain")
    ap.add_argument("--run", action="append", default=[], help="OUT, or OUT:OWNER_TIF for a run on several ranks")
    args = ap.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.base, name="chain"))
    path = S.chain_path(L, L["chain_w"])
    units = L["units"]
    big = max(path, key=lambda u: units[u]["nodes"])
    print(f"CHAINSUM the chain from {os.path.basename(args.base)}: {len(path)} units, its largest unit {big} "
          f"({units[big]['nodes']} nodes, {units[big]['cells']} cells, one-rank index {units[big]['onerank']})")
    for spec in args.run:
        out, _, tif = spec.partition(":")
        rows = T.unitwork_rows(out)
        rt = P.read_ranktime(out)
        E = max(r["evaluations"] for r in rt.values())
        if tif:
            K, co, uo = T.owners(L, tif)
            lev = P.unit_levels(uo, L["link_from"], L["link_to"], L["nunits"])
            place = P.local_unit_order(L, uo, lev)
            key = lambda u: (int(uo[u]), int(place[u]))  # noqa: E731
        else:
            key = lambda u: (0, int(units[u]["onerank"]))  # noqa: E731
        chain, matched, big_s = 0.0, 0, float("nan")
        for u in path:
            q = rows.get(key(u))
            if q is None or (q["lakes"], q["leaves"], q["cells"]) != (units[u]["nodes"], units[u]["leaves"], units[u]["cells"]):
                continue
            matched += 1
            chain += q["seconds"]
            if u == big:
                big_s = q["seconds"]
        every = sum(q["seconds"] for q in rows.values())
        clocked = sum(1 for q in rows.values() if q.get("clocks", 0.0) > 0.0)
        print(f"CHAINSUM {os.path.basename(out)[:-4]:<16} evaluations {E:.0f}; chain {chain:.3f} s = {1e3 * chain / E:.4f} ms/eval "
              f"({matched} of {len(path)} chain units matched); largest unit {big_s:.3f} s = {1e3 * big_s / E:.4f} ms/eval; "
              f"every unit {every:.3f} s = {1e3 * every / E:.4f} ms/eval; units with clocks {clocked} of {len(rows)}")


if __name__ == "__main__":
    main()

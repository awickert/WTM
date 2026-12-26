#!/usr/bin/env python3
"""HOW MANY RANKS FOR A DOMAIN, BEFORE RUNNING IT, from its land cells and its depression hierarchy alone (2026-12-25;
Andy: "how many cells and/or DH levels are needed before an extra rank no longer helps?" and "Create a ratio or
somesuch to be able to use the domain's cells and DH to tell us how many ranks would be best").

THE RATIO. Per evaluation of the residual, from what hierarchy_export.x writes (land cells, lake cells, units, their
lakes, the overflow links):
  W  the whole residual work of one rank: land cells x c_land + lake cells x (c_in + c_setup + c_out) + lakes x c_lake
  P  the part a rank does before its extended FSM can start, all ranks together: land cells x c_land + lake cells x (c_in +
     c_setup); with K ranks the head of the chain has P / K of it
  C  the longest overflow chain's work: lakes on the chain x c_lake (the chain is the path of most lakes through the
     units' overflow links, its units run one after another whatever the rank count)
  T(K) ~ max(W / K, P / K + C), so:
  K_bind   = (W - P) / C   the rank count at which the chain starts to set the time (below it, ranks pay off fully)
  K_useful = 4 P / C       the rank count past which doubling gains under 10 % (P / (2K) < 0.1 (P / K + C))
The constants (c_*) are fitted once, from one run, and are A PROPOSAL; they are printed with their source.

For each rank count K the landscape is cut as partition.py cuts it (regions(), slack 0.05, split 0.5) and an
evaluation is modeled with evaluation_pipe (the extended FSM as a pipe, --priority). Printed per K: the predicted time
(seconds per evaluation, the latest rank done), the speedup over one rank, the parallel efficiency, the land cells per
rank, and the floor t0 + chain (the head rank's own part before its extended FSM plus the longest chain of unit work). Then:
  THE KNEE (A PROPOSAL): the smallest K at which doubling the ranks gains less than 10 % of the predicted time.
  THE CHAIN: the longest path of unit work through the overflow (bottom_level), its units, its lakes (nodes), the
             deepest merge tree among its units (depth in the depression hierarchy, leaf to unit top), and the rank
             crossings along it at the knee.
  THE RULE: T(K) ~ max(W / K, P / K + C), W the whole residual work of one rank, P the part of it a rank does
             before its extended FSM (cells, lake fields in, and the extended FSM's own setup), C the chain.
             Doubling past K gains P / (2 K), so it gains less than 10 % once K > 4 P / C: K_useful ~ 4 P / C.

THE CURVE. The same terms, rank count by rank count, from partition.py's own cut (regions()) and its model of an
evaluation with the extended FSM as a pipe (evaluation_pipe), so the rule can be read against the model. A unit's
work is its lakes x c_lake (over Minneopa's 2393 units the lakes follow the one-rank extended FSM seconds with
correlation 0.969); with --unitwork of a one-rank run of THIS landscape (EFSMUNIT, RANKTIME lines; UNITWORK in runs before 2026-12-26) its measured seconds are used instead.

Usage:
  python3 suggest_ranks.py --network DIR --mask TIF [--unitwork OUT] [--ranks 1 2 4 ...] [--priority lakes]
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402

KNEE_GAIN = 0.10   # PROPOSAL: doubling the ranks must gain at least this share of the time

# THE CONSTANTS, seconds per evaluation of the residual, fitted from ONE run: Minneopa Creek HUC-10 at 30 m, one rank,
# Agate job 11190978 (whole_n1_r1.out, build 1ae335bd, section 79's config, 5044 evaluations; RANKTIME cells 141.444,
# lake_in 16.985, walk 138.496, lake_out 5.472, lake_resid 15.886 s; UNITWORK 58.101 s over 6019 lakes in 2393 units;
# 321763 land cells, 319476 lake cells). A PROPOSAL: one landscape, one node type, one config.
SOURCE = "Agate job 11190978, whole_n1_r1 (Minneopa HUC-10 30 m, one rank, 5044 evaluations)"
C_LAND = 141.444 / 5044 / 321763                   # the pass over a land cell (RANKTIME cells)
C_IN = 16.985 / 5044 / 319476                      # bringing a lake cell's fields to the extended FSM (lake_in)
C_SETUP = (138.496 - 58.101) / 5044 / 319476       # the extended FSM outside the units' own seconds, by lake cell
C_OUT = (5.472 + 15.886) / 5044 / 319476           # the answers back and the lake cells' residuals (lake_out, lake_resid)
C_LAKE = 58.101 / 5044 / 6019                      # a lake (node) of a unit, in the units' own seconds


def constants_unitwork(network, mask, path):
    """A one-rank EFSMUNIT file for `network` from the constants alone (evaluations = 1, so times are per evaluation):
    a unit's seconds its lakes x C_LAKE; the RANKTIME parts from the land and lake cells."""
    nx, ny, leaf, nodes, units = P.read_network(network)
    land, _ = P.read_mask(mask, nx, ny)
    lake_cells = sum(u["cells"] for u in units)
    with open(path, "w") as f:
        total = 0.0
        for u in units:
            s = C_LAKE * u["nodes"]
            total += s
            f.write(f"EFSMUNIT rank=0 unit={u['onerank']} level=0 lakes={u['nodes']} leaves={u['leaves']} cells={u['cells']} "
                    f"turns=0 events=0 seconds={s:.12f} shed_writes=0\n")
        f.write(f"RANKTIME rank=0 of=1 evaluations=1 residual=0 cells={C_LAND * land.sum():.12f} "
                f"lake_in={C_IN * lake_cells:.12f} walk={total + C_SETUP * lake_cells:.12f} exchange=0 "
                f"lake_out={C_OUT * lake_cells * 5.472 / (5.472 + 15.886):.12f} lake_resid={C_OUT * lake_cells * 15.886 / (5.472 + 15.886):.12f} "
                f"damping_wait=0 rest=0 lake_units={len(units)} lake_cells={lake_cells} grid_cells={nx * ny} land_cells={int(land.sum())}\n")


def rule(W, Pre, C):
    """THE RULE in one place: T(K) ~ max(W / K, P / K + C). Returns (K_bind, K_useful, T): the rank count at which the
    chain starts to set the time, the one past which doubling gains under KNEE_GAIN, and the time as a function of K."""
    k_bind = (W - Pre) / C
    k_useful = (1 - 2 * KNEE_GAIN) * Pre / (2 * KNEE_GAIN * C)   # P / (2K) = KNEE_GAIN (P / K + C); 4 P / C at 10 %
    return k_bind, k_useful, (lambda K: max(W / K, Pre / K + C))


def chain_path(L, weight):
    """The units of the longest chain by `weight`, upstream first."""
    nl = L["nunits"]
    bl = P.bottom_level(L, weight)
    lf, lt = L["link_from"], L["link_to"]
    outs = [[] for _ in range(nl)]
    for f, t in set(zip(lf.tolist(), lt.tolist())):
        if f < nl and t < nl and f != t:
            outs[f].append(t)
    u = int(np.argmax(bl))
    path = [u]
    while outs[u]:
        u = max(outs[u], key=lambda v: bl[v])
        path.append(u)
    return path


def merge_depth(L, u):
    """The deepest leaf under unit u's top node, in parent steps (depth in the depression hierarchy)."""
    nodes = L["nodes"]
    unit, parent = nodes["unit"], nodes["parent"]
    best = 0
    for k in np.flatnonzero(unit == u):
        d, j = 0, k
        while parent[j] >= 0 and unit[parent[j]] == u:
            j = parent[j]; d += 1
        best = max(best, d)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", help="a one-rank run of THIS landscape with output.trace.timing (else the constants)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    ap.add_argument("--priority", choices=P.PRIORITIES, default="lakes")
    ap.add_argument("--name", default="landscape")
    args = ap.parse_args(argv)
    uw = args.unitwork
    if not uw:
        import tempfile
        uw = os.path.join(tempfile.mkdtemp(), "unitwork.txt")
        constants_unitwork(args.network, args.mask, uw)
        print(f"work: from the hierarchy and the constants of {SOURCE} (PROPOSAL), seconds per evaluation: land cell "
              f"{C_LAND:.4e}, lake cell {C_IN:.4e} in + {C_SETUP:.4e} walk setup + {C_OUT:.4e} out, lake of a unit {C_LAKE:.4e}")
    else:
        print(f"work: the one-rank run {uw} (EFSMUNIT seconds by unit)")
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=uw, name=args.name))
    o = L["onerank"]
    E = o["evaluations"]
    sec = L["chain_w"]
    land = int(L["land"].sum())
    Pre = o["cells"] + o["lake_in"] + (o["walk"] - sec.sum())
    path = chain_path(L, sec)
    C = float(sec[path].sum())
    W = o["cells"] + o["lake_in"] + o["walk"] + o["lake_out"] + o["lake_resid"]
    print(f"{args.name}: land cells {land}, lake cells {int(L['lake_cell'].sum())}, units {L['nunits']}; per evaluation "
          f"({E:.0f} evaluations): whole residual work W {1e3 * W / E:.3f} ms, before the walk P {1e3 * Pre / E:.3f} ms, "
          f"chain C {1e3 * C / E:.3f} ms")
    lakes = np.array([r["nodes"] for r in L["units"]])
    print(f"CHAIN units {len(path)}, lakes {int(lakes[path].sum())}, deepest merge tree among them "
          f"{max(merge_depth(L, u) for u in path)} parent steps, its largest unit {float(sec[path].max()) / E * 1e3:.3f} ms")
    k_bind, k_useful, rule_t = rule(W, Pre, C)
    print(f"RATIO W / C = {W / C:.1f}; P / C = {Pre / C:.1f}")
    print(f"RULE the chain starts to set the time at K_bind = (W - P) / C = {k_bind:.1f} ranks "
          f"({land / k_bind:.0f} land cells per rank); doubling gains under 10 % past K_useful = 4 P / C = "
          f"{k_useful:.1f} ranks ({land / k_useful:.0f} land cells per rank)")
    print("CURVE     K  predicted_ms  speedup  efficiency  land/rank  floor_ms  rule_ms  crossings_on_chain")
    T = {}
    for K in args.ranks:
        if K == 1:
            co = np.where(L["land"], 0, -1)
            uo = np.zeros(L["nall"], dtype=np.int64)
        else:
            uo, co, *_ = P.regions(L, K, 0.05, 0.5)
        lo = P.lake_owner_by_cells(L, K, co)
        ev = P.evaluation_pipe(L, K, lo, co, args.priority)
        T[K] = float(ev["done"].max())
        floor = max(ev["t0"][lo[u]] + b for u, b in enumerate(P.bottom_level(L, sec)))
        cross = sum(lo[a] != lo[b] for a, b in zip(path[:-1], path[1:]))
        rule_k = rule_t(K)
        print(f"CURVE {K:5d} {1e3 * T[K] / E:12.3f} {T[min(T)] / T[K]:8.2f} {T[min(T)] / T[K] / K:11.3f} {land / K:10.0f} "
              f"{1e3 * floor / E:9.3f} {1e3 * rule_k / E:8.3f} {cross:6d}")
    ks = sorted(T)
    knee = next((k for k in ks if 2 * k in T and (T[k] - T[2 * k]) / T[k] < KNEE_GAIN), None)
    print(f"KNEE (doubling gains < {100 * KNEE_GAIN:.0f} %, a proposal): "
          + (f"{knee} ranks, {land / knee:.0f} land cells per rank" if knee else "not reached in the counts given"))


if __name__ == "__main__":
    main()

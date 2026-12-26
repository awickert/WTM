#!/usr/bin/env python3
"""STRIPS OF WHOLE COLUMNS ON THE CELL LIST, cut for equal LAND or for equal predicted WORK (2026-12-25; Andy: "We
balance strips for compute time, which might just be land cells or might be more complicated").

  land   each strip the same land cells (as benchmark/minneopa/agate_list_scaling.sbatch cut them: a column goes to the
         strip its middle falls in)
  work   each strip the same predicted work of one evaluation, a column's work the sum over its land cells of
             C_LAND                                  every land cell (the pass over the cells)
           + C_IN + C_SETUP + C_OUT                  a lake cell (its fields to the extended FSM, its setup, back)
           + C_LAKE x (lakes of its unit) / (lake cells of its unit)   the unit's own extended FSM, spread over its lake cells
         with suggest_ranks.py's constants (fitted once from Agate job 11190978's one-rank run: A PROPOSAL). The extended
         FSM runs on a unit on the rank that holds most of its lake cells, so spreading its work over its cells is itself an
         approximation (the largest unit, 0.4 ms an evaluation, is one rank's whatever the strips).
Writes <name>_strips_<rule>_<K>.tif and prints each with partition.py's PATH line (evaluation_pipe, --priority).

Usage:
  python3 strips.py --network DIR --mask TIF [--unitwork OUT] --ranks 4 8 16 64 [--out DIR] [--name N]
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402


def column_owner(weight_col, K):
    """A column to the strip its middle falls in, by the running weight."""
    tot = weight_col.sum()
    return np.minimum(K - 1, ((np.cumsum(weight_col) - weight_col / 2) * K / tot).astype(np.int64))


def cell_work(L):
    """Predicted work of one evaluation by cell (seconds), as the docstring says."""
    land, lc, unit = L["land"], L["lake_cell"], L["unit"]
    nl = L["nunits"]
    lakes = np.array([r["nodes"] for r in L["units"]], dtype=float)
    per_cell_unit = S.C_LAKE * lakes / np.maximum(L["cells_u"], 1)
    w = np.where(land, S.C_LAND, 0.0)
    w = w + np.where(lc, S.C_IN + S.C_SETUP + S.C_OUT, 0.0)
    u = np.where(lc & (unit >= 0) & (unit < nl), unit, -1)
    w[u >= 0] += per_cell_unit[u[u >= 0]]
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", help="a one-rank run for the PATH lines' model (else suggest_ranks.py's constants)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 64])
    ap.add_argument("--priority", choices=P.PRIORITIES, default="lakes")
    ap.add_argument("--out")
    ap.add_argument("--name", default="landscape")
    args = ap.parse_args(argv)
    uw = args.unitwork
    if not uw:
        uw = os.path.join(tempfile.mkdtemp(), "unitwork.txt")
        S.constants_unitwork(args.network, args.mask, uw)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=uw, name=args.name))
    args.model = "pipe"
    land = L["land"]
    w = cell_work(L)
    print(f"predicted work of one evaluation, summed over the cells: {1e3 * w.sum():.3f} ms (constants of {S.SOURCE})")
    for K in args.ranks:
        for rule, col in (("land", land.sum(0).astype(float)), ("work", w.sum(0))):
            owner = column_owner(col, K)
            co = np.where(land, np.broadcast_to(owner, land.shape), -1)
            uo = P.lake_owner_by_cells(L, K, co)
            lw = np.bincount(co[land], weights=w[land], minlength=K)
            lcnt = np.bincount(co[land], minlength=K)
            print(f"STRIPS {rule:<4} K={K:3d}: land most/mean {lcnt.max() / lcnt.mean():.3f}, predicted work most/mean "
                  f"{lw.max() / lw.mean():.3f}")
            print(P.path_line(f"strips {rule} K={K}", P.evaluate(L, K, uo, co, args)))
            if args.out:
                P.write_owner(args, L, K, co, uo, f"strips_{rule}")


if __name__ == "__main__":
    main()

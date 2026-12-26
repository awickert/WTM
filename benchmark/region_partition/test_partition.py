#!/usr/bin/env python3
"""Tests of the partition tool (benchmark/region_partition/partition.py).

  python3 test_partition.py                 the tests on a hand-made landscape, and on the exported networks if
                                            REGION_NETWORKS names a directory holding minneopa/ (hierarchy_export.x's
                                            output plus unitwork_n1.txt) and REGION_MINNEOPA_MASK the mask
  python3 test_partition.py --bites         the same tests against broken copies of the tool, each of which must fail

What each test holds, and where it reads:
  owned once     every land cell has exactly one rank in [0, K) and every other cell none (the owner map itself)
  downstream     every overflow link that crosses ranks goes from a lower rank to a higher one, so the ranks' graph
                 of overflow is acyclic and water crosses a cut only downstream (the links of nodes.tsv against the
                 owner of each unit)
  at home        every lake cell of a unit that is not split lies on the rank that runs the extended FSM on the unit
  determinism    two runs in separate processes write the same owner raster, byte for byte
  hand-made      a 12 by 3 landscape of two metadepressions, one of two units (B spills into A) and one of one unit
                 (C), each 18 cells: on two ranks the answer is A and B on one rank and C on the other; one link, not
                 crossing; three cell edges of boundary
  no lake        the same 12 by 3 cells with no depression: one piece of land, and it all belongs to one rank
  ratio          suggest_ranks.py's rule T(K) ~ max(W / K, P / K + C), as identities of its own terms: at K_bind the two
                 times are equal, and at K_useful doubling the ranks gains exactly KNEE_GAIN of the time; and the tool
                 runs whole on the hand-made landscape, its curve at one rank equal to W
  rectangles     the port of src/rank_cut.hpp gives the widths the model printed for parallel.rank_cut: work on
                 Minneopa at 16 and 64 ranks (Agate runs_defaultcut, cells_n16_work_w30_r1 and cells_n64_work_w30_r1)
"""

import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


def write_handmade(d):
    """12 by 3 cells, all land. Leaves: 1 (A) columns 0-3, 2 (B) columns 4-5, 3 (C) columns 6-11. B spills into A,
    A and C to the ocean. Units in the model's order (upstream first): 0 = B, 1 = A, 2 = C."""
    import rasterio
    from rasterio.transform import from_origin
    nx, ny = 12, 3
    leaf = np.zeros((ny, nx), dtype="<i4")
    leaf[:, 0:4] = 1; leaf[:, 4:6] = 2; leaf[:, 6:12] = 3
    leaf.tofile(os.path.join(d, "leaf.i32"))
    with open(os.path.join(d, "grid.txt"), "w") as f:
        f.write(f"{nx} {ny}\n")
    with open(os.path.join(d, "nodes.tsv"), "w") as f:
        f.write("k\tparent\tlchild\trchild\tneighbor\tspill_leaf\tcontained\tsill\tleaf_cells\tunit\n")
        f.write("0\t-1\t-1\t-1\t-1\t-1\t1\tinf\t0\t-1\n")
        f.write("1\t-1\t-1\t-1\t-1\t-1\t0\t5\t12\t1\n")
        f.write("2\t-1\t-1\t-1\t-1\t1\t0\t6\t6\t0\n")
        f.write("3\t-1\t-1\t-1\t-1\t-1\t0\t5\t18\t2\n")
    with open(os.path.join(d, "units.tsv"), "w") as f:
        f.write("unit\tlevel\tnodes\tleaves\tcells\ttop\tout_units\tonerank\n")
        f.write("0\t0\t1\t1\t6\t2\t1\t0\n")
        f.write("1\t1\t1\t1\t12\t1\t-\t1\n")
        f.write("2\t0\t1\t1\t18\t3\t-\t2\n")
    prof = dict(driver="GTiff", width=nx, height=ny, count=1, dtype="float32", crs="EPSG:4326",
                transform=from_origin(0, 3, 1, 1))
    with rasterio.open(os.path.join(d, "mask.tif"), "w", **prof) as dst:
        dst.write(np.ones((ny, nx), dtype="float32"), 1)


def write_no_lake(d):
    """The hand-made landscape's cells with no depression: the ocean is the only node, and there is no unit."""
    write_handmade(d)
    np.full((3, 12), -1, dtype="<i4").tofile(os.path.join(d, "leaf.i32"))
    for name, rows in (("nodes.tsv", 2), ("units.tsv", 1)):
        lines = open(os.path.join(d, name)).read().splitlines()[:rows]
        with open(os.path.join(d, name), "w") as f:
            f.write("\n".join(lines) + "\n")


def run_tool(net, mask, K, extra=()):
    args = ["--network", net, "--mask", mask, "--ranks", str(K), "--rectangles"] + list(extra)
    ns = P.argparse.Namespace(network=net, mask=mask, unitwork=None, ranks=[K], slack=0.05, split=0.5, whole=False,
                              slacks=[], rectangles=[], per_rank=False, out=None, name="t")
    for i, a in enumerate(extra):
        if a == "--unitwork":
            ns.unitwork = extra[i + 1]
    L = P.build(ns)
    uo, co, *_ = P.regions(L, K, 0.05, 0.5)
    return L, uo, co


def tests_on(L, uo, co, K, label):
    land = L["land"]
    check(f"{label} owned once", bool(np.all((co[land] >= 0) & (co[land] < K)) and np.all(co[~land] == -1)),
          f"{int(land.sum())} land cells")
    lf, lt = L["link_from"], L["link_to"]
    cross = uo[lf] != uo[lt]
    check(f"{label} downstream", bool(np.all(uo[lt][cross] > uo[lf][cross])),
          f"{int(cross.sum())} of {len(lf)} links cross ranks, every one to a higher rank")
    # at home, for units not split: a unit is split when its land is more than half the mean rank's
    mean = L["pc"].sum() / K
    whole = np.zeros(L["nall"], dtype=bool)
    whole[: L["nunits"]] = L["pc"][: L["nunits"]] <= 0.5 * mean
    lc = L["lake_cell"] & whole[np.maximum(L["unit"], 0)]
    check(f"{label} at home", bool(np.all(co[lc] == uo[L["unit"][lc]])), f"{int(lc.sum())} lake cells of whole units")


def main(bites=False):
    with tempfile.TemporaryDirectory() as d:
        write_handmade(d)
        L, uo, co = run_tool(d, os.path.join(d, "mask.tif"), 2)
        tests_on(L, uo, co, 2, "hand-made")
        expect = np.zeros((3, 12), dtype=np.int64); expect[:, 6:] = 1
        same = np.array_equal(co, expect) or np.array_equal(co, 1 - expect)
        dsc = P.describe("h", 2, L["land"], co, L["unit"], uo, L["lake_w"], L["link_from"], L["link_to"], L["lake_cell"])
        check("hand-made answer", same and dsc["links_cross"] == 0 and dsc["cut_edges"] == 3 and dsc["links"] == 1,
              f"owners by column {co[0].tolist()}, links {dsc['links']} crossing {dsc['links_cross']}, boundary {dsc['cut_edges']}")
        # determinism, in two processes
        outs = []
        for k in range(2):
            o = os.path.join(d, f"out{k}")
            subprocess.run([sys.executable, os.path.join(HERE, "partition.py"), "--network", d, "--mask", os.path.join(d, "mask.tif"),
                            "--ranks", "2", "--rectangles", "--out", o, "--name", "h"], check=True, capture_output=True)
            arr = __import__("rasterio").open(os.path.join(o, "h_owner_2.tif")).read(1)
            outs.append(hashlib.sha256(arr.tobytes()).hexdigest())
        check("hand-made determinism", outs[0] == outs[1], outs[0][:16])

    with tempfile.TemporaryDirectory() as d:
        write_no_lake(d)
        L, uo, co = run_tool(d, os.path.join(d, "mask.tif"), 2)
        tests_on(L, uo, co, 2, "no lake")
        check("no lake answer", L["nunits"] == 0 and len(np.unique(co)) == 1, f"units {L['nunits']}, owners {np.unique(co).tolist()}")

    # the ratio: identities of the rule's own terms (Minneopa's DEM watershed terms, ms per evaluation, and two others)
    for W, Pre, C in ((78.435, 58.886, 2.788), (63.101, 47.348, 1.412), (10.0, 9.0, 0.01)):
        kb, ku, T = S.rule(W, Pre, C)
        gain = (T(ku) - T(2 * ku)) / T(ku)
        check(f"ratio W={W} P={Pre} C={C}", abs(W / kb - (Pre / kb + C)) < 1e-12 * W and abs(gain - S.KNEE_GAIN) < 1e-12
              and ku > kb, f"K_bind {kb:.3f}, K_useful {ku:.3f}, doubling there gains {gain:.6f}")
    with tempfile.TemporaryDirectory() as d:
        write_handmade(d)
        out = subprocess.run([sys.executable, os.path.join(HERE, "suggest_ranks.py"), "--network", d, "--mask",
                              os.path.join(d, "mask.tif"), "--ranks", "1", "2"], capture_output=True, text=True)
        rows = {int(l.split()[1]): float(l.split()[2]) for l in out.stdout.splitlines() if l.startswith("CURVE") and l.split()[1].isdigit()}
        Wms = next((float(l.split("W ")[1].split()[0]) for l in out.stdout.splitlines() if "whole residual work W" in l), None)
        check("ratio tool on the hand-made landscape", out.returncode == 0 and 1 in rows and Wms is not None
              and abs(rows[1] - Wms) < 1e-3, f"exit {out.returncode}, one rank {rows.get(1)} ms against W {Wms} ms")

    nets = os.environ.get("REGION_NETWORKS")
    mask = os.environ.get("REGION_MINNEOPA_MASK")
    if nets and mask and os.path.isdir(os.path.join(nets, "minneopa")):
        net = os.path.join(nets, "minneopa")
        uw = os.path.join(net, "unitwork_n1.txt")
        for K in (16, 64, 256):
            L, uo, co = run_tool(net, mask, K, ("--unitwork", uw))
            tests_on(L, uo, co, K, f"minneopa K={K}")
        L2, uo2, co2 = run_tool(net, mask, 64, ("--unitwork", uw))
        L3, uo3, co3 = run_tool(net, mask, 64, ("--unitwork", uw))
        check("minneopa determinism (in process)", np.array_equal(co2, co3) and np.array_equal(uo2, uo3))
        land = L2["land"]
        for K, widths in ((16, [185, 96, 73, 61, 57, 51, 43, 44, 48, 60, 56, 58, 63, 59, 70, 272]),
                          (64, [108, 32, 24, 22, 22, 25, 25, 25, 21, 18, 17, 16, 16, 16, 15, 14, 14, 14, 14, 14, 14, 14, 12, 11,
                                11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 13, 15, 15, 15, 15, 14, 14, 14, 14, 14, 15, 14, 14,
                                15, 15, 16, 16, 16, 15, 14, 14, 14, 15, 19, 21, 33, 49, 73, 120])):
            _, lx, ly = P.rectangle_owner(land, K, "work")
            check(f"rectangles work K={K} as the model printed", list(lx) == widths and list(ly) == [576],
                  f"{len(lx)} columns by {len(ly)} rows")
    else:
        print("  (the exported networks: REGION_NETWORKS and REGION_MINNEOPA_MASK not given; those tests not run)")
    print(f"{'ALL PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return not FAILED


BITES = {
    # each a broken copy of one step; the tests must fail on every one
    "sequence parents first": ("keyed_postorder", lambda orig: (lambda down, up, key: orig(down, up, key)[::-1])),
    "cells to the wrong unit": ("cell_units", lambda orig: (lambda *a: (lambda r: (r[0], np.where(r[1] >= 0, (r[1] + 1) % max(r[2], 1), -1), *r[2:]))(orig(*a)))),
    "a cell left unowned": ("regions", lambda orig: (lambda *a: (lambda r: (r[0], np.where(np.arange(r[1].size).reshape(r[1].shape) == np.flatnonzero(r[1] >= 0)[0], -1, r[1]), *r[2:]))(orig(*a)))),
    "ratio's useful count at 2 P / C": ("S.rule", lambda orig: (lambda W, Pre, C: (lambda r: (r[0], r[1] / 2, r[2]))(orig(W, Pre, C)))),
    "rank cut not placed": ("balanced_cut", lambda orig: (lambda weight, ranks, min_width=1: (P.equal_widths(weight.shape[1], ranks), [weight.shape[0]]))),
}

if __name__ == "__main__":
    if "--bites" in sys.argv:
        results = {}
        for name, (fn, make) in BITES.items():
            mod, fn = (S, fn[2:]) if fn.startswith("S.") else (P, fn)   # "S.": a step of suggest_ranks.py
            orig = getattr(mod, fn)
            setattr(mod, fn, make(orig))
            FAILED.clear()
            print(f"BITE {name}:")
            try:
                ok = main()
            except Exception as e:   # a broken copy may also stop the tool outright; that is a failure too
                print(f"  stopped: {type(e).__name__}: {e}")
                ok = False
            setattr(mod, fn, orig)
            results[name] = ok
        print("BITES: " + "; ".join(f"{k}: {'NOT CAUGHT' if v else 'caught'}" for k, v in results.items()))
        sys.exit(0 if not any(results.values()) else 1)
    sys.exit(0 if main() else 1)

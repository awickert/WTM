#!/usr/bin/env python3
"""THE PARTITION TOOL: EVERY LAND CELL GIVEN TO A RANK BY THE LANDSCAPE'S DRAINAGE (stage 2 of
benchmark/REGION_LAYOUT_PLAN.md; 2026-12-25). Outside the model: it reads files and writes files.

WHAT IT MAKES. A rank's REGION is a whole metadepression (a tree of lake units joined by overflow whose last unit
spills to the ocean or off the grid), a group of small ones, or a piece of a large one cut along the overflow tree.
Every lake cell lies in the region of the rank that runs the extended FSM on its unit, so the lake cells a rank
runs it on are all its own.

THE INPUTS
  --network DIR   what benchmark/region_partition/hierarchy_export.x wrote: grid.txt, leaf.i32 (each land cell's
                  leaf depression, -1 for none), nodes.tsv, units.tsv. The exporter makes the hierarchy and the lake
                  network as the model does and prints the model's own count line, which is to be compared with a
                  run's ("lakes in the solve: ... leaf depressions with ... cells").
  --mask TIF      the land mask the run used (land where it is not 0 and has data).
  --unitwork OUT  optional: the output of a ONE-RANK run with output.trace.timing (EFSMUNIT and RANKTIME lines; UNITWORK in runs before 2026-12-26).
                  Each unit's lake work is then its own seconds over that run (EFSMUNIT seconds), plus the rest of
                  the extended FSM (RANKTIME efsm less the units' seconds) spread over the lake cells. Without it a unit's
                  lake work is its number of cells, the weight ExtendedFsmParts::build gives a unit under `catchment`
                  (src/extended_fsm_parts.hpp:125). BOTH ARE PROPOSALS.

THE METHOD (every choice here is a PROPOSAL)
  1. A land cell in no leaf depression (the hierarchy's OCEAN label on land: it drains off the grid or to the
     ocean without a pit) is given the unit of the nearest lake cell over land, by rings of four-neighbor steps;
     where two units reach it in the same ring, the lower unit number. Land with no lake cell anywhere in its
     four-connected piece becomes a unit of its own with no lake work.
  2. The units make a forest: each unit's DOWNSTREAM unit is the lowest-numbered unit its lakes spill into (as
     ExtendedFsmParts::build does under `catchment`, src/extended_fsm_parts.hpp:126-132); a unit that spills only to the ocean
     is a root. A root and everything upstream of it is one metadepression.
  3. The units are put in one sequence, children before their parent, so that every subtree (a subcatchment) is
     one run and every metadepression one run. Siblings, and the metadepressions, are taken in the order of a
     Hilbert curve through their centroids, so that runs next to each other lie next to each other on the map.
  4. The sequence is cut into as many runs as there are ranks. A run's load is two numbers, its land cells and
     its lake work, each as a share of the mean rank's; the two are balanced SEPARATELY: the cut makes the larger
     of the two shares, each against its own floor, as small as contiguous runs allow (cut_sequence; found by
     halving, each bound tested by the greedy run that is optimal for contiguous runs). With every run in this order,
     water crosses from one rank to another only toward a later rank: the ranks' graph of overflow is acyclic.
  5. COMPACTNESS, ONE PARAMETER, --slack (default 0.05): each run may carry up to (1 + slack) times the bounds
     of step 4 and must carry at least (1 - slack) of its fair share of the land still to be given out; within
     that, each cut is placed, from the first run on, where the run's boundary with every other cell is shortest
     (in cell edges), so long as the runs that remain can still be cut under the bounds. slack 0 is balance
     first; a larger slack shortens boundaries and loses balance.
  It uses no random number and no clock; the result is the same however it is run (tests: test_partition.py).

WHAT IT PRINTS for every owner map, by rank and in total: land cells; lake units and lake work; the overflow links
that cross ranks and the ranks each rank receives from; the boundary with other ranks in cell edges, the ghost
cells it implies (land cells of other ranks beside a rank's own, which a land-only layout would receive) and the
neighbor ranks; the bounding rectangle of each region and the share of it that is the region's own (what a rank's
local arrays would carry as padding), and the share of the row stretches (first to last own cell of each row,
what the pass visited until it went over the land cells alone); the longest chain of lake units, overall and inside one rank, by lake work, and
the levels (rank crossings on the worst chain plus one, as the model counts them, src/extended_fsm_parts.hpp:176-192);
and the lake cells at home. The same numbers are printed for today's rectangles under parallel.rank_cut equal and
work (the cut of src/rank_cut.hpp, ported here and checked against the model's printed widths), with the lake units
given by `cells` (the rank whose rectangle holds most of the unit's cells, src/extended_fsm_parts.hpp:110-118); for
rectangles the DMDA's own ghost ring (land or not) is printed beside the land-only count.

THE TIME OF AN EVALUATION (with --unitwork of a ONE-rank run). The per-rank residual time of a run on many ranks is
mostly WAITING, in the lake exchange and in the scatters that take the extended FSM's answers back (job 11190978, 64 ranks:
work of a rank 3 to 9 s, residual 9.4 to 19.0 s). So each owner map is also given a PATH line: when the latest rank is
done with the residual, by evaluation_path, a model of the extended FSM level by level, fitted to that job's RANKTIME lines;
the levels; the rank pairs on crossing links and on lake cells away from the rank that runs the extended FSM on them; and the slowest
rank's work at each level. --compare RUN_OUT OWNER_TIF prints, rank by rank, the model beside a run's RANKTIME parts.
SINCE THE EXTENDED FSM IS A PIPE (fe03577f), the PATH line is evaluation_pipe's: each rank runs it on a unit as soon
as it has run on what feeds the unit and the rank is free, taking of the units it can run on the one of highest
--priority (`index`: the first in its rank's order, the extended FSM of fe03577f; `seconds`, `lakes`, `cells`: the longest chain of that weight
downstream of the unit, HEFT's upward rank). It fits job 11197149's pipe runs at 64 ranks with correlation 0.985 and
0.987 over ranks (latest rank done), and its time each rank waits for records with 0.994 (RANKTIME exchange).

Usage:
  python3 partition.py --network DIR --mask TIF [--unitwork OUT] --ranks 4 16 64 256 [--slack 0.05] [--out DIR]
                       [--compare RUN_OUT OWNER_TIF ...]
"""

import argparse
import os
import sys
import time

import numpy as np

KLANDCELLWORK = 30   # src/WTM.cpp, kLandCellWork: a land cell's weight under rank_cut `work`, any other cell 1


# ----------------------------------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------------------------------
def read_network(netdir):
    with open(os.path.join(netdir, "grid.txt")) as f:
        nx, ny = (int(v) for v in f.read().split())
    leaf = np.fromfile(os.path.join(netdir, "leaf.i32"), dtype="<i4").reshape(ny, nx)
    # a map with no depression has one node, the ocean, and genfromtxt gives a single row as a scalar
    nodes = np.atleast_1d(np.genfromtxt(os.path.join(netdir, "nodes.tsv"), delimiter="\t", names=True, dtype=None, encoding=None))
    units = []
    with open(os.path.join(netdir, "units.tsv")) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            units.append({"level": int(row["level"]), "nodes": int(row["nodes"]), "leaves": int(row["leaves"]),
                          "cells": int(row["cells"]), "top": int(row["top"]), "onerank": int(row["onerank"]),
                          "out": [] if row["out_units"] == "-" else [int(v) for v in row["out_units"].split(";")]})
    return nx, ny, leaf, nodes, units


def read_mask(path, nx, ny):
    import rasterio
    with rasterio.open(path) as src:
        m = src.read(1)
        profile = src.profile
    if m.shape != (ny, nx):
        raise SystemExit(f"mask {m.shape} is not the network's grid {(ny, nx)}")
    # land as the model has it (src/study_area.hpp): not 0, not 2 (an outlet), and not the file's no-data value, unless
    # that is 1
    nodata = profile.get("nodata")
    outside = np.zeros(m.shape, bool) if nodata is None else np.isnan(m) if np.isnan(nodata) else m == np.array(nodata, m.dtype)
    return (m == 1) | ((m != 0) & (m != 2) & ~outside), profile


def efsm_field(kv):
    """A RANKTIME line's fields with the extended FSM's under `efsm`: runs before 2026-12-26 call it `walk`."""
    if "walk" in kv and "efsm" not in kv:
        kv["efsm"] = kv.pop("walk")
    return kv


def read_ranktime(path):
    """The RANKTIME lines of a run with output.trace.timing, by rank: {rank: {field: value}}. The extended FSM's
    field is `efsm` (`walk` in runs before 2026-12-26, read as `efsm`)."""
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("RANKTIME rank="):
                kv = efsm_field(dict(q.split("=") for q in line.split()[1:]))
                out[int(kv["rank"])] = {k: float(v) for k, v in kv.items()}
    return out


def read_unitwork(path):
    """EFSMUNIT (or, before 2026-12-26, UNITWORK) and RANKTIME lines of a run with output.trace.timing. Returns ({(rank, unit): (seconds, lakes, leaves,
    cells)}, the ranks, the sum of RANKTIME efsm over the ranks)."""
    work, efsm, ranks = {}, 0.0, None
    with open(path) as f:
        for line in f:
            if line.startswith(("EFSMUNIT rank=", "UNITWORK rank=")):   # EFSMUNIT since 2026-12-26; older runs say UNITWORK
                kv = dict(q.split("=") for q in line.split()[1:])
                work[(int(kv["rank"]), int(kv["unit"]))] = (float(kv["seconds"]), int(kv["lakes"]), int(kv["leaves"]), int(kv["cells"]))
            elif line.startswith("RANKTIME rank="):
                kv = efsm_field(dict(q.split("=") for q in line.split()[1:]))
                ranks = int(kv["of"])
                efsm += float(kv["efsm"])
    return work, ranks, efsm


def unit_seconds(units, work, ranks):
    """Each unit's seconds. From a ONE-rank run every unit is matched by its index there (hierarchy_export.x writes it:
    `onerank`), and its (lakes, leaves, cells) must agree. From a run on several ranks a unit's index is its rank's
    own, which this tool does not rebuild; units are then matched by (lakes, leaves, cells): the multiset of these
    must be the network's, and a unit gets the mean seconds of the units of the run that share its three numbers
    (A PROPOSAL; the tiny units are the ones that share them). Returns (seconds by unit, how they were matched)."""
    n = len(units)
    sec = np.zeros(n)
    if ranks == 1:
        bad = 0
        for u, r in enumerate(units):
            w = work.get((0, r["onerank"]))
            if w is None or (w[1], w[2], w[3]) != (r["nodes"], r["leaves"], r["cells"]):
                bad += 1
                continue
            sec[u] = w[0]
        if bad or len(work) != n:
            raise SystemExit(f"EFSMUNIT does not match the network: {bad} of {n} units differ, {len(work)} lines")
        return sec, f"{n} of {n} units matched one to one by their index on one rank, (lakes, leaves, cells) agreeing"
    from collections import defaultdict
    cls = defaultdict(list)
    for w in work.values():
        cls[(w[1], w[2], w[3])].append(w[0])
    mine = defaultdict(int)
    for r in units:
        mine[(r["nodes"], r["leaves"], r["cells"])] += 1
    diff = sum(abs(len(cls.get(k, [])) - v) for k, v in mine.items()) + sum(len(v) for k, v in cls.items() if k not in mine)
    if diff or len(work) != n:
        raise SystemExit(f"EFSMUNIT's units are not the network's: {diff} differ by (lakes, leaves, cells), {len(work)} lines")
    unique = 0
    for u, r in enumerate(units):
        v = cls[(r["nodes"], r["leaves"], r["cells"])]
        sec[u] = float(np.mean(v)); unique += len(v) == 1
    return sec, (f"{n} units matched by (lakes, leaves, cells) from a run on {ranks} ranks: {unique} one to one, "
                 f"{n - unique} given the mean of the units that share their three numbers")


# ----------------------------------------------------------------------------------------------------------------
# the landscape as units
# ----------------------------------------------------------------------------------------------------------------
def shifted_min(a, big):
    """For every cell the least of its four neighbors' values (big off the grid)."""
    out = np.full(a.shape, big, dtype=a.dtype)
    out[1:, :] = np.minimum(out[1:, :], a[:-1, :])
    out[:-1, :] = np.minimum(out[:-1, :], a[1:, :])
    out[:, 1:] = np.minimum(out[:, 1:], a[:, :-1])
    out[:, :-1] = np.minimum(out[:, :-1], a[:, 1:])
    return out


def cell_units(land, leaf, unit_of_node, nunits):
    """Each land cell's leaf: its own, else that of the nearest lake cell over land (step 1: rings of four-neighbor
    steps; the lowest leaf number among those that reach it in the same ring); then the pieces of land with no lake
    cell, as units of their own numbered from nunits. Returns (leaf per cell: -1 off land and in such pieces; unit
    per cell: -1 off land; number of units; cells attached by distance; cells in units of their own; rings)."""
    cleaf = np.where(land & (leaf >= 0), leaf, -1).astype(np.int64)
    if np.any(unit_of_node[cleaf[cleaf >= 0]] < 0):
        raise SystemExit("a lake cell's leaf has no unit")
    big = np.iinfo(np.int64).max
    open_ = land & (cleaf < 0)
    attached, rings = int(open_.sum()), 0
    while True:
        near = shifted_min(np.where(cleaf >= 0, cleaf, big), big)
        take = open_ & (near < big)
        if not take.any():
            break
        cleaf[take] = near[take]
        open_ &= ~take
        rings += 1
    attached -= int(open_.sum())
    alone = int(open_.sum())
    unit = np.full(land.shape, -1, dtype=np.int64)
    has = cleaf >= 0
    unit[has] = unit_of_node[cleaf[has]]
    if alone:   # four-connected pieces, numbered in the order of their first cell (row by row)
        from collections import deque
        ny, nx = land.shape
        lab = np.full(land.shape, -1, dtype=np.int64)
        n = 0
        for c in np.flatnonzero(open_):
            j0, i0 = divmod(int(c), nx)
            if lab[j0, i0] >= 0:
                continue
            lab[j0, i0] = n
            q = deque([(j0, i0)])
            while q:
                j, i = q.popleft()
                for jj, ii in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
                    if 0 <= jj < ny and 0 <= ii < nx and open_[jj, ii] and lab[jj, ii] < 0:
                        lab[jj, ii] = n; q.append((jj, ii))
            n += 1
        unit[open_] = nunits + lab[open_]
        nunits += n
    return cleaf, unit, nunits, attached, alone, rings


def hilbert_key(x, y, order):
    """Index along a Hilbert curve of side 2**order (the classic xy2d), vectorized."""
    x = x.astype(np.int64).copy(); y = y.astype(np.int64).copy()
    d = np.zeros_like(x)
    s = 1 << (order - 1)
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        # rotate
        flip = (ry == 0) & (rx == 1)
        x = np.where(flip, s - 1 - x, x); y = np.where(flip, s - 1 - y, y)
        swap = ry == 0
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        s >>= 1
    return d


def unit_graph(units, nunits_all):
    """down[u]: the lowest-numbered unit u spills into (-1: a root); also how many units spill into more than one."""
    down = np.full(nunits_all, -1, dtype=np.int64)
    several = 0
    for u, r in enumerate(units):
        if r["out"]:
            down[u] = min(r["out"])
            several += len(r["out"]) > 1
    return down, several


def links_of(nodes):
    """Every overflow link between units as the model counts them (src/extended_fsm_parts.hpp:182-190): a node whose spill
    leaf lies in another unit. Returns arrays (from unit, to unit)."""
    unit = nodes["unit"]
    spill = nodes["spill_leaf"]
    ok = (unit >= 0) & (spill >= 0)
    frm = unit[ok]
    to = unit[spill[ok]]
    keep = (to >= 0) & (to != frm)
    return frm[keep].astype(np.int64), to[keep].astype(np.int64)


def unit_order(down):
    """A first post-order of the overflow forest (children before their parent), and each unit's upstream units.
    Refuses a ring of links (the model puts such units together at the end, src/extended_fsm.hpp:274-277)."""
    n = len(down)
    up = [[] for _ in range(n)]
    for u in range(n):
        if down[u] >= 0:
            up[down[u]].append(u)
    # subtree sums of x, y and cells, by a post-order without keys first
    order0, stack = [], []
    for r in range(n):
        if down[r] >= 0:
            continue
        stack.append((r, 0))
        while stack:
            u, at = stack.pop()
            if at < len(up[u]):
                stack.append((u, at + 1)); stack.append((up[u][at], 0))
            else:
                order0.append(u)
    if len(order0) != n:
        raise SystemExit(f"the units' overflow forest holds {len(order0)} of {n} units: a ring of overflow links")
    return order0, up


def subtree_keys(order0, down, sumx, sumy, cnt, nx, ny):
    """Step 3's keys: the Hilbert index of each unit's SUBTREE centroid (its land cells and all upstream of it)."""
    sx, sy, sc = sumx.astype(float).copy(), sumy.astype(float).copy(), cnt.astype(float).copy()
    for u in order0:   # children before parents
        d = down[u]
        if d >= 0:
            sx[d] += sx[u]; sy[d] += sy[u]; sc[d] += sc[u]
    order = int(np.ceil(np.log2(max(nx, ny, 2))))
    cxs = np.where(sc > 0, sx / np.maximum(sc, 1), 0.0)
    cys = np.where(sc > 0, sy / np.maximum(sc, 1), 0.0)
    return hilbert_key(np.floor(cxs), np.floor(cys), order)


def keyed_postorder(down, up, key):
    n = len(down)
    roots = sorted([u for u in range(n) if down[u] < 0], key=lambda u: (key[u], u))
    kids = [sorted(c, key=lambda v: (key[v], v)) for c in up]
    seq, stack = [], []
    for r in roots:
        stack.append((r, 0))
        while stack:
            u, at = stack.pop()
            if at < len(kids[u]):
                stack.append((u, at + 1)); stack.append((kids[u][at], 0))
            else:
                seq.append(u)
    return np.array(seq, dtype=np.int64)


# ----------------------------------------------------------------------------------------------------------------
# the cut of the sequence (steps 4 and 5)
# ----------------------------------------------------------------------------------------------------------------
def cut_sequence(p, l, K, slack, adj, deg):
    """p, l: each item's land cells and lake work, in sequence order. adj[i]: {j: edges} between items i and j
    (sequence positions); deg[i]: edges of i to all others. Returns (end of each run, t, the factor used).

    THE TWO LOADS ARE BALANCED SEPARATELY. Each has its own floor: the least bound on a run's land cells that
    contiguous runs allow when the lake work is left free (P*), and the least bound on its lake work with the land
    left free (L*); each is at least its largest single item. The cut then asks for the least t >= 1 for which every
    run holds at most t P* land cells and t L* lake work, so that neither load is made uneven to suit the other
    beyond what the order of the units forces. --slack widens both bounds by (1 + slack) for compactness."""
    n = len(p)
    pm = p.sum() / K
    lm = l.sum() / K if l.sum() > 0 else 1.0
    a = p / pm
    b = l / lm if l.sum() > 0 else np.zeros(n)
    A = np.concatenate([[0.0], np.cumsum(a)])
    Bc = np.concatenate([[0.0], np.cumsum(b)])
    INF = float("inf")

    def far_all(bp, bl):   # for each start s, the farthest end e with the run [s, e) under both bounds; at least s+1
        ea = np.searchsorted(A, A[:-1] + bp * (1 + 1e-12), side="right") - 1 if bp < INF else np.full(n, n)
        eb = np.searchsorted(Bc, Bc[:-1] + bl * (1 + 1e-12), side="right") - 1 if bl < INF else np.full(n, n)
        e = np.minimum(ea, eb)
        return np.maximum(e, np.arange(n) + 1)

    def parts_needed(bp, bl):
        far = far_all(bp, bl)
        s, k = 0, 0
        while s < n:
            s = int(far[s]); k += 1
        return k

    def least(fits, lo, hi):
        if fits(lo):
            return lo
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if fits(mid):
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-12 * hi:
                break
        return hi

    if n == 0:
        return np.zeros(K, dtype=np.int64), 1.0, 1.0, (0.0, 0.0)
    p_star = least(lambda x: parts_needed(x, INF) <= K, max(float(a.max()), 1.0 if n >= K else float(a.max())), float(A[-1]) + 1.0)
    l_star = least(lambda x: parts_needed(INF, x) <= K, max(float(b.max()), 1.0 if (n >= K and b.sum() > 0) else float(b.max())),
                   float(Bc[-1]) + 1.0) if b.sum() > 0 else INF
    t = least(lambda x: parts_needed(x * p_star, x * l_star) <= K, 1.0, float(K) + 1.0)
    f = t * (1.0 + slack)
    far = far_all(f * p_star, f * l_star)
    need = np.zeros(n + 1, dtype=np.int64)
    for s in range(n - 1, -1, -1):
        need[s] = 1 + need[far[s]]
    # Placing the cuts, from the first run on. A run must carry at least (1 - slack) of the land still to be
    # given out divided by the runs still to make (else the shortest boundary would be the smallest run); among the
    # ends that allow it, and from which the rest can still be cut under the bounds, the run's boundary decides.
    ends, s = [], 0
    for k in range(K):
        if s >= n:
            ends.append(n); continue
        if k == K - 1:
            ends.append(n); s = n; continue
        hi_e = int(far[s])
        rest = K - k - 1
        cand = [e for e in range(s + 1, hi_e + 1) if need[e] <= rest]
        if not cand:
            raise RuntimeError("no feasible cut: the bound was not tested as it is used")
        floor_land = (1.0 - slack) * (A[-1] - A[s]) / (K - k)
        big = [e for e in cand if A[e] - A[s] >= floor_land]
        if not big:
            ends.append(cand[-1]); s = cand[-1]; continue
        cut, best_e, best_cut = 0, None, None
        e_set = set(big)
        for e in range(s + 1, hi_e + 1):
            i = e - 1
            inside = sum(w for j, w in adj[i].items() if s <= j < i)
            cut += deg[i] - 2 * inside
            if e in e_set and (best_cut is None or cut <= best_cut):
                best_cut, best_e = cut, e
        ends.append(best_e); s = best_e
    return np.array(ends, dtype=np.int64), t, f, (p_star, l_star)


# ----------------------------------------------------------------------------------------------------------------
# today's rectangles (src/rank_cut.hpp, ported)
# ----------------------------------------------------------------------------------------------------------------
def equal_widths(length, parts):
    return [length // parts + (1 if k < length % parts else 0) for k in range(parts)]


def petsc_decide_shape(M, N, size):
    """PETSc's own choice of m columns by n rows for a 2D DMDA left to PETSC_DECIDE (DMSetUp_DA_2D, as remembered:
    m = round(sqrt(M size / N)), lowered until it divides size; swapped so that the longer side has more columns).
    UNVERIFIED against the PETSc source here; it gives 4x4 at 16 ranks and 8x8 at 64 on Minneopa, as the runs print
    (benchmark/minneopa/results.txt:2560, 2576)."""
    m = int(0.5 + np.sqrt(M * size / N))
    m = max(m, 1)
    while m > 0:
        n = size // m
        if m * n == size:
            break
        m -= 1
    if M > N and m < n:
        m, n = n, m
    return m, n


def balanced_one_way(load, length, across, parts, min_width, fullest):
    """balanced_cut_one_way (src/rank_cut.hpp:88-133), vectorized over positions."""
    L, P = length, parts
    before = np.zeros((L + 1, across), dtype=np.int64)
    before[1:] = np.cumsum(load.reshape(L, across), axis=0)

    def fits(ceiling, want_widths=False):
        can = np.zeros((P + 1, L + 1), dtype=bool)
        can[P, L] = True
        for p in range(P - 1, -1, -1):
            # next(e): the nearest t >= e + min_width with can[p+1][t]
            idx = np.where(can[p + 1], np.arange(L + 1), L + 1)
            nearest = np.minimum.accumulate(idx[::-1])[::-1]       # nearest t >= position
            e = np.arange(L + 1)
            to = e + min_width
            nxt = np.full(L + 1, L + 1)
            okto = to <= L
            nxt[okto] = nearest[to[okto]]
            valid = nxt <= L
            run = np.zeros(L + 1, dtype=bool)
            ev = e[valid]
            run[valid] = (before[nxt[valid]] - before[ev]).max(axis=1) <= ceiling
            can[p] = valid & run
        if not can[0, 0]:
            return None
        widths, at = [], 0
        for p in range(P):
            end = 0
            e = at + min_width
            while e <= L and (before[e] - before[at]).max() <= ceiling:
                if can[p + 1, e]:
                    end = e
                e += 1
            widths.append(end - at); at = end
        return widths

    lo, hi = 0, int(fullest)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if fits(mid) is not None:
            hi = mid
        else:
            lo = mid + 1
    w = fits(hi)
    if w is None:
        raise RuntimeError("balanced_one_way: the cut in hand does not fit under its own fullest rectangle")
    return w, hi


def rank_loads(weight, lx, ly):
    col = np.repeat(np.arange(len(lx)), lx)
    row = np.repeat(np.arange(len(ly)), ly)
    owner = row[:, None] * len(lx) + col[None, :]
    return np.bincount(owner.ravel(), weights=weight.ravel(), minlength=len(lx) * len(ly)).astype(np.int64), owner


def balanced_cut_shape(weight, m, n, min_width=1):
    ny, nx = weight.shape
    lx, ly = equal_widths(nx, m), equal_widths(ny, n)
    fullest = int(rank_loads(weight, lx, ly)[0].max())
    while True:
        before = fullest
        strip = np.repeat(np.arange(n), ly)
        load = np.zeros((nx, n), dtype=np.int64)
        for k in range(n):
            load[:, k] = weight[strip == k].sum(axis=0)
        lx, fullest = balanced_one_way(load.ravel(), nx, n, m, min_width, fullest)
        strip = np.repeat(np.arange(m), lx)
        load = np.zeros((ny, m), dtype=np.int64)
        for k in range(m):
            load[:, k] = weight[:, strip == k].sum(axis=1)
        ly, fullest = balanced_one_way(load.ravel(), ny, m, n, min_width, fullest)
        if fullest >= before:
            break
    return lx, ly


def balanced_cut(weight, ranks, min_width=1):
    ny, nx = weight.shape
    best = None
    for m in range(1, ranks + 1):
        if ranks % m or m * min_width > nx or (ranks // m) * min_width > ny:
            continue
        n = ranks // m
        lx, ly = balanced_cut_shape(weight, m, n, min_width)
        fullest = int(rank_loads(weight, lx, ly)[0].max())
        length = (m - 1) * ny + (n - 1) * nx
        if best is None or fullest < best[0] or (fullest == best[0] and length < best[1]):
            best = (fullest, length, lx, ly)
    return best[2], best[3]


def rectangle_owner(land, ranks, rule):
    ny, nx = land.shape
    if rule == "equal":
        m, n = petsc_decide_shape(nx, ny, ranks)
        lx, ly = equal_widths(nx, m), equal_widths(ny, n)
    else:
        weight = np.where(land, KLANDCELLWORK, 1).astype(np.int64)
        lx, ly = balanced_cut(weight, ranks)
    owner = rank_loads(np.ones(land.shape), lx, ly)[1]
    return owner, lx, ly


# ----------------------------------------------------------------------------------------------------------------
# what an owner map is
# ----------------------------------------------------------------------------------------------------------------
def describe(name, K, land, cell_owner, unit, unit_owner, lake_w, link_from, link_to, lake_cell, rect=None, chain_w=None):
    """Every number of the docstring for one owner map. cell_owner: the rank of every land cell (-1 elsewhere);
    unit_owner: the rank that runs the extended FSM on each unit."""
    ny, nx = land.shape
    out = {"name": name, "K": K}
    own = cell_owner
    landcells = np.bincount(own[land], minlength=K)
    out["land"] = landcells
    nunits = len(unit_owner)
    lake_units = np.zeros(K, dtype=np.int64)
    lw = np.zeros(K)
    is_lake_unit = np.zeros(nunits, dtype=bool)
    is_lake_unit[: len(lake_w)] = lake_w > 0
    np.add.at(lake_units, unit_owner[is_lake_unit], 1)
    np.add.at(lw, unit_owner[: len(lake_w)], lake_w)
    out["units"], out["lakework"] = lake_units, lw
    # overflow links
    cross = unit_owner[link_from] != unit_owner[link_to]
    out["links"], out["links_cross"] = len(link_from), int(cross.sum())
    recv = [set() for _ in range(K)]
    for f, t in zip(unit_owner[link_from][cross], unit_owner[link_to][cross]):
        recv[t].add(f)
    out["recv_from"] = np.array([len(s) for s in recv])
    # boundary between ranks over land, in cell edges, and land ghosts
    b = np.zeros(K, dtype=np.int64)
    ghost = np.zeros(K, dtype=np.int64)
    nbr = [set() for _ in range(K)]
    pairs = []
    for (sl_a, sl_b) in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                         ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        oa, ob = own[sl_a], own[sl_b]
        both = (oa >= 0) & (ob >= 0) & (oa != ob)
        np.add.at(b, oa[both], 1); np.add.at(b, ob[both], 1)
        pairs.append(np.stack([oa[both], ob[both]]))
    pr = np.concatenate(pairs, axis=1) if pairs else np.zeros((2, 0), dtype=np.int64)
    for a_, b_ in set(map(tuple, np.unique(np.concatenate([pr, pr[::-1]], axis=1), axis=1).T.tolist())):
        nbr[a_].add(b_)
    # ghost cells: land cells of another rank that are a 4-neighbor of a rank's own cell (counted once a rank)
    codes = []
    idx = np.arange(nx * ny).reshape(ny, nx)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ys = slice(max(0, -dy), ny - max(0, dy)); yd = slice(max(0, dy), ny - max(0, -dy) if dy < 0 else ny)
        xs = slice(max(0, -dx), nx - max(0, dx)); xd = slice(max(0, dx), nx - max(0, -dx) if dx < 0 else nx)
        oa = own[ys, xs]; ob = own[yd, xd]
        both = (oa >= 0) & (ob >= 0) & (oa != ob)
        codes.append(oa[both].astype(np.int64) * (nx * ny) + idx[yd, xd][both])
    if codes:
        cc = np.unique(np.concatenate(codes))
        np.add.at(ghost, cc // (nx * ny), 1)
    out["boundary"], out["ghost"] = b, ghost
    out["neighbors"] = np.array([len(s) for s in nbr])
    out["cut_edges"] = int(b.sum() // 2)
    # bounding rectangles and row stretches
    bb_cells = np.zeros(K, dtype=np.int64)
    stretch = np.zeros(K, dtype=np.int64)
    jj, ii = np.nonzero(land)
    oo = own[jj, ii]
    for r in range(K):
        sel = oo == r
        if not sel.any():
            continue
        j, i = jj[sel], ii[sel]
        bb_cells[r] = (j.max() - j.min() + 1) * (i.max() - i.min() + 1)
        # per row, first to last own cell
        order = np.lexsort((i, j))
        j2, i2 = j[order], i[order]
        starts = np.r_[0, np.nonzero(np.diff(j2))[0] + 1]
        ends = np.r_[starts[1:], len(j2)] - 1
        stretch[r] = int(np.sum(i2[ends] - i2[starts] + 1))
    out["bbox"], out["stretch"] = bb_cells, stretch
    if rect is not None:
        lx, ly = rect
        # the DMDA's ghost ring for a star stencil of width 1: the cells beside each side inside the grid
        ring = np.zeros(K, dtype=np.int64)
        m = len(lx)
        x0 = np.r_[0, np.cumsum(lx)[:-1]]; y0 = np.r_[0, np.cumsum(ly)[:-1]]
        for py in range(len(ly)):
            for px in range(m):
                r = py * m + px
                ring[r] = (lx[px] * ((y0[py] > 0) + (y0[py] + ly[py] < ny)) + ly[py] * ((x0[px] > 0) + (x0[px] + lx[px] < nx)))
                bb_cells[r] = lx[px] * ly[py]
        out["dmda_ring"], out["bbox"] = ring, bb_cells
    # chains: the longest path of units by lake work; overall, inside one rank; and levels by rank crossings
    nl = len(lake_w)
    cw = lake_w if chain_w is None else chain_w
    keep = (link_from < nl) & (link_to < nl)
    lf, lt = link_from[keep], link_to[keep]
    ins = np.zeros(nl, dtype=np.int64)
    np.add.at(ins, lt, 1)
    outs = [[] for _ in range(nl)]
    for f, t in zip(lf, lt):
        outs[f].append(t)
    ready = [u for u in range(nl) if ins[u] == 0]
    best_all = cw.astype(float).copy()
    best_one = cw.astype(float).copy()
    cross_lv = np.zeros(nl, dtype=np.int64)
    seen = 0
    while ready:
        u = ready.pop(); seen += 1
        for v in outs[u]:
            best_all[v] = max(best_all[v], best_all[u] + cw[v])
            if unit_owner[v] == unit_owner[u]:
                best_one[v] = max(best_one[v], best_one[u] + cw[v])
            cross_lv[v] = max(cross_lv[v], cross_lv[u] + (unit_owner[v] != unit_owner[u]))
            ins[v] -= 1
            if ins[v] == 0:
                ready.append(v)
    out["chain_all"] = float(best_all.max()) if nl else 0.0
    out["chain_one"] = float(best_one.max()) if nl else 0.0
    out["levels"] = int(cross_lv.max() + 1) if nl else 0
    out["acyclic_units"] = seen == nl
    # the ranks' graph of overflow
    rg = {}
    for f, t in zip(unit_owner[link_from][cross], unit_owner[link_to][cross]):
        rg.setdefault(int(f), set()).add(int(t))
    out["rank_graph_acyclic"] = graph_acyclic(rg, K)
    out["rank_graph_forward"] = all(t > f for f, ts in rg.items() for t in ts)
    # lake cells at home
    lc = lake_cell
    out["lake_cells"] = int(lc.sum())
    out["lake_home"] = int(np.sum(own[lc] == unit_owner[unit[lc]]))
    return out


def graph_acyclic(g, K):
    state = [0] * K
    for s in range(K):
        if state[s]:
            continue
        stack = [(s, iter(sorted(g.get(s, ()))))]
        state[s] = 1
        while stack:
            u, it = stack[-1]
            v = next(it, None)
            if v is None:
                state[u] = 2; stack.pop(); continue
            if state[v] == 1:
                return False
            if state[v] == 0:
                state[v] = 1; stack.append((v, iter(sorted(g.get(v, ())))))
    return True


def mm(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    return x.max(), mean, (x.max() / mean if mean > 0 else float("nan")), x.min()


def summary_line(d, lake_unit_name):
    land = mm(d["land"]); lw = mm(d["lakework"])
    gh = d["ghost"]
    s = (f"{d['name']:<22} K={d['K']:<4} land most/mean {land[2]:6.3f} (most {int(land[0])}, mean {land[1]:.0f}, fewest {int(land[3])}) | "
         f"lake work most/mean {lw[2]:6.3f} | links crossing {d['links_cross']} of {d['links']}, receive from most {d['recv_from'].max()} | "
         f"boundary {d['cut_edges']} edges, ghosts (land) mean {gh.mean():.0f} most {gh.max()}, neighbors most {d['neighbors'].max()} mean {d['neighbors'].mean():.1f}")
    if "dmda_ring" in d:
        s += f", DMDA ring mean {d['dmda_ring'].mean():.0f} most {d['dmda_ring'].max()}"
    fill = d["land"].sum() / max(d["bbox"].sum(), 1)
    sfill = d["land"].sum() / max(d["stretch"].sum(), 1)
    s += (f" | own share of bounding rectangles {fill:.3f} (worst rank {np.min(np.where(d['bbox'] > 0, d['land'] / np.maximum(d['bbox'], 1), 1)):.3f}), "
          f"of row stretches {sfill:.3f} | chain all {d['chain_all']:.3f}, on one rank {d['chain_one']:.3f} ({lake_unit_name}), levels {d['levels']} | "
          f"lake cells at home {d['lake_home']} of {d['lake_cells']} | rank graph acyclic {d['rank_graph_acyclic']}")
    return s + "\n" + table_row(d)


ROW_HEAD = ("ROW owner map              K   land   lake  links  recv  boundary  ghosts      nbrs  dmda_ring   own/bbox  own/strch  "
            "chain_one  levels  lake_home")


def table_row(d):
    """One line of the headline table: land and lake work as most/mean; links crossing ranks; the most ranks one
    rank receives from; boundary in cell edges; land ghosts mean/most; neighbor ranks most; the DMDA ring mean
    (rectangles only); own cells as a share of the bounding rectangles and of the row stretches, over all ranks;
    the longest chain on one rank; levels; lake cells at home as a share."""
    land = mm(d["land"]); lw = mm(d["lakework"])
    ring = f"{d['dmda_ring'].mean():9.0f}" if "dmda_ring" in d else "        -"
    return (f"ROW {d['name']:<22} {d['K']:4d} {land[2]:6.3f} {lw[2]:6.3f} {d['links_cross']:6d} {d['recv_from'].max():5d} {d['cut_edges']:9d}"
            f" {d['ghost'].mean():6.0f}/{d['ghost'].max():<5d} {d['neighbors'].max():4d} {ring}"
            f" {d['land'].sum() / max(d['bbox'].sum(), 1):10.3f} {d['land'].sum() / max(d['stretch'].sum(), 1):10.3f}"
            f" {d['chain_one']:10.3f} {d['levels']:7d} {d['lake_home'] / max(d['lake_cells'], 1):10.4f}")


def per_rank_table(d):
    rows = ["rank   land  units  lakework  recv_from  boundary  ghosts  nbrs   bbox_cells  own/bbox  stretch_cells" +
            ("  dmda_ring" if "dmda_ring" in d else "")]
    for r in range(d["K"]):
        bb = d["bbox"][r]
        rows.append(f"{r:4d} {d['land'][r]:7d} {d['units'][r]:6d} {d['lakework'][r]:9.3f} {d['recv_from'][r]:9d} {d['boundary'][r]:9d}"
                    f" {d['ghost'][r]:7d} {d['neighbors'][r]:5d} {bb:11d} {d['land'][r] / bb if bb else 0:9.3f} {d['stretch'][r]:13d}" +
                    (f" {d['dmda_ring'][r]:10d}" if "dmda_ring" in d else ""))
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------------------------
# the time of one evaluation, as the extended FSM runs it (src/extended_fsm_parts.hpp exchange, src/transient_groundwater.cpp)
# ----------------------------------------------------------------------------------------------------------------
def unit_levels(unit_owner, link_from, link_to, nl):
    """Each unit's level as ExtendedFsmParts::build counts it (src/extended_fsm_parts.hpp:176-192): the most rank crossings on any
    chain of overflow that leads to it."""
    keep = (link_from < nl) & (link_to < nl)
    lf, lt = link_from[keep], link_to[keep]
    ins = np.zeros(nl, dtype=np.int64)
    np.add.at(ins, lt, 1)
    outs = [[] for _ in range(nl)]
    for f, t in zip(lf, lt):
        outs[f].append(t)
    lev = np.zeros(nl, dtype=np.int64)
    ready = [u for u in range(nl) if ins[u] == 0]
    while ready:
        u = ready.pop()
        for v in outs[u]:
            lev[v] = max(lev[v], lev[u] + (unit_owner[v] != unit_owner[u]))
            ins[v] -= 1
            if ins[v] == 0:
                ready.append(v)
    return lev


def lake_owner_by_cells(L, K, cell_owner):
    """The model's rule under parallel.layout: regions (`cells`, src/extended_fsm_parts.hpp:110-118): each unit to the rank
    that holds most of its lake cells, the lowest rank on a tie."""
    nunits = L["nunits"]
    lc = L["lake_cell"]
    cnt = np.zeros((nunits, K), dtype=np.int64)
    np.add.at(cnt, (L["unit"][lc], cell_owner[lc]), 1)
    return np.argmax(cnt, axis=1)


def evaluation_path(L, K, unit_owner, cell_owner):
    """WHEN EACH RANK IS DONE WITH ONE EVALUATION, in the seconds of the one-rank run (summed over its evaluations),
    from its parts (RANKTIME): a rank first passes over its cells (`cells`, by land cells) and brings the lake fields
    in (`lake_in`, by the lake cells of the units it runs the extended FSM on). Then it runs the extended FSM: first
    the part of it that is not the units' own seconds (RANKTIME efsm less the EFSMUNIT seconds, by lake cells), then,
    LEVEL BY LEVEL, its units of that level (EFSMUNIT seconds); at level l it waits for every rank that sends to it at
    l to have run that level (exchange(), point to point). Then the answers go back (`lake_out`) by three scatters (from_local of the
    target, the evaporation and the shed): in each, a rank that holds lake cells of a unit run elsewhere waits
    for the rank that runs it to have finished the scatter before, so a wait travels three ranks along such pairs.
    Then the lake residuals (`lake_resid`).
    FITTED, NOT READ FROM THE CODE: that the extended FSM outside the units' seconds comes before the levels, and that the
    scatter waits run three deep, are what fit the RANKTIME lines of the 64- and 16-rank runs of job 11190978
    (correlation over ranks of the predicted against the measured end of the extended FSM 0.997 and 0.989, of the end of
    the scatters 0.998 and 0.994, each given the measured times before it); spreading that part over the units by
    their cells put the end of the extended FSM 46 % late at 64 ranks. The evaluations of a run are taken as alike (a sum
    of maxima taken as the maximum of sums), and a message as taking no time. A MODEL, A PROPOSAL.
    Returns a dict of per-rank arrays: work (cells, lake_in, efsm, lake_out, lake_resid), efsm_end, done; and
    levels, the work at each level on its busiest rank."""
    o = L["onerank"]
    nl = L["nunits"]
    uo = unit_owner[:nl]
    land_r = np.bincount(cell_owner[L["land"]], minlength=K).astype(float)
    cells_u = L["cells_u"]
    lake_r = np.bincount(uo, weights=cells_u, minlength=K)
    share_l = lake_r / cells_u.sum()
    cells = o["cells"] * land_r / land_r.sum()
    lake_in = o["lake_in"] * share_l
    lake_out = o["lake_out"] * share_l
    lake_resid = o["lake_resid"] * share_l
    sec = L["chain_w"]                                       # the units' own seconds
    before = np.bincount(uo, weights=L["lake_w"] - sec, minlength=K)   # the rest of the extended FSM, by lake cells
    lev = unit_levels(unit_owner, L["link_from"], L["link_to"], nl)
    nlev = int(lev.max()) + 1 if nl else 1
    w = np.zeros((K, nlev))
    np.add.at(w, (uo, lev), sec)
    # who waits for whom at each level: a crossing link from unit f sends at f's level
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl)
    lf, lt = lf[keep], lt[keep]
    cr = uo[lf] != uo[lt]
    pairs = {}
    for f, t in zip(lf[cr], lt[cr]):
        pairs.setdefault(int(lev[f]), set()).add((int(uo[f]), int(uo[t])))
    t = cells + lake_in + before
    for l in range(nlev):
        done = t + w[:, l]
        t = done.copy()
        for s_, r_ in pairs.get(l, ()):
            t[r_] = max(t[r_], done[s_])
    efsm_end = t
    # the scatter back: a rank that holds lake cells of a unit run elsewhere waits for that rank
    lc = L["lake_cell"]
    holder = cell_owner[lc]
    runner = uo[L["unit"][lc]]
    away = holder != runner
    scatter_pairs = set(zip(holder[away].tolist(), runner[away].tolist()))
    out_start = efsm_end.copy()
    for _ in range(3):   # from_local of the target, the evaporation and the shed
        nxt = out_start.copy()
        for h, wk in scatter_pairs:
            nxt[h] = max(nxt[h], out_start[wk])
        out_start = nxt
    done = out_start + lake_out + lake_resid
    return dict(cells=cells, lake_in=lake_in, efsm=w.sum(axis=1) + before, lake_out=lake_out, lake_resid=lake_resid,
                efsm_end=efsm_end, done=done, levels=nlev, per_level=w.max(axis=0), crossing_pairs=sum(len(v) for v in pairs.values()),
                scatter_pairs=len(scatter_pairs), lake_away=int(away.sum()))


def local_unit_order(L, unit_owner, lev):
    """Each unit's place in the order its rank's ExtendedFsm::units lists it (src/extended_fsm.hpp, build_units, with
    levels given, as ExtendedFsmParts::build makes a rank's network): the rank's units numbered by their first node, taken
    from a stack (the last ready first) in which a unit is ready when every unit of the rank that sends to it has been
    taken, then stably sorted by level. The extended FSM as a pipe takes, of the units it can run on, the first in this
    order
    (`index`, the scheduler before 2026-12-25). Returns place by unit (a rank's own numbering)."""
    nodes = L["nodes"]
    nl = L["nunits"]
    unit = nodes["unit"].astype(np.int64)
    spill = nodes["spill_leaf"].astype(np.int64)
    first = np.full(nl, np.iinfo(np.int64).max, dtype=np.int64)
    ks = np.flatnonzero(unit >= 0)
    np.minimum.at(first, unit[ks], ks)
    place = np.zeros(nl, dtype=np.int64)
    uo = unit_owner[:nl]
    for r in np.unique(uo):
        mine = np.flatnonzero(uo == r)
        raw = mine[np.argsort(first[mine], kind="stable")]          # the rank's units by their first node
        rid = {int(u): i for i, u in enumerate(raw)}
        n = len(raw)
        to = [[] for _ in range(n)]
        waiting = np.zeros(n, dtype=np.int64)
        for k in ks[np.isin(unit[ks], raw)]:                          # nodes in node order, as build_units reads them
            u, l = rid[int(unit[k])], spill[k]
            if l < 0 or unit[l] < 0 or uo[unit[l]] != r:
                continue
            v = rid[int(unit[l])]
            if v != u and v not in to[u]:
                to[u].append(v); waiting[v] += 1
        ready = [u for u in range(n) if waiting[u] == 0]
        order = []
        while ready:
            u = ready.pop(); order.append(u)
            for v in to[u]:
                waiting[v] -= 1
                if waiting[v] == 0:
                    ready.append(v)
        if len(order) != n:
            raise SystemExit(f"rank {r}: a ring of overflow among its units (the model puts them together; not modeled)")
        order.sort(key=lambda u: lev[raw[u]])                         # stable, as std::stable_sort by level
        for i, u in enumerate(order):
            place[raw[u]] = i
    return place


def bottom_level(L, weight):
    """CRITICAL-PATH PRIORITY: each unit's weight plus the largest bottom level of the units it spills into (the
    longest chain of unit work from the unit to the end of its metadepression, itself included). The `upward rank` of
    HEFT (Topcuoglu, Hariri and Wu, 2002) with no communication cost."""
    nl = L["nunits"]
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl)
    lf, lt = lf[keep], lt[keep]
    outs = [[] for _ in range(nl)]
    ins = np.zeros(nl, dtype=np.int64)
    for f, t in zip(lf, lt):
        outs[f].append(t)
        ins[t] += 1
    order, ready = [], [u for u in range(nl) if ins[u] == 0]
    while ready:
        u = ready.pop(); order.append(u)
        for v in outs[u]:
            ins[v] -= 1
            if ins[v] == 0:
                ready.append(v)
    bl = np.asarray(weight, dtype=float).copy()
    for u in reversed(order):
        if outs[u]:
            bl[u] = weight[u] + max(bl[v] for v in outs[u])
    return bl


PRIORITIES = ("index", "seconds", "lakes", "cells")


def unit_priority(L, rule):
    """By unit, larger first. `index`: none (the extended FSM as a pipe before 2026-12-25 takes the first in its rank's order);
    otherwise the bottom level (bottom_level) by a unit's weight: `seconds` its own seconds in the one-rank run (the
    best the model can know), `lakes` its nodes (the lakes it can hold: corr 0.969 with the seconds over the 2393
    units of Minneopa's one-rank run), `cells` its lake cells (0.843)."""
    if rule == "index":
        return None
    w = {"seconds": L["chain_w"], "lakes": np.array([r["nodes"] for r in L["units"]], dtype=float),
         "cells": L["cells_u"]}[rule]
    return bottom_level(L, w)


def evaluation_pipe(L, K, unit_owner, cell_owner, priority="index"):
    """WHEN EACH RANK IS DONE WITH ONE EVALUATION, WITH THE EXTENDED FSM AS A PIPE (src/extended_fsm.hpp, next_unit;
    fe03577f on): as evaluation_path, except the units' part. A rank runs the extended FSM on a unit when it has run
    on every unit that sends to it (on this rank, or on another, whose record then arrives at once: a message takes no
    time) and the rank is free; of the units it can run on at that moment it takes the one of highest `priority`
    (unit_priority; ties, and `index`, by the rank's own order, local_unit_order), and it is never interrupted. While
    it can run on none it waits. A discrete-event simulation over all ranks. Returns evaluation_path's dict, with
    `start` and `finish` by unit and `wait` by rank (time inside the units' part of the extended FSM spent waiting
    for records)."""
    import heapq
    base = evaluation_path(L, K, unit_owner, cell_owner)
    nl = L["nunits"]
    uo = unit_owner[:nl]
    sec = L["chain_w"]
    lev = unit_levels(unit_owner, L["link_from"], L["link_to"], nl)
    place = local_unit_order(L, unit_owner, lev)
    pr = unit_priority(L, priority)
    key = (lambda u: (place[u],)) if pr is None else (lambda u: (-pr[u], place[u]))
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    pairs = sorted(set(zip(lf[keep].tolist(), lt[keep].tolist())))
    outs = [[] for _ in range(nl)]
    need = np.zeros(nl, dtype=np.int64)
    for f, t in pairs:
        outs[f].append(t); need[t] += 1
    lake_r = np.bincount(uo, weights=L["lake_w"] - sec, minlength=K)
    t0 = base["cells"] + base["lake_in"] + lake_r
    ready = [[] for _ in range(K)]          # heaps of (key, unit): every unit that sends to it run
    for u in range(nl):
        if need[u] == 0:
            heapq.heappush(ready[uo[u]], (key(u), u))
    busy = np.zeros(K, dtype=bool)
    free_at = t0.copy()
    wait = np.zeros(K)
    start, finish = np.full(nl, np.nan), np.full(nl, np.nan)
    ev = [(float(t0[r]), 1, r) for r in range(K)]   # (time, 0 a unit done / 1 a rank looks for work, unit or rank)
    heapq.heapify(ev)
    while ev:
        t, kind, x = heapq.heappop(ev)
        if kind == 0:
            u = x
            r = uo[u]
            finish[u] = t
            busy[r] = False; free_at[r] = t
            for v in outs[u]:
                need[v] -= 1
                if need[v] == 0:
                    heapq.heappush(ready[uo[v]], (key(v), v))
                    if uo[v] != r and not busy[uo[v]]:
                        heapq.heappush(ev, (t, 1, int(uo[v])))
            heapq.heappush(ev, (t, 1, int(r)))
        else:
            r = x
            if busy[r] or not ready[r] or t < free_at[r]:
                continue
            _, u = heapq.heappop(ready[r])
            wait[r] += t - free_at[r]
            start[u] = t; busy[r] = True
            heapq.heappush(ev, (t + sec[u], 0, int(u)))
    if np.isnan(finish).any():
        raise RuntimeError("evaluation_pipe: some units were never run (a ring of overflow)")
    efsm_end = t0.copy()
    np.maximum.at(efsm_end, uo, finish)
    # the scatter back, as in evaluation_path
    lc = L["lake_cell"]
    holder = cell_owner[lc]
    runner = uo[L["unit"][lc]]
    away = holder != runner
    scatter_pairs = set(zip(holder[away].tolist(), runner[away].tolist()))
    out_start = efsm_end.copy()
    for _ in range(3):
        nxt = out_start.copy()
        for h, wk in scatter_pairs:
            nxt[h] = max(nxt[h], out_start[wk])
        out_start = nxt
    out = dict(base)
    out.update(t0=t0, efsm_end=efsm_end, done=out_start + base["lake_out"] + base["lake_resid"], start=start, finish=finish, wait=wait,
               priority=priority)
    return out


def evaluate(L, K, unit_owner, cell_owner, args):
    """The model of an evaluation that --model and --priority ask for."""
    if args.model == "level":
        return evaluation_path(L, K, unit_owner, cell_owner)
    return evaluation_pipe(L, K, unit_owner, cell_owner, args.priority)


def path_line(name, ev):
    """One line: the predicted time of an evaluation (the latest rank), the most and the mean work of a rank."""
    work = ev["cells"] + ev["lake_in"] + ev["efsm"] + ev["lake_out"] + ev["lake_resid"]
    return (f"PATH {name:<28} levels {ev['levels']:3d}, rank pairs on crossing links {ev['crossing_pairs']:4d}, lake cells away from "
            f"the running rank {ev['lake_away']} in {ev['scatter_pairs']} rank pairs | predicted evaluation "
            f"(latest rank done) {ev['done'].max():8.3f} s | work of a rank: most {work.max():7.3f}, mean {work.mean():7.3f} | "
            f"slowest rank's work at each level: {' '.join(f'{x:.2f}' for x in ev['per_level'])}")


def compare_run(L, run_out, owner_tif, model="pipe", priority="index"):
    """PREDICTED AGAINST MEASURED, rank by rank, for a run on an owner map: the RANKTIME parts of the run beside the
    parts the model gives them from the one-rank run: `level` (evaluation_path, the extended FSM level by level, before
    fe03577f) or `pipe` (evaluation_pipe with `priority`). The measured `done` is the residual less damping_wait and
    rest (the time the model's clock gives the evaluation before its sum over all ranks). The per-rank lines are
    printed for the model asked; a totals line for each model and priority."""
    import rasterio
    rt = read_ranktime(run_out)
    K = len(rt)
    with rasterio.open(owner_tif) as src:
        own = src.read(1).astype(np.int64)
    cell_owner = np.where(L["land"], own, -1)
    uo = lake_owner_by_cells(L, K, cell_owner)
    m = {k: np.array([rt[r][k] for r in range(K)]) for k in ("residual", "cells", "lake_in", "efsm", "exchange", "lake_out",
                                                               "lake_resid", "damping_wait", "rest")}
    mdone = m["residual"] - m["damping_wait"] - m["rest"]
    mefsmend = m["cells"] + m["lake_in"] + m["efsm"] + m["exchange"]
    models = [("level", None)] + [("pipe", p) for p in PRIORITIES]
    evs = {mp: (evaluation_path(L, K, uo, cell_owner) if mp[0] == "level" else evaluation_pipe(L, K, uo, cell_owner, mp[1]))
           for mp in models}
    ev = evs[(model, None if model == "level" else priority)]
    lines = [f"COMPARE {os.path.basename(run_out)} on {os.path.basename(owner_tif)}: {K} ranks; predicted in one-rank seconds "
             f"(p_, model {model}{'' if model == 'level' else ' ' + priority}), measured (m_); m_wait = exchange + lake_out, the waits",
             "COMPARE rank  p_cells m_cells  p_efsm m_efsm  p_lkio m_lkio   m_wait  p_efsmend m_efsmend  p_done m_done  m_resid"]
    for r in range(K):
        lines.append(f"COMPARE {r:4d} {ev['cells'][r]:8.3f} {m['cells'][r]:7.3f} {ev['efsm'][r]:7.3f} {m['efsm'][r]:6.3f} "
                     f"{ev['lake_in'][r] + ev['lake_resid'][r]:7.3f} {m['lake_in'][r] + m['lake_resid'][r]:6.3f} "
                     f"{m['exchange'][r] + m['lake_out'][r]:8.3f} {ev['efsm_end'][r]:10.3f} "
                     f"{mefsmend[r]:9.3f} {ev['done'][r]:7.3f} {mdone[r]:6.3f} "
                     f"{m['residual'][r]:8.3f}")
    lines.append(f"COMPARE totals: cells measured/predicted {m['cells'].sum() / ev['cells'].sum():.3f}, efsm {m['efsm'].sum() / ev['efsm'].sum():.3f}; "
                 f"measured latest rank done {mdone.max():.3f}, end of the extended FSM {mefsmend.max():.3f}")
    for (mo, p), e in evs.items():
        c = np.corrcoef(e["done"], mdone)[0, 1] if K > 1 else float("nan")
        cw = np.corrcoef(e["efsm_end"], mefsmend)[0, 1] if K > 1 else float("nan")
        lines.append(f"COMPARE model {mo:<5} {p or '-':<7}: latest rank done predicted {e['done'].max():7.3f} (measured/predicted "
                     f"{mdone.max() / e['done'].max():.3f}); correlation over ranks of done {c:.3f}, of the end of the extended FSM {cw:.3f}")
    lines.append(path_line(os.path.basename(owner_tif), ev))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------
def build(args):
    t0 = time.process_time()
    onerank = None
    nx, ny, leaf, nodes, units = read_network(args.network)
    land, profile = read_mask(args.mask, nx, ny)
    nunits = len(units)
    unit_of_node = nodes["unit"].astype(np.int64)
    cleaf, unit, nall, attached, alone, rings = cell_units(land, leaf, unit_of_node, nunits)
    lake_cell = land & (leaf >= 0)
    print(f"landscape {args.name}: grid {nx} by {ny}, land cells {int(land.sum())}, lake cells {int(lake_cell.sum())}, "
          f"units {nunits}; land in no leaf {attached + alone}: {attached} given to the leaf of the nearest lake cell over land "
          f"(in {rings} rings), {alone} in {nall - nunits} piece(s) with no lake, each a unit of its own")
    # lake work per unit
    cells_u = np.array([r["cells"] for r in units], dtype=float)
    if args.unitwork:
        work, ranks, efsm = read_unitwork(args.unitwork)
        sec, how = unit_seconds(units, work, ranks)
        rest = efsm - sec.sum()
        lake_w = sec + rest * cells_u / cells_u.sum()
        chain_w = sec
        lake_name = f"the units' own seconds over the run on {ranks} rank(s)"
        if ranks == 1:
            onerank = read_ranktime(args.unitwork)[0]
        print(f"lake work: EFSMUNIT of {args.unitwork}: {how}; units' seconds {sec.sum():.3f}, RANKTIME efsm summed "
              f"over the ranks {efsm:.3f}, the rest {rest:.3f} spread by lake cells")
    else:
        lake_w = cells_u.copy()
        chain_w = cells_u.copy()
        lake_name = "lake cells"
        print("lake work: a unit's lake cells (no EFSMUNIT given)")
    down_u, several = unit_graph(units, nunits)
    down = np.concatenate([down_u, np.full(nall - nunits, -1)])
    link_from, link_to = links_of(nodes)
    # per unit: land cells, sums of coordinates
    flat = unit[land]
    jj, ii = np.nonzero(land)
    pc = np.bincount(flat, minlength=nall).astype(float)
    sx = np.bincount(flat, weights=ii, minlength=nall)
    sy = np.bincount(flat, weights=jj, minlength=nall)
    lw_all = np.concatenate([lake_w, np.zeros(nall - nunits)])
    roots = int(np.sum(down < 0))
    print(f"units: {nall} (with the {nall - nunits} of no lake); metadepressions (roots of the overflow forest) {roots}; "
          f"units that spill into more than one unit {several} (the lowest-numbered taken as downstream); "
          f"overflow links between units {len(link_from)}")
    order0, up = unit_order(down)
    key = subtree_keys(order0, down, sx, sy, pc, nx, ny)
    seq = keyed_postorder(down, up, key)
    # each unit's leaves in the order of its merge tree (left child first), for a unit that is split by leaf
    lch, rch, nunit = nodes["lchild"], nodes["rchild"], nodes["unit"]
    leaves_of = [[] for _ in range(nunits)]
    for u, r in enumerate(units):
        stack = [r["top"]]
        while stack:
            k = stack.pop()
            if lch[k] < 0 and rch[k] < 0:
                leaves_of[u].append(k); continue
            for c in (rch[k], lch[k]):
                if c >= 0 and nunit[c] == u:
                    stack.append(c)
    leaf_land = np.bincount(cleaf[land & (cleaf >= 0)], minlength=len(nodes)).astype(float)
    gy, gx = np.mgrid[0:ny, 0:nx]
    hkey = hilbert_key(gx.ravel(), gy.ravel(), int(np.ceil(np.log2(max(nx, ny, 2))))).reshape(ny, nx)
    t_setup = time.process_time() - t0
    return dict(nx=nx, ny=ny, land=land, profile=profile, unit=unit, cleaf=cleaf, nall=nall, nunits=nunits, lake_w=lake_w,
                lw_all=lw_all, pc=pc, seq=seq, leaves_of=leaves_of, leaf_land=leaf_land, nnodes=len(nodes), hkey=hkey,
                link_from=link_from, link_to=link_to, nodes=nodes,
                lake_cell=lake_cell, lake_name=lake_name, chain_w=chain_w, units=units, t_setup=t_setup, onerank=onerank,
                cells_u=cells_u)


def items_for(L, K, split_share):
    """The pieces the sequence is cut into. A unit is one piece, unless split_share is given and the unit's land is
    more than split_share of the mean rank's land: then each of its leaves (with the land attached to it) is a
    piece, in the order of the unit's merge tree, where the unit stood in the sequence, and the unit's lake work
    goes with its leaf of most land (the rank that holds that leaf runs the extended FSM on the unit). A leaf that is itself larger
    than split_share of the mean is cut into that many runs of its cells along the Hilbert curve. A PROPOSAL: the
    extended FSM on a unit stays on one rank, and its cells on other ranks are then lake cells away from home."""
    land, unit, cleaf = L["land"], L["unit"], L["cleaf"]
    mean = L["pc"].sum() / K
    split = np.zeros(L["nall"], dtype=bool)
    if split_share is not None:
        split[: L["nunits"]] = L["pc"][: L["nunits"]] > split_share * mean
    item_of_unit = np.full(L["nall"], -1, dtype=np.int64)
    item_of_leaf = np.full(L["nnodes"], -1, dtype=np.int64)
    chunks_of_leaf = np.ones(L["nnodes"], dtype=np.int64)
    unit_item = np.full(L["nall"], -1, dtype=np.int64)
    p, l = [], []
    piece = split_share * mean if split_share is not None else None
    for u in L["seq"]:
        if not split[u]:
            item_of_unit[u] = unit_item[u] = len(p)
            p.append(L["pc"][u]); l.append(L["lw_all"][u])
            continue
        lv = L["leaves_of"][u]
        top = max(lv, key=lambda k: (L["leaf_land"][k], -k))
        for k in lv:
            nk = int(max(1, np.ceil(L["leaf_land"][k] / piece)))
            chunks_of_leaf[k] = nk
            item_of_leaf[k] = len(p)
            if k == top:
                unit_item[u] = len(p)
            sizes = np.diff(np.floor(np.arange(nk + 1) * L["leaf_land"][k] / nk))
            for q in range(nk):
                p.append(float(sizes[q])); l.append(L["lw_all"][u] if (k == top and q == 0) else 0.0)
    cell_item = np.full(land.shape, -1, dtype=np.int64)
    sp = land & (unit >= 0) & split[np.maximum(unit, 0)]
    cell_item[sp] = item_of_leaf[cleaf[sp]]
    big_leaf = sp & (chunks_of_leaf[np.maximum(cleaf, 0)] > 1)
    if big_leaf.any():
        flat = np.flatnonzero(big_leaf)
        lf = cleaf.ravel()[flat]
        hk = L["hkey"].ravel()[flat]
        o = np.lexsort((flat, hk, lf))
        flat, lf = flat[o], lf[o]
        starts = np.r_[0, np.flatnonzero(np.diff(lf)) + 1]
        ends = np.r_[starts[1:], len(lf)]
        for a_, b_ in zip(starts, ends):
            k = lf[a_]; nk = chunks_of_leaf[k]; cnt = b_ - a_
            q = (np.arange(cnt) * nk) // cnt
            cell_item.ravel()[flat[a_:b_]] = item_of_leaf[k] + q
    ns = land & ~sp
    cell_item[ns] = item_of_unit[unit[ns]]
    if np.any(cell_item[land] < 0):
        raise RuntimeError("a land cell belongs to no piece")
    n = len(p)
    pairs = []
    for a_, b_ in ((cell_item[:, :-1], cell_item[:, 1:]), (cell_item[:-1, :], cell_item[1:, :])):
        both = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
        pairs.append(np.stack([a_[both], b_[both]]))
    pr = np.sort(np.concatenate(pairs, axis=1), axis=0)
    upairs, counts = np.unique(pr, axis=1, return_counts=True)
    adj = [dict() for _ in range(n)]
    deg = np.zeros(n, dtype=np.int64)
    for (u, v), c in zip(upairs.T, counts):
        adj[u][v] = adj[u].get(v, 0) + int(c)
        adj[v][u] = adj[v].get(u, 0) + int(c)
        deg[u] += c; deg[v] += c
    return np.array(p), np.array(l), adj, deg, cell_item, unit_item, int(split.sum())


def regions(L, K, slack, split_share=0.5):
    p, l, adj, deg, cell_item, unit_item, nsplit = items_for(L, K, split_share)
    ends, best, bound, floors = cut_sequence(p, l, K, slack, adj, deg)
    item_owner = np.searchsorted(ends, np.arange(len(p)), side="right")
    unit_owner = item_owner[unit_item]
    cell_owner = np.where(cell_item >= 0, item_owner[np.maximum(cell_item, 0)], -1)
    return unit_owner, cell_owner, best, bound, floors, nsplit


def rank_slack(L, K, unit_owner, ev):
    """HOW MUCH LATER EACH RANK COULD FINISH ITS PART BEFORE THE EVALUATION ENDS LATER, from evaluation_pipe's
    schedule: every unit's latest finish (the latest start of the units it feeds, the end of the extended FSM for the
    last ones; as late as possible, the schedule's order on each rank kept: a unit must also be done before the next
    unit its rank runs starts late) less its finish; a rank's slack the least over its units, or the end of the
    extended FSM less its own end of it if it runs on none; for a rank, how far the start of its part could move (each unit
    delayed by that less the time the rank stood idle before it). A rank that gates the critical path has 0."""
    nl = L["nunits"]
    uo = unit_owner[:nl]
    sec = L["chain_w"]
    end = float(ev["efsm_end"].max())
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    outs = [[] for _ in range(nl)]
    for f, t in set(zip(lf[keep].tolist(), lt[keep].tolist())):
        outs[f].append(t)
    nxt = np.full(nl, -1, dtype=np.int64)            # the unit its rank runs next
    for r in range(K):
        mine = np.flatnonzero(uo == r)
        mine = mine[np.argsort(ev["start"][mine], kind="stable")]
        nxt[mine[:-1]] = mine[1:]
    late = np.full(nl, end)                          # latest finish
    for u in np.argsort(-ev["finish"], kind="stable"):
        t = end
        for v in outs[u]:
            t = min(t, late[v] - sec[v])
        if nxt[u] >= 0:
            t = min(t, late[nxt[u]] - sec[nxt[u]])
        late[u] = t
    # Delaying a rank's start of its units by d delays its i-th unit by d less the idle time before it (G_i), so the
    # rank's slack is the least over its units of G_i + the unit's float, and of G + the margin of its own end of the extended FSM.
    slack = end - ev["efsm_end"]
    flt = late - ev["finish"]
    for r in range(K):
        mine = np.flatnonzero(uo == r)
        if not len(mine):
            continue
        mine = mine[np.argsort(ev["start"][mine], kind="stable")]
        free = ev["t0"][r]
        G, best = 0.0, np.inf
        for u in mine:
            G += max(0.0, ev["start"][u] - free)
            best = min(best, G + flt[u])
            free = ev["finish"][u]
        slack[r] = min(best, G + end - ev["efsm_end"][r])
    return np.maximum(slack, 0.0)


def regions_by_finish(L, K, slack, split_share=0.5, priority="lakes", rounds=60, rate=1.0):
    """A CUT FOR THE PREDICTED EVALUATION, NOT FOR EQUAL WORK. The extended FSM is a pipe, so a rank's time is its own work
    plus what it waits for: equal work is not equal finish. Start from regions() (the sequence of step 3, cut by
    steps 4 and 5); keep the sequence and move only where it is cut. Each round evaluates the cut with
    evaluation_pipe (`priority`), and gives every run a share of the land that shrinks where the rank finishes late
    and grows where it has SLACK (rank_slack: how much later it could finish its work without delaying the latest
    rank; share *= exp(rate (slack - mean slack) / predicted time)), then cuts the sequence again where the running
    land meets the running shares. (By finish time alone it did not move: the last rank to finish is late because it
    waits for others, and land taken from it only made the ranks it waits for later.) The cut of least predicted evaluation (latest rank done)
    is kept, regions()'s own among the candidates, so it is never predicted worse. Balancing predicted FINISH TIMES
    rather than work: a multiplicative-weights rule, A PROPOSAL (rounds and rate too). The boundaries are no longer
    placed for compactness (step 5); describe() prints what that costs. Returns regions()'s tuple, with the
    predicted time of the start and of the cut kept in place of `floors`."""
    p, l, adj, deg, cell_item, unit_item, nsplit = items_for(L, K, split_share)
    ends0, best_t, bound, _ = cut_sequence(p, l, K, slack, adj, deg)
    A = np.concatenate([[0.0], np.cumsum(p)])
    n = len(p)

    def owners(ends):
        item_owner = np.searchsorted(ends, np.arange(n), side="right")
        cell_owner = np.where(cell_item >= 0, item_owner[np.maximum(cell_item, 0)], -1)
        return item_owner[unit_item], cell_owner

    def predict(ends):
        uo, co = owners(ends)
        lo = lake_owner_by_cells(L, K, co)
        ev = evaluation_pipe(L, K, lo, co, priority)
        return ev, rank_slack(L, K, lo, ev)

    ev, slack = predict(ends0)
    start = best = float(ev["done"].max())
    best_ends = ends0
    share = np.diff(np.concatenate([[0.0], A[ends0]])) / A[-1]
    for _ in range(rounds):
        share = share * np.exp(rate * (slack - slack.mean()) / best)
        share /= share.sum()
        ends = np.searchsorted(A, np.cumsum(share)[:-1] * A[-1], side="left").astype(np.int64)
        for k in range(K - 1):                       # every run holds at least one item
            ends[k] = min(max(ends[k], (ends[k - 1] if k else 0) + 1), n - (K - 1 - k))
        ends = np.concatenate([ends, [n]])
        ev, slack = predict(ends)
        if ev["done"].max() < best:
            best, best_ends = float(ev["done"].max()), ends
    uo, co = owners(best_ends)
    return uo, co, best_t, bound, (start, best), nsplit


def rectangles(L, K, rule):
    owner, lx, ly = rectangle_owner(L["land"], K, rule)
    cell_owner = np.where(L["land"], owner, -1)
    # the `cells` rule: each unit to the rank whose rectangle holds most of its lake cells (lowest rank on a tie)
    nunits = L["nunits"]
    lc = L["lake_cell"]
    u = L["unit"][lc]; r = owner[lc]
    cnt = np.zeros((nunits, K), dtype=np.int64)
    np.add.at(cnt, (u, r), 1)
    unit_owner = np.zeros(L["nall"], dtype=np.int64)
    unit_owner[:nunits] = np.argmax(cnt, axis=1)
    # units with no lake (pieces of land of their own) are not run: give them the rank of their first cell
    for v in range(nunits, L["nall"]):
        cells = np.nonzero(L["unit"] == v)
        unit_owner[v] = owner[cells[0][0], cells[1][0]]
    return unit_owner, cell_owner, lx, ly


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork")
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--slack", type=float, default=0.05, help="PROPOSAL: the compactness parameter of step 5")
    ap.add_argument("--split", type=float, default=0.5,
                    help="PROPOSAL: a unit with more land than this share of the mean rank's is split by leaf")
    ap.add_argument("--whole", action="store_true", help="also tabulate regions of whole units (no split)")
    ap.add_argument("--slacks", type=float, nargs="*", default=[], help="further slacks to tabulate (totals only)")
    ap.add_argument("--rectangles", nargs="*", default=["equal", "work"])
    ap.add_argument("--per-rank", action="store_true", help="print the per-rank tables")
    ap.add_argument("--out", help="directory for the owner rasters and unit lists")
    ap.add_argument("--name", default="landscape")
    ap.add_argument("--model", choices=("pipe", "level"), default="pipe",
                    help="the extended FSM the PATH lines and --compare's rank lines model: as a pipe (fe03577f on) or level by level")
    ap.add_argument("--priority", choices=PRIORITIES, default="index",
                    help="which ready unit the extended FSM as a pipe takes first (evaluation_pipe; index: the extended FSM of "
                         "fe03577f)")
    ap.add_argument("--finish", type=int, default=0, metavar="ROUNDS",
                    help="also cut for the predicted evaluation (regions_by_finish, needs --unitwork of a one-rank run) in "
                         "this many rounds (PROPOSAL: 60), and write its owner maps as <name>_finish_<K>.tif")
    ap.add_argument("--finish-rate", type=float, default=0.5, help="PROPOSAL: regions_by_finish's rate")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("RUN_OUT", "OWNER_TIF"),
                    help="a run with output.trace.timing on an owner map: its RANKTIME parts beside the predicted ones "
                         "(needs --unitwork of a one-rank run)")
    args = ap.parse_args(argv)
    c0, w0 = time.process_time(), time.time()
    L = build(args)
    if args.compare and L["onerank"] is None:
        raise SystemExit("--compare needs --unitwork of a ONE-rank run with output.trace.timing")
    for run_out, owner_tif in args.compare:
        print(compare_run(L, run_out, owner_tif, args.model, args.priority))
    print(ROW_HEAD)
    results = []
    for K in args.ranks:
        unit_owner, cell_owner, best, bound, floors, nsplit = regions(L, K, args.slack, args.split)
        d = describe(f"regions s{args.slack:g} split{args.split if args.split is not None else '-'}", K, L["land"], cell_owner, L["unit"], unit_owner, L["lake_w"],
                     L["link_from"], L["link_to"], L["lake_cell"], chain_w=L["chain_w"])
        d["best"], d["bound"] = best, bound
        print(summary_line(d, L["lake_name"]) + f" | floors: land {floors[0]:.4f}, lake {floors[1]:.4f} of the mean; t {best:.4f}, used {bound:.4f}; units split by leaf {nsplit}")
        if args.per_rank:
            print(per_rank_table(d))
        if L["onerank"] is not None:
            print(path_line(f"regions K={K}", evaluate(L, K, lake_owner_by_cells(L, K, cell_owner), cell_owner, args)))
        results.append(d)
        if args.out:
            write_owner(args, L, K, cell_owner, unit_owner)
        if args.finish:
            if L["onerank"] is None:
                raise SystemExit("--finish needs --unitwork of a ONE-rank run with output.trace.timing")
            uo, co, b2, bd2, (p0, p1), ns2 = regions_by_finish(L, K, args.slack, args.split, args.priority, args.finish, args.finish_rate)
            df = describe(f"finish s{args.slack:g} r{args.finish}", K, L["land"], co, L["unit"], uo, L["lake_w"], L["link_from"],
                          L["link_to"], L["lake_cell"], chain_w=L["chain_w"])
            print(summary_line(df, L["lake_name"]) + f" | predicted (priority {args.priority}) {p0:.3f} s from regions, {p1:.3f} s this cut")
            print(path_line(f"finish K={K}", evaluate(L, K, lake_owner_by_cells(L, K, co), co, args)))
            if args.out:
                write_owner(args, L, K, co, uo, "finish")
        if args.whole:
            uo, co, b2, bd2, fl2, ns2 = regions(L, K, args.slack, None)
            dw = describe(f"regions s{args.slack:g} whole", K, L["land"], co, L["unit"], uo, L["lake_w"], L["link_from"],
                          L["link_to"], L["lake_cell"], chain_w=L["chain_w"])
            print(summary_line(dw, L["lake_name"]) + f" | floors: land {fl2[0]:.4f}, lake {fl2[1]:.4f}; t {b2:.4f}, used {bd2:.4f}")
        for s in args.slacks:
            uo, co, b2, bd2, fl2, ns2 = regions(L, K, s, args.split)
            d2 = describe(f"regions s{s:g} split{args.split if args.split is not None else '-'}", K, L["land"], co, L["unit"], uo, L["lake_w"], L["link_from"],
                          L["link_to"], L["lake_cell"], chain_w=L["chain_w"])
            print(summary_line(d2, L["lake_name"]) + f" | floors: land {fl2[0]:.4f}, lake {fl2[1]:.4f}; t {b2:.4f}, used {bd2:.4f}; units split by leaf {ns2}")
        for rule in args.rectangles:
            uo, co, lx, ly = rectangles(L, K, rule)
            d3 = describe(f"rectangles {rule} {len(lx)}x{len(ly)}", K, L["land"], co, L["unit"], uo, L["lake_w"],
                          L["link_from"], L["link_to"], L["lake_cell"], rect=(lx, ly), chain_w=L["chain_w"])
            print(summary_line(d3, L["lake_name"]) + f" | widths {' '.join(map(str, lx))}; heights {' '.join(map(str, ly))}")
            if L["onerank"] is not None:   # the pass over cells modeled by land cells alone, as for the regions
                print(path_line(f"rectangles {rule} K={K}", evaluate(L, K, lake_owner_by_cells(L, K, co), co, args)))
            if args.out:   # on land, for --compare against a run on rectangles (the model's own cut makes the run's)
                write_owner(args, L, K, co, uo, f"rect_{rule}")
            if args.per_rank:
                print(per_rank_table(d3))
    print(f"time: {time.process_time() - c0:.2f} s of one core (setup {L['t_setup']:.2f} s), wall {time.time() - w0:.2f} s")
    return L, results


def write_owner(args, L, K, cell_owner, unit_owner, kind="owner"):
    import rasterio
    os.makedirs(args.out, exist_ok=True)
    prof = dict(L["profile"]); prof.update(dtype="int32", count=1, nodata=-1, compress="deflate")
    with rasterio.open(os.path.join(args.out, f"{args.name}_{kind}_{K}.tif"), "w", **prof) as dst:
        dst.write(cell_owner.astype(np.int32), 1)
    with open(os.path.join(args.out, f"{args.name}_{'units' if kind == 'owner' else kind + '_units'}_{K}.tsv"), "w") as f:
        f.write("unit\trank\tland_cells\tlake_work\n")
        for u in range(L["nall"]):
            f.write(f"{u}\t{unit_owner[u]}\t{int(L['pc'][u])}\t{L['lw_all'][u]:.6f}\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""mpi_calls_report.py <prefix> <run.out> [--top N]

Reads what libmpi_calls.so (mpi_calls.c) wrote for one run, <prefix>.r<rank>.calls and <prefix>.r<rank>.sites, and the
run's own output (for the counts of evaluations and solver iterations in its SOLVETIME line of rank 0), and prints:

  COLL   one line a call site of a collective: the kind, the calls a rank made there, per evaluation and per solver
         iteration, the bytes a call, and the seconds a rank spent in it (mean over the ranks), split in two:
           wait   the time before the LAST rank arrived (the call cannot end before it; this is waiting for another
                  rank, whatever kept that rank: its own work, or the node not running it)
           own    the time after the last rank arrived: the collective's own cost
         then the own time a call (median, 99th percentile, mean), which rank arrived last most often (and how often),
         and the stack (the model's frames, innermost first).
  P2P    one line a call site of a point-to-point or completion call: calls over all ranks, per evaluation, seconds
         summed over the ranks, and the stack.
  CLASS  the collectives summed by where they are made: conv (the convergence test, waterStep and residualWater),
         anderson (SNESSolve_Anderson and the NGMRES helpers it calls), eval_barrier (the trace's barrier after each
         evaluation, TimedResidualEvaluation), residual (inside FormFunctionLocal), other (the rest).

Records are matched across the ranks by communicator and their number on it (a collective is made in the same order
on every rank of a communicator); the stacks are matched by file and offset, since libraries load at other
addresses on other ranks. Times come from one CLOCK_MONOTONIC, the same on every core of a node.
"""
import glob
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np

REC = np.dtype([("t_in", "<f8"), ("t_out", "<f8"), ("comm", "<i8"), ("site", "<i4"), ("seq", "<u4"), ("bytes", "<i4"), ("pad", "<i4")])
COLLECTIVE = {"Allreduce", "Iallreduce", "Reduce", "Barrier", "Bcast", "Gather", "Gatherv", "Scatter", "Scatterv",
              "Allgather", "Allgatherv", "Alltoall", "Alltoallv", "Scan", "Exscan", "Neighbor"}


def elf_is_exec(path, cache={}):
    if path not in cache:
        try:
            with open(path, "rb") as f:
                h = f.read(18)
            cache[path] = h[16] == 2   # e_type ET_EXEC
        except OSError:
            cache[path] = False
    return cache[path]


def frame_key(tok):
    # file@addr@base -> (file, offset in the file as addr2line wants it)
    try:
        f, a, b = tok.split("@")
        a, b = int(a, 16), int(b, 16)
    except ValueError:
        return ("?", 0)
    return (f, a if elf_is_exec(f) else a - b)


def read_sites(path):
    sites = {}
    for line in open(path):
        p = line.split()
        sid, kind, count, sec, nbytes = int(p[0]), p[1], float(p[2]), float(p[3]), float(p[4])
        sites[sid] = (kind, count, sec, nbytes, tuple(frame_key(t) for t in p[5:]))
    return sites


SYM = {}


def symbolize(frames):
    by_file = defaultdict(set)
    for f, off in frames:
        if f != "?" and (f, off) not in SYM:
            by_file[f].add(off)
    for f, offs in by_file.items():
        offs = sorted(offs)
        out = subprocess.run(["addr2line", "-f", "-C", "-e", f] + [hex(o) for o in offs], capture_output=True, text=True).stdout.split("\n")
        for i, o in enumerate(offs):
            fn = out[2 * i] if 2 * i < len(out) else "?"
            loc = out[2 * i + 1] if 2 * i + 1 < len(out) else "?"
            fn = re.sub(r"\(.*", "", fn)
            SYM[(f, o)] = (fn, os.path.basename(loc.split(" ")[0]), os.path.basename(f))


def describe(stack, model_only=True):
    parts = []
    for fr in stack:
        fn, loc, lib = SYM.get(fr, ("?", "?", "?"))
        if lib.startswith("libmpi_calls") or lib.startswith("libmpi.so"):
            continue
        if model_only and not lib.startswith("wtm") and not fn.startswith(("SNES", "Vec", "PetscSF", "DM", "KSP", "MatMult", "PetscSplit")):
            continue
        parts.append(f"{fn}[{loc}]")
    return " < ".join(parts[:7])


def klass(stack):
    names = [SYM.get(fr, ("?",))[0] for fr in stack]
    s = " ".join(names)
    if "TimedResidualEvaluation" in s and not "FormFunctionLocal" in s:
        return "eval_barrier"
    if "waterStep" in s or "residualWater" in s or "VolumeStepConverged" in s or "SNESConverged" in s:
        return "conv"
    if "FormFunctionLocal" in s:
        return "residual"
    if "SNESSolve_Anderson" in s or "SNESNGMRES" in s:
        return "anderson"
    return "other"


def main():
    prefix, runout = sys.argv[1], sys.argv[2]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 60
    counts = {}
    for line in open(runout, errors="replace"):
        if line.startswith("SOLVETIME rank=0 "):
            counts = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[0-9.eE+-]+)", line)}
    evals, its = counts.get("evals", float("nan")), counts.get("iterations", float("nan"))
    files = sorted(glob.glob(prefix + ".r*.calls"), key=lambda p: int(p.rsplit(".r", 1)[1].split(".")[0]))
    n = len(files)
    print(f"RUN {os.path.basename(prefix)}: {n} ranks; evaluations {evals:.0f}, solver iterations {its:.0f}, solves {counts.get('solves', 0):.0f}, "
          f"passes {counts.get('passes', 0):.0f}, attempts {counts.get('attempts', 0):.0f}")
    recs, sites = [], []
    for r in range(n):
        recs.append(np.fromfile(f"{prefix}.r{r}.calls", dtype=REC))
        sites.append(read_sites(f"{prefix}.r{r}.sites"))
    symbolize({fr for s in sites for v in s.values() for fr in v[4]})
    # canonical site: (kind, stack)
    canon = [{sid: (v[0], v[4]) for sid, v in s.items()} for s in sites]
    # --- collectives, matched across ranks
    # A communicator's handle is not the same number on every rank (PETSc's inner communicator is not), so the
    # communicators are matched by how many collectives each rank made on them: a count that every rank has on
    # exactly one of its communicators names the same communicator everywhere. The others are left unmatched.
    by_count = []
    for rr in recs:
        u, c = np.unique(rr["comm"], return_counts=True)
        d = defaultdict(list)
        for h, k in zip(u.tolist(), c.tolist()):
            d[k].append(h)
        by_count.append({k: v[0] for k, v in d.items() if len(v) == 1})
    shared = sorted(set.intersection(*[set(d) for d in by_count]), reverse=True)
    print(f"MATCH communicators by their count of collectives: {shared}")
    per_rank = []
    for r in range(n):
        rr = recs[r]
        cidx = {by_count[r][k]: i for i, k in enumerate(shared)}
        ci = np.array([cidx.get(int(c), -1) for c in rr["comm"]], dtype=np.int64)
        key = np.where(ci >= 0, ci * (1 << 32) + rr["seq"].astype(np.int64), -1 - np.arange(len(rr)) - r * (1 << 40))
        per_rank.append(dict(zip(key.tolist(), range(len(rr)))))
    common = set(per_rank[0])
    for d in per_rank[1:]:
        common &= set(d)
    allkeys = set().union(*per_rank)
    print(f"MATCH collectives: {len(common)} matched on all ranks, {len(allkeys) - len(common)} not (a communicator of fewer ranks, or a miscount)")
    keys = sorted(common)
    idx = np.array([[per_rank[r][k] for k in keys] for r in range(n)])
    t_in = np.array([recs[r]["t_in"][idx[r]] for r in range(n)])
    t_out = np.array([recs[r]["t_out"][idx[r]] for r in range(n)])
    site0 = [canon[0][s] for s in recs[0]["site"][idx[0]]]
    bytes0 = recs[0]["bytes"][idx[0]]
    mism = sum(1 for r in range(1, n) for j, s in enumerate(recs[r]["site"][idx[r]]) if canon[r][s][1] != site0[j][1])
    print(f"MATCH call sites differing between rank 0 and another rank at the same collective: {mism} (0: the matching holds)")
    last_in = t_in.max(axis=0)
    wait = last_in[None, :] - t_in          # [rank, call]
    own = t_out - last_in[None, :]
    late = t_in.argmax(axis=0)
    groups = defaultdict(list)
    for j, s in enumerate(site0):
        groups[s].append(j)
    rows = []
    for s, js in groups.items():
        js = np.array(js)
        own_call = own[:, js].mean(axis=0)   # a call's own time, mean over the ranks
        lc = Counter(late[js].tolist()).most_common(1)[0]
        rows.append((wait[:, js].sum() / n + own[:, js].sum() / n, s, len(js), float(bytes0[js].mean()), wait[:, js].sum() / n,
                     own[:, js].sum() / n, np.median(own_call), np.percentile(own_call, 99), own_call.mean(), lc))
    rows.sort(key=lambda x: -x[0])
    print(f"COLL {'kind':<10} {'class':<12} {'calls':>7} {'/eval':>6} {'/iter':>6} {'bytes':>6} {'s/rank':>8} {'wait':>8} {'own':>8} "
          f"{'own med us':>10} {'p99 us':>8} {'mean us':>8}  late rank (share)  stack")
    tot = defaultdict(lambda: np.zeros(3))
    for total, s, c, b, w, o, med, p99, mean, lc in rows:
        k = klass(s[1])
        tot[k] += (c, w, o)
        if len(rows) <= top or total > 0.01:
            print(f"COLL {s[0]:<10} {k:<12} {c:7d} {c / evals:6.3f} {c / its:6.3f} {b:6.0f} {total:8.3f} {w:8.3f} {o:8.3f} {1e6 * med:10.1f} "
                  f"{1e6 * p99:8.1f} {1e6 * mean:8.1f}  {lc[0]:>3} ({lc[1] / c:4.2f})  {describe(s[1])}")
    for k, (c, w, o) in sorted(tot.items(), key=lambda x: -x[1][1] - x[1][2]):
        print(f"CLASS {k:<12} calls {c:7.0f} ({c / evals:.3f} an evaluation, {c / its:.3f} an iteration); seconds a rank {w + o:8.3f} = "
              f"wait {w:8.3f} + own {o:8.3f}; own a call {1e6 * o / max(c, 1):.1f} us")
    allown = own.mean(axis=0)
    print(f"OWN every collective (mean over ranks, a call): median {1e6 * np.median(allown):.1f} us, p90 {1e6 * np.percentile(allown, 90):.1f}, "
          f"p99 {1e6 * np.percentile(allown, 99):.1f}, max {1e6 * allown.max():.1f}, mean {1e6 * allown.mean():.1f}; "
          f"calls whose own time is over 100 us: {(allown > 100e-6).sum()} of {len(allown)}, holding {allown[allown > 100e-6].sum():.3f} of {allown.sum():.3f} s")
    # --- point to point, summed over ranks by canonical site
    p2p = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in range(n):
        for sid, (kind, cnt, sec, nb, stack) in sites[r].items():
            if kind in COLLECTIVE:
                continue
            a = p2p[(kind, stack)]
            a[0] += cnt; a[1] += sec; a[2] += nb
    print(f"P2P  {'kind':<9} {'calls(all ranks)':>16} {'/eval':>7} {'s summed':>9} {'bytes/call':>10}  stack")
    for (kind, stack), (cnt, sec, nb) in sorted(p2p.items(), key=lambda x: -x[1][1])[:top]:
        print(f"P2P  {kind:<9} {cnt:16.0f} {cnt / evals:7.2f} {sec:9.3f} {nb / max(cnt, 1):10.0f}  {describe(stack)}")


if __name__ == "__main__":
    main()

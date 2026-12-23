#!/usr/bin/env python3
"""
WHAT A RANK'S TIME IN THE EXCHANGE OF THE LAKE WALK IS MADE OF, AND WHAT ANOTHER ORDER OF THE UNITS WOULD LEAVE OF IT
(results.txt, 46). Reads what a model with trial_exchange_trace.patch wrote with WTM_EXCHTRACE=<dir>:
  exchtrace_rank<r>.bin         the moments of every walk of rank r, as (tag, id, seconds on the node's steady clock)
  exchtrace_units_rank<r>.txt   U <unit> <level> <nodes> <cells> <the nodes' numbers in the landscape>
                                T <unit> <the leaf one of its nodes spills into, by the landscape's number> far|near

    exchange_trace.py <dir>

Every number printed is a sum over the walks of the run, in seconds, unless it says otherwise. The definitions:
  in the exchange   between a rank's entry into LakeParts::exchange and its leaving it (a call with no rank to send to
                    or receive from returns at once and is not counted)
  waiting           inside MPI_Probe: from the end of the sends, or of the unpacking of the message before, to the
                    moment the probe for the next rank's message returns
  the rest          packing and sending, receiving and unpacking, MPI_Waitall
WHAT THE RANK WAITED FOR, FOLLOWED UP THE CHAIN: over the span of each wait, what the awaited rank was doing: not yet in
its walk (its cells, the scatters), before its units (setup, standing water, shedding), walking a unit (by the unit's
level), packing or unpacking, after it had sent (the message on its way), or itself waiting, in which case its wait is
followed in the same way to the rank IT awaited. So every second of a wait ends on something a rank was doing.
THE ORDERS, WORKED OUT FROM THE MEASURED TIMES (each walk by itself, with that walk's own seconds for every unit, every
rank's entry into the walk and its parts before and after the units as measured; a message costs nothing):
  as built        the units by level, every rank waiting after each level for every rank that sends to it at that level.
                  Held against the measured end of each walk: what the two differ by is what this arithmetic leaves out.
  by unit         a unit is walked when the units that spill into it are done, wherever they are; what it sends on goes
                  out when it is done. A rank goes through its units in a fixed order and waits only for the next one's
                  own feeds. Two fixed orders: the present one (level by level), and the order a rank would take them
                  in if it always took, of its units that can be walked, the one with the longest chain below it (made
                  once from the mean seconds, then held through every walk).
  no rank busy    every unit starts the moment its feeds are done (as many hands as units): the chain alone
  no waiting      every rank goes through its units without waiting for anything: the busiest rank alone
The end of a walk is when its last rank leaves it: every rank waits for that one before the evaluation goes on.
"""
import glob
import heapq
import os
import sys

import numpy as np

WALK_IN, UNITS_BEGIN, UNIT_START, UNIT_END, EX_IN, EX_SENT, EX_GOT, EX_UNPACKED, EX_OUT, WALK_OUT = range(1, 11)


def load(d):
    ranks = sorted(int(os.path.basename(p)[len("exchtrace_rank"):-4]) for p in glob.glob(os.path.join(d, "exchtrace_rank*.bin")))
    R = {}
    for r in ranks:
        a = np.fromfile(os.path.join(d, f"exchtrace_rank{r}.bin"), dtype=[("tag", "i4"), ("id", "i4"), ("t", "f8")])
        starts = np.flatnonzero(a["tag"] == WALK_IN)
        W = len(starts)
        n = len(a) // W
        if len(a) != W * n:
            sys.exit(f"rank {r}: {len(a)} records are not {W} walks of one length")
        tag = a["tag"].reshape(W, n)
        idd = a["id"].reshape(W, n)
        if (tag != tag[0]).any() or (idd != idd[0]).any():
            sys.exit(f"rank {r}: the walks do not all make the same calls in the same order")
        units, targets = {}, []
        with open(os.path.join(d, f"exchtrace_units_rank{r}.txt")) as f:
            for line in f:
                p = line.split()
                if p[0] == "U":
                    units[int(p[1])] = dict(level=int(p[2]), cells=int(p[4]), nodes=[int(x) for x in p[5:]])
                else:
                    targets.append((int(p[1]), int(p[2]), p[3]))
        R[r] = dict(tag=tag[0], id=idd[0], t=a["t"].reshape(W, n).T.copy(), units=units, targets=targets, W=W)
    return R


def main():
    d = sys.argv[1]
    R = load(d)
    ranks = sorted(R)
    W = R[ranks[0]]["W"]
    for r in ranks:
        if R[r]["W"] != W:
            sys.exit(f"rank {r} made {R[r]['W']} walks, rank {ranks[0]} {W}")
    print(f"{d}: {len(ranks)} ranks, {W} walks each")

    # ---- the units of the landscape, and what spills into what ----
    unit_of_node = {}
    for r in ranks:
        for u, U in R[r]["units"].items():
            for k in U["nodes"]:
                unit_of_node[k] = (r, u)
    preds = {(r, u): set() for r in ranks for u in R[r]["units"]}
    succs = {k: set() for k in preds}
    for r in ranks:
        for u, leaf, _ in R[r]["targets"]:
            v = unit_of_node.get(leaf)
            if v is None or v == (r, u):
                continue
            preds[v].add((r, u)); succs[(r, u)].add(v)
    level = {(r, u): R[r]["units"][u]["level"] for r in ranks for u in R[r]["units"]}
    nlev = 1 + max(level.values())
    far_links = sum(1 for v in preds for p in preds[v] if p[0] != v[0])
    print(f"units {len(preds)}, levels {nlev}, links between units {sum(len(s) for s in succs.values())}, of them between ranks {far_links}")

    # ---- each rank's walk as spans: (kind, key, start[W], end[W]) ----
    T = {}
    for r in ranks:
        tag, idd, t = R[r]["tag"], R[r]["id"], R[r]["t"]
        n = len(tag)
        spans, waits, calls = [], [], []
        lvl = None
        ustart = {}
        dur = {}
        t_ub = None
        for i in range(n):
            g, x = tag[i], idd[i]
            if g == UNITS_BEGIN:
                spans.append(("before_units", None, t[0], t[i])); t_ub = t[i]
            elif g == UNIT_START:
                ustart[x] = t[i]
            elif g == UNIT_END:
                spans.append(("unit", x, ustart[x], t[i])); dur[x] = t[i] - ustart[x]
            elif g == EX_IN:
                lvl = x; calls.append([x, t[i], None])
            elif g == EX_SENT:
                spans.append(("traffic", lvl, t[i - 1], t[i]))
            elif g == EX_GOT:
                waits.append((lvl, x, t[i - 1], t[i]))       # (level, awaited rank, from, to)
            elif g == EX_UNPACKED:
                spans.append(("traffic", lvl, t[i - 1], t[i]))
            elif g == EX_OUT:
                spans.append(("traffic", lvl, t[i - 1], t[i])); calls[-1][2] = t[i]
        # the moment this rank had sent its messages of a level (EX_SENT), by level
        sent = {idd[i]: t[i] for i in range(n) if tag[i] == EX_SENT}
        last_before_out = t[n - 2] if n >= 2 else t[0]
        # the end part: after the last unit or exchange, to WALK_OUT
        T[r] = dict(spans=spans, waits=waits, calls=calls, sent=sent, t_in=t[0], t_out=t[n - 1], t_ub=t_ub, dur=dur,
                    end_part=t[n - 1] - last_before_out)

    # ---- (1) the exchange, by rank: waiting and the rest ----
    print("\n(1) IN THE EXCHANGE, BY RANK [s, summed over the walks]: in the exchange = waiting + the rest; and the rank's units, its walk from entry to leaving")
    print("rank  units  in_exchange  waiting  rest | units'_seconds  whole_walk | waiting by level")
    tot_w = tot_x = 0.0
    wait_rank = {}
    for r in ranks:
        X = sum(float((c[2] - c[1]).sum()) for c in T[r]["calls"])
        wl = {}
        for (l, s, a, b) in T[r]["waits"]:
            wl[l] = wl.get(l, 0.0) + float((b - a).sum())
        Wt = sum(wl.values())
        wait_rank[r] = Wt
        tot_w += Wt; tot_x += X
        us = sum(float(v.sum()) for v in T[r]["dur"].values())
        print(f"{r:4d}  {len(R[r]['units']):5d}  {X:11.3f}  {Wt:7.3f}  {X - Wt:4.3f} | {us:14.3f}  {float((T[r]['t_out'] - T[r]['t_in']).sum()):10.3f} | "
              + " ".join(f"{l}:{v:.3f}" for l, v in sorted(wl.items())))
    print(f"all ranks: in the exchange {tot_x:.3f}, waiting {tot_w:.3f} ({100 * tot_w / max(tot_x, 1e-300):.1f} %), the rest {tot_x - tot_w:.3f}")

    # ---- (2) who waits for whom ----
    print("\n(2) THE TEN LONGEST WAITS [s]: the rank that waits, the level, the rank awaited")
    allw = sorted(((float((b - a).sum()), r, l, s) for r in ranks for (l, s, a, b) in T[r]["waits"]), reverse=True)
    for w, r, l, s in allw[:10]:
        print(f"  rank {r} at level {l} for rank {s}: {w:.3f}")

    # ---- (3) what the awaited rank was doing, followed up the chain ----
    def attribute(s, l, a, b, out, depth=0):
        """Over [a, b] (arrays over the walks; empty where b <= a), what rank s was doing; s is awaited for level l."""
        live = b > a
        if not live.any():
            return
        ts = T[s]
        sent = ts["sent"].get(l)
        if sent is not None:                                   # after it had sent: the message on its way
            o = np.clip(b - np.maximum(a, sent), 0.0, None) * live
            out["after it had sent"] = out.get("after it had sent", 0.0) + float(o.sum())
            b = np.minimum(b, sent)
        o = np.clip(np.minimum(b, ts["t_in"]) - a, 0.0, None)
        out["not yet in its walk"] = out.get("not yet in its walk", 0.0) + float(o.sum())
        for kind, key, s0, s1 in ts["spans"]:
            o = np.clip(np.minimum(b, s1) - np.maximum(a, s0), 0.0, None)
            tot = float(o.sum())
            if tot <= 0.0:
                continue
            if kind == "unit":
                name = f"walking a unit of level {R[s]['units'][key]['level']}"
            elif kind == "before_units":
                name = "before its units (setup, standing water, shedding)"
            else:
                name = "packing, sending, receiving, unpacking"
            out[name] = out.get(name, 0.0) + tot
        for (l2, s2, w0, w1) in ts["waits"]:
            a2, b2 = np.maximum(a, w0), np.minimum(b, w1)
            if (b2 > a2).any():
                attribute(s2, l2, a2, np.maximum(b2, a2), out, depth + 1)

    def show(title, who):
        out = {}
        total = 0.0
        for r in who:
            for (l, s, a, b) in T[r]["waits"]:
                total += float((b - a).sum())
                attribute(s, l, a, b, out)
        print(title + f" (waiting {total:.3f} s; accounted for {sum(out.values()):.3f} s)")
        for k, v in sorted(out.items(), key=lambda kv: -kv[1]):
            print(f"    {v:9.3f} s  {100 * v / max(total, 1e-300):5.1f} %  {k}")

    busiest = sorted(ranks, key=lambda r: -wait_rank[r])
    print("\n(3) WHAT THE AWAITED RANKS WERE DOING WHILE A RANK WAITED, followed up the chain to a rank that was not itself waiting")
    for r in busiest[:3]:
        show(f"  rank {r}", [r])
    show("  all ranks", ranks)

    # ---- (4) the orders ----
    keys = sorted(preds)
    idx = {k: i for i, k in enumerate(keys)}
    D = np.empty((len(keys), W))
    for k in keys:
        D[idx[k]] = T[k[0]]["dur"][k[1]]
    Dm = D.mean(axis=1)
    measured_end = np.max(np.stack([T[r]["t_out"] for r in ranks]), axis=0)
    first_in = np.min(np.stack([T[r]["t_in"] for r in ranks]), axis=0)
    # a rank's start of its units, as measured; a rank with no unit has none
    ub = {r: (T[r]["t_ub"] if T[r]["t_ub"] is not None else T[r]["t_in"]) for r in ranks}
    endp = {r: T[r]["end_part"] for r in ranks}
    own = {r: sorted(u for (q, u) in keys if q == r) for r in ranks}     # the present order: the unit's number

    # who sends to whom at each level (as LakeParts::build makes it)
    recv = {(r, l): set() for r in ranks for l in range(nlev)}
    takes_part = set()
    for v in keys:
        for p in preds[v]:
            if p[0] != v[0]:
                recv[(v[0], level[p])].add(p[0]); takes_part.add((v[0], level[p])); takes_part.add((p[0], level[p]))

    def as_built():
        t = {r: ub[r].copy() for r in ranks}
        for l in range(nlev):
            for r in ranks:
                for u in own[r]:
                    if level[(r, u)] == l:
                        t[r] = t[r] + D[idx[(r, u)]]
            sent = {r: t[r].copy() for r in ranks}
            for r in ranks:
                for s in recv[(r, l)]:
                    t[r] = np.maximum(t[r], sent[s])
        return {r: t[r] + endp[r] for r in ranks}

    def by_unit(order):
        """order: every unit of the landscape, each after all that spill into it; a rank takes its own in that order."""
        t = {r: ub[r].copy() for r in ranks}
        end = {}
        for k in order:
            s = t[k[0]]
            for p in preds[k]:
                if p[0] != k[0]:
                    s = np.maximum(s, end[p])
            end[k] = s + D[idx[k]]
            t[k[0]] = end[k]
        return {r: t[r] + endp[r] for r in ranks}

    def no_rank_busy():
        order = topo()
        end = {}
        last = {r: ub[r].copy() for r in ranks}
        for k in order:
            s = ub[k[0]]
            for p in preds[k]:
                s = np.maximum(s, end[p])
            end[k] = s + D[idx[k]]
            last[k[0]] = np.maximum(last[k[0]], end[k])
        return {r: last[r] + endp[r] for r in ranks}

    def no_waiting():
        return {r: ub[r] + sum(D[idx[(r, u)]] for u in own[r]) + endp[r] if own[r] else ub[r] + endp[r] for r in ranks}

    def topo():
        left = {k: len(preds[k]) for k in keys}
        ready = [k for k in keys if left[k] == 0]
        order = []
        while ready:
            k = ready.pop(); order.append(k)
            for v in succs[k]:
                left[v] -= 1
                if left[v] == 0:
                    ready.append(v)
        if len(order) != len(keys):
            sys.exit("the units' links make a ring")
        return order

    def present_order():
        # level by level, each rank's units in their own order: a valid order (a link never goes down a level)
        return sorted(keys, key=lambda k: (level[k], k[0], k[1]))

    def greedy_order(priority):
        """Each rank always takes, of its units whose feeds are done, the one `priority` puts first; mean seconds."""
        ubm = {r: float(ub[r].mean() - first_in.mean()) for r in ranks}
        left = {k: len(preds[k]) for k in keys}
        avail = {k: 0.0 for k in keys}
        ready = {r: [] for r in ranks}
        for k in keys:
            if left[k] == 0:
                heapq.heappush(ready[k[0]], (priority(k), k))
        free = dict(ubm)
        events = [(ubm[r], r) for r in ranks]
        heapq.heapify(events)
        pending = {r: [] for r in ranks}                      # units whose feeds are done, but only from a later moment
        order = []
        busy_until = dict(ubm)
        while events:
            now, r = heapq.heappop(events)
            if now < busy_until[r] - 1e-15:
                continue
            still = []
            for (ta, k) in pending[r]:
                if ta <= now:
                    heapq.heappush(ready[r], (priority(k), k))
                else:
                    still.append((ta, k))
            pending[r] = still
            if not ready[r]:
                if pending[r]:
                    heapq.heappush(events, (min(ta for ta, _ in pending[r]), r))
                continue
            _, k = heapq.heappop(ready[r])
            e = now + Dm[idx[k]]
            busy_until[r] = e
            order.append((now, len(order), k))
            heapq.heappush(events, (e, r))
            for v in succs[k]:
                left[v] -= 1
                avail[v] = max(avail[v], e)
                if left[v] == 0:
                    pending[v[0]].append((avail[v], v))
                    heapq.heappush(events, (max(avail[v], busy_until[v[0]]), v[0]))
        if len(order) != len(keys):
            sys.exit(f"the greedy order placed {len(order)} of {len(keys)} units")
        return [k for _, _, k in sorted(order)]

    below = {}
    for k in reversed(topo()):
        below[k] = Dm[idx[k]] + max((below[v] for v in succs[k]), default=0.0)

    def report(name, out):
        end = np.max(np.stack([out[r] for r in ranks]), axis=0)
        last = np.argmax(np.stack([out[r] for r in ranks]), axis=0)
        most = np.bincount(last, minlength=len(ranks))
        b = int(np.argmax(most))
        idle = {r: float((out[r] - endp[r] - ub[r]).sum() - sum(float(D[idx[(r, u)]].sum()) for u in own[r])) for r in ranks}
        worst = max(idle, key=lambda r: idle[r])
        print(f"  {name:34s} {float((end - first_in).sum()):9.3f}   {float((end - measured_end).sum()):+9.3f}   rank {ranks[b]} in {100 * most[b] / W:.0f} % of the walks   "
              f"{sum(idle.values()):9.3f}   rank {worst}: {idle[worst]:.3f}")

    print("\n(4) THE ORDERS [s, summed over the walks]. 'walk': from the first rank's entry to the last rank's leaving; 'against measured': the same less the")
    print("    measured; 'last': the rank that most often leaves last; 'waited': the seconds all ranks stand between units, and the rank that stands longest")
    print(f"  {'order':34s} {'walk':>9s}   {'against measured':>9s}   last   waited (all ranks)   most")
    print(f"  {'measured':34s} {float((measured_end - first_in).sum()):9.3f}   {0.0:+9.3f}")
    report("as built (worked out)", as_built())
    report("by unit, the present order", by_unit(present_order()))
    report("by unit, longest chain below first", by_unit(greedy_order(lambda k: -below[k])))
    report("by unit, first come (unit number)", by_unit(greedy_order(lambda k: (level[k], k[1]))))
    report("no rank busy (the chain alone)", no_rank_busy())
    report("no waiting (the busiest rank alone)", no_waiting())
    print(f"  the units' seconds, all ranks: {float(D.sum()):.3f}; the rank with most: "
          + max(((sum(float(D[idx[(r, u)]].sum()) for u in own[r]), r) for r in ranks), key=lambda x: x[0]).__repr__())
    print(f"  the longest chain of units by their mean seconds, a walk: {max(below.values()):.6f} s; times {W} walks: {max(below.values()) * W:.3f} s")
    # the entry into the walk: how far apart the ranks enter
    tin = np.stack([T[r]["t_in"] for r in ranks])
    print(f"  the ranks' entry into the walk: last less first, summed over the walks: {float((tin.max(axis=0) - tin.min(axis=0)).sum()):.3f} s; "
          f"the rank that most often enters last: rank {ranks[int(np.argmax(np.bincount(np.argmax(tin, axis=0), minlength=len(ranks))))]}")


if __name__ == "__main__":
    main()

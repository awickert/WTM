#!/usr/bin/env python3
"""WHAT BOUNDS THE CHAIN IN A RUN ON SEVERAL RANKS: ITS OWN WORK, OR THE HAND-OFF? (2026-12-26, the chain floor.)

From ONE run on several ranks with output.trace.timing (RANKTIME, EFSMTIME, EFSMUNIT lines; WALKTIME and UNITWORK in runs before 2026-12-26) and its owner map:
the extended FSM as a pipe is worked out again (partition.evaluation_pipe's rules: a rank runs the ready unit of highest
priority, the model's: the longest chain of LAKES downstream, src/extended_fsm_parts.hpp; never interrupted) with THAT
run's own numbers, per evaluation (the run's sums over its evaluations, divided by them):
  each unit's seconds     the run's EFSMUNIT (matched to the network by rank and the rank's own index,
                          partition.local_unit_order, checked by lakes, leaves and cells)
  a rank's start of units RANKTIME cells + lake_in + EFSMTIME setup + start + standing + shedding
  after its units         EFSMTIME end
and a hand-off of `lat` seconds on every record that crosses to another rank. What the run measured for the same
span, a rank's end of the extended FSM, is RANKTIME cells + lake_in + efsm + exchange. Printed for each lat: the latest
rank's modeled end against the measured, the correlation over ranks, and the modeled critical path (the units
whose ends set the latest rank's end, followed back) with its work, its waits and its crossings.
A MODEL: evaluations are taken as alike (a sum of maxima is taken as the maximum of sums); every gap it leaves
against the measured is the hand-off, OR the evaluations differing, OR both. Only a trace separates them.

Usage:
  python3 chain_wait.py --network DIR --mask TIF --unitwork ONE_RANK_OUT --run OUT --owner TIF [--lat 0 1e-5 ...]
"""

import argparse
import contextlib
import heapq
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402
from chain_table import owners, unitwork_rows  # noqa: E402


def lines(path, *tags):
    """{rank: {field: value}} of the lines with any of these tags (a tag renamed on 2026-12-26: give the new and the old)."""
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(tuple(t + " rank=" for t in tags)):
                kv = P.efsm_field(dict(q.split("=") for q in line.split()[1:]))   # RANKTIME: `walk` before 2026-12-26
                out[int(kv["rank"])] = {k: float(v) for k, v in kv.items()}
    return out


def pipe(L, uo, sec, t0, after, pr_key, outs, need0, lat, K):
    """The discrete-event pipe. Returns start, finish by unit, the end of each rank's extended FSM, and by unit the unit
    whose record last released it (or -1: released by its own rank being free, or ready at the start)."""
    nl = L["nunits"]
    need = need0.copy()
    ready = [[] for _ in range(K)]
    for u in range(nl):
        if need[u] == 0:
            heapq.heappush(ready[uo[u]], (pr_key(u), u))
    busy = np.zeros(K, dtype=bool)
    free_at = t0.copy()
    start, finish = np.full(nl, np.nan), np.full(nl, np.nan)
    arrive = np.zeros(nl)            # when the last record a unit needs arrived
    last_from = np.full(nl, -1)
    ev = [(float(t0[r]), 1, r) for r in range(K)]
    heapq.heapify(ev)
    while ev:
        t, kind, x = heapq.heappop(ev)
        if kind == 0:
            u = x
            r = uo[u]
            finish[u] = t
            busy[r] = False
            free_at[r] = t
            for v in outs[u]:
                ta = t + (lat if uo[v] != r else 0.0)
                if ta >= arrive[v]:
                    arrive[v] = ta; last_from[v] = u
                need[v] -= 1
                if need[v] == 0:
                    heapq.heappush(ev, (arrive[v], 2, int(v)))
            heapq.heappush(ev, (t, 1, int(r)))
        elif kind == 2:
            v = x
            heapq.heappush(ready[uo[v]], (pr_key(v), v))
            heapq.heappush(ev, (t, 1, int(uo[v])))
        else:
            r = x
            if busy[r] or not ready[r] or t < free_at[r]:
                continue
            _, u = heapq.heappop(ready[r])
            start[u] = t
            busy[r] = True
            heapq.heappush(ev, (t + sec[u], 0, int(u)))
    efsm_end = t0.copy()
    np.maximum.at(efsm_end, uo, finish)
    return start, finish, efsm_end + after, arrive, last_from


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", required=True, help="the ONE-rank run (for the network's units and the chain)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--lat", type=float, nargs="+", default=[0.0, 5e-6, 2e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4])
    ap.add_argument("--scale", type=float, nargs="*", default=[],
                    help="also: the run with the chain's largest unit's seconds times each of these (lat 0)")
    args = ap.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.unitwork, name="chain"))
    nl = L["nunits"]
    K, co, uo_all = owners(L, args.owner)
    uo = uo_all[:nl]
    rt, wt = lines(args.run, "RANKTIME"), lines(args.run, "EFSMTIME", "WALKTIME")
    E = rt[0]["evaluations"]
    lev = P.unit_levels(uo_all, L["link_from"], L["link_to"], nl)
    place = P.local_unit_order(L, uo_all, lev)
    rw = unitwork_rows(args.run)
    sec = np.zeros(nl)
    bad = 0
    for u in range(nl):
        r = L["units"][u]
        q = rw.get((int(uo[u]), int(place[u])))
        if q is None or (q["lakes"], q["leaves"], q["cells"]) != (r["nodes"], r["leaves"], r["cells"]):
            bad += 1
            continue
        sec[u] = q["seconds"] / E
    if bad:
        raise SystemExit(f"{bad} of {nl} units of the run not matched")
    t0 = np.array([(rt[r]["cells"] + rt[r]["lake_in"] + wt[r]["setup"] + wt[r]["start"] + wt[r]["standing"] + wt[r]["shedding"]) / E
                   for r in range(K)])
    after = np.array([wt[r]["end"] / E for r in range(K)])
    meas = np.array([(rt[r]["cells"] + rt[r]["lake_in"] + rt[r]["efsm"] + rt[r]["exchange"]) / E for r in range(K)])
    own = np.bincount(uo, weights=sec, minlength=K)
    print(f"RUN {os.path.basename(args.run)}: {K} ranks, {E:.0f} evaluations; all {nl} units matched; per evaluation, ms:")
    print("RANK  r  start_units  units_own  after  measured_end_of_efsm  exchange  lake_out  residual")
    for r in range(K):
        print(f"RANK {r:2d} {1e3 * t0[r]:11.3f} {1e3 * own[r]:10.3f} {1e3 * after[r]:6.3f} {1e3 * meas[r]:20.3f} "
              f"{1e3 * rt[r]['exchange'] / E:9.3f} {1e3 * rt[r]['lake_out'] / E:9.3f} {1e3 * rt[r]['residual'] / E:9.3f}")
    pr = P.unit_priority(L, "lakes")
    key = lambda u: (-pr[u], place[u])
    lf, lt = L["link_from"], L["link_to"]
    keep = (lf < nl) & (lt < nl) & (lf != lt)
    outs = [[] for _ in range(nl)]
    need0 = np.zeros(nl, dtype=np.int64)
    for f, t in sorted(set(zip(lf[keep].tolist(), lt[keep].tolist()))):
        outs[f].append(t); need0[t] += 1
    chain = S.chain_path(L, L["chain_w"])
    print(f"CHAIN (by the one-rank seconds) in this run's own seconds: {1e3 * sec[chain].sum():.3f} ms per evaluation, "
          f"{len(chain)} units, crossings {sum(uo[a] != uo[b] for a, b in zip(chain[:-1], chain[1:]))}")
    lr = int(np.argmax(meas))
    print(f"MEASURED latest end of the extended FSM: rank {lr}, {1e3 * meas[lr]:.3f} ms per evaluation")

    def report(tag, s, lat):
        start, finish, end, arrive, last_from = pipe(L, uo, s, t0, after, key, outs, need0, lat, K)
        r = int(np.argmax(end))
        # the critical path, followed back from the latest rank's last unit
        mine = np.flatnonzero(uo == r)
        u = int(mine[np.argmax(finish[mine])]) if len(mine) else -1
        work = 0.0
        cross = onrank = 0
        path = []
        while u >= 0:
            # what set u's start: the record that released it (it started the moment that arrived), or else the
            # unit before it on its rank (it started the moment that ended), or else its rank's start of units
            path.append(u)
            work += s[u]
            ru = uo[u]
            if last_from[u] >= 0 and abs(start[u] - arrive[u]) < 1e-12:
                v = int(last_from[u])
                cross += int(uo[v] != ru)
                u = v
                continue
            same = np.flatnonzero((uo == ru) & (np.abs(finish - start[u]) < 1e-12))
            same = [v for v in same if v != u]
            if same:
                onrank += 1
                u = int(same[0])
            else:
                break
        c = np.corrcoef(end, meas)[0, 1]
        print(f"MODEL {tag:<26} lat {1e6 * lat:7.1f} us: latest rank {r:2d} end {1e3 * end[r]:7.3f} ms (measured latest "
              f"{1e3 * meas.max():.3f}; modeled/measured {end.max() / meas.max():.3f}); corr over ranks {c:.3f}; its critical "
              f"path: {len(path)} units ({sum(1 for u in path if u in chain_set)} on the chain), work {1e3 * work:.3f} ms, crossings {cross}, "
              f"queued behind its rank's own units {onrank}, begins at rank {uo[path[-1]]}'s start of units "
              f"{1e3 * t0[uo[path[-1]]]:.3f} ms; largest unit on it {1e3 * max(s[u] for u in path):.3f} ms")
        return end

    chain_set = set(int(u) for u in chain)

    for lat in args.lat:
        report("run's own seconds", sec, lat)
    big = chain[int(np.argmax(sec[chain]))]
    for f in args.scale:
        s2 = sec.copy(); s2[big] *= f
        report(f"largest chain unit x{f:g}", s2, 0.0)
    s3 = sec.copy(); s3[chain] = 0.0
    report("chain units free", s3, 0.0)


if __name__ == "__main__":
    main()

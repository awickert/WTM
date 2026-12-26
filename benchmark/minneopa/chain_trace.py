#!/usr/bin/env python3
"""WHAT SETS THE END OF THE EXTENDED FSM'S WALK, EVALUATION BY EVALUATION, FROM A TRACE (2026-12-26, the chain floor).

Reads what a model with trial_chain_trace.patch wrote with WTM_CHAINTRACE=<dir>: chaintrace_rank<r>.bin, records
(tag, id, seconds on the node's steady clock). Each rank's records are cut into evaluations at RESID_IN; every rank
makes the same evaluations. A rank's units are matched to the network's by partition.local_unit_order (rank, the
rank's own index), so that the units of the one-rank chain (suggest_ranks.chain_path on its UNITWORK) are known.

THE CRITICAL PATH OF AN EVALUATION, measured. It ends where the latest rank's units end (UNITS_END: the walk's last
unit and the pipe's finish). Followed back from that rank's last unit, a unit's start was set by:
  a record          the rank waited (a WAIT span ends between the unit before it and its start): the last record it
                    got before the start released it. The record is matched to its POST on the sending rank (the k-th
                    message from s to r in the evaluation is the k-th that r probed from s: MPI keeps their order),
                    and the path goes on from the unit the sender walked just before that post. The hop is split:
                    post (sender's unit end to its post), flight (post to the receiver's probe return), unpack (probe
                    return to the record's end of unpacking), choose (from there to the unit's start).
  its own rank      no wait: the unit before it on its rank ended, and the rank took it next (queued). The gap is
                    choose. A unit queued behind one NOT on the chain is the order's cost.
  the rank's head   its first unit: the rank's time from entering the residual to that unit (ghost exchange, its
                    cells, the lake fields in, the walk's setup and standing water), plus how late that rank entered
                    the evaluation after the first rank did (entry skew).
Every second of the span from the first rank's entry into the evaluation to the latest rank's UNITS_END lands in one
of: entry skew, head (ghosts, cells, lake_in, setup), unit work (chain units / others), choose, post, flight,
unpack, after-units (the last unit's end to UNITS_END). Printed as sums over the evaluations, seconds; checked to add
up to the span.
THE CHAIN'S OWN HOPS: for every crossing of the one-rank chain, in every evaluation, from the sending unit's end to
the receiving unit's start, split by what the receiving rank was doing when the record was posted: not yet at its
units (head), walking another unit (busy), or waiting (idle).

Usage:
  chain_trace.py --trace DIR --network DIR --mask TIF --unitwork ONE_RANK_OUT --owner TIF
"""
import argparse
import contextlib
import glob
import io
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "region_partition"))
import partition as P  # noqa: E402
import suggest_ranks as S  # noqa: E402

(RESID_IN, GHOSTS_DONE, CELLS_DONE, LAKE_IN_DONE, UNITS_BEGIN, UNIT_START, UNIT_END, POST, MSG_SIZE, PROBED, GOT,
 WAIT_IN, WAIT_OUT, FINISH_IN, FINISH_OUT, UNITS_END, LAKE_OUT_DONE, RESID_OUT, UNIT_FEED) = range(1, 20)
REC = np.dtype([("tag", "<i4"), ("id", "<i4"), ("t", "<f8")])


class Eval:
    """One rank's records of one evaluation."""
    __slots__ = ("t", "units", "posts", "probes", "waits", "first", "feeds")

    def __init__(self, recs):
        self.t = {}
        self.units = []          # (local unit, start, end)
        self.posts = []          # (dest, time, size, local unit before it or -1 in finish)
        self.probes = []         # (src, probed, got)
        self.waits = []          # (in, out)
        self.feeds = {}          # local unit: the rate changes and lumps sent to its leaves (UNIT_FEED, patch v2)
        last_unit, in_finish, open_unit, wi = -1, False, None, None
        for tag, i, t in recs:
            if tag in (RESID_IN, GHOSTS_DONE, CELLS_DONE, LAKE_IN_DONE, UNITS_BEGIN, UNITS_END, LAKE_OUT_DONE, RESID_OUT):
                self.t.setdefault(tag, t)
            elif tag == UNIT_START:
                open_unit = (i, t)
            elif tag == UNIT_FEED:
                self.feeds[open_unit[0]] = i
            elif tag == UNIT_END:
                self.units.append((i, open_unit[1], t)); last_unit = i; open_unit = None
            elif tag == POST:
                self.posts.append([i, t, 0, -1 if in_finish else last_unit])
            elif tag == MSG_SIZE:
                self.posts[-1][2] = i
            elif tag == PROBED:
                self.probes.append([i, t, t])
            elif tag == GOT:
                self.probes[-1][2] = t
            elif tag == WAIT_IN:
                wi = t
            elif tag == WAIT_OUT:
                self.waits.append((wi, t))
            elif tag == FINISH_IN:
                in_finish = True
            elif tag == FINISH_OUT:
                in_finish = False


def read_rank(path):
    a = np.fromfile(path, dtype=REC)
    cut = np.flatnonzero(a["tag"] == RESID_IN)
    out = []
    for j, s in enumerate(cut):
        e = cut[j + 1] if j + 1 < len(cut) else len(a)
        out.append(Eval([(int(x["tag"]), int(x["id"]), float(x["t"])) for x in a[s:e]]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", required=True)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(args.trace, "chaintrace_rank*.bin")), key=lambda p: int(p.split("rank")[-1][:-4]))
    K = len(files)
    ev = [read_rank(f) for f in files]
    nE = {len(e) for e in ev}
    if len(nE) != 1:
        raise SystemExit(f"ranks differ in their evaluations: {sorted(nE)}")
    nE = nE.pop()
    # the network's units, the chain, and each rank's own index of them
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=args.unitwork, name="trace"))
    import rasterio
    with rasterio.open(args.owner) as src:
        own = src.read(1).astype(np.int64)
    co = np.where(L["land"], own, -1)
    uo_all = P.lake_owner_by_cells(L, K, co)
    nl = L["nunits"]
    uo = uo_all[:nl]
    lev = P.unit_levels(uo_all, L["link_from"], L["link_to"], nl)
    place = P.local_unit_order(L, uo_all, lev)
    glob_of = {(int(uo[u]), int(place[u])): u for u in range(nl)}
    chain = S.chain_path(L, L["chain_w"])
    on_chain = np.zeros(nl, dtype=bool); on_chain[chain] = True
    E1 = L["onerank"]["evaluations"]
    print(f"TRACE {args.trace}: {K} ranks, {nE} evaluations; the one-rank chain {len(chain)} units, "
          f"{1e3 * L['chain_w'][chain].sum() / E1:.3f} ms per evaluation there")
    sizes = np.array([p[2] for e in ev for x in e for p in x.posts], dtype=float)
    if len(sizes):
        print(f"MESSAGES {len(sizes)} posts, doubles per message: median {np.median(sizes):.0f}, 99th percentile "
              f"{np.percentile(sizes, 99):.0f}, largest {sizes.max():.0f} ({8 * sizes.max():.0f} bytes)")
    parts = defaultdict(float)
    path_units = path_chain = 0
    latest_rank = np.zeros(K, dtype=np.int64)
    hop_stats = defaultdict(lambda: defaultdict(float))     # (from, to) -> what
    unit_meas = defaultdict(float)
    unit_feed = defaultdict(float)
    for e in range(nE):
        R = [ev[r][e] for r in range(K)]
        for r, x in enumerate(R):
            for (lu, s, t) in x.units:
                unit_meas[glob_of[(r, lu)]] += t - s
            for lu, f in x.feeds.items():
                unit_feed[glob_of[(r, lu)]] += f
        t_first = min(x.t[RESID_IN] for x in R)
        ends = np.array([x.t.get(UNITS_END, x.t.get(LAKE_OUT_DONE, x.t[RESID_IN])) for x in R])
        rr = int(np.argmax(ends))
        latest_rank[rr] += 1
        span = ends[rr] - t_first
        parts["span"] += span
        # message matching: k-th post s->d <-> k-th probe at d from s
        post_of = {}
        cnt = defaultdict(int)
        for s, x in enumerate(R):
            for p in x.posts:
                post_of[(s, p[0], cnt[(s, p[0])])] = p; cnt[(s, p[0])] += 1
        probe_k = {}
        cnt = defaultdict(int)
        for d, x in enumerate(R):
            for q in x.probes:
                probe_k[(d, id(q))] = cnt[(d, q[0])]; cnt[(d, q[0])] += 1
        # follow back
        x = R[rr]
        if not x.units:
            parts["head_no_units"] += span; continue
        k = len(x.units) - 1
        r = rr
        parts["after_units"] += ends[rr] - x.units[k][2]
        acc = 0.0
        acc += ends[rr] - x.units[k][2]
        while True:
            x = R[r]
            lu, s0, t1 = x.units[k]
            g = glob_of[(r, lu)]
            w = t1 - s0
            parts["work_chain" if on_chain[g] else "work_other"] += w; acc += w
            path_units += 1; path_chain += int(on_chain[g])
            prev_end = x.units[k - 1][2] if k > 0 else None
            lo = prev_end if prev_end is not None else x.t.get(UNITS_BEGIN, x.t[RESID_IN])
            waited = any(wo > lo and wo <= s0 + 1e-12 for (wi, wo) in x.waits)
            if waited:
                got = [q for q in x.probes if lo <= q[2] <= s0 + 1e-12]
                q = got[-1]
                p = post_of[(q[0], r, probe_k[(r, id(q))])]
                parts["choose"] += s0 - q[2]; parts["unpack"] += q[2] - q[1]; parts["flight"] += q[1] - p[1]
                acc += s0 - p[1]
                sx = R[q[0]]
                if p[3] < 0:
                    parts["sender_in_finish"] += 1
                    # the sender was in finish: from its last unit's end
                    ku = len(sx.units) - 1
                else:
                    ku = max(i for i, uu in enumerate(sx.units) if uu[0] == p[3] and uu[2] <= p[1] + 1e-12)
                parts["post"] += p[1] - sx.units[ku][2]; acc += p[1] - sx.units[ku][2]
                parts["crossings"] += 1
                r, k = q[0], ku
                continue
            if k > 0:
                parts["choose"] += s0 - prev_end; acc += s0 - prev_end
                parts["queued_behind_other" if not on_chain[glob_of[(r, x.units[k - 1][0])]] else "queued_behind_chain"] += 1
                k -= 1
                continue
            # the head of the path
            t_in = x.t[RESID_IN]
            parts["entry_skew"] += t_in - t_first
            parts["head_ghosts"] += x.t[GHOSTS_DONE] - t_in
            parts["head_cells"] += x.t[CELLS_DONE] - x.t[GHOSTS_DONE]
            parts["head_lake_in"] += x.t[LAKE_IN_DONE] - x.t[CELLS_DONE]
            parts["head_setup"] += s0 - x.t[LAKE_IN_DONE]
            parts[f"head_rank_{r}"] += 1
            acc += s0 - t_first
            break
        parts["unaccounted"] += span - acc
        # the chain's own crossing hops
        for a, b in zip(chain[:-1], chain[1:]):
            ra, rb = int(uo[a]), int(uo[b])
            if ra == rb:
                continue
            xa, xb = R[ra], R[rb]
            ua = [u for u in xa.units if u[0] == place[a]]
            ub = [u for u in xb.units if u[0] == place[b]]
            if not ua or not ub:
                continue
            ta, sb = ua[0][2], ub[0][1]
            posts = [p for p in xa.posts if p[0] == rb and p[3] == place[a]]
            tp = posts[0][1] if posts else ta
            h = hop_stats[(int(a), int(b))]
            h["n"] += 1; h["delay"] += sb - ta; h["post"] += tp - ta
            first_unit = xb.units[0][1] if xb.units else sb
            if tp < first_unit:
                h["receiver_head"] += 1; h["delay_head"] += sb - ta
            elif any(u[1] <= tp < u[2] for u in xb.units):
                h["receiver_busy"] += 1; h["delay_busy"] += sb - ta
            else:
                h["receiver_idle"] += 1; h["delay_idle"] += sb - ta
    print(f"LATEST rank (by UNITS_END), evaluations: " + ", ".join(f"{r}: {n}" for r, n in enumerate(latest_rank) if n))
    names = ["entry_skew", "head_ghosts", "head_cells", "head_lake_in", "head_setup", "work_chain", "work_other", "choose",
             "post", "flight", "unpack", "after_units", "unaccounted"]
    tot = parts["span"]
    print(f"PATH span (first rank's entry to the latest rank's UNITS_END) summed over evaluations {tot:.3f} s = "
          f"{1e3 * tot / nE:.3f} ms per evaluation; its parts:")
    for n in names:
        print(f"PATH {n:<14} {parts[n]:9.3f} s  {1e3 * parts[n] / nE:7.3f} ms/eval  {parts[n] / tot:6.3f}")
    print(f"PATH units on it {path_units / nE:.1f} per evaluation, of them on the one-rank chain {path_chain / nE:.1f}; "
          f"crossings {parts['crossings'] / nE:.2f} per evaluation (sender in its finish {parts['sender_in_finish']:.0f} times); "
          f"queued behind a unit not on the chain {parts['queued_behind_other'] / nE:.1f}, behind a chain unit "
          f"{parts['queued_behind_chain'] / nE:.1f} per evaluation; heads: "
          + ", ".join(f"rank {k[10:]} {v:.0f}" for k, v in sorted(parts.items()) if k.startswith("head_rank_")))
    print("HOP the one-rank chain's crossings, ms per evaluation (mean over evaluations): sender unit -> receiver unit, "
          "ranks, delay (end to start), post, and the delay by what the receiver was doing at the post: n, mean ms")
    for (a, b), h in hop_stats.items():
        n = h["n"]
        line = (f"HOP {a:5d} -> {b:5d}  r{int(uo[a]):2d} -> r{int(uo[b]):2d}  delay {1e3 * h['delay'] / n:7.4f}  post "
                f"{1e3 * h['post'] / n:7.4f}")
        for what in ("head", "busy", "idle"):
            m = h[f"receiver_{what}"]
            line += f"  {what} {m:5.0f} {1e3 * h[f'delay_{what}'] / m if m else 0:8.4f}"
        print(line)
    tot_delay = sum(h["delay"] for h in hop_stats.values())
    print(f"HOP all the chain's crossings: {1e3 * tot_delay / nE:.3f} ms per evaluation from a sending unit's end to the "
          f"receiving unit's start; the chain's units' own time in this run "
          f"{1e3 * sum(unit_meas[u] for u in chain) / nE:.3f} ms per evaluation")

    if unit_feed:
        us = np.array(sorted(unit_meas))
        sec = np.array([unit_meas[u] for u in us]) / nE
        feed = np.array([unit_feed[u] for u in us]) / nE
        lakes = np.array([L["units"][u]["nodes"] for u in us])
        one = lakes == 1
        print(f"FEED rate changes and lumps sent to a unit's leaves, per walk; units of one lake: corr of seconds with the feed "
              f"{np.corrcoef(sec[one], feed[one])[0, 1]:.3f} ({one.sum()} units); least-squares ms = a + b x feed: "
              + "a {:.5f}, b {:.3e}".format(*np.polyfit(feed[one], 1e3 * sec[one], 1)[::-1]))
        print("FEED the chain's units: unit lakes feed/walk ms/walk")
        for u in chain:
            print(f"FEED {u:5d} {L['units'][u]['nodes']:4d} {unit_feed[u] / nE:10.1f} {1e3 * unit_meas[u] / nE:8.4f}")


if __name__ == "__main__":
    main()

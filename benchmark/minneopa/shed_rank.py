#!/usr/bin/env python3
"""THE SHEDDING WRITES BY UNIT (2026-12-26, branch shed-rewrites): from the UNITWORK / EFSMUNIT lines of a run's output,
the units ranked by shed_writes, with their seconds, turns and events, the writes per event, and what share of all the
units' seconds and writes the top units hold.
    python3 shed_rank.py <run.out> [...] [--top N]
"""
import re
import sys

top = 8
files = []
for a in sys.argv[1:]:
    if a.startswith("--top="):
        top = int(a.split("=", 1)[1])
    else:
        files.append(a)
pat = re.compile(r"^(?:UNITWORK|EFSMUNIT) (.*)$")
for f in files:
    rows = []
    with open(f, errors="replace") as h:
        for line in h:
            m = pat.match(line)
            if m:
                rows.append({k: float(v) for k, v in (kv.split("=") for kv in m.group(1).split())})
    if not rows:
        print(f"{f}: no unit lines")
        continue
    sec = sum(r["seconds"] for r in rows)
    wr = sum(r["shed_writes"] for r in rows)
    ev = sum(r["events"] for r in rows)
    print(f"{f}: {len(rows)} units; all units: seconds {sec:.3f}, shed_writes {wr:.0f}, events {ev:.0f}, writes per event {wr / max(ev, 1):.2f}")
    rows.sort(key=lambda r: -r["shed_writes"])
    for r in rows[:top]:
        print(f"    rank={r['rank']:.0f} unit={r['unit']:.0f} level={r['level']:.0f} lakes={r['lakes']:.0f} cells={r['cells']:.0f} "
              f"turns={r['turns']:.0f} events={r['events']:.0f} seconds={r['seconds']:.3f} shed_writes={r['shed_writes']:.0f} "
              f"per_event={r['shed_writes'] / max(r['events'], 1):.1f} share_seconds={r['seconds'] / sec:.3f} share_writes={r['shed_writes'] / max(wr, 1):.3f}")
    s_top = sum(r["seconds"] for r in rows[:top])
    print(f"    top {top} by shed_writes: {s_top:.3f} s of {sec:.3f} s of all units' seconds ({s_top / sec:.3f})")

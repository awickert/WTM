#!/usr/bin/env python3
"""THE LATER STEPS OF A ONE-RANK RUN, FROM TWO RUNS THAT FOLLOW THE SAME STEPS (2026-12-26): a longer run's UNITWORK
and RANKTIME less a shorter run's, unit by unit, written as one UNITWORK file that suggest_ranks.py --unitwork reads.
UNITWORK and RANKTIME are sums over a run, so the difference is the work of the steps the longer run took after the
shorter one stopped, IF the two runs took the same steps up to there (same config, same build, same start; check
their STEPTIME lines: the last step of a run is clipped to its end, so the shorter run's last step may differ). The
script prints both runs' STEPTIME (step, dt, passes) side by side and says where they part.

A unit's difference below zero (timing noise between the two runs) is written as 0 and counted.

Usage:
  python3 unitwork_difference.py LONG.out SHORT.out OUT.txt
"""

import sys


def read(path):
    units, rank, steps = {}, None, []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(("EFSMUNIT rank=", "UNITWORK rank=")):   # EFSMUNIT since 2026-12-26
                kv = dict(q.split("=") for q in line.split()[1:])
                units[int(kv["unit"])] = kv
            elif line.startswith("RANKTIME rank="):
                rank = dict(q.split("=") for q in line.split()[1:])
                if "walk" in rank:   # the extended FSM's part is `efsm` since 2026-12-26, `walk` before
                    rank.setdefault("efsm", rank.pop("walk"))
            elif line.startswith("STEPTIME step="):
                kv = dict(q.split("=") for q in line.split()[1:])
                steps.append((int(kv["step"]), kv["dt"], kv["passes"]))
    if rank is None or rank["of"] != "1":
        raise SystemExit(f"{path}: not a one-rank run with RANKTIME")
    return units, rank, steps


def main(argv):
    long_path, short_path, out = argv
    ul, rl, sl = read(long_path)
    us, rs, ss = read(short_path)
    part = next((i for i, (a, b) in enumerate(zip(sl, ss)) if a != b), min(len(sl), len(ss)))
    print(f"STEPS long {len(sl)}, short {len(ss)}; the same for the first {part} steps"
          + ("" if part >= len(ss) else f"; short step {ss[part][0]} dt {ss[part][1]} against long dt {sl[part][1]}"
             + (" (the short run's last step, clipped to its end)" if part == len(ss) - 1 else " (NOT only its last step)")))
    if set(ul) != set(us):
        raise SystemExit("the two runs' units differ")
    neg = 0
    with open(out, "w") as f:
        for u in sorted(ul):
            a, b = ul[u], us[u]
            if (a["lakes"], a["leaves"], a["cells"]) != (b["lakes"], b["leaves"], b["cells"]):
                raise SystemExit(f"unit {u} differs between the runs")
            d = float(a["seconds"]) - float(b["seconds"])
            if d < 0:
                neg += 1; d = 0.0
            f.write(f"UNITWORK rank=0 unit={u} level={a['level']} lakes={a['lakes']} leaves={a['leaves']} cells={a['cells']} "
                    f"turns={int(a['turns']) - int(b['turns'])} events={int(a['events']) - int(b['events'])} seconds={d:.6f} "
                    f"shed_writes=0\n")
        diff = {}
        for k, v in rl.items():
            if k in ("rank", "of", "lake_units", "lake_cells", "grid_cells", "land_cells"):
                diff[k] = v
            else:
                diff[k] = f"{float(v) - float(rs[k]):.6f}"
        f.write("RANKTIME " + " ".join(f"{k}={v}" for k, v in diff.items()) + "\n")
    print(f"DIFFERENCE evaluations {diff['evaluations']} ({rl['evaluations']} - {rs['evaluations']}); units below zero "
          f"written as 0: {neg} of {len(ul)}; wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])

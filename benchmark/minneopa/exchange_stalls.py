#!/usr/bin/env python3
"""
WHERE A SLOW RUN LOSES ITS TIME: IN COMPUTING, OR WHERE RANKS MEET (results.txt, 46g). Reads the traces of
trial_exchange_trace.patch (the form that also records the residual around the walk).

    exchange_stalls.py <trace dir> [<trace dir> ...]

For each run, by rank, walk by walk:
  cells pass        from the rank's entry into the residual to the end of its pass over its cells: computing only,
                    no rank waits for another in it. `over its running median`: the seconds by which a pass is longer
                    than the median of the 50 passes around it (the pass is the same work from one walk to the next),
                    summed; `passes over by 10 ms`: how many are longer than that median by more than 10 ms.
  units             each unit from its beginning to its end, summed; and the units longer than 10 ms.
and for ranks 0 and the rank with the most land (given as the rank whose cells pass is longest), the distribution over
the walks of three spans in which a rank waits for others:
  lake_in           from the end of its cells to having its five lake fields (five VecScatterBegin and VecScatterEnd)
  fields back       from leaving the walk to having put its three fields back (three scatters)
  between           from having its fields back to its next entry into the residual (the solver, its reductions, the
                    exchange of ghost cells): nothing of the lakes
The 10 ms and the 50 passes are this script's own choices, for looking; nothing in the model reads them.
"""
import glob
import os
import sys

import numpy as np

DT = [("tag", "i4"), ("id", "i4"), ("t", "f8")]
UNIT_START, UNIT_END, WALK_OUT, RESID_IN, CELLS_DONE, LAKE_IN_DONE, LAKE_OUT_DONE = 3, 4, 10, 11, 12, 15, 16


def spread(x):
    return (f"median {1e3 * np.median(x):.2f} ms, 90th {1e3 * np.quantile(x, 0.9):.2f}, 99th {1e3 * np.quantile(x, 0.99):.2f}, longest {1e3 * x.max():.1f} ms; "
            f"sum {x.sum():.1f} s")


def main():
    for d in sys.argv[1:]:
        ranks = sorted(int(os.path.basename(p)[len("exchtrace_rank"):-4]) for p in glob.glob(os.path.join(d, "exchtrace_rank*.bin")))
        rows, keep = [], {}
        for r in ranks:
            a = np.fromfile(os.path.join(d, f"exchtrace_rank{r}.bin"), dtype=DT)
            t, g = a["t"], a["tag"]
            rin, cd, lid, wo, lod = t[g == RESID_IN], t[g == CELLS_DONE], t[g == LAKE_IN_DONE], t[g == WALK_OUT], t[g == LAKE_OUT_DONE]
            n = min(len(rin), len(cd), len(lid), len(wo), len(lod))
            c = cd[:n] - rin[:n]
            med = np.array([np.median(c[max(0, i - 25):i + 25]) for i in range(n)])
            ex = np.clip(c - med, 0.0, None)
            us, ue = t[g == UNIT_START], t[g == UNIT_END]
            m = min(len(us), len(ue))
            ud = ue[:m] - us[:m]
            rows.append((r, c.sum(), ex.sum(), int((ex > 0.010).sum()), 1e3 * ex.max(), ud.sum(), int((ud > 0.010).sum())))
            keep[r] = (lid[:n] - cd[:n], lod[:n] - wo[:n], rin[1:n] - lod[:n - 1], n)
        print(f"{d}: {len(ranks)} ranks")
        print(" rank  cells pass [s]  over its running median [s]  passes over by 10 ms  longest over [ms] | units [s]  units longer than 10 ms")
        for x in rows:
            print(" %4d  %14.3f  %27.3f  %20d  %17.1f | %9.3f  %23d" % x)
        print(f" all ranks: cells pass {sum(x[1] for x in rows):.3f} s, over the running median {sum(x[2] for x in rows):.3f} s, "
              f"passes over by 10 ms {sum(x[3] for x in rows)}; units {sum(x[5] for x in rows):.3f} s")
        most = max(rows, key=lambda x: x[1])[0]
        for r in sorted({ranks[0], most}):
            li, lo, gap, n = keep[r]
            print(f" rank {r}, {n} walks | lake_in: {spread(li)} | fields back: {spread(lo)} | between: {spread(gap)}")


if __name__ == "__main__":
    main()

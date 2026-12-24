#!/usr/bin/env python3
"""walk_reuse_summary.py <run dir> [...]: what src/walk_reuse_probe.hpp wrote (walkreuse_r<rank>.txt), read.

Every rank's WR lines are joined by their walk number e (every rank walks at every evaluation, so e is the same
evaluation on every rank) and summed over the ranks. Only walks held against a previous one (prev=1) count.
Prints, for the whole run and split by (a) loose pass against full pass, (b) groups of step attempts, (c) the
place of the walk in its solve (the first walks of a solve against the last): the share of the units, of their
leaf cells and of the units' seconds whose input change d_in (own and sent) is <= 0 (the bit), 1e-15, 1e-12,
1e-9, 1e-6, and the same for d_own (own cell inputs alone); the share whose event sequence A (lakes) or B (with
the dry cells' arrivals) is the previous walk's, token for token. Then the largest output change that reuse at
each tolerance would leave out (inj), the run's histograms, and the units' seconds by unit. Nothing is
thresholded; the tolerances are the probe's."""
import sys, glob, os, re, collections
import numpy as np

TOLS = ["bit", "1e-15", "1e-12", "1e-9", "1e-6"]


def parse(path):
    wr, units, hist, ratio, end = [], [], [], [], None
    for line in open(path):
        if line.startswith("WR "):
            d = {}
            for kv in line.split()[1:]:
                k, v = kv.split("=", 1)
                d[k] = [float(x) for x in v.split(",")] if "," in v else float(v)
            wr.append(d)
        elif line.startswith("UNIT "):
            d = {}
            for kv in line.split()[1:]:
                k, v = kv.split("=", 1)
                d[k] = [float(x) for x in v.split(",")] if "," in v else float(v)
            units.append(d)
        elif line.startswith("HIN "):
            hist.append(line.split()[1:])
        elif line.startswith("HRATIO "):
            ratio.append(line.rstrip())
        elif line.startswith("END "):
            end = line.rstrip()
    return wr, units, hist, ratio, end


def main(run):
    files = sorted(glob.glob(os.path.join(run, "walkreuse_r*.txt")), key=lambda f: int(re.search(r"_r(\d+)\.txt$", f).group(1)))
    print(f"RUN {run}: {len(files)} rank file(s), {sum(os.path.getsize(f) for f in files) / 1e6:.1f} MB")
    by_e = collections.defaultdict(list)
    all_units, hists, ratios = [], collections.defaultdict(lambda: np.zeros(6)), []
    for f in files:
        wr, units, hist, ratio, end = parse(f)
        for d in wr:
            by_e[int(d["e"])].append(d)
        all_units += units
        for h in hist:
            kv = dict(x.split("=", 1) for x in h)
            hists[kv["bin"]] += np.array([float(kv[k]) for k in ("A_differ", "A_same", "seconds_A_differ", "seconds_A_same", "B_differ", "B_same")])
        ratios += ratio
        print(f"  {os.path.basename(f)}: {len(wr)} walks; {end}")
    evals = []
    for e in sorted(by_e):
        rows = by_e[e]
        if not all(r["prev"] == 1 for r in rows):
            continue
        s = {"e": e, "att": rows[0]["att"], "solve": rows[0]["solve"], "k": rows[0]["k"], "loose": rows[0]["loose"], "stage": rows[0]["stage"],
             "insnes": rows[0]["insnes"], "dt": rows[0]["dt"]}
        for key in ("units", "cells", "ut", "wt", "sA_u", "sA_c", "sA_t", "sB_u", "sB_c", "sB_t", "reused_u", "reused_c"):
            s[key] = sum(r[key] for r in rows)
        for key in ("in_u", "in_c", "in_t", "own_u", "own_c", "own_t"):
            s[key] = np.sum([np.atleast_1d(r[key]) for r in rows], axis=0)
        s["inj"] = np.max([np.atleast_1d(r["inj"]) for r in rows], axis=0)
        s["outmax"] = max(r["outmax"] for r in rows)
        s["allbit"] = min(r["allbit"] for r in rows)
        s["tshiftA"] = max(r["tshiftA"] for r in rows)
        s["detbad"] = sum(r.get("detbad", 0) for r in rows); s["seqbad"] = sum(r.get("seqbad", 0) for r in rows)
        evals.append(s)
    # the place of each walk in its solve, from its end
    n_in_solve = collections.Counter(s["solve"] for s in evals)
    seen = collections.Counter()
    for s in evals:
        seen[s["solve"]] += 1
        s["from_end"] = n_in_solve[s["solve"]] - seen[s["solve"]] + 1
        s["pos"] = seen[s["solve"]]
    print(f"walks held against the one before: {len(evals)} of {len(by_e)}; solves {len(n_in_solve)}; attempts {len(set(s['att'] for s in evals))}")

    def table(title, groups):
        print(f"\n== {title}")
        print(f"{'group':>22} {'walks':>6} | {'d_in <= tol: units / cells / seconds (%)':^72} | {'d_own <= tol: units (%)':^34} | seq A: u/c/s (%)   | seq B: u/c/s (%)   | unit s / walk s")
        print(f"{'':>22} {'':>6} | " + " ".join(f"{t:>14}" for t in TOLS) + " | " + " ".join(f"{t:>6}" for t in TOLS) + " |")
        for name, sel in groups:
            if not sel:
                print(f"{name:>22} {0:>6} |")
                continue
            U = sum(s["units"] for s in sel); C = sum(s["cells"] for s in sel); T = sum(s["ut"] for s in sel); W = sum(s["wt"] for s in sel)
            iu = np.sum([s["in_u"] for s in sel], axis=0); ic = np.sum([s["in_c"] for s in sel], axis=0); it = np.sum([s["in_t"] for s in sel], axis=0)
            ou = np.sum([s["own_u"] for s in sel], axis=0)
            pct = lambda a, b: 100.0 * a / b if b else float("nan")
            cols = " ".join(f"{pct(iu[i], U):4.1f}/{pct(ic[i], C):4.1f}/{pct(it[i], T):4.1f}" for i in range(5))
            ocols = " ".join(f"{pct(ou[i], U):6.1f}" for i in range(5))
            sa = f"{pct(sum(s['sA_u'] for s in sel), U):4.1f}/{pct(sum(s['sA_c'] for s in sel), C):4.1f}/{pct(sum(s['sA_t'] for s in sel), T):4.1f}"
            sb = f"{pct(sum(s['sB_u'] for s in sel), U):4.1f}/{pct(sum(s['sB_c'] for s in sel), C):4.1f}/{pct(sum(s['sB_t'] for s in sel), T):4.1f}"
            print(f"{name:>22} {len(sel):>6} | {cols} | {ocols} | {sa:>18} | {sb:>18} | {T:8.2f} / {W:8.2f}")

    table("THE WHOLE RUN", [("all", evals)])
    table("LOOSE PASSES AGAINST FULL PASSES", [("loose", [s for s in evals if s["loose"] == 1]), ("full", [s for s in evals if s["loose"] == 0])])
    atts = sorted(set(s["att"] for s in evals))
    q = np.array_split(np.array(atts), 5)
    table("STEP ATTEMPTS IN FIFTHS OF THE RUN (by attempt number)",
          [(f"att {int(g[0])}-{int(g[-1])}", [s for s in evals if g[0] <= s["att"] <= g[-1]]) for g in q if len(g)])
    table("PLACE IN THE SOLVE (pos 2: the second walk of a solve, against the first; from_end 1: the solve's last walk)",
          [("pos 1 (vs last solve)", [s for s in evals if s["pos"] == 1]), ("pos 2", [s for s in evals if s["pos"] == 2]),
           ("pos 3", [s for s in evals if s["pos"] == 3]), ("pos 4-10", [s for s in evals if 4 <= s["pos"] <= 10]),
           ("pos > 10", [s for s in evals if s["pos"] > 10]), ("from_end 3", [s for s in evals if s["from_end"] == 3 and s["pos"] > 1]),
           ("from_end 2", [s for s in evals if s["from_end"] == 2 and s["pos"] > 1]), ("from_end 1", [s for s in evals if s["from_end"] == 1 and s["pos"] > 1])])
    table("TR-BDF2 STAGE", [("stage 1", [s for s in evals if s["stage"] == 1]), ("stage 2", [s for s in evals if s["stage"] == 2])])

    print("\n== THE PROBE'S OWN CHECK: unit-walks with d_in = 0 whose answer (detbad) or sequence B with moments (seqbad) differs:",
          sum(s["detbad"] for s in evals), sum(s["seqbad"] for s in evals), "(must be 0 and 0)")
    print("\n== WALKS WITH EVERY UNIT'S INPUTS THE SAME TO THE BIT (allbit, on every rank):", sum(1 for s in evals if s["allbit"] == 1), "of", len(evals))
    print("\n== WHAT REUSE AT EACH TOLERANCE WOULD LEAVE OUT, AGAINST THE PREVIOUS WALK: the largest |change of stored water at the end| (m)"
          " at a cell of a unit with 0 < d_in <= tol; over the walks: median, 90th percentile, largest; and the walks where it is above 1e-6 m")
    inj = np.array([s["inj"] for s in evals])
    for i, t in enumerate(TOLS):
        if i == 0:
            continue
        v = inj[:, i]
        print(f"  tol {t:>6}: median {np.median(v):.3e}  p90 {np.percentile(v, 90):.3e}  max {v.max():.3e}  walks > 1e-6 m: {int((v > 1e-6).sum())}")
    om = np.array([s["outmax"] for s in evals])
    print(f"  all units (any d_in): median {np.median(om):.3e}  p90 {np.percentile(om, 90):.3e}  max {om.max():.3e}")
    ts = np.array([s["tshiftA"] for s in evals])
    print(f"  largest event moment shift / tau where sequence A is the same, over the walks: median {np.median(ts):.3e}  p90 {np.percentile(ts, 90):.3e}  max {ts.max():.3e}")
    if any(s["reused_u"] for s in evals):
        ru = sum(s["reused_u"] for s in evals); U = sum(s["units"] for s in evals); rc = sum(s["reused_c"] for s in evals); C = sum(s["cells"] for s in evals)
        print(f"\n== THE TRIAL OF (b): answers replaced by kept ones: {ru} unit-walks of {U} ({100.0 * ru / U:.1f} %), {100.0 * rc / C:.1f} % of cell-walks")

    print("\n== HIN (all ranks): units by d_in bin; sequence A differs / same; seconds; sequence B differs / same")
    for b in ["0", "1e-15", "1e-12", "1e-9", "1e-6", "1e-3", ">1e-3", "struct"]:
        h = hists[b]
        print(f"  {b:>7}: A differ {int(h[0]):>9} same {int(h[1]):>9} | seconds differ {h[2]:9.2f} same {h[3]:9.2f} | B differ {int(h[4]):>9} same {int(h[5]):>9}")
    print("\n== HRATIO by rank file (floor(log10(d_out_rel / d_in)), units with 0 < d_in < inf):")
    for r in ratios:
        print("  " + r)

    if all_units:
        sec = np.array([u["seconds"] for u in all_units]); tot = sec.sum()
        order = np.argsort(-sec)
        n = len(sec)
        print(f"\n== THE UNITS' SECONDS: {n} units, {tot:.2f} s over the run")
        for frac in (0.001, 0.01, 0.1, 0.5):
            k = max(1, int(round(frac * n)))
            print(f"  the busiest {frac * 100:g} % ({k} units): {100.0 * sec[order[:k]].sum() / tot:.1f} % of the seconds")
        le = np.array([u["seconds_le"] for u in all_units])
        print("  seconds in walks with d_in <= tol, as a share of all: " + ", ".join(f"{t} {100.0 * le[:, i].sum() / tot:.1f} %" for i, t in enumerate(TOLS)))
        lv = collections.defaultdict(float); lc = collections.defaultdict(int)
        for u in all_units:
            lv[int(u["level"])] += u["seconds"]; lc[int(u["level"])] += 1
        print("  by level: " + "; ".join(f"{l}: {lc[l]} units {100.0 * lv[l] / tot:.1f} %" for l in sorted(lv)))
        print("  the 15 busiest units: u level nodes cells seconds events/walk sameA% sameB% | walks d_in<=bit,1e-12,1e-9,1e-6 (%)")
        for i in order[:15]:
            u = all_units[i]
            ev = max(u["evals"], 1)
            print(f"    {int(u['u']):>5} {int(u['level']):>3} {int(u['nodes']):>5} {int(u['cells']):>6} {u['seconds']:8.3f} {u['events'] / ev:8.1f} "
                  f"{100 * u['sameA'] / ev:5.1f} {100 * u['sameB'] / ev:5.1f} | {100 * u['evals_le'][0] / ev:5.1f} {100 * u['evals_le'][2] / ev:5.1f} "
                  f"{100 * u['evals_le'][3] / ev:5.1f} {100 * u['evals_le'][4] / ev:5.1f}")


if __name__ == "__main__":
    for run in sys.argv[1:]:
        main(run)

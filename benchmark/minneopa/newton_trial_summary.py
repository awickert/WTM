#!/usr/bin/env python3
"""Summarize the TRIAL lines of a Newton-trial run (branch newton-trial; agate_newton_trial.sbatch).

    newton_trial_summary.py <run>.out [...]

Under WTM_TRIAL_SNES=shadow each solve of the default model has one line holding the default solver (A) and the
trial solver (S) on the same stage from the same start. Printed: the evaluations of each over the run, and split by
kind of solve (stage, warm start from an earlier pass or not, loose pass or the accepted one); the trial solver's
failures by reason; the solves where the trial took fewer evaluations; and the difference of the two answers, as
water at the worst land cell, on the accepted passes (loose=0), against the stopping test's tolerance where given.
Under `replace` the lines hold one solver (R): its evaluations, iterations and failures.
"""
import re
import sys
from collections import Counter, defaultdict

PAT = re.compile(r"(\w+)=([^\s|]+)")


def parse(path):
    rows = []
    for line in open(path, errors="replace"):
        if not line.startswith("TRIAL "):
            continue
        head, *parts = line.split("|")
        r = {"head": dict(PAT.findall(head))}
        for p in parts:
            p = p.strip()
            key = p.split()[0] if p else ""
            r[key] = dict(PAT.findall(p))
        rows.append(r)
    return rows


def main():
    for path in sys.argv[1:]:
        rows = parse(path)
        print(f"== {path}: {len(rows)} solves")
        if not rows:
            continue
        if "S" in rows[0]:
            totA = sum(int(r["A"]["evals"]) for r in rows)
            totS = sum(int(r["S"]["evals"]) for r in rows)
            print(f"evaluations: default (Anderson) {totA}, trial {totS}, trial/default {totS / max(totA, 1):.3f}")
            by = defaultdict(lambda: [0, 0, 0])
            for r in rows:
                h = r["head"]
                k = f"stage={h['stage']} warm={h['warm']} loose={h['loose']}"
                by[k][0] += 1
                by[k][1] += int(r["A"]["evals"])
                by[k][2] += int(r["S"]["evals"])
            for k in sorted(by):
                n, a, s = by[k]
                print(f"  {k}: {n} solves, A {a} ({a / n:.1f}/solve), S {s} ({s / n:.1f}/solve), S/A {s / max(a, 1):.2f}")
            reasons = Counter(r["S"]["reason"] for r in rows)
            print("trial reasons:", dict(reasons))
            print("default reasons:", dict(Counter(r["A"]["reason"] for r in rows)))
            fewer = sum(1 for r in rows if int(r["S"]["evals"]) < int(r["A"]["evals"]))
            print(f"solves where the trial took fewer evaluations: {fewer} of {len(rows)}")
            its = sum(int(r["S"]["its"]) for r in rows)
            lin = sum(int(r["S"]["lin"]) for r in rows)
            print(f"trial Newton iterations {its}, Krylov iterations {lin}; default iterations {sum(int(r['A']['its']) for r in rows)}")
            acc = [r for r in rows if r["head"]["loose"] == "0" and not r["S"]["reason"].startswith("DIVERGED")]
            if acc:
                dm = sorted(float(r["dV"]["max"]) for r in acc)
                print(f"accepted-pass solves both converged: {len(acc)}; dV max over them {dm[-1]:.3e} m, median {dm[len(dm) // 2]:.3e} m")
            # the ratio by size of the default solve
            bins = defaultdict(lambda: [0, 0, 0])
            for r in rows:
                a = int(r["A"]["evals"])
                b = "<=3" if a <= 3 else "4-10" if a <= 10 else "11-30" if a <= 30 else "31-100" if a <= 100 else ">100"
                bins[b][0] += 1
                bins[b][1] += a
                bins[b][2] += int(r["S"]["evals"])
            for b in ["<=3", "4-10", "11-30", "31-100", ">100"]:
                if b in bins:
                    n, a, s = bins[b]
                    print(f"  default solve of {b} evals: {n} solves, A {a}, S {s}, S/A {s / max(a, 1):.2f}")
        else:
            tot = sum(int(r["R"]["evals"]) for r in rows)
            print(f"evaluations {tot}; reasons {dict(Counter(r['R']['reason'] for r in rows))}")
            print(f"Newton iterations {sum(int(r['R']['its']) for r in rows)}, Krylov {sum(int(r['R']['lin']) for r in rows)}")


if __name__ == "__main__":
    main()

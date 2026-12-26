#!/usr/bin/env python3
"""WHERE A RUN'S RESIDUAL EVALUATIONS GO: by step attempt, by stage, by coupling pass, accepted against rejected.

Reads a WTM run's ordinary output (.out) with output.trace: dt (DTTRACE, DTFAIL, DTCOST, STEPTIME, COUPLINGPASS) and,
when the run had output.trace.water_step, its ITERTRACE lines (one per iteration, with the TR-BDF2 stage).

What is counted, and from where:
  - A solve makes one residual evaluation at its start and one per iteration (SOLVETIME: evals = iterations + solves,
    evals_extra 0 on the default path; the script checks this against the run's SOLVETIME line and says so).
  - Stage 2's iterations of each pass: DTTRACE iters= (printed after stage 2), or from ITERTRACE.
  - Stage 1's iterations: from ITERTRACE when present; otherwise DTCOST its_step (all passes, both stages) less
    the stage-2 iterations. A step cut to the end of a report prints no DTCOST: without ITERTRACE its stage-1
    iterations are UNKNOWN and are shown as such (the run's total then closes the books for them, as one lump).
  - A rejected attempt: DTFAIL (the solve that stopped, its iterations) or DTTRACE accepted=0 (rejected on error).
Usage: eval_ledger.py run.out [--rows]
"""
import re
import sys

KV = re.compile(r"(\w+)=([^\s]+)")


def kv(line):
    return dict(KV.findall(line))


def parse(path):
    attempts = []
    cur = None
    solve = None   # the ITERTRACE solve under way: [stage, last it]

    def new():
        return {"passes": [], "stage2": [], "stage1_it": [], "stage2_it": [], "fail": None, "its_step": None,
                "accepted": None, "dt": None, "wall": None, "step": None, "cut": False, "dtcost": None}

    def close_solve():
        nonlocal solve
        if solve is not None:
            (cur["stage1_it"] if solve[0] == 1 else cur["stage2_it"]).append(solve[1])
            solve = None

    solvetime = None
    for line in open(path, errors="replace"):
        if cur is None:
            cur = new()
        if line.startswith("ITERTRACE"):
            d = kv(line)
            st, it = int(d["stage"]), int(d["it"])
            if solve is not None and (st != solve[0] or it <= solve[1]):
                close_solve()
            if solve is None:
                solve = [st, it]
            solve[1] = it
        elif line.startswith("DTTRACE"):
            close_solve()
            d = kv(line)
            cur["stage2"].append(int(d["iters"]))
            cur["dt"] = float(d["dt"])
            if d.get("accepted") == "0":
                cur["accepted"] = False
                attempts.append(cur)
                cur = None
        elif line.startswith("DTFAIL"):
            close_solve()
            d = kv(line)
            cur["fail"] = d
            cur["dt"] = float(d["dt"])
            cur["accepted"] = False
            attempts.append(cur)
            cur = None
        elif line.startswith("COUPLINGPASS"):
            cur["passes"].append(kv(line))
        elif line.startswith("STEPTIME"):
            close_solve()
            d = kv(line)
            cur["accepted"] = True
            cur["step"] = int(d["step"])
            cur["wall"] = float(d["wall"])
            cur["dt"] = float(d["dt"])
            attempts.append(cur)
            cur = None
        elif line.startswith("DTCOST"):
            d = kv(line)
            attempts[-1]["its_step"] = int(d["its_step"])
            attempts[-1]["dtcost"] = d
        elif line.startswith("DTCARRY"):
            attempts[-1]["cut"] = True
        elif line.startswith("SOLVETIME rank=0 "):
            solvetime = kv(line)
    return attempts, solvetime


def ledger(a):
    """(stage-1 iterations or None, stage-2 iterations, solves) of one attempt."""
    if a["stage1_it"] or a["stage2_it"]:   # ITERTRACE: exact
        s1, s2 = sum(a["stage1_it"]), sum(a["stage2_it"])
        return s1, s2, len(a["stage1_it"]) + len(a["stage2_it"])
    if a["fail"] is not None:
        its = int(a["fail"]["iters"])
        if a["fail"]["stage"] == "stage1":   # stage 1 stopped: no stage 2 in that pass
            s2 = sum(a["stage2"])
            return None if a["stage2"] else its, s2, 2 * len(a["stage2"]) + 1
        return None, sum(a["stage2"]) + its, 2 * (len(a["stage2"]) + 1)
    s2 = sum(a["stage2"])
    s1 = a["its_step"] - s2 if a["its_step"] is not None else None
    return s1, s2, 2 * len(a["stage2"])


def main():
    path = sys.argv[1]
    attempts, st = parse(path)
    rows = []
    for k, a in enumerate(attempts, 1):
        s1, s2, nsolve = ledger(a)
        ev = None if s1 is None else s1 + s2 + nsolve
        rows.append((k, a, s1, s2, nsolve, ev))
    known = sum(r[5] for r in rows if r[5] is not None)
    unknown = [r for r in rows if r[5] is None]
    total = int(float(st["evals"])) if st else None
    print(f"LEDGER {path}")
    if st:
        print(f"LEDGER SOLVETIME: evals {st['evals']} = iterations {st['iterations']} + solves {st['solves']}"
              f" ({int(float(st['iterations'])) + int(float(st['solves']))}); evals_extra {st['evals_extra']};"
              f" attempts {st['attempts']}, rejected {st['rejected']}, passes {st['passes']}")
    lump = None
    if unknown and total is not None:
        lump = total - known - sum(r[3] + r[4] for r in unknown)   # stage-1 iterations of the unknown attempts together
        print(f"LEDGER stage-1 iterations of the {len(unknown)} attempt(s) with no DTCOST or ITERTRACE (cut to a report's"
              f" end), together: {lump}")
    if "--rows" in sys.argv:
        print("LEDGER  #  step  dt_s          passes  acc  cut  stage1  stage2  solves  evals  wall_s")
        for k, a, s1, s2, ns, ev in rows:
            print(f"ROW {k:3d} {a['step'] if a['step'] else '-':>5} {a['dt']:.6e} {len(a['passes']):5d}"
                  f"  {'yes' if a['accepted'] else 'NO ':3s}  {'cut' if a['cut'] else '   '}"
                  f"  {s1 if s1 is not None else '?':>6} {s2:7d} {ns:7d} {ev if ev is not None else '?':>6}"
                  f"  {a['wall'] if a['wall'] is not None else '-'}")
    # summaries
    acc = [r for r in rows if r[1]["accepted"]]
    rej = [r for r in rows if not r[1]["accepted"]]
    ev_rej = sum(r[5] for r in rej if r[5] is not None)
    s1_all = sum(r[2] for r in rows if r[2] is not None) + (lump or 0)
    s2_all = sum(r[3] for r in rows)
    solves = sum(r[4] for r in rows)
    print(f"LEDGER by stage: stage-1 iterations {s1_all}, stage-2 iterations {s2_all}, solves {solves} (one evaluation"
          f" each at its start); evaluations {s1_all + s2_all + solves}")
    print(f"LEDGER rejected attempts {len(rej)}: evaluations {ev_rej}"
          f" ({100 * ev_rej / total:.2f} % of {total})" if total else "")
    # by pass: pass 1 against later passes (stage 2 only, unless ITERTRACE)
    p1 = sum(r[1]["stage2"][0] for r in rows if r[1]["stage2"])
    pl = sum(sum(r[1]["stage2"][1:]) for r in rows)
    multi = [r for r in rows if len(r[1]["passes"]) > 1]
    print(f"LEDGER coupling: attempts with more than one pass {len(multi)}; stage-2 iterations in first passes {p1},"
          f" in later passes {pl}")
    # cumulative by step (accepted), in bands
    bands = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 30), (31, 40), (41, 10**9)]
    print("LEDGER band   attempts  evaluations  share   model_time_s")
    for lo, hi in bands:
        sel = [r for r in rows if r[1]["step"] is not None and lo <= r[1]["step"] <= hi]
        if not sel:
            continue
        # rejected attempts are booked with the step they were retried as (the next accepted one)
        evs = [r[5] for r in sel]
        e = sum(x for x in evs if x is not None)
        q = "" if all(x is not None for x in evs) else " +?"
        mt = sum(r[1]["dt"] for r in sel)
        print(f"BAND steps {lo}-{hi if hi < 10**9 else 'end'}: {len(sel):3d} {e:8d}{q:3s} {100 * e / total:6.1f} % {mt:.4e}")


if __name__ == "__main__":
    main()

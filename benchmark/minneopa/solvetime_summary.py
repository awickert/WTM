#!/usr/bin/env python3
"""solvetime_summary.py [--brief] <run.out> [<run.out> ...]

Reads the SOLVETIME, RANKTIME and STEPTIME lines of a run made with output.trace.timing (src/solve_timing.hpp)
and prints, for each run: whether the parts add up to what they split, on every rank; and each part for the
mean rank, for the busiest rank and for rank 0, in seconds over the run.

THE BUSIEST RANK is the one whose extended FSM on its own lake units took longest (RANKTIME efsm), as in
results.txt, section 18. Rank 0 is shown beside it because rank 0 alone works on the whole fields between solves.
Three parts of a SOLVETIME line are differences the model made (run_rest, between_steps, solver), so the sums
over them are exact by construction; the sums marked CHECK below compare readings of different clocks.
--brief: the checks, then the mean and the busiest rank in a few lines each, with RANKTIME's parts of resid.
"""
import re
import sys


def fields(line):
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?[0-9.eE+-]+)", line)}


COUPLE_PARTS = ["couple_gather", "couple_rank0", "couple_fsm", "couple_level", "couple_ceiling", "couple_scatter"]
# whole: the parts that are meant to add up to it
SPLITS = [
    ("run", ["hierarchy", "report", "run_rest"]),
    ("report", ["report_before", "stepping", "report_after"]),
    ("stepping", ["step", "between_steps"]),
    ("step", ["build", "snapshot", "pass_setup", "gw", "skim", "budget", "couple", "lake_rates", "grid", "step_end"]),
    ("couple", COUPLE_PARTS),
    ("gw", ["gw_setup", "gw_lake_setup", "snes", "gw_between", "gw_estimate", "gw_budget", "gw_commit"]),
    ("snes", ["eval", "eval_wait", "conv", "solver"]),
    ("eval", ["resid", "ghost"]),
]
# which of them compare two clocks (the others hold a part made by subtraction)
CHECKED = {"step", "gw", "report", "couple"}
ORDER = ["run", "hierarchy", "report", "run_rest", "report_before", "stepping", "report_after", "step", "between_steps",
         "build", "snapshot", "pass_setup", "gw", "skim", "budget", "couple", *COUPLE_PARTS, "lake_rates", "grid", "step_end",
         "gw_setup", "gw_lake_setup", "snes", "gw_between", "gw_estimate", "gw_budget", "gw_commit",
         "eval", "resid", "ghost", "eval_wait", "conv", "waterstep", "waterstep_reduce", "reswater", "reswater_reduce", "solver",
         "eval_extra", "resid_extra"]
INDENT = {"run": 0, "hierarchy": 1, "report": 1, "run_rest": 1, "report_before": 2, "stepping": 2, "report_after": 2,
          "step": 3, "between_steps": 3, "build": 4, "snapshot": 4, "pass_setup": 4, "gw": 4, "skim": 4, "budget": 4,
          "couple": 4, "couple_gather": 5, "couple_rank0": 5, "couple_fsm": 5, "couple_level": 5, "couple_ceiling": 5,
          "couple_scatter": 5, "lake_rates": 4, "grid": 4, "step_end": 4, "gw_setup": 5, "gw_lake_setup": 5, "snes": 5,
          "gw_between": 5, "gw_estimate": 5, "gw_budget": 5, "gw_commit": 5, "eval": 6, "conv": 6, "solver": 6,
          "resid": 7, "ghost": 7, "eval_wait": 6, "eval_extra": 6, "resid_extra": 7, "waterstep": 7, "waterstep_reduce": 8,
          "reswater": 7, "reswater_reduce": 8}
COUNTS = ["reports", "attempts", "rejected", "passes", "solves", "iterations", "evals", "evals_extra", "conv_calls", "reduces"]


def summarize(path):
    solve, rank, steps = [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("SOLVETIME "):
                solve.append(fields(line))
                solve[-1].setdefault("eval_wait", 0.0)   # a run made before the barrier after each evaluation has none
                for k in COUPLE_PARTS:   # nor the parts of couple, a run made before 2026-12-25
                    solve[-1].setdefault(k, 0.0)
            elif line.startswith("RANKTIME "):
                rank.append(fields(line))
                if "walk" in rank[-1]:   # the extended FSM's part is `efsm` since 2026-12-26, `walk` before
                    rank[-1].setdefault("efsm", rank[-1].pop("walk"))
            elif line.startswith("STEPTIME "):
                steps.append(fields(line))
    if not solve:
        print(f"{path}: no SOLVETIME lines")
        return
    n = len(solve)
    print(f"== {path}: {n} rank(s)")
    print("   counts (rank 0): " + " ".join(f"{c}={solve[0][c]:.0f}" for c in COUNTS))
    for whole, parts in SPLITS:
        if not any(s[p] for s in solve for p in parts):
            continue   # a run made before these parts were timed
        worst = max(abs(sum(s[p] for p in parts) - s[whole]) / s[whole] if s[whole] > 0 else 0.0 for s in solve)
        kind = "CHECK" if whole in CHECKED else "by construction"
        print(f"   {whole:8s} = {' + '.join(parts)}: largest difference on any rank {100 * worst:.3f} % ({kind})")
    if rank and len(rank) == n:
        worst = max(abs(s["resid"] + s["resid_extra"] - r["residual"]) / r["residual"] for s, r in zip(solve, rank))
        print(f"   CHECK resid + resid_extra against RANKTIME residual: largest difference on any rank {100 * worst:.3f} %")
        worst = max(abs(s["evals"] + s["evals_extra"] - r["evaluations"]) for s, r in zip(solve, rank))
        print(f"   CHECK evals + evals_extra against RANKTIME evaluations: largest difference on any rank {worst:.0f}")
    if steps:
        walls = sum(s["wall"] for s in steps)
        print(f"   CHECK step on rank 0 {solve[0]['step']:.3f} s against the STEPTIME walls of the {len(steps)} accepted steps "
              f"{walls:.3f} s (the difference is the rejected attempts: {solve[0]['rejected']:.0f})")
    busiest = max(range(n), key=lambda r: rank[r]["efsm"]) if rank and len(rank) == n else 0
    mean = {k: sum(s[k] for s in solve) / n for k in ORDER}
    if BRIEF:
        ranked = rank and len(rank) == n
        rmean = {k: sum(r[k] for r in rank) / n for k in RANKPARTS if k in rank[0]} if ranked else None
        for label, s, r in [("mean rank", mean, rmean), (f"busiest rank ({busiest})", solve[busiest], rank[busiest] if ranked else None)]:
            other_step = s["step"] - s["gw"] - s["couple"] - s["build"] - s["snapshot"]
            print(f"   {label}: run {s['run']:.1f} = step {s['step']:.1f} + report_before {s['report_before']:.1f} + the rest "
                  f"{s['run'] - s['step'] - s['report_before']:.1f} | step = gw {s['gw']:.1f} + couple {s['couple']:.1f} + build {s['build']:.1f} "
                  f"+ snapshot {s['snapshot']:.1f} + the rest {other_step:.1f}")
            print(f"   {' ' * len(label)}  gw = snes {s['snes']:.1f} + the rest {s['gw'] - s['snes']:.1f} | snes = eval {s['eval']:.1f} + eval_wait "
                  f"{s['eval_wait']:.1f} + conv {s['conv']:.1f} + solver {s['solver']:.1f} | conv = waterstep {s['waterstep']:.1f} (its sums "
                  f"{s['waterstep_reduce']:.1f}) + reswater {s['reswater']:.1f} (its sums {s['reswater_reduce']:.1f})")
            if r:
                print(f"   {' ' * len(label)}  eval = ghost {s['ghost']:.1f} + resid {s['resid']:.1f} = cells {r['cells']:.1f} + lake_in {r['lake_in']:.1f} "
                      f"+ efsm {r['efsm']:.1f} + exchange {r['exchange']:.1f} + lake_out {r['lake_out']:.1f}"
                      + "".join(f" + {k} {r[k]:.1f}" for k in RANKPARTS_SINCE_47 if k in r))
        for k in ["snes", "eval", "eval_wait", "solver", "conv"]:
            vals = [s[k] for s in solve]
            print(f"   {k} over the ranks: least {min(vals):.1f}, most {max(vals):.1f}", end=";" if k != "conv" else "\n")
        return
    print(f"   seconds over the run        mean rank   busiest (rank {busiest})   rank 0     least      most")
    for k in ORDER:
        vals = [s[k] for s in solve]
        print(f"   {'  ' * INDENT[k] + k:28s} {mean[k]:9.3f}   {solve[busiest][k]:9.3f}        {solve[0][k]:9.3f} {min(vals):9.3f} {max(vals):9.3f}")
    if rank and len(rank) == n:
        print("   RANKTIME, for the same ranks (inside resid):")
        for k in [k for k in RANKPARTS if k in rank[0]]:
            vals = [r[k] for r in rank]
            print(f"   {'  ' * 8 + k:28s} {sum(vals) / n:9.3f}   {rank[busiest][k]:9.3f}        {rank[0][k]:9.3f} {min(vals):9.3f} {max(vals):9.3f}")


# RANKTIME's parts. The last three are read since results.txt, section 47; in a run made before it `cells` is
# the evaluation less the four lake parts and holds them.
RANKPARTS_SINCE_47 = ["lake_resid", "damping_wait", "rest"]
RANKPARTS = ["residual", "cells", "lake_in", "efsm", "exchange", "lake_out"] + RANKPARTS_SINCE_47
BRIEF = "--brief" in sys.argv[1:]
for p in sys.argv[1:]:
    if p != "--brief":
        summarize(p)

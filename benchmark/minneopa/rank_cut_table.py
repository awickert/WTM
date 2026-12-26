#!/usr/bin/env python3
"""rank_cut_table.py <output of agate_rank_cut.sbatch> ...: one row a run, from the job's own RANKCUT lines
(results.txt, section 47). Nothing is computed here beyond two sums and the ratios named below; nothing is left out.

Input: the lines "RANKCUT round <r> <arm> <owners> <n> ranks (...) exit <rc> wall <s> s; ..." that the job prints
for every run, which hold the node's load before the run, the wall, the evaluations of the residual, and from the
run's RANKTIME lines the mean and the largest over the ranks of every part of an evaluation, summed over the run.

Columns, all seconds summed over the run's evaluations unless said:
  arm      the cut (parallel.rank_cut), with the shape as columns x rows where the job fixed it
  round    the round of the job; the arms are run in turn within a round
  load     the node's 1-minute load before the run (128 cores a node; the node is shared)
  wall     the run's clock time, s
  evals    evaluations of the residual (a count)
  pass     the pass over a rank's cells (RANKTIME cells): the mean rank's, the slowest rank's, slowest / mean
  land     the land cells of the fullest rank / of the mean rank (a count's ratio)
  lake_in  the lake fields brought to the extended FSM, which holds a rank's wait for the slowest pass: mean rank's (largest)
  efsm     the extended FSM on a rank's own lake units: mean (largest) (`walk` in jobs before 2026-12-26)
  exch     the exchanges inside the extended FSM, where a rank waits for the ranks upstream: mean (largest)
  lake_out the answers taken back: mean (largest)
  damp     the wait inside the damping's sum over all ranks: mean (largest)
  eval     the mean rank's whole evaluation as RANKTIME's parts add up: pass + lake_in + efsm + exch + lake_out
           + lake_resid + damp + rest, all mean rank's (a sum made here)
  resid    RANKTIME's residual itself, the mean rank's, where the job printed it (agate_rank_cut.sbatch from
           2026-12-24); it is what eval adds up to, read and not summed
Then, per arm, the MEDIAN over the rounds of slowest pass, mean lake_in, eval and wall, and the least wall.
A wall on a shared node is not a measure by itself (46g): the pass is a rank's own computing and holds.
"""
import re
import sys
from statistics import median

NUM = r"([0-9.]+)"
RESID = re.compile(r"; residual: mean rank " + NUM)
PAT = re.compile(
    r"RANKCUT round (\d+) (\S+) (\S+) (\d+) ranks \(load " + NUM + r" on \d+ cores before\) exit (\d+) wall " + NUM + r" s; "
    r"residual evaluations: (\d+) made.*?pass over the cells: mean rank " + NUM + r", slowest " + NUM + r" \(rank (\d+)\), slowest / mean " + NUM +
    r"; land cells: mean \d+, most \d+ \(rank \d+\), most / mean " + NUM + r"; residual of rank 0 " + NUM +
    r"; mean rank \(largest\): lake_in " + NUM + r" \(" + NUM + r"\) (?:efsm|walk) " + NUM + r" \(" + NUM + r"\) exchange " + NUM + r" \(" + NUM +
    r"\) lake_out " + NUM + r" \(" + NUM + r"\) lake_resid " + NUM + r" \(" + NUM + r"\) damping_wait " + NUM + r" \(" + NUM + r"\) rest " + NUM)

for path in sys.argv[1:]:
    rows = []
    head = ""
    for line in open(path, errors="replace"):
        if line.startswith("RANKCUT job"):
            head = line.strip()
        m = PAT.match(line)
        if m:
            g = m.groups()
            f = [float(v) for v in g[4:5] + g[6:7] + g[8:10] + g[11:]]
            rm = RESID.search(line)
            rows.append(dict(resid=float(rm.group(1)) if rm else None, round=int(g[0]), arm=g[1], owners=g[2], ranks=int(g[3]), load=f[0], rc=int(g[5]), wall=f[1], evals=int(g[7]),
                             pass_mean=f[2], pass_slow=f[3], slow_rank=int(g[10]), pass_ratio=f[4], land_ratio=f[5], res0=f[6],
                             lake_in=f[7], lake_in_max=f[8], efsm=f[9], efsm_max=f[10], exch=f[11], exch_max=f[12], lake_out=f[13],
                             lake_out_max=f[14], lake_resid=f[15], damp=f[17], damp_max=f[18], rest=f[19]))
    if not rows:
        print(f"{path}: no RANKCUT run lines"); continue
    for r in rows:
        r["eval"] = r["pass_mean"] + r["lake_in"] + r["efsm"] + r["exch"] + r["lake_out"] + r["lake_resid"] + r["damp"] + r["rest"]
    print(f"== {head}")
    print(f"   {rows[0]['ranks']} ranks, dev.lake_owners: {rows[0]['owners']}")
    print("   arm          round   load     wall  evals |  pass: mean  slowest  slowest/mean  land most/mean | lake_in mean (largest)    efsm mean (largest)    exch mean (largest)  lake_out mean (largest)    damp mean (largest) |   eval  resid")
    for r in rows:
        print(f"   {r['arm']:12s} {r['round']:5d} {r['load']:6.1f} {r['wall']:8.2f} {r['evals']:6d} | {r['pass_mean']:10.3f} {r['pass_slow']:8.3f} {r['pass_ratio']:13.3f} {r['land_ratio']:15.3f} |"
              f" {r['lake_in']:12.3f} ({r['lake_in_max']:7.3f}) {r['efsm']:12.3f} ({r['efsm_max']:7.3f}) {r['exch']:12.3f} ({r['exch_max']:7.3f}) {r['lake_out']:14.3f} ({r['lake_out_max']:7.3f})"
              f" {r['damp']:12.3f} ({r['damp_max']:7.3f}) | {r['eval']:6.2f}" + ("" if r["resid"] is None else f" {r['resid']:6.2f}") + ("" if r["rc"] == 0 else f"   EXIT {r['rc']}"))
    print("   MEDIAN OVER THE ROUNDS, by arm:  rounds | slowest pass | lake_in, mean rank | eval, mean rank | wall (least wall)")
    arms = []
    for r in rows:
        if r["arm"] not in arms: arms.append(r["arm"])
    for a in arms:
        rr = [r for r in rows if r["arm"] == a]
        print(f"   {a:12s} {len(rr):22d} | {median(r['pass_slow'] for r in rr):12.3f} | {median(r['lake_in'] for r in rr):18.3f} | {median(r['eval'] for r in rr):15.2f} |"
              f" {median(r['wall'] for r in rr):8.2f} ({min(r['wall'] for r in rr):.2f})")

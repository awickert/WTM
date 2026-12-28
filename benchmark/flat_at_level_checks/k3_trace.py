#!/usr/bin/env python3
"""The give trace of tests/lake_in_solve arm k3 (two 20-yr steps), stage by stage, for the grounds of chosen cells.

    k3_trace.py <run dir holding k3_2_trace.{give,err} and its rasters> <inputs dir> ["r,c r,c ..."] [--all-solves]

The trace (WTM_TRACE_GIVE with WTM_TRACE_GIVE_APPEND, src/extended_fsm.hpp) holds EVERY call of the extended FSM: each
lake with a ground above its water (GIVELAKE) and each cell of the ground at that lake's level (GIVECELL), as the call
left them at the END of its stage. A solve is a run of calls with one stage length tau; its LAST call is at the
solve's last iterate. A step is passes x (stage 1, stage 2); the passes of each step are read from the run's
COUPLINGPASS lines, and the last pass's two solves are the step's own (assigned from the end of the trace backwards;
the trace opens with one call of tau 0, the supplied table taken up).
The trace's cell index c is the model's own order, not the raster's (it is not row * columns + column: 2218 of 2309
grounds differ that way, job 11504712). A cell is FOUND, as benchmark/bowl_spilling_diagnose/diag.py finds it: at each
step's last call, among the cells with the trace cell's ground, the one whose stored water in the table the run
wrote for that step (tests/wtm_volume.stored_volume) is the trace's stored_end; the match's error is printed, and a
cell that several raster cells match equally (cells of one ground all standing at their surface) is said to be one of
them. Printed for every cell of a ground that holds one of the chosen cells.
Rates are printed in m/yr (cells) and m3/yr (lakes): the trace's are per second.
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("WTM_TESTS", os.path.join(HERE, "..", "..", "tests")))   # WTM_TESTS: a tree's tests/, run from outside one
import wtm_volume as VOL  # noqa: E402

Y = 31536000.0
args = [a for a in sys.argv[1:] if not a.startswith("--")]
every = "--all-solves" in sys.argv
run, inputs = args[0], args[1]
cells = [tuple(int(v) for v in s.split(",")) for s in (args[2] if len(args) > 2 else "11,14 7,14 8,15 10,15 8,16").split()]
z = rasterio.open(f"{inputs}/twobasin_t0_topography.tif").read(1).astype(float)
phi = rasterio.open(f"{inputs}/twobasin_porosity.tif").read(1).astype(float)
ny, nx = z.shape
tabs = {}
for f in sorted(glob.glob(f"{run}/k3_2_trace_0*.tif")):
    yr = int(re.search(r"_(\d+)yr\.tif$", f).group(1))
    tabs[yr] = rasterio.open(f).read(1).astype(float)

calls, cur = [], None
for line in open(f"{run}/k3_2_trace.give"):
    t = line.split()
    if not t:
        continue
    if t[0] == "GIVECALL":
        cur = dict(call=int(t[1].split("=")[1]), tau=float(t[2].split("=")[1]), lakes=[], cells={})
        calls.append(cur)
    elif t[0] == "GIVELAKE":
        cur["lakes"].append(dict(x.split("=", 1) for x in t[1:]))
    elif t[0] == "GIVECELL":
        d = dict(x.split("=", 1) for x in t[1:])
        cur["cells"][int(d["c"])] = d
solves = []
for c in calls:
    if solves and solves[-1][-1]["tau"] == c["tau"]:
        solves[-1].append(c)
    else:
        solves.append([c])
passes = {}
for line in open(f"{run}/k3_2_trace.err", errors="replace"):
    m = re.match(r"COUPLINGPASS step=(\d+) pass=(\d+)", line)
    if m:
        passes[int(m.group(1))] = int(m.group(2))
print(f"TRACE {run}/k3_2_trace.give: {len(calls)} calls in {len(solves)} solves (runs of one tau); passes by step (COUPLINGPASS): {passes}")
print("  solves in order, (tau in yr, calls): " + " ".join(f"({s[0]['tau'] / Y:.4f}, {len(s)})" for s in solves))
step_of, at = {}, len(solves)
for st in sorted(passes, reverse=True):
    step_of[st] = (solves[at - 2], solves[at - 1])
    at -= 2 * passes[st]
where = {}   # trace index -> (row, column), or a tuple of the cells that match equally
for st in sorted(step_of):
    last = step_of[st][1][-1]
    yr = 20 * st
    if yr not in tabs:
        continue
    V = VOL.stored_volume(tabs[yr], phi, smoothing=0.01, taper=True)
    worst, n = 0.0, 0
    for i, d in last["cells"].items():
        if d["made"] != "1":
            continue
        cand = [(int(r), int(q)) for r, q in np.argwhere(np.abs(z - float(d["z"])) < 1e-4)]
        err = sorted((abs(V[r, q] - float(d["stored_end"])), (r, q)) for r, q in cand)
        if not err:
            continue
        n += 1
        same = [rq for e, rq in err if e - err[0][0] < 1e-9]
        worst = max(worst, err[0][0])
        if len(same) == 1 and err[0][0] < 1e-6:
            where[i] = same[0]
        elif i not in where:
            where[i] = tuple(same)
    print(f"  FOUND at step {st}'s last call ({yr} yr): {n} cells made; largest |stored water of the table - stored_end| over their best matches {worst:.3e} m")
zs = {round(z[r, q], 3) for (r, q) in cells}


def show(tag, c):
    print(f"  {tag}: call {c['call']}, tau {c['tau'] / Y:.6f} yr")
    for L in c["lakes"]:
        R, lack, s = float(L["R"]), float(L["lack"]), float(L["s"])
        mine = [d for d in c["cells"].values() if d["k"] == L["k"]]
        made = [d for d in mine if d["made"] == "1"]
        nroom = sum(1 for d in made if float(d["S_minus_surf"]) < 0)
        print(f"     LAKE k={L['k']} regime={L['regime']} ground {L['mg']} of {L['ng']} at {float(L['ground_z']):.4f} m ({len(mine)} cells: {len(made)} made, {nroom} below their surface, "
              f"{sum(int(d['pin']) for d in made)} pinned), level {float(L['level']):.6f}, sill {float(L['sill']):.4f}; R {R * Y:.5e} m3/yr, lack of the cells at their surface {lack * Y:.5e} m3/yr, "
              f"room_area {float(L['room_area']):.4e} m2, s (the trace's own formula) {s * Y:.6f} m/yr, to_ocean {float(L['to_ocean']):.4e} m3")
    for i, d in sorted(c["cells"].items(), key=lambda kv: (kv[1]["k"], float(kv[1]["z"]), kv[0])):
        if round(float(d["z"]), 3) not in zs:
            continue
        w = where.get(i)
        name = "(%d,%d)" % w if w and isinstance(w[0], int) else ("one of " + " ".join("(%d,%d)" % x for x in w) if w else "not found")
        if d["made"] != "1":
            print(f"     cell c={i} {name} ground {float(d['z']):.4f} lake k={d['k']}: not made in this call")
            continue
        inflow, lack, give = (float(d[k]) * Y for k in ("inflow", "lack", "give"))
        s0, s1 = float(d["stored0"]), float(d["stored_end"])
        print(f"     cell c={i} {name} ground {float(d['z']):.4f} lake k={d['k']}: inflow {inflow: .5f}  lack {lack: .5f}  give {give: .5f} m/yr  inflow+give {inflow + give: .5f}; "
              f"pin {d['pin']} held {d['held']} wet {d['wet']}; stored water: stage start {s0: .5f}, stage end {s1: .5f} m (change {s1 - s0: .5f}); S - surface {float(d['S_minus_surf']): .5f}")
    seen = {round(float(d["z"]), 3) for d in c["cells"].values()}
    for (r, q) in cells:
        if round(z[r, q], 3) not in seen:
            print(f"     cell ({r},{q}) ground {z[r, q]:.4f}: its ground is not the ground at any lake's level in this call")


print("\nTHE TABLES THE RUN WROTE, water table against the ground (m): " + "; ".join(
    f"({r},{q}) " + " ".join(f"{yr} yr {tabs[yr][r, q]:.4f}" for yr in sorted(tabs)) for (r, q) in cells))
for st in sorted(step_of):
    for sg, sv in zip((1, 2), step_of[st]):
        show(f"STEP {st} STAGE {sg} (last pass, last call of its solve)", sv[-1])
if every:
    print("\nEVERY SOLVE, its last call:")
    for i, s in enumerate(solves):
        show(f"solve {i + 1} of {len(solves)}", s[-1])

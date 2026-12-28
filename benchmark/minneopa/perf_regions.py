#!/usr/bin/env python3
"""perf_regions.py <perf script output, .gz or plain> <binary>

The samples of `perf record -g` of one wtm.x run, by part of the residual evaluation of model: fully_coupled, read from
the call chain (addr2line -i on every frame, as perf_lines.py does):
  the model's lines of FormFunctionLocal (src/transient_groundwater.cpp) around the walk's call, and inside the walk's
  call the line of lake_network_margin (src/lake_network.hpp) and, under the walk (its line 3178), the line of the walk's
  own body that holds the sample. A library function built without frame pointers (std::_Rb_tree_increment, memmove,
  memset) hides its caller: its samples are counted under the frame above that caller, named as such.
For agate_efsm_passes.sbatch (2026-12-26). The line ranges are those of 962871db's sources.
"""
import gzip, re, subprocess, sys
from collections import Counter

src, binary = sys.argv[1], sys.argv[2]
frame = re.compile(r"^\s*([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$")
opener = gzip.open if src.endswith(".gz") else open
samples, cur = [], []
with opener(src, "rt", errors="replace") as f:
    for line in f:
        m = frame.match(line)
        if m:
            cur.append((int(m.group(1), 16), m.group(2), m.group(3)))
        elif not line.strip():
            if cur:
                samples.append(cur)
            cur = []
if cur:
    samples.append(cur)
n = len(samples)
bname = binary.rsplit("/", 1)[-1]
addrs = sorted({(ip if i == 0 else ip - 1) for s in samples for i, (ip, sym, dso) in enumerate(s) if dso.endswith(bname)})
p = subprocess.run(["addr2line", "-a", "-f", "-i", "-C", "-e", binary], input="\n".join(f"{a:x}" for a in addrs) + "\n",
                   stdout=subprocess.PIPE, universal_newlines=True)
chain, lines, i = {}, p.stdout.splitlines(), 0
while i < len(lines):
    if re.fullmatch(r"0x[0-9a-f]+", lines[i]):
        at = int(lines[i], 16); chain[at] = []; i += 1; continue
    loc = re.sub(r" \(discriminator \d+\)", "", lines[i + 1] if i + 1 < len(lines) else "??:0").rsplit("/", 1)[-1]
    chain[at].append((re.sub(r"\(.*", "", lines[i])[:60], loc)); i += 2


def stack(s):   # outermost first; a library frame keeps its symbol
    out = []
    for i, (ip, sym, dso) in enumerate(s):
        if dso.endswith(bname):
            out.extend(chain.get(ip if i == 0 else ip - 1, [(sym, "??")]))
        else:
            out.append((re.sub(r"\+0x[0-9a-f]+$", "", sym), "lib:" + dso.rsplit("/", 1)[-1]))
    return list(reversed(out))


def at(loc, name):
    m = re.fullmatch(re.escape(name) + r":(\d+)", loc)
    return int(m.group(1)) if m else None


WALK = [(1338, 1989, "walk: setup (arrays, lambdas, leaves made lakes)"), (1990, 2090, "walk: standing (first phase or memo taken up)"),
        (2091, 2103, "walk: shedding (LakeShedding::make over every cell)"), (2104, 2129, "walk: units' order set up"),
        (2130, 2146, "walk: next_unit (the scan of the free units)"), (2147, 2149, "walk: take_unit"),
        (2150, 3072, "walk: inside the units"), (3073, 3086, "walk: send_unit, finish"), (3087, 3157, "walk: end")]
MARGIN = [(3167, 3176, "margin: the result's four arrays assigned"), (3177, 3177, "margin: lake_hand"), (3179, 3182, "margin: answers copied into the arrays")]
TG = [(3730, 3744, "model: lake_in (five gathers)"), (3745, 3776, "model: before the walk (direct_stage, pipe)"),
      (3781, 3789, "model: after the walk (tallies)"), (3790, 3795, "model: lake_out (three scatters)"),
      (3796, 3816, "model: lake_resid (the loop over owned cells)")]
reg, sub = Counter(), Counter()
for s in samples:
    st = stack(s)
    name = None
    tg = [at(l, "transient_groundwater.cpp") for f, l in st if f.startswith("FanDarcyGroundwater::FormFunctionLocal") or l.startswith("transient_groundwater.cpp")]
    tg = [x for x in tg if x is not None]
    walk_call = any(l == "transient_groundwater.cpp:3780" or l == "transient_groundwater.cpp:3777" for f, l in st)
    if walk_call:
        ln = [at(l, "lake_network.hpp") for f, l in st]
        idx = [k for k, (f, l) in enumerate(st) if l == "lake_network.hpp:3178"]
        if idx:
            k = idx[0]
            inner = st[k + 1] if k + 1 < len(st) else None
            if inner is None:
                name = "walk: (leaf in the walk's own frame)"
            elif inner[1].startswith("lib:"):
                name = f"walk: caller hidden, library {inner[0]}"
            else:
                x = at(inner[1], "lake_network.hpp")
                name = next((r for a, b, r in WALK if x is not None and a <= x <= b), f"walk: other {inner[1]}")
                sub[(name, inner[1])] += 1
        else:
            m = [x for x in ln if x is not None and 3163 <= x <= 3212]
            if m:
                x = m[0]
                name = next((r for a, b, r in MARGIN if a <= x <= b), f"margin: other line {x}")
                if x == 3177:
                    ins = [at(l, "lake_network.hpp") for f, l in st]
                    ins = [y for y in ins if y is not None and 1282 <= y <= 1320]
                    sub[(name, f"lake_network.hpp:{ins[0] if ins else '?'}")] += 1
            else:
                name = "walk call: other (lake_network_path, wrapper)"
    elif tg:
        x = tg[0]
        name = next((r for a, b, r in TG if a <= x <= b), None)
        if name is None:
            name = "model: the pass over the cells (to line 3727)" if x <= 3727 else f"model: other FormFunctionLocal line {x}"
    elif any(f.startswith("FanDarcyGroundwater::FormFunctionLocal") for f, l in st):
        name = "model: FormFunctionLocal, line unknown (OpenMP outlined body)"
    else:
        name = "outside the residual (solver, convergence test, setup)"
    reg[name] += 1
print(f"PERFREGIONS samples {n} ({n / 999.0:.1f} s at 999 Hz) from {src}")
for k, v in sorted(reg.items(), key=lambda kv: -kv[1]):
    print(f"REGION {v:8d} {100.0 * v / n:6.2f}% {v / 999.0:8.2f}s  {k}")
for (r, l), v in sorted(sub.items(), key=lambda kv: -kv[1])[:150]:
    print(f"LINE   {v:8d} {100.0 * v / n:6.2f}% {v / 999.0:8.2f}s  {r} @ {l}")

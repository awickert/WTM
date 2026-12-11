#!/usr/bin/env python3
"""Build the inputs and configs for the handoff-scaling check. Writes into this directory only."""
import os, re, shutil, sys
import numpy as np, rasterio
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/awickert/models/WTM"
SRC = f"{REPO}/tests/coupling_iteration"
# fixture "fill": the suite's own inputs. fixture "slug": same, plus 2 m of standing water on rim rows 2..4
for fx in ("fill", "slug"):
    d = f"{HERE}/inputs_{fx}"
    if os.path.isdir(d): shutil.rmtree(d)
    shutil.copytree(f"{SRC}/inputs", d)
p = f"{HERE}/inputs_slug/coupling_iteration_t0_starting_wt.tif"
with rasterio.open(p) as r: prof, a = r.profile, r.read(1)
a[2:5, 2:22] = 2.0
with rasterio.open(p, "w", **prof) as w: w.write(a, 1)
print("slug: cells with standing water", int((a > 0).sum()), "depth 2.0 m")

base = open(f"{SRC}/config_transient.yaml").read()
adapt = """    mode: adaptive
    dt: 985500
    dt_min: "9.855s"
    error_tol: 0.5
    grow: 1.5
    shrink: 0.25
    grow_if_niter_leq: 8
    max_retries: 15
    norm: rms
"""
def cfg(stem, fx, iters, mode, div=1):
    s = base.replace("@INPUTS@", f"{HERE}/inputs_{fx}").replace("@WORK@", f"{HERE}/out").replace("@STEM@", stem).replace("@ITER@", str(iters))
    if mode == "fixed":
        blk = f"    mode: fixed\n    dt: {985500/div!r}\n    error_tol: 0.1\n"
        s = re.sub(r'report_interval: "4"', f'report_interval: "{4*div}"', s)
    else:
        blk = adapt
    i0 = s.index("  time_step:\n") + len("  time_step:\n"); i1 = s.index("dev:\n")
    s = s[:i0] + blk + s[i1:]
    s = s.replace("dt: false", "dt: true") if "trace" in s else s
    open(f"{HERE}/{stem}.yaml", "w").write(s)
os.makedirs(f"{HERE}/out", exist_ok=True)
for fx in ("fill", "slug"):
    cfg(f"{fx}_ref",  fx, 1, "fixed", 32)
    cfg(f"{fx}_ref4", fx, 4, "fixed", 32)
    cfg(f"{fx}_f1",   fx, 1, "fixed", 1)
    cfg(f"{fx}_a1",   fx, 1, "adaptive")
    cfg(f"{fx}_a4",   fx, 4, "adaptive")

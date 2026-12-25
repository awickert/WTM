#!/usr/bin/env python3
"""pass_by_cells.py <output of agate_rank_cut.sbatch>: WHAT A RANK'S PASS OVER ITS CELLS COSTS BY KIND OF CELL
(results.txt, section 47).

Input: the RANKTIME lines the job prints for round 1 of each arm ("RANKCUT round 1 <arm> RANKTIME rank=... "),
one a rank, each with the rank's seconds in its pass over its cells summed over the run (cells=), the cells it
holds, whatever the shape they make (grid_cells=), and the land cells among them (land_cells=), all written by the
run itself.

For each arm, and for all arms together, the least-squares fit WITH NO CONSTANT TERM of
    seconds = a * land_cells + b * (grid_cells - land_cells)
over the ranks. Printed: a and b in seconds per million cells; b / a, what a cell outside the mask costs against
a land cell; and the largest misfit of any rank beside the largest pass. No rank is left out and nothing is
weighted. Where the ranks hold land cells alone there is no b to find, and the fit is not for such a run. The
fit says how the seconds divide between the two kinds of cell in THESE runs; it is not a law."""
import re
import sys

import numpy as np

arms = {}
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"RANKCUT round 1 (\S+) RANKTIME (.*)", line)
    if not m:
        continue
    v = dict(kv.split("=") for kv in m.group(2).split())
    arms.setdefault(m.group(1), []).append((float(v["land_cells"]), float(v["grid_cells"]) - float(v["land_cells"]), float(v["cells"])))
print(f"{sys.argv[1].split('/')[-1]}: seconds of a rank's pass over its cells = a * land cells + b * cells outside the mask (least squares, no constant)")
everything = []
for arm, rows in list(arms.items()) + [("all arms", None)]:
    if rows is None:
        rows = everything
    else:
        everything += rows
    A = np.array(rows)
    (a, b), *_ = np.linalg.lstsq(A[:, :2], A[:, 2], rcond=None)
    misfit = np.abs(A[:, :2] @ np.array([a, b]) - A[:, 2]).max()
    print(f"  {arm:12s} ranks {len(rows):4d}: a = {1e6 * a:7.2f} s per million land cells, b = {1e6 * b:6.2f} s per million cells outside the mask; "
          f"b / a = {b / a:.4f} (1 / {a / b:.1f}); largest misfit {misfit:.3f} s, largest pass {A[:, 2].max():.3f} s")

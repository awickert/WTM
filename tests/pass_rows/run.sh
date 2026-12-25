#!/usr/bin/env bash
# ASSUMES: fixed-dt, mpi-identity, surface-water-routing   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# PASS ROWS: does the residual's pass over each row's stretch of cells write what the pass over every cell
# writes, to the last bit, at every evaluation, on every rank?
#
# WHY THIS SUITE EXISTS. The pass over a rank's cells in the residual computes, of each row, only the stretch
# from its first land cell to its last (src/pass_rows.hpp; benchmark/minneopa/results.txt, section 50). A cell
# outside its row's stretch takes its own head as its residual, a copy, and its 1/T is not computed. The
# answer must not move by a bit. output.trace.pass_check is the identity for that, made where the stretches
# act: in every evaluation the pass over the stretches and the pass over every cell are both made, from the
# same arrays, and every entry of every array the pass writes is compared; PASSCHECK gives the counts and any
# difference ends the run with exit 1. The unit cases (src/test_pass_rows.cpp) hold the stretches themselves;
# this suite holds the model's own pass, with everything it writes.
#
# The fixture (make_inputs.py) is one mask with every kind of row: a row that is all land, rows whose land
# starts and ends at different columns, cells outside the mask BETWEEN land cells of a row (a hole inside the
# land, and gaps), a row with no land between rows that have some, and rows with no land at the end, so that
# a cut into four rows of rectangles leaves a rank with no land at all. It is run with a ring of cells
# outside the mask around it and the lakes in the solve (config.yaml), and without the ring, so that land
# stands at the edge of the grid, under both land boundaries, with the routing off and with FillSpillMerge
# between the solves (config_edge.yaml).
#
# THE LAYOUT'S CELLS AND FACES. Every checked arm also has output.trace.layout_check on: the pass goes over the
# lists of cells and the table of faces that the layout gives (src/layout.hpp), and beside it is made the pass over
# rows and columns as it was before them, which works out at each face what lies across it from the ground as it is
# at that evaluation. LAYOUTCHECK gives the counts. In the `ground` arms the ground changes at every report of a
# transient run, and the table of faces must be made again with it.
#
# Asserts:
#   SEES     : the fixture shows what the suite is for, read from PASSCHECK itself. Every checked arm
#              compared entries in evaluations of every rank. On one rank the stretches hold MORE cells
#              than the land (the cells between land cells are visited: 22 of them) and FEWER than the
#              grid. In the arms cut into four rows of rectangles one rank has no land and still made
#              evaluations. With the lakes in the solve the arrays compared include the lake fields. LAYOUTCHECK
#              compared what PASSCHECK did. In the ground arms the rise that land cells at the edge of the grid
#              take for their off-map face differs between the two times, and the change moves the answer.
#   RAN      : every arm ran to its end (a checked arm may end with exit 1, the check's own verdict: SAME).
#   SAME     : in every checked arm, on every rank, no entry differs in either check, and the run ends with exit 0.
#   PLAIN    : each checked arm, which goes on with what the pass over every cell wrote, and the same arm
#              with the check off, which is the pass over the stretches alone, write the same rasters, every
#              band of every report, 0 exactly. The pass as it was and the pass as it is, end to end.
#   RANKS    : with the lakes in the solve, one rank and four (two ways) and six give the same stored water.
#
# SHOWN TO BITE (2026-12-24, Agate; benchmark/minneopa/results.txt, section 50): with a row's stretch ended one
# cell short in PassRows, SAME fails in every checked arm (PASSCHECK counts the entries), and RAN and PLAIN fail:
# an unchecked run then computes with the wrong pass and its steps are refused.
# For the layout's cells and faces (2026-12-25, Agate job 11138654): with the table of faces NOT made again when the
# ground changes, SAME fails in the two checked ground arms and nowhere else, on LAYOUTCHECK alone; with one cell left
# out of the list of cells, and with two of a cell's faces exchanged, SAME fails in every checked arm.
#
# Usage:  tests/pass_rows/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
[[ -f inputs/passrows_ring_porosity.tif && -f inputs/passrows_edge_t1_topography.tif ]] || python3 make_inputs.py >/dev/null
make_work passrows
PY="${PY:-python3}"; export OMP_NUM_THREADS=1
MPIRUN="${MPIRUN:-mpirun}"
INPUTS=$(readlink -f inputs)

# No arm's exit ends the suite here: a checked arm ends with exit 1 when the check counts a difference, which SAME
# reads, and an unchecked arm whose pass is wrong may not run to its end at all, which RAN and PLAIN read.
launch() { # $1 stem, $2 ranks, then the options of the grid's cut
  local stem=$1 n=$2; shift 2
  if [ "$n" -gt 1 ]; then $MPIRUN -n "$n" "$WTM" "$WORK/$stem.yaml" "$@" > "$WORK/$stem.err" 2>&1
  else "$WTM" "$WORK/$stem.yaml" "$@" > "$WORK/$stem.err" 2>&1; fi
  echo "$?" > "$WORK/$stem.rc"
}
ring_arm() { # $1 stem, $2 check (true|false), $3 ranks, then the options of the grid's cut
  local stem=$1 check=$2 n=$3; shift 3
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$stem|g" -e "s|@CHECK@|$check|" config.yaml > "$WORK/$stem.yaml"
  launch "$stem" "$n" "$@"
}
# The ground of the run (RUNTYPE, TEND): as it is at t0, or changing from t0 to TEND at every report.
RUNTYPE=equilibrium; TEND=t0
edge_arm() { # $1 stem, $2 check, $3 routing (off|continuous), $4 land boundary, $5 ranks, then the options of the grid's cut
  local stem=$1 check=$2 routing=$3 land=$4 n=$5; shift 5
  sed -e "s|@INPUTS@|$INPUTS|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$stem|g" -e "s|@CHECK@|$check|" \
      -e "s|@ROUTING@|$routing|" -e "s|@ITERS@|$(coupling_iters_for "$routing")|" -e "s|@LAND@|$land|" \
      -e "s|@RUNTYPE@|$RUNTYPE|" -e "s|@TEND@|$TEND|" config_edge.yaml > "$WORK/$stem.yaml"
  launch "$stem" "$n" "$@"
}
ROWS4=(-da_processors_x 1 -da_processors_y 4)   # four rows of rectangles: the last (or the first) holds no land

echo "=== pass rows: the pass over each row's stretch against the pass over every cell ==="
ring_arm ring_n1        true  1
ring_arm ring_n1_plain  false 1
ring_arm ring_n4        true  4
ring_arm ring_n4_plain  false 4
ring_arm ring_rows4     true  4 "${ROWS4[@]}"
ring_arm ring_n6        true  6
edge_arm edge_off        true  off        neumann_toposlope   1
edge_arm edge_off_plain  false off        neumann_toposlope   1
edge_arm edge_rows4      true  off        neumann_toposlope   4 "${ROWS4[@]}"
edge_arm edge_dir        true  off        dirichlet_sea_level 4
edge_arm edge_dir_plain  false off        dirichlet_sea_level 4
edge_arm edge_fsm        true  continuous neumann_toposlope   4
edge_arm edge_fsm_plain  false continuous neumann_toposlope   4
RUNTYPE=transient
TEND=t1 edge_arm ground_n1        true  off neumann_toposlope 1
TEND=t1 edge_arm ground_n1_plain  false off neumann_toposlope 1
TEND=t1 edge_arm ground_rows4     true  off neumann_toposlope 4 "${ROWS4[@]}"
TEND=t0 edge_arm ground_still     false off neumann_toposlope 1   # the same run on ground that stays as it is at t0

# RANKS_TOL: the largest difference in stored water (m) at any land cell between one rank and several, at any
#   report. Taken from tests/lake_in_solve (the same config), where it is derived: ten times the tolerance each
#   solve is asked for in water (water_volume_tol, 1e-08). Measured here, 2026-12-24: 2.0e-12 m of water table.
export RANKS_TOL=1e-7
W="$WORK" "$PY" - <<'PYEOF'
import glob, os, re, sys
import numpy as np
import rasterio
sys.path.insert(0, "..")
import wtm_volume as VOL

W = os.environ["W"]
fails = []
def check(name, cond, detail):
    print(f"  {'OK  ' if cond else 'FAIL'}  {name}: {detail}")
    if not cond: fails.append(name)
def passcheck(arm, name="PASSCHECK"):
    """The PASSCHECK (or LAYOUTCHECK) lines of an arm: a list of dicts by rank, and the dict of the line for all ranks."""
    ranks, total = [], None
    for line in open(f"{W}/{arm}.err", errors="replace"):
        if line.startswith(name + " rank="):
            ranks.append({k: float(v) for k, v in (kv.split("=") for kv in line.split()[1:])})
        elif line.startswith(name + " all ranks:"):
            total = {k: float(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
            total["arrays"] = re.findall(r"([\w/]+) \d+(?:,|\s|$)", line.split("by array:")[1])
    return ranks, total
def rasters(arm):
    return sorted(glob.glob(f"{W}/{arm}_0*.tif"))
def bands(path):
    with rasterio.open(path) as s: return s.read()
def exit_of(arm): return int(open(f"{W}/{arm}.rc").read())

CHECKED = ["ring_n1", "ring_n4", "ring_rows4", "ring_n6", "edge_off", "edge_rows4", "edge_dir", "edge_fsm", "ground_n1", "ground_rows4"]
PAIRS = [("ring_n1", "ring_n1_plain"), ("ring_n4", "ring_n4_plain"), ("edge_off", "edge_off_plain"),
         ("edge_dir", "edge_dir_plain"), ("edge_fsm", "edge_fsm_plain"), ("ground_n1", "ground_n1_plain")]
seen = {a: passcheck(a) for a in CHECKED}
layout = {a: passcheck(a, "LAYOUTCHECK") for a in CHECKED}

# RAN
ALL = CHECKED + [b for _, b in PAIRS] + ["ground_still"]
ended = {a: os.path.exists(f"{W}/{a}.rc") and (exit_of(a) == 0 or (a in CHECKED and exit_of(a) == 1 and seen[a][1] is not None)) for a in ALL}
check("RAN (every arm ran to its end)", all(ended.values()),
      f"{sum(ended.values())} of {len(ALL)}" + "".join(f"; {a}: exit {exit_of(a)}" for a in ALL if not ended[a]))

# SEES
quiet = [a for a in CHECKED if seen[a][1] is None or seen[a][1]["compared"] <= 0 or any(r["evaluations"] <= 0 or r["compared"] <= 0 for r in seen[a][0])]
check("SEES (every checked arm compared entries, in evaluations of every rank)", not quiet,
      "; ".join(f"{a}: {seen[a][1]['evaluations']:.0f} evaluations, {seen[a][1]['compared']:.0f} entries" for a in CHECKED if seen[a][1]) + (f"; NOT: {quiet}" if quiet else ""))
unlike = [a for a in CHECKED if layout[a][1] is None or seen[a][1] is None or
          any(layout[a][1][k] != seen[a][1][k] for k in ("evaluations", "compared", "arrays"))]
check("SEES (LAYOUTCHECK compared the entries and arrays that PASSCHECK did, in every checked arm)", not unlike,
      f"{len(CHECKED) - len(unlike)} of {len(CHECKED)} arms" + (f"; NOT: {unlike}" if unlike else ""))
for a in ("ring_n1", "edge_off"):
    r = seen[a][0][0] if seen[a][0] else {"land_cells": 0, "stretch_cells": 0, "grid_cells": 0}
    check(f"SEES ({a}: the stretches hold more cells than the land and fewer than the grid)",
          r["land_cells"] < r["stretch_cells"] < r["grid_cells"] and r["stretch_cells"] - r["land_cells"] == 22,
          f"grid {r['grid_cells']:.0f}, stretches {r['stretch_cells']:.0f}, land {r['land_cells']:.0f}")
for a in ("ring_rows4", "edge_rows4"):
    bare = [r for r in seen[a][0] if r["land_cells"] == 0]
    check(f"SEES ({a}: a rank with no land, which still made evaluations and computes no cell)",
          len(seen[a][0]) == 4 and len(bare) >= 1 and all(r["evaluations"] > 0 and r["stretch_cells"] == 0 and r["compared"] > 0 for r in bare),
          "; ".join(f"rank {r['rank']:.0f}: land {r['land_cells']:.0f}, stretches {r['stretch_cells']:.0f}, evaluations {r['evaluations']:.0f}" for r in seen[a][0]))
arrays = seen["ring_n1"][1]["arrays"] if seen["ring_n1"][1] else []
check("SEES (with the lakes in the solve, everything a land cell is given is compared)",
      all(n in arrays for n in ("f", "1/T", "scale", "exfiltration", "evap_path", "lake_q", "lake_s0", "own_end", "own_evap", "own_at")),
      f"arrays: {', '.join(arrays)}")

# The ground arms: the rise at the edge of the grid is another at t1, and it is the ground that moves the answer.
land_edge = bands("inputs/passrows_edge_t0_mask.tif")[0] > 0
def edge_rises(time):
    """The rise of the ground from the opposite neighbor at every off-map face of a land cell that has one."""
    z = bands(f"inputs/passrows_edge_{time}_topography.tif")[0].astype(np.float64)
    faces = [(z[:, 0] - z[:, 1], land_edge[:, 0]), (z[:, -1] - z[:, -2], land_edge[:, -1]),
             (z[0] - z[1], land_edge[0]), (z[-1] - z[-2], land_edge[-1])]
    return np.concatenate([rise[land] for rise, land in faces])
moved = np.abs(edge_rises("t1") - edge_rises("t0"))
last_n, last_s = rasters("ground_n1_plain"), rasters("ground_still")
answer = float(np.abs(bands(last_n[-1])[0].astype(np.float64) - bands(last_s[-1])[0])[land_edge].max()) if last_n and last_s else 0.0
check("SEES (the ground arms: the rise at the off-map faces of land cells changes, and the change of the ground moves the answer)",
      np.count_nonzero(moved) > moved.size / 2 and answer > 0.0,
      f"the rise changes at {np.count_nonzero(moved)} of {moved.size} off-map faces, by up to {moved.max() if moved.size else 0:.2f} m; "
      f"the last table differs from that of the run on still ground by up to {answer:.3g} m")

# SAME
differ = {a: seen[a][1]["differences"] + layout[a][1]["differences"] for a in CHECKED if seen[a][1] and layout[a][1]}
exits = {a: exit_of(a) if os.path.exists(f"{W}/{a}.rc") else -1 for a in CHECKED}
check("SAME (no entry differs in either check, on any rank, at any evaluation of any checked arm; every run ends with exit 0)",
      len(differ) == len(CHECKED) and all(v == 0 for v in differ.values()) and all(v == 0 for v in exits.values()),
      "; ".join(f"{a}: {differ.get(a, float('nan')):.0f} differences, exit {exits[a]}" for a in CHECKED))

# PLAIN
for a, b in PAIRS:
    ra, rb = rasters(a), rasters(b)
    worst, same_bits = 0.0, len(ra) == len(rb) and len(ra) > 0
    for pa, pb in zip(ra, rb):
        A, B = bands(pa), bands(pb)
        same_bits = same_bits and A.shape == B.shape and A.tobytes() == B.tobytes()
        if A.shape == B.shape: worst = max(worst, float(np.nanmax(np.abs(A.astype(np.float64) - B.astype(np.float64)))))
    check(f"PLAIN ({a} and {b}: the pass over every cell and the pass over the stretches write the same rasters)",
          same_bits, f"{len(ra)} and {len(rb)} reports, every band the same bytes: {same_bits}; largest difference {worst:.3e}")

# RANKS. Two water tables are compared as STORED WATER (m of water at each cell), the model's own norm.
tol = float(os.environ["RANKS_TOL"])
def band1(path):
    with rasterio.open(path) as s: return s.read(1).astype(np.float64)
land = band1("inputs/passrows_ring_t0_mask.tif") > 0
poro = band1("inputs/passrows_ring_porosity.tif")
for a in ("ring_n4", "ring_rows4", "ring_n6"):
    ra, rb = rasters("ring_n1"), rasters(a)
    if not ra or len(ra) != len(rb):
        check(f"RANKS (ring_n1 and {a} give the same water table, at every report)", False, f"{len(ra)} and {len(rb)} reports")
        continue
    worst = max(float(VOL.volume_diff(band1(pa), band1(pb), poro, taper=True)[land].max()) for pa, pb in zip(ra, rb))
    check(f"RANKS (ring_n1 and {a} give the same water table, at every report)", worst < tol,
          f"{len(ra)} and {len(rb)} reports, largest difference {worst:.2e} m of water (tol RANKS_TOL={tol})")

print("PASS ROWS: ALL PASSED" if not fails else f"PASS ROWS: FAILED ({len(fails)})")
sys.exit(1 if fails else 0)
PYEOF

#!/usr/bin/env python3
"""The checks of tests/regions (run.sh has what they are and why). It works from ONE thing per run, `owner`: the rank that
holds each cell. For the rectangles that is made from the widths and heights the run prints, for an owner map it is the
map. Nothing below knows which it was, so the arms of owner maps are judged as the rectangles are.

Usage: judge.py WORK     with WORK/ran.tsv: stem, map, cut, ranks, crosses for every run made ("-" for the 1-rank runs)
"""
import glob
import os
import re
import sys

import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import owner_maps  # noqa: E402
import wtm_volume as VOL  # noqa: E402
from wtm_log import RunLog  # noqa: E402

W = sys.argv[1]
TOL = {k: float(os.environ[k]) for k in ("TABLE_TOL", "LINKS_TOL", "CLOSES_TOL", "RESID_TOL", "BOOKS_TOL", "FLOW_MIN", "CHANGE_MIN")}
WET = 1e-3        # m of standing water that make a cell part of a lake, as in the other lake suites
REPORTS, STEPS = 7, 12
YEAR = 31536000.0
UNITS = re.compile(r"lakes in the solve: (\d+) units of lakes, each run on the rank that holds it; (\d+) lie on more than one rank; "
                   r"(\d+) overflow links cross ranks")
CUT = re.compile(r"rank cut: \w+ \(parallel.rank_cut\): (\d+) columns by (\d+) rows of rectangles; land cells in a rank: most (\d+), "
                 r"mean \S+, fewest (\d+).*; widths([ \d]+); heights([ \d]+)")
EFSM = re.compile(r"lakes in the solve: \d+ extended FSM calls; events \d+, lakes filling to a sill (\d+), merges (\d+), splits \d+; "
                  r"calls that ran out of their event guard: (\d+)")
LINKED = re.compile(r"water handed across rank links over (\d+) accepted step\(s\): (\S+) m3 sent, (\S+) m3 received")
COLUMNS = ["total_recharge_added", "total_evap_removed", "total_loss_to_ocean", "total_ocean_outflow", "stored_volume"]
failed = False


def check(name, faults, detail):
    """`faults`: what went wrong, one text for each; none is a pass."""
    global failed
    failed |= bool(faults)
    print(f"  {'FAIL' if faults else 'OK  '} {name}: {detail}" + "".join(f"\n         {f}" for f in faults))


def tif(path):
    with rasterio.open(path) as s:
        return s.read(1).astype(float)


class Map:
    def __init__(self, name):
        inp = os.path.join(HERE, "inputs", name)
        self.land = tif(f"{inp}_t0_mask.tif") > 0
        self.ground = tif(f"{inp}_t0_topography.tif")
        self.full = owner_maps.L.full_depth(self.ground.astype("float32"), self.land) * self.land
        self.poro = tif(f"{inp}_porosity.tif")
        with rasterio.open(f"{inp}_t0_mask.tif") as s:
            dy = s.transform.a * 111195.0   # m, north to south
        # Water a year between two cells for each meter of head, near enough for a flow that is only asked to be there.
        self.per_year = tif(f"{inp}_horizontal_ksat.tif").max() * 200.0 * YEAR / dy ** 2   # K x fdepth.a x year / cell^2


class Run:
    def __init__(self, stem, name, cut, ranks, crosses):
        self.stem, self.map, self.cut, self.ranks, self.crosses = stem, name, cut, int(ranks), crosses.split(",")
        self.say = open(f"{W}/{stem}.err", errors="replace").read()
        self.table = [tif(f) for f in sorted(glob.glob(f"{W}/{stem}_0*.tif"))]
        self.log = RunLog(f"{W}/{stem}.txt")
        self.steps = self.rows("BUDGETTRACE")
        self.links = self.rows("LINKTRACE")
        self.sent = sum(d["sent"] for d in self.links)
        self.units = [tuple(map(int, u)) for u in UNITS.findall(self.say)]
        self.efsm = EFSM.search(self.say)

    def rows(self, tag):
        return [{k: float(v) for k, v in (t.split("=", 1) for t in m.split())}
                for m in re.findall(tag + r"((?: [a-z_]+=[-+.0-9e]+)+)", self.say)]

    def owners(self, land):
        """(the rank of every cell, a fault or None)"""
        if self.cut.endswith(".asc"):
            return owner_maps.read_map(f"{W}/{self.stem}.owner.asc"), None
        m = CUT.search(self.say)
        if not m:
            return None, f"{self.stem}: the run does not print its rectangles"
        lx, ly = (np.array(m.group(k).split(), dtype=int) for k in (5, 6))
        px, py = np.repeat(np.arange(lx.size), lx), np.repeat(np.arange(ly.size), ly)
        owner = py[:, None] * lx.size + px[None, :]
        if owner.shape != land.shape or lx.size * ly.size != self.ranks:
            return None, f"{self.stem}: rectangles of {owner.shape} cells for {lx.size * ly.size} ranks"
        cells = np.bincount(owner[land], minlength=self.ranks)
        same = (cells.max(), cells.min()) == (int(m.group(3)), int(m.group(4)))
        return owner, None if same else f"{self.stem}: land cells in a rank {cells}, and the run says most {m.group(3)}, fewest {m.group(4)}"


def across(m, ref, owner):
    """What a cut has on both sides of it in the 1-rank run: (lakes that hold water and change, the largest flow of groundwater
    between two cells of different owners, m/yr)."""
    label = owner_maps.groups((ref.table[-1] > WET) & m.land)
    lakes = 0
    for n in range(1, label.max() + 1):
        at = label == n
        water = [float(np.maximum(t, 0)[at].mean()) for t in ref.table]
        lakes += np.unique(owner[at]).size > 1 and max(water) - min(water) > TOL["CHANGE_MIN"]
    head = m.ground + ref.table[-1]
    pairs = owner_maps.neighbors(np.where(m.land, owner, -1))
    return lakes, max((abs(head[p] - head[q]) * m.per_year for p, q in pairs if p[0] == q[0] or p[1] == q[1]), default=0.0)


runs = [Run(*line.rstrip("\n").split("\t")) for line in open(f"{W}/ran.tsv")]
refs = {r.map: r for r in runs if r.cut == "-"}
arms = [r for r in runs if r.cut != "-"]
maps = {name: Map(name) for name in refs}

short = [f"{r.stem}: {len(r.table)} reports, {len(r.steps)} steps, {len(r.links)} steps in the link tally, lake report {bool(r.efsm)}" for r in runs
         if len(r.table) != REPORTS or len(r.steps) != STEPS or len(r.links) != STEPS
         or (not r.efsm and r.map != "no_lake")]
check("WHOLE (every run wrote what the checks read)", short, f"{len(runs)} runs, {REPORTS} reports and {STEPS} steps each")
if short:
    sys.exit(1)

# ---- SEES ---- the runs on 1 rank: is there anything to compare?
faults, told = [], []
for name, r in refs.items():
    m = maps[name]
    wet = [(t > WET) & m.land for t in r.table]
    lakes = int(owner_maps.groups(wet[-1]).max())
    volume = [float(np.where(w, t, 0).sum()) / m.land.sum() for w, t in zip(wet, r.table)]
    fills, merges = (int(r.efsm.group(1)), int(r.efsm.group(2))) if r.efsm else (0, 0)
    told.append(f"{name} {lakes} lake(s) on {int(wet[-1].sum())} cells, {volume[-1]:.3f} m, {fills} fills, {merges} merges")
    over = float(np.where(m.land, r.table[-1] - m.full, 0).max())
    if name == "no_lake":
        if lakes:
            faults.append(f"{name}: {lakes} lakes on a landscape with no depression")
    elif not lakes or max(volume) - min(volume) < TOL["CHANGE_MIN"]:
        faults.append(f"{name}: {lakes} lakes, their water between {min(volume):.2g} and {max(volume):.2g} m over the land")
    if name in ("merging", "nested") and not merges:
        faults.append(f"{name}: no lakes merged")
    if over > TOL["TABLE_TOL"]:
        faults.append(f"{name}: water stands {over:.2e} m higher than the lowest way out of its depression")
    if r.sent or [u for u in r.units if u[1] or u[2]]:
        faults.append(f"{name}: 1 rank hands water to another")
check("SEES (on 1 rank: lakes that hold water, change during the run and never stand above their outlets; merges where the landscape "
      "has them; none where it has none)", faults, "; ".join(told))

# ---- the arms ----
geometry, crossing, lakes_bad, table_bad, closed, linked, books = [], [], [], [], [], [], []
print("  arm: largest difference from 1 rank in stored water (m), land median and maximum, and the lakes' level (m); the cut crosses")
worst = dict(table=0.0, level=0.0, volume=0.0)
for r in arms:
    m, ref = maps[r.map], refs[r.map]
    owner, fault = r.owners(m.land)
    if fault:
        geometry.append(fault)
        continue

    # TABLE
    apart = [VOL.volume_diff(x, y, m.poro, taper=True)[m.land] for x, y in zip(r.table, ref.table)]
    middle, most = max(float(np.median(a)) for a in apart), max(float(a.max()) for a in apart)
    worst["table"] = max(worst["table"], most)
    if not most < TOL["TABLE_TOL"]:
        table_bad.append(f"{r.stem}: {most:.2e} m at one cell, median {middle:.2e} m")

    # LAKES: the 1-rank run's, at every report. The level is the highest head on a lake's cells; the water, its mean depth.
    level = volume = 0.0
    extent = 0
    for x, y in zip(r.table, ref.table):
        wx, wy = (x > WET) & m.land, (y > WET) & m.land
        extent += int(((wx != wy) & (np.abs(y - WET) > TOL["TABLE_TOL"])).sum())
        label = owner_maps.groups(wy)
        for n in range(1, label.max() + 1):
            at = label == n
            level = max(level, abs(float((m.ground + x)[at].max() - (m.ground + y)[at].max())))
            volume = max(volume, abs(float(np.maximum(x, 0)[at].mean() - y[at].mean())))
    worst["level"], worst["volume"] = max(worst["level"], level), max(worst["volume"], volume)
    if extent or not max(level, volume) < TOL["TABLE_TOL"]:
        lakes_bad.append(f"{r.stem}: level {level:.2e} m, water {volume:.2e} m over the lake, {extent} cells wet in one run and dry in the other")

    # CROSSES
    cut_lakes, flow = across(m, ref, owner)
    split, crossing_links = (min(u[k] for u in r.units) for k in (1, 2)) if r.units else (0, 0)
    seen = {"lake": cut_lakes > 0 and split > 0, "link": crossing_links > 0 and r.sent > 0, "ground": flow > TOL["FLOW_MIN"]}
    missing = [what for what in set(r.crosses + ["ground"]) if not seen[what]]
    what = (f"{cut_lakes} lake(s) (the model: {split} units), {crossing_links} link(s) with {r.sent:.2e} m3, groundwater {flow:.1e} m/yr")
    if missing:
        crossing.append(f"{r.stem} says it crosses {', '.join(missing)}, and does not: {what}")
    print(f"    {r.stem:34s} {middle:.1e} {most:.1e} {level:.1e}   {what}")

    # BOOKS
    off = {c: max(abs(x - y) / max(abs(y), 1.0) for x, y in zip(r.log.col(c), ref.log.col(c))) for c in COLUMNS}
    books += [f"{r.stem}: {c} {v:.2e}" for c, v in off.items() if not v < TOL["BOOKS_TOL"]]
    worst["books"] = max([worst.get("books", 0.0)] + list(off.values()))

for r in runs:
    # CLOSES
    recharge, residual = r.log.last("total_recharge_added"), r.log.last("budget_residual")
    step = max(abs(d["d_resid"]) / abs(d["d_rech"]) for d in r.steps)
    worst["run"], worst["step"] = max(worst.get("run", 0), abs(residual) / recharge), max(worst.get("step", 0), step)
    if not (abs(residual) / recharge < TOL["CLOSES_TOL"] and step < TOL["RESID_TOL"]):
        closed.append(f"{r.stem}: residual {abs(residual) / recharge:.2e} of the recharge over the run, {step:.2e} at one step")
    if "DROPPED" in r.say or (r.efsm and int(r.efsm.group(3))):
        closed.append(f"{r.stem}: water DROPPED, or a call of the extended FSM that ran out")
    # LINKS
    lost = max([abs(d["sent"] - d["received"]) / max(d["sent"], d["received"]) for d in r.links if d["sent"] or d["received"]] + [0.0])
    records = all(d["links"] == d["links_received"] for d in r.links)
    end = LINKED.search(r.say)
    worst["links"] = max(worst.get("links", 0), lost)
    if not lost <= TOL["LINKS_TOL"] or not records or not end or "differed from the water sent" in r.say \
            or abs(float(end.group(2)) - r.sent) > 1e-11 * max(r.sent, 1.0):
        linked.append(f"{r.stem}: {lost:.2e} of the water sent at one step not received; as many records received as sent {records}; "
                      f"the run's last line: {end.group(0) if end else 'missing'}")

# ---- the arms that were skipped ---- what their owner maps would cross, from the 1-rank run of the landscape
skipped = [line.rstrip("\n").split("\t") for line in open(f"{W}/skipped.tsv")] if os.path.exists(f"{W}/skipped.tsv") else []
would = []
for stem, name, path, crosses in skipped:
    lakes, flow = across(maps[name], refs[name], owner_maps.read_map(path))
    if ("lake" in crosses.split(",") and not lakes) or not flow > TOL["FLOW_MIN"]:
        would.append(f"{stem} says it crosses {crosses}: {lakes} lake(s), groundwater {flow:.1e} m/yr")

n = len(arms)
check("GEOMETRY (the rank of every cell, as the checks have it, gives the land cells a rank that the run prints)", geometry, f"{n} arms")
check("CROSSES (every cut crosses what arms.tsv says: a lake with water that changes, a link with water in it, groundwater)", crossing, f"{n} arms")
if skipped:
    check("WOULD CROSS (the skipped owner maps have a lake with water that changes, and groundwater, across them where arms.tsv says so; "
          "links cannot be asked without the model)", would, f"{len(skipped)} maps")
check("LAKES (each lake's level, extent and water are the 1-rank run's, at every report)", lakes_bad,
      f"{n} arms: level {worst['level']:.1e} m, water {worst['volume']:.1e} m (tol TABLE_TOL={TOL['TABLE_TOL']})")
check("TABLE (the water table is the 1-rank run's at every land cell and report, as stored water)", table_bad,
      f"{n} arms: {worst['table']:.1e} m (tol TABLE_TOL={TOL['TABLE_TOL']})")
check("CLOSES (every run's own budget closes, over the run and at every step; nothing DROPPED)", closed,
      f"{len(runs)} runs: {worst['run']:.1e} of the recharge (tol CLOSES_TOL={TOL['CLOSES_TOL']}), one step {worst['step']:.1e} (tol RESID_TOL={TOL['RESID_TOL']})")
check("LINKS (at every step the water received across rank links is the water sent, record for record)", linked,
      f"{len(runs)} runs: {worst['links']:.1e} of the water sent (tol LINKS_TOL={TOL['LINKS_TOL']})")
check("BOOKS (recharge, evaporation, both losses to the ocean and stored water are the 1-rank run's at every report)", books,
      f"{n} arms: {worst.get('books', 0):.1e} (tol BOOKS_TOL={TOL['BOOKS_TOL']})")
sys.exit(1 if failed else 0)

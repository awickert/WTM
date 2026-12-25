"""The books of a run split in two at a snapshot: BASELINE and BOOKS.

Read by tests/lake_in_solve_restart and tests/restart_continues, so both suites hold the books of a continued run
to the same two checks, made the same way.

  BASELINE  (1) the quantity the code touches: the continued run's budget baseline (Parameters::stored_volume_initial),
            taken after the snapshot's state is read, with ModelStoredVolume (src/irf.cpp): the water table's water and
            the water in transit. (2) The quantity read: the baseline the continued run prints ("budget baseline: ..."),
            against `stored_volume_of_that_run` in the snapshot it started from, which the writing run computed with
            the same function on the same state, and its printed water in transit against the snapshot's. (3) The same
            object: one function of one state, both written with 17 digits, so they must be EQUAL, with no tolerance.
  BOOKS     the continued run's budget_residual at its first report against the unbroken run's change in
            budget_residual over the same report, to a bound in the report's recharge. Not the same object: with the
            water the same (CONTINUES) and the report's inputs and outputs the same, the baseline is the only term that
            can move it by more than rounding, so this catches anything the books lose that BASELINE does not name.

And the guard of their CUT arms, a run written under one cut of the grid among the ranks and continued under another:

  held      the cells each rank of a run holds and the land cells of them, from the RANKTIME lines the run prints
            (output.trace.timing). It says nothing of the shape a rank's cells make. Two runs that differ in it hold
            the grid differently; two that agree may still.
"""
import glob
import re

from osgeo import gdal

from wtm_log import RunLog, read_trace

gdal.UseExceptions()
BASELINE_RE = re.compile(r"^budget baseline: (\S+) m3 stored at the start of the run \(the water table's (\S+) m3 "
                         r"and (\S+) m3 of water in transit", re.M)


def last_snapshot(work, stem):
    return sorted(glob.glob(f"{work}/{stem}_0*.tif"))[-1]


def held(work, stem):
    """[(cells, land cells) of each rank], by rank."""
    rows = {}
    for line in open(f"{work}/{stem}.err", errors="replace"):
        if line.startswith("RANKTIME rank="):
            v = dict(kv.split("=") for kv in line.split()[1:])
            rows[int(v["rank"])] = (int(v["grid_cells"]), int(v["land_cells"]))
    return [rows[r] for r in sorted(rows)]


def cells(rows):
    return ", ".join(f"{all_of} ({land})" for all_of, land in rows)


def baseline(work, h1, h2):
    """(equal, detail, transit at the split) for the run h2 continued from h1's last snapshot."""
    ds = gdal.Open(last_snapshot(work, h1))
    stored = ds.GetMetadataItem("stored_volume_of_that_run", "WTM_RESTART")
    transit = ds.GetMetadataItem("water_in_transit", "WTM_RESTART")
    m = BASELINE_RE.search(open(f"{work}/{h2}.err", errors="replace").read())
    if stored is None or transit is None or m is None:
        return False, (f"{h2}: snapshot stored_volume_of_that_run {stored}, water_in_transit {transit}; "
                       f"printed baseline {'found' if m else 'NOT FOUND'}"), float("nan")
    eq = float(m.group(1)) == float(stored) and float(m.group(3)) == float(transit)
    return eq, (f"{h2}: printed baseline {m.group(1)} m3 against the snapshot's {stored} m3 (apart "
                f"{float(m.group(1)) - float(stored):.3e}); water in transit printed {m.group(3)} against {transit}"), float(transit)


def closes(work, stem):
    """THE BOOKS OF ONE RUN CLOSE, at every report and every step (2026-12-25; tests/restart_continues, REMOVED BOOKS).

    (1) The quantities the code touches: the water a run takes out of the model (total_removed_after_step, booked where
    surface_water.remove_after_step cuts the solve's table; total_shed_to_ocean under routing: off, where nothing routes
    what the solve hands to the surface) and the model's stored water (ModelStoredVolume). (2) The quantities read: the
    run log's budget_residual, report by report; BUDGETTRACE's d_resid, step by step; and REMOVEDTRACE's model_before,
    model_after and removed. (3) The same objects for REMOVEDTRACE, an IDENTITY: the store before the deletion less the
    store after it is the water booked. Not the same for the other two, which are sums with every other term: they say
    the deletion is booked once and nowhere else, where a deletion left out or booked twice shows as itself.

    Returns (worst |d budget_residual| / d recharge over the reports, worst |d_resid| / d_rech over the steps, worst
    |model_before - model_after - removed| / removed over the steps that removed water, REMOVEDTRACE lines, the run's
    last row of the run log as a dict)."""
    L = RunLog(f"{work}/{stem}.txt")
    res, rech = L.col("budget_residual"), L.col("total_recharge_added")
    rep = max(abs(r1 - r0) / (q1 - q0) for (r0, q0), (r1, q1) in zip([(0.0, 0.0)] + list(zip(res, rech)), zip(res, rech)))
    bt = [{k: float(v) for k, v in d.items()} for d in read_trace(f"{work}/{stem}.err", "BUDGETTRACE")]
    step = max((abs(d["d_resid"]) / abs(d["d_rech"]) for d in bt), default=float("inf"))
    rt = [{k: float(v) for k, v in d.items()} for d in read_trace(f"{work}/{stem}.err", "REMOVEDTRACE")]
    ident = max((abs(d["model_before"] - d["model_after"] - d["removed"]) / d["removed"] for d in rt if d["removed"] > 0),
                default=0.0)
    return rep, step, ident, len(rt), {n: L.col(n)[-1] for n in L.names}


def books(work, whole, h1, h2):
    """(apart in m3, the first report's recharge after the split, the water in transit at the split from h1's run log)."""
    Lw, L1, L2 = (RunLog(f"{work}/{s}.txt") for s in (whole, h1, h2))
    k = len(L1.col("budget_residual")) - 1   # the split, as a report of the unbroken run
    apart = L2.col("budget_residual")[0] - (Lw.col("budget_residual")[k + 1] - Lw.col("budget_residual")[k])
    return apart, L2.col("total_recharge_added")[0], L1.col("water_in_transit")[k]

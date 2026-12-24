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


def no_lag(work, stem):
    """THE REMOVAL LEAVES NOTHING OWED TO A CELL IT EMPTIED (2026-12-26; tests/restart_continues, REMOVED NO LAG).

    (1) The quantity the code touches: coupling_handoff, the water the next step's build delivers, on every cell the
    removal found standing. (2) The quantity read: REMOVEDTRACE's owed_left, the sum of |coupling_handoff| x area over
    those cells after the removal, made in remove_standing_water from the same array, and `transit`, water_in_transit
    after it. (3) The same object for owed_left. `transit` is not: it is the record's cut less what was booked, which
    is 0 only if every owed parcel on the lake, the leveling's spill with it, was taken.

    Returns (largest owed_left, largest |transit| / removed over the steps that removed water, owed water deleted in
    all, REMOVEDTRACE lines). Raises KeyError on a trace without these fields (a build before the change)."""
    rt = [{k: float(v) for k, v in d.items()} for d in read_trace(f"{work}/{stem}.err", "REMOVEDTRACE")]
    left = max((d["owed_left"] for d in rt), default=float("inf"))
    transit = max((abs(d["transit"]) / d["removed"] for d in rt if d["removed"] > 0), default=0.0)
    return left, transit, sum(d["owed"] for d in rt), len(rt)


def books(work, whole, h1, h2):
    """(apart in m3, the first report's recharge after the split, the water in transit at the split from h1's run log)."""
    Lw, L1, L2 = (RunLog(f"{work}/{s}.txt") for s in (whole, h1, h2))
    k = len(L1.col("budget_residual")) - 1   # the split, as a report of the unbroken run
    apart = L2.col("budget_residual")[0] - (Lw.col("budget_residual")[k + 1] - Lw.col("budget_residual")[k])
    return apart, L2.col("total_recharge_added")[0], L1.col("water_in_transit")[k]

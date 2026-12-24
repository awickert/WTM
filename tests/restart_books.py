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

from wtm_log import RunLog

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


def books(work, whole, h1, h2):
    """(apart in m3, the first report's recharge after the split, the water in transit at the split from h1's run log)."""
    Lw, L1, L2 = (RunLog(f"{work}/{s}.txt") for s in (whole, h1, h2))
    k = len(L1.col("budget_residual")) - 1   # the split, as a report of the unbroken run
    apart = L2.col("budget_residual")[0] - (Lw.col("budget_residual")[k + 1] - Lw.col("budget_residual")[k])
    return apart, L2.col("total_recharge_added")[0], L1.col("water_in_transit")[k]

# report.py <stem>...: the run log's own budget columns for each run, and the FillSpillMerge ledger.
import sys, re, os
sys.path.insert(0, "/home/awickert/models/WTM/tests")
from wtm_log import RunLog
print("columns: run-log values at the LAST report unless noted. residual = budget_residual / total_recharge_added")
for stem in sys.argv[1:]:
    L = RunLog(stem + ".txt"); R = L.col("total_recharge_added"); b = L.col("budget_residual"); e = L.col("exact_budget_residual")
    t = open(stem + ".stdout", errors="replace").read()
    st = [(int(a), int(c)) for a, c in re.findall(r"adaptive dt: (\d+) steps \((\d+) rejected\)", t)]
    led = [(float(x), float(y)) for x, y in re.findall(r"FSMLEDGER runoff_in=(\S+) .* open=(\S+)", t)]
    lake = re.findall(r"FSMTRACE wet_cells=(\d+) lake_volume=(\S+) max_depth=(\S+)", t)
    worst = max(abs(x / r) for x, r in zip(b, R))
    print(f"{stem}: reports {len(b)}, years {L.last('elapsed_time_s')/31536000:.0f}, solves {L.last('solves_done'):.0f}, rejects {L.last('rejects_done'):.0f}")
    print(f"   residual at end {b[-1]/R[-1]:+.3e}; worst at any report {worst:.3e}; exact residual at end {e[-1]/R[-1]:+.3e}")
    print(f"   recharge {R[-1]:.4e} m^3; evaporation {L.last('total_evap_removed')/R[-1]:.4f}, groundwater to ocean {L.last('total_ocean_outflow')/R[-1]:.4f}, "
          f"surface spill to ocean {L.last('total_loss_to_ocean')/R[-1]:.4f}, change in storage {(L.last('stored_volume')-L.col('stored_volume')[0])/R[-1]:+.4f} (since first report) of recharge")
    if led: print(f"   FillSpillMerge ledger: {len(led)} calls, max |open| / max water in = {max(abs(o) for _, o in led)/max(r for r, _ in led):.2e}")
    if lake: print(f"   lakes at end: {lake[-1][0]} wet cells, volume {float(lake[-1][1]):.4e} m^3, deepest {float(lake[-1][2]):.2f} m")

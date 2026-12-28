import glob, re, numpy as np, sys
from osgeo import gdal
gdal.UseExceptions()
sys.path.insert(0, '/home/awickert/models/WTM/tests'); import wtm_log
def tables(s):
    out = {}
    for f in sorted(glob.glob(f"{s}_0*.tif")):
        yr = int(re.search(r"_(\d+)yr\.tif$", f).group(1)); d = gdal.Open(f); out[yr] = d.GetRasterBand(1).ReadAsArray().astype(float)
    return out
def stored(w, por=0.25): return np.where(w > 0, w, por * w)
M = ('lakeeq', 'path', 'lake'); N = ('5', '1', '0p25', '0p05')
T = {f"{m}_{n}": tables(f"{m}_{n}") for m in M for n in N}
yrs = sorted(T['lake_0p05'])
print("METHODS: lakeeq = shipped (one equation per lake, between passes); path = each cell's own path inside the solve;")
print("         lake = each lake followed as one level inside the solve (model: fully_coupled)")
print("the 0.05-yr runs against each other, worst cell over all 61 saves (m of water):")
for a, b in (('lakeeq', 'path'), ('lakeeq', 'lake'), ('path', 'lake')):
    print(f"  {a} against {b}: {max(np.abs(stored(T[a+'_0p05'][y]) - stored(T[b+'_0p05'][y])).max() for y in yrs):.3e}")
print()
print("Worst cell, m of stored water, against the SAME method at 0.05-yr steps; saves every 5 yr")
print(f"{'run':12} {'worst, all saves':>17} {'at yr':>6} {'at 5 yr':>10} {'at 10 yr':>10} {'at 25 yr':>10} {'at 50 yr':>10} {'at 300 yr':>10} {'passes':>7} {'steps':>6} {'at cap':>10} {'wall s':>7}")
for m in M:
    ref = T[m + '_0p05']
    for n in ('5', '1', '0p25'):
        s = f"{m}_{n}"; t = T[s]; e = {y: np.abs(stored(t[y]) - stored(ref[y])).max() for y in yrs if y in t}
        yw = max(e, key=e.get); L = wtm_log.read_log(f"{s}.txt")
        cap = re.search(r"^coupling passes: (\d+ of \d+)", open(f"{s}.log", errors='replace').read(), re.M)
        try: wall = open(f"{s}.wall").read().split()[-1]
        except OSError: wall = "-"
        print(f"{s:12} {e[yw]:17.3e} {yw:6d} {e.get(5, float('nan')):10.3e} {e.get(10, float('nan')):10.3e} {e.get(25, float('nan')):10.3e} {e.get(50, float('nan')):10.3e} {e.get(300, float('nan')):10.3e} {int(L.last('coupling_passes_total')):7d} {int(L.last('solves_done')):6d} {cap.group(1) if cap else 'none':>10} {wall:>7}")
print()
for s in ('lakeeq_1', 'path_1', 'lake_1', 'lakeeq_5', 'path_5', 'lake_5'):
    L = wtm_log.read_log(f"{s}.txt"); f = sorted(glob.glob(f"{s}_0*.tif"))[-1]; d = gdal.Open(f); w = d.GetRasterBand(1).ReadAsArray().astype(float)
    ev = [float(re.search(r" d_evap=(\S+)", l).group(1)) for l in open(f"{s}.log", errors='replace') if l.startswith('BUDGETTRACE')]
    dt = 1.0 if s.endswith('_1') else 5.0
    print(f"{s:10} settled at 300 yr: ponded cells {int((w>1e-4).sum())}, depth sum {w[w>1e-4].sum():.4f} m, evaporation per yr {ev[-1]/dt:.6e} m^3, budget residual / recharge {L.last('budget_residual')/L.last('total_recharge_added'):.2e}")

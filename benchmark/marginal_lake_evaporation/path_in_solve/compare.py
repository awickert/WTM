import sys, glob, re, numpy as np
from osgeo import gdal
gdal.UseExceptions()
sys.path.insert(0, '/home/awickert/models/WTM/tests'); import wtm_log
W = sys.argv[1]
ds = gdal.Open('/home/awickert/models/WTM/tests/marginal_lake/inputs/bowl_t0_topography.tif'); z = ds.GetRasterBand(1).ReadAsArray().astype(float)
print("COLUMNS: step (yr); ponded = cells with standing water in the last saved table; depth sum = sum of standing-water depth over them (m);")
print("  level = ground + depth at the deepest cell (m); edge table = mean table above ground on the ring at 96.889 m (m);")
print("  evap/yr = evaporation of the last step / its length, from BUDGETTRACE d_evap (m^3/yr); passes = coupling passes in the run; steps; wall (s)")
print(f"{'run':14} {'step':>5} {'ponded':>6} {'depth sum':>10} {'level':>10} {'edge table':>11} {'evap/yr':>14} {'passes':>7} {'steps':>6} {'wall':>6} {'budget resid/rech':>18}")
for m in ('lakeeq', 'path'):
    for n, dt in (('5', 5.0), ('1', 1.0), ('0p25', 0.25)):
        s = f"{m}_{n}"
        f = sorted(glob.glob(f"{W}/{s}_0*.tif"))[-1]; d = gdal.Open(f); w = d.GetRasterBand(1).ReadAsArray().astype(float)
        wet = w > 1e-4; k = np.unravel_index(np.argmax(w), w.shape)
        edge = np.isclose(z, 96.888832, atol=1e-3)
        ev = [float(re.search(r" d_evap=(\S+)", l).group(1)) for l in open(f"{W}/{s}.log", errors='replace') if l.startswith('BUDGETTRACE')]
        L = wtm_log.read_log(f"{W}/{s}.txt")
        print(f"{s:14} {dt:5.2f} {int(wet.sum()):6d} {w[wet].sum():10.4f} {z[k]+w[k]:10.5f} {w[edge].mean():11.3e} {ev[-1]/dt:14.6e} {int(L.last('coupling_passes_total')):7d} {int(L.last('solves_done')):6d} {open(f'{W}/{s}.wall').read().split()[-1]:>6} {L.last('budget_residual')/L.last('total_recharge_added'):18.2e}")

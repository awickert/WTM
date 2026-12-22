import sys, glob, re, numpy as np
from osgeo import gdal
gdal.UseExceptions()
W = sys.argv[1]
def tables(s):
    out = {}
    for f in sorted(glob.glob(f"{W}/{s}_0*.tif")):
        yr = int(re.search(r"_(\d+)yr\.tif$", f).group(1)); d = gdal.Open(f); out[yr] = d.GetRasterBand(1).ReadAsArray().astype(float)
    return out
def stored(w, por=0.25): return np.where(w > 0, w, por * w)
T = {s: tables(s) for s in [f"{m}_{n}" for m in ('lakeeq', 'path') for n in ('5', '1', '0p25', '0p05')]}
ref_l, ref_p = T['lakeeq_0p05'], T['path_0p05']
yrs = sorted(ref_p)
x = max(np.abs(stored(ref_l[y]) - stored(ref_p[y])).max() for y in yrs)
print(f"the two methods' 0.05-yr runs against each other, worst cell over all {len(yrs)} saves: {x:.3e} m of water")
print()
print("Worst cell, in m of stored water, against the SAME method at 0.05-yr steps (saves every 5 yr):")
print(f"{'run':12} {'worst over all saves':>21} {'at yr':>6} {'at 5 yr':>10} {'at 10 yr':>10} {'at 25 yr':>10} {'at 50 yr':>10} {'at 300 yr':>10}")
for m, ref in (('lakeeq', ref_l), ('path', ref_p)):
    for n in ('5', '1', '0p25'):
        t = T[f"{m}_{n}"]; e = {y: np.abs(stored(t[y]) - stored(ref[y])).max() for y in yrs if y in t}
        yw = max(e, key=e.get)
        print(f"{m+'_'+n:12} {e[yw]:21.3e} {yw:6d} {e.get(5, float('nan')):10.3e} {e.get(10, float('nan')):10.3e} {e.get(25, float('nan')):10.3e} {e.get(50, float('nan')):10.3e} {e.get(300, float('nan')):10.3e}")

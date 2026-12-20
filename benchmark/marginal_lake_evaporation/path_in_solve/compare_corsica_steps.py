# Corsica, wet forcing, 100 yr from the committed settled table, 4 ranks, runoff_ratio 0.
# For each run: budget closure from the run log; then each method's final water table at 2-yr and
# 5-yr steps against ITS OWN 1-yr run (land cells), and the two methods against each other at 1 yr.
import numpy as np, rasterio, glob
def final(n): return rasterio.open(sorted(glob.glob(f'{n}/e_*_100yr.tif'))[-1]).read(1).astype(float)
mask=rasterio.open('inp/corsica_dry_mask.tif').read(1)!=0
print("inputs: <run>/e_*_100yr.tif (final water table depth, m), inp/corsica_dry_mask.tif (land = nonzero: %d cells), <run>.txt (run log)"%mask.sum())
def row(n):
    L=open(f'{n}.txt').read().splitlines(); h=[l for l in L if 'budget_residual' in l][0].split(); d=[l for l in L if l[:1].isdigit()][-1].split()
    g=dict(zip(h,d)); return g
print("%-6s %12s %12s %14s %14s %8s"%("run","resid/rech","exact/rech","evaporated m3","to ocean m3","wall s"))
for n in ('ship1','ship2','ship5','ship10','lake1','lake2','lake5','lake10'):
    g=row(n); r=float(g['total_recharge_added'])
    print("%-6s %12.2e %12.2e %14.5e %14.5e %8s"%(n,float(g['budget_residual'])/r,float(g['exact_budget_residual'])/r,float(g['total_evap_removed']),float(g['total_ocean_outflow']),open(n+'.wall').read().split()[-1]))
F={n:final(n) for n in ('ship1','ship2','ship5','ship10','lake1','lake2','lake5','lake10')}
print("\n|difference| of final water table over land cells (m): median, 99th percentile, max, cells over 1 cm")
for a,b in (('ship2','ship1'),('ship5','ship1'),('ship10','ship1'),('lake2','lake1'),('lake5','lake1'),('lake10','lake1'),('lake1','ship1')):
    d=np.abs(F[a]-F[b])[mask]
    print("%-6s vs %-6s  median %.3e  p99 %.3e  max %.3e  over 1 cm: %d"%(a,b,np.median(d),np.percentile(d,99),d.max(),(d>0.01).sum()))

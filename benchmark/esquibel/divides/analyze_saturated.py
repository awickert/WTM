"""100-yr runs from a saturated table (water table at the surface) on the Esquibel divides domain.
sat_old = committed code; sat_rule = growth-by-cost step rule (branch dt-cost-rule, uncommitted).
Adaptive step, 4 ranks, both run side by side (and beside other tests for part of the time).
Tables saved every 10 yr. Mask: land = domain_divides mask == 1.
'moved' = |wtd(t) - wtd(t - 10 yr)| over land. Steps and dt from DTTRACE lines, grouped by equal dt
(one line per coupling pass). Padded reference = esq/A (padded domain, committed code, 100 yr)."""
import glob, itertools, numpy as np, rasterio
land=rasterio.open('/home/awickert/models/WTM/benchmark/esquibel/domain_divides/Esquibel_010000_mask.tif').read(1)==1
def tabs(n): return [rasterio.open(p).read(1) for p in sorted(glob.glob(f'long/{n}/e_*.tif'))]
T={n:tabs(n) for n in ['sat_old','sat_rule']}
for n,t in T.items():
    print(f'\n{n}: {[l.strip() for l in open(f"long/{n}.time") if l.startswith("WALL")][-1]}')
    rows=[]
    for l in open(f'long/{n}.stdout'):
        if l.startswith('DTTRACE'):
            d=dict(x.split('=') for x in l.split()[1:]); rows.append((float(d['dt'])/86400,int(d['iters']),int(d['accepted'])))
    acc=[r for r in rows if r[2]]; groups=[(k,len(list(g))) for k,g in itertools.groupby(acc,key=lambda r:r[0])]
    dts=np.array([g[0] for g in groups])
    print(f'  solves accepted {len(acc)}, rejected {len(rows)-len(acc)}; distinct-dt groups {len(groups)}; iterations (second stage) summed {sum(r[1] for r in rows)}')
    print(f'  dt of groups, days: min {dts.min():.2f}, median {np.median(dts):.1f}, max {dts.max():.1f}; last ten: '+' '.join('%.0f'%x for x in dts[-10:]))
    print('  decade   moved_max_m  moved_median_m  cells>1cm  cells>1m   mean_wtd_m')
    for i in range(1,len(t)):
        d=np.abs(t[i]-t[i-1])[land]
        print(f'  {10*(i-1):3d}-{10*i:3d}  {d.max():.3e}   {np.median(d):.3e}   {(d>0.01).sum():7d}  {(d>1).sum():7d}   {t[i][land].mean():.4f}')
d=np.abs(T['sat_old'][-1]-T['sat_rule'][-1])[land]
print(f'\n|sat_old - sat_rule| at 100 yr over land: max {d.max():.3e} m, median {np.median(d):.3e} m, cells > 1 cm {(d>0.01).sum()}, > 1 m {(d>1).sum()}')
A=rasterio.open('A/e_000000010_100yr.tif').read(1)
d=(T['sat_old'][-1]-A)[land]
print(f'sat_old (divides) minus A (padded) at 100 yr over the divides land: max {d.max():.3f} m, min {d.min():.3f} m, median {np.median(d):.3e} m, cells |d| > 1 m {(np.abs(d)>1).sum()}, > 1 cm {(np.abs(d)>0.01).sum()}')

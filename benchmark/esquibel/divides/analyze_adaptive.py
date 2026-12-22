"""Two-year adaptive tests on the Esquibel divides domain, from the padded run's 100-yr table.
Inputs: long/{ad_old,ad_rule}.stdout (DTTRACE lines: one per accepted or rejected step),
        long/*.time (wall, /usr/bin/time, 4 ranks, the two runs concurrent),
        final tables at 2 yr; reference = div/v18 (fixed 18-day step) and div/v9 (fixed 9-day).
Mask: land = benchmark/esquibel/domain_divides mask == 1."""
import re, glob, numpy as np, rasterio
D='/home/awickert/models/WTM/benchmark/esquibel/domain_divides/'
m=glob.glob(D+'*mask*')[0]; land=rasterio.open(m).read(1)==1
print('mask file',m,'land cells',land.sum())
def tab(p): return rasterio.open(p).read(1)
ref={'fixed18':tab('div/v18/e_000000040_2yr.tif'),'fixed9':tab(sorted(glob.glob('div/v9/*_2yr.tif'))[-1])}
for n in ['ad_old','ad_rule']:
    dt=[];it=[];acc=[]
    for l in open(f'long/{n}.stdout'):
        if l.startswith('DTTRACE'):
            d=dict(x.split('=') for x in l.split()[1:])
            dt.append(float(d['dt'])/86400);it.append(int(d['iters']));acc.append(int(d['accepted']))
    dt=np.array(dt);it=np.array(it);acc=np.array(acc)
    wall=[l for l in open(f'long/{n}.time') if l.startswith('WALL')][-1].strip()
    print(f'\n{n}: {wall}; steps accepted {acc.sum()}, rejected {(acc==0).sum()}; DTTRACE iters summed {it.sum()}')
    print('  dt (days) of accepted steps: first %.1f, median %.1f, max %.1f, last %.1f'%(dt[acc==1][0],np.median(dt[acc==1]),dt[acc==1].max(),dt[acc==1][-1]))
    print('  dt sequence (days):',' '.join('%.0f'%x+('' if a else 'x') for x,a in zip(dt,acc)))
    print('  iters sequence    :',' '.join(str(x) for x in it))
    w=tab(f'long/{n}/e_000000002_2yr.tif')
    for k,r in ref.items():
        d=np.abs(w-r)[land]
        print(f'  |wtd - {k}| at 2 yr over land: max {d.max():.3e} m, median {np.median(d):.3e} m, cells > 1 cm {(d>0.01).sum()}, > 1 m {(d>1).sum()}')

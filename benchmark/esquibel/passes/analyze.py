"""Pass-count study. Esquibel divides domain, 2 yr from the padded run's 100-yr table, fixed 18-day
step (40 steps), 4 ranks. Arms p1,p2,p3,p4,p8: surface_water.coupling.iterations = 1,2,3,4,8 (the cap
on coupling passes per step), committed binary. Arms w0,w1: experimental binary (branch
pass-warm-start, uncommitted), cap 4; w1 starts each later pass from the previous pass's answer.
Columns: solves = DTTRACE lines (one per pass); iters = sum of DTTRACE iters (second stage of each
solve only); stopped = COUPLING converged lines (steps whose passes stopped before the cap);
wall from /usr/bin/time (machine shared with two other 4-rank runs, arms run two at a time);
|wtd - ref| at 2 yr over land (mask of domain_divides == 1): max, median, cells > 1 cm, > 1 mm.
ref = the 8-pass arm."""
import glob, os, numpy as np, rasterio
land=rasterio.open('/home/awickert/models/WTM/benchmark/esquibel/domain_divides/Esquibel_010000_mask.tif').read(1)==1
def tab(n): return rasterio.open(sorted(glob.glob(f'pass/{n}/*_2yr.tif'))[-1]).read(1)
ref=tab('p8')
print('arm  solves  iters  stopped  wall_s   max_m      median_m   >1cm  >1mm')
for n in ['p1','p2','p3','p4','p8','w0','w1','t6','t5']:
    if not glob.glob(f'pass/{n}/*_2yr.tif'): continue
    L=open(f'pass/{n}.stdout').read().split('\n')
    dt=[l for l in L if l.startswith('DTTRACE')]
    its=sum(int(dict(x.split('=') for x in l.split()[1:])['iters']) for l in dt)
    conv=sum(l.startswith('COUPLING converged') for l in L)
    wall=[l.split()[1] for l in open(f'pass/{n}.time') if l.startswith('WALL')][-1]
    d=np.abs(tab(n)-ref)[land]
    print(f'{n:4s} {len(dt):6d} {its:6d} {conv:7d} {wall:>8s}  {d.max():.3e}  {np.median(d):.3e} {(d>0.01).sum():5d} {(d>0.001).sum():5d}')
for n in ['w0','w1','t6','t5']:
    P=[dict(x.split('=') for x in l.split()[1:]) for l in open(f'pass/{n}.stdout') if l.startswith('PASSTRACE')] if os.path.exists(f'pass/{n}.stdout') else []
    if not P: continue
    print(f'\n{n}: PASSTRACE, by pass: mean iterations stage 1, stage 2; median and max relative change of the recharge grid from the pass before')
    for p in sorted(set(int(q['pass']) for q in P)):
        Q=[q for q in P if int(q['pass'])==p and int(q['step'])>3]
        rc=np.array([float(q['rel_change']) for q in Q])
        print(f"  pass {p}: n={len(Q)}  its1 {np.mean([int(q['its1']) for q in Q]):.1f}  its2 {np.mean([int(q['its2']) for q in Q]):.1f}  rel_change median {np.median(rc):.3e} max {rc.max():.3e}")
    print('  total iterations, both stages:',sum(int(q['its1'])+int(q['its2']) for q in P))
if glob.glob('pass/w1/*_2yr.tif') and glob.glob('pass/w0/*_2yr.tif'):
    d=np.abs(tab('w1')-tab('w0'))[land]; print(f'\n|w1 - w0| over land: max {d.max():.3e} m, median {np.median(d):.3e} m, cells > 1 cm {(d>0.01).sum()}, > 1 mm {(d>0.001).sum()}')
    d=np.abs(tab('p4')-tab('w0'))[land]; print(f'|p4 - w0| over land (same method, two binaries): max {d.max():.3e} m')

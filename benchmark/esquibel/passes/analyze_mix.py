"""Passes against solver iterations: Esquibel divides domain, fixed 18-day step, 4 ranks, three arms
at a time, experimental binary (branch pass-warm-start, uncommitted). Usage: analyze.py <dir>.
Arm names: f<F>_t<T>: later passes start from the previous pass's answer and their solves stop once
the residual is F times below that solve's own start (fI = full solves); passes stop when the
recharge grid's relative change is below T; a step is accepted only after a pass with a full solve,
except the _nofinal arms. Cap 12 passes. base4 = today's method (cap 4, cold solves, stop 1e-8).
ref12 = 12 full passes, the reference.
Columns: passes/step = PASSTRACE lines per step (steps 4 on; the first three steps do not iterate);
its/step = solver iterations, both stages, all passes, per step; wall from /usr/bin/time;
error = |wtd - ref12| at the end over land (mask == 1): max, cells > 1 cm, > 1 mm;
budget = run log, last row: exact_budget_residual / total_recharge_added."""
import sys, glob, numpy as np, rasterio
sys.path.insert(0,'/home/awickert/models/WTM/tests'); import wtm_log
D=sys.argv[1]
land=rasterio.open('/home/awickert/models/WTM/benchmark/esquibel/domain_divides/Esquibel_010000_mask.tif').read(1)==1
def tab(n):
    f=sorted(glob.glob(f'{D}/{n}/e_*.tif')); return rasterio.open(f[-1]).read(1)
ref=tab('ref12')
print('arm                 passes/step  its/step  wall_s   max_err_m   >1cm  >1mm   budget')
for line in open(f'{D}/arms.txt'):
    n=line.split()[0]
    try:
        wall=[l.split()[1] for l in open(f'{D}/{n}.time') if l.startswith('WALL')][-1]
    except Exception: continue
    P=[dict(x.split('=') for x in l.split()[1:]) for l in open(f'{D}/{n}.stdout') if l.startswith('PASSTRACE')]
    P=[q for q in P if int(q['step'])>3]; steps=len(set(q['step'] for q in P))
    its=sum(int(q['its1'])+int(q['its2']) for q in P)
    d=np.abs(tab(n)-ref)[land]
    L=wtm_log.read_log(f'{D}/{n}.txt'); b=L.last('exact_budget_residual')/L.last('total_recharge_added')
    print(f'{n:19s} {len(P)/steps:8.2f}  {its/steps:9.1f} {wall:>8s}   {d.max():.3e} {(d>0.01).sum():5d} {(d>0.001).sum():5d}  {b:+.2e}')

# reads sweep.sh's runs. passes = COUPLINGPASS lines; iters = sum of DTTRACE iters; evals = RANKTIME rank 0 evaluations;
# steps/rej = accepted/refused DTTRACE. dP = largest |difference| of any cell's placement handed on, 1 against 4 ranks;
# dW = the same of the written water table over all reports, land; err = |table - same form at error_tol 0.0003, 1 rank|, land,
# worst report's (max, median); move = |table - switch-off table at the same error_tol, 1 rank|, worst report (max, median)
import re,sys,glob,numpy as np
from osgeo import gdal; gdal.UseExceptions()
F=sys.argv[1]+"/fix/"
def tab(a): return [gdal.Open(f).ReadAsArray()[0].astype(float) for f in sorted(glob.glob(F+a+"_0*yr.tif"))][1:]
land=None
def log(a):
    L=open(F+a+".err",errors="replace").read()
    it=[(int(i),int(c)) for i,c in re.findall(r"^DTTRACE .*?iters=(\d+) accepted=(\d)",L,re.M)]
    return len(re.findall(r"^COUPLINGPASS",L,re.M)),sum(i for i,_ in it),int(re.search(r"RANKTIME rank=0 .*?evaluations=(\d+)",L)[1]),sum(c for _,c in it),sum(1-c for _,c in it)
def place(a): return [(l.split()[1:3],np.array(l.split()[3:],float)) for l in open(F+a+".place")]
def mm(A,B):
    d=[np.abs(x-y)[land] for x,y in zip(A,B)]; k=max(range(len(d)),key=lambda i:d[i].max()); return d[k].max(),np.median(d[k])
import os
lm=gdal.Open("/home/awickert/models/WTM-surface-blend-trial/tests/lake_in_solve_ranks/inputs/chains_t0_mask.tif") if os.path.exists("/home/awickert/models/WTM-surface-blend-trial/tests/lake_in_solve_ranks/inputs/chains_t0_mask.tif") else None
land=lm.ReadAsArray()>0; print("land cells",land.sum())
print(f"{'error_tol':>9} {'taper':>5} | passes n1 n4 | iters n1 n4 | evals n1 n4 | steps rej | dP        dW       | err max, median     | move max, median")
for t in "0.0003 0.001 0.002 0.003 0.005 0.01 0.03 0.1".split():
  for f in "off 0.01 0.02".split():
    a,b=f"e{t}_t{f}_n1",f"e{t}_t{f}_n4"; x,y=log(a),log(b); P,Q=place(a),place(b)
    same=[p[0] for p in P]==[q[0] for q in Q]; dp=max(np.abs(p[1]-q[1]).max() for p,q in zip(P,Q)) if same else float('nan')
    A=tab(a); e=mm(A,tab(f"e0.0003_t{f}_n1")); m=mm(A,tab(f"e{t}_toff_n1"))
    print(f"{t:>9} {f:>5} | {x[0]:4d} {y[0]:4d}   | {x[1]:4d} {y[1]:4d}  | {x[2]:5d} {y[2]:5d} | {x[3]:3d} {x[4]:3d} | {dp:.2e} {mm(A,tab(b))[0]:.2e} | {e[0]:.2e} {e[1]:.2e} | {m[0]:.2e} {m[1]:.2e}")

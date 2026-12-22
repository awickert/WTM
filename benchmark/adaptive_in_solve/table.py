import glob, re, sys, numpy as np, rasterio
T='/home/awickert/models/WTM/tests/lake_in_solve/inputs'
mask=rasterio.open(T+'/twobasin_t0_mask.tif').read(1)!=0 if glob.glob(T+'/twobasin_t0_mask.tif') else None
def snaps(a): return [rasterio.open(f).read(1).astype(float) for f in sorted(glob.glob(a+'_0*.tif'))]
def steps(a):
    t=open(a+'.err',errors='replace').read()
    m=re.findall(r'adaptive dt: (\d+) steps \((\d+) rejected\)',t)
    ev=re.search(r'residual evaluations: (\d+) made',t)
    return (sum(int(x) for x,_ in m), sum(int(y) for _,y in m), int(ev.group(1)) if ev else -1)
print('# error = |water table - the same routing run at fixed 1/16-yr steps|, land cells, m. Reports are 4 yr apart.')
print('%-28s %7s %5s %6s | %-21s | %-21s | %-21s'%('run','steps','rej','evals','at 4 yr: max / median','at 8 yr: max / median','at 40 yr: max / median'))
for r in ('in_solve','continuous'):
    ref=snaps('ref_'+r)
    for a in ['fx_%s_31536000'%r,'fx_%s_7884000'%r]+['ad_%s_%s'%(r,t) for t in sys.argv[1:] or ('0.1','0.01','0.001')]:
        s=snaps(a)
        if len(s)!=len(ref): print(a,'reports',len(s),'vs',len(ref)); continue
        st=steps(a); n=a.split('_')[-1]
        if a.startswith('fx'): st=(int(round(40*31536000/int(n))),0,st[2])
        cells=[]
        for k in (1,2,10):
            d=np.abs(s[k]-ref[k]); d=d[mask] if mask is not None else d.ravel(); cells.append('%.2e / %.2e'%(d.max(),np.median(d)))
        print('%-28s %7d %5d %6d | %-21s | %-21s | %-21s'%(a,st[0],st[1],st[2],*cells))

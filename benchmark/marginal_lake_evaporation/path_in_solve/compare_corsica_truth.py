# Corsica: every run's final water table against each method's own 0.25-yr run, and against the other's.
# Run in the directory of the runs (see results_corsica_final.txt for what they are).
import numpy as np, rasterio, glob
def final(n): return rasterio.open(sorted(glob.glob(f'{n}/e_*_100yr.tif'))[-1]).read(1).astype(float)
mask=rasterio.open('inp/corsica_dry_mask.tif').read(1)!=0
names=['shipq','ship1','ship2','ship5','ship10','lakeq','lake1','lake2','lake5','lake10']
F={n:final(n) for n in names}
print("final water table at 100 yr, |difference| over %d land cells (m), against EACH method's 0.25-yr run (shipq, lakeq)"%mask.sum())
print("%-7s | vs shipq: median  p99      max      >1cm | vs lakeq: median  p99      max      >1cm | wall s"%"run")
for n in names:
    a=np.abs(F[n]-F['shipq'])[mask]; b=np.abs(F[n]-F['lakeq'])[mask]
    print("%-7s | %.2e %.2e %.2e %4d | %.2e %.2e %.2e %4d | %s"%(n,np.median(a),np.percentile(a,99),a.max(),(a>0.01).sum(),np.median(b),np.percentile(b,99),b.max(),(b>0.01).sum(),open(n+'.wall').read().split()[-1]))

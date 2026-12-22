# Where does the lake method's evaporation change when ground at the sill is wetted by the lake?
# inputs: evap_new.all / evap_old.all = per-cell evaporation (m^3) summed over the accepted steps of 100 yr at 1-yr
# steps, from a temporary probe at the commit of each step; "old" = ground at the sill out of the lake's reach.
import numpy as np, rasterio, glob
def load(f):
    d={}
    for l in open(f):
        j,i,v=l.split(); d[(int(j),int(i))]=float(v)
    return d
N=load('evap_new.all'); O=load('evap_old.all')
topo=rasterio.open('inp/corsica_dry_topography.tif').read(1).astype(float)
openE=rasterio.open('inp/corsica_dry_open_water_evaporation.tif').read(1).astype(float)
landE=rasterio.open('inp/corsica_dry_evaporation.tif').read(1).astype(float)
wn=rasterio.open(sorted(glob.glob('ev_new/e_*_100yr.tif'))[-1]).read(1).astype(float)
wo=rasterio.open(sorted(glob.glob('ev_old/e_*_100yr.tif'))[-1]).read(1).astype(float)
keys=sorted(N); dn=np.array([N[k] for k in keys]); do=np.array([O.get(k,0.0) for k in keys]); d=dn-do
print("total evaporation, probe: new %.5e  old %.5e  difference %.5e m3 (run logs: 1.73278e+10 and 1.69909e+10)"%(dn.sum(),do.sum(),d.sum()))
order=np.argsort(-np.abs(d)); cum=np.cumsum(d[order])
for n in (9,20,50,100,300): print("  the %3d cells that changed most carry %.4e m3 = %.1f %% of the difference"%(n,cum[n-1],100*cum[n-1]/d.sum()))
print("\nthe 14 cells that changed most:")
print(" row col | ground m | evap new, old (m of water per yr) | open-water rate, land rate in the input (per yr?) | wtd at 100 yr new, old")
import rasterio
with rasterio.open('inp/corsica_dry_topography.tif') as src: tr=src.transform; lat=None
area=None
for q in order[:14]:
    j,i=keys[q]
    print(" %3d %3d | %7.1f | %14.6e %14.6e (m3 per yr) | %8.4f %8.4f | %9.4f %9.4f"%(j,i,topo[j,i],dn[q]/100,do[q]/100,openE[j,i],landE[j,i],wn[j,i],wo[j,i]))

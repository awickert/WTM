import sys, glob, numpy as np, rasterio
HERE="/home/awickert/models/WTM/benchmark/corsica_transient"
land = rasterio.open(HERE+"/inputs/corsica_wet_mask.tif").read(1) == 1
def ser(s): return [rasterio.open(f).read(1) for f in sorted(glob.glob(f"{s}/e_0*.tif"))]
ref = ser(sys.argv[1])
print(f"largest difference over land from {sys.argv[1]} (m), at 10, 20, 30, 40 yr; cells over 1 cm at 10 yr")
for s in sys.argv[2:]:
    x = ser(s); d = [np.abs(x[k]-ref[k])[land] for k in range(1,5)]
    print(f"  {s:22s} " + "  ".join(f"{v.max():.3e}" for v in d) + f"   {int((d[0]>0.01).sum())}")

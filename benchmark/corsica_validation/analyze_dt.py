# analyze_dt.py: where and in what units do the settled tables at different fixed steps differ?
# Inputs: c_dt1, c_dt2p5, c_dt5 (300 yr at fixed steps of 1, 2.5, 5 yr from the settled 1-yr table of fixed_n1).
import sys, numpy as np, rasterio
from scipy import ndimage
sys.path.insert(0, "/home/awickert/models/WTM/tests"); import wtm_volume as VOL
C = "/home/awickert/models/WTM/examples/island_equilibrium/_work_corsica"
rd = lambda p: rasterio.open(p).read(1).astype(float)
land = rd(f"{C}/corsica_t0_mask.tif") > 0
por = rd(f"{C}/corsica_porosity.tif"); topo = rd(f"{C}/corsica_t0_topography.tif")
fin = lambda s: rd(VOL.latest_output(f"{s}/e_"))
w1, w25, w5 = fin("c_dt1"), fin("c_dt2p5"), fin("c_dt5")
print("porosity over land: min %.3f max %.3f" % (por[land].min(), por[land].max()))
d5 = w5 - w1; d25 = w25 - w1
v5 = VOL.volume_diff(w5, w1, por)          # metres of WATER (the solver's stored-water count)
big = (np.abs(d5) > 0.01) & land
print(f"step 5 yr minus step 1 yr, {int(big.sum())} land cells above 1 cm of head:")
print("  in head:  max %.3f m, median %.4f m" % (np.abs(d5[big]).max(), np.median(np.abs(d5[big]))))
print("  in water: max %.4f m, median %.5f m; sum over those cells of |water| / sum of |head| = %.3f" % (np.abs(v5[big]).max(), np.median(np.abs(v5[big])), np.abs(v5[big]).sum()/np.abs(d5[big]).sum()))
print("  sign of head change: %d lower at the bigger step, %d higher" % ((d5[big] < 0).sum(), (d5[big] > 0).sum()))
# linearity in the step: ratio (5yr - 1yr) / (2.5yr - 1yr) should be 4 / 1.5 = 2.67 if the state is linear in dt
both = big & (np.abs(d25) > 0.01)
r = d5[both] / d25[both]
print("  ratio (5 yr - 1 yr) / (2.5 yr - 1 yr) over %d cells: median %.2f, 25-75 %% range %.2f to %.2f (2.67 if linear in the step)" % (both.sum(), np.median(r), *np.percentile(r, [25, 75])))
# where: depth of the table, distance to lakes and to the ocean
lake = land & (w1 > 0.05); ocean = ~land
dl = ndimage.distance_transform_edt(~lake); do = ndimage.distance_transform_edt(~ocean)
print("  table depth at the 1-yr state in those cells: median %.1f m, 10-90 %% %.1f to %.1f m" % (np.median(w1[big]), *np.percentile(w1[big], [10, 90])))
print("  distance to the nearest lake cell (cells): median %.1f; within 1 cell: %d, within 3: %d, farther than 10: %d" % (np.median(dl[big]), (dl[big] <= 1.5).sum(), (dl[big] <= 3).sum(), (dl[big] > 10).sum()))
print("  distance to the ocean (cells): median %.1f; within 2 cells: %d" % (np.median(do[big]), (do[big] <= 2).sum()))
print("  for comparison, all land cells: median distance to a lake %.1f, to the ocean %.1f" % (np.median(dl[land]), np.median(do[land])))
print("  lake cells themselves (%d): max |head change| %.4f m" % (lake.sum(), np.abs(d5[lake]).max()))
# surface state: is the cell at or above the surface (a skim cell) in either run?
print("  of those cells: %d at or above the surface at 1 yr, %d at 5 yr; land cells within 1 cm of the surface: %d at 1 yr, %d at 5 yr" % ((w1[big] >= -1e-6).sum(), (w5[big] >= -1e-6).sum(), (land & (np.abs(w1) < 0.01)).sum(), (land & (np.abs(w5) < 0.01)).sum()))
i = np.argmax(np.where(land, np.abs(d5), 0)); y, x = divmod(i, w1.shape[1])
print("  largest: row %d col %d, elevation %.0f m: table %.2f m (1 yr), %.2f m (2.5 yr), %.2f m (5 yr); lake distance %.1f, ocean distance %.1f cells" % (y, x, topo[y, x], w1[y, x], w25[y, x], w5[y, x], dl[y, x], do[y, x]))

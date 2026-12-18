# report_sweep.py [dir] : the Corsica open-water-evaporation sweep (sweep/run_sweep.sh).
# Inputs: <tag>_A (cold start, adaptive, 2000 yr), <tag>_B1 / <tag>_B5 (from A's end, 300 yr at fixed 1 / 5 yr).
# Every column is defined in the header it prints. Land = mask > 0. Lake cell = land cell with water table
# more than 1e-3 m above ground in the final table (LAKE_MIN, a reporting cut only).
import sys, os, re, glob, numpy as np, rasterio
sys.path.insert(0, "/home/awickert/models/WTM/tests")
from wtm_log import RunLog
import wtm_volume as VOL
S = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
rd = lambda p: rasterio.open(p).read(1).astype(float)
LAKE_MIN = 1e-3
print(f"inputs: {S}; land = mask > 0; lake cell = land cell with wtd > LAKE_MIN = {LAKE_MIN} m in the final table")
print("columns:")
print("  precip, owe   precipitation and open-water evaporation (m/yr), medians over land of the input rasters")
print("  lakes      lake cells / summed depth (m) in the final table of B1")
print("  evap, gw, spill   run-log totals of B1 over its 300 yr, as fractions of total_recharge_added:")
print("             total_evap_removed, total_ocean_outflow, total_loss_to_ocean")
print("  budget     budget_residual / total_recharge_added at the last report: A, B1, B5")
print("  steady     max over land of |stored water(B1 end) - stored water(A end)|, m of water")
print("  1 vs 5 yr  stored water per land cell, B5 end minus B1 end: max |.| and median |.|, m of water;")
print("             and the number of land cells where |.| > 0.01 m")
print("  solves, wall   A: solves_done at the end, wall seconds from sweep/STATUS (runs shared the machine)")
status = open(f"{S}/STATUS").read() if os.path.exists(f"{S}/STATUS") else ""
for tag in sorted({os.path.basename(p)[:-7] for p in glob.glob(f"{S}/x*_A.yaml")}, key=lambda t: float(t[1:].replace("p", "."))):
    IN = f"{S}/in_{tag}"
    mask = rd(f"{IN}/corsica_t0_mask.tif") > 0; por = rd(f"{IN}/corsica_porosity.tif")
    owe = np.median(rd(f"{IN}/corsica_t0_open_water_evaporation.tif")[mask]); pr = np.median(rd(f"{IN}/corsica_t0_precipitation.tif")[mask])
    try:
        a = rd(VOL.latest_output(f"{S}/{tag}_A/e_")); b1 = rd(VOL.latest_output(f"{S}/{tag}_B1/e_")); b5 = rd(VOL.latest_output(f"{S}/{tag}_B5/e_"))
        LA, L1, L5 = (RunLog(f"{S}/{tag}_{x}.txt") for x in ("A", "B1", "B5"))
    except Exception as e:
        print(f"{tag}: owe {owe:.3f}: not complete ({type(e).__name__}: {e})"); continue
    sv = lambda w: VOL.stored_volume(w, por)
    d15 = np.abs(sv(b5) - sv(b1))[mask]; dst = np.abs(sv(b1) - sv(a))[mask]
    lake = mask & (b1 > LAKE_MIN); R = L1.last("total_recharge_added")
    res = lambda L: L.last("budget_residual") / L.last("total_recharge_added")
    m = re.search(rf"{tag}_A done (\d+) s", status)
    print(f"{tag}: precip {pr:.3f} owe {owe:.3f} | lakes {int(lake.sum())} cells / {b1[lake].sum():.1f} m | evap {L1.last('total_evap_removed')/R:.4f} gw {L1.last('total_ocean_outflow')/R:.4f} spill {L1.last('total_loss_to_ocean')/R:.4f}"
          f" | budget {res(LA):+.1e} {res(L1):+.1e} {res(L5):+.1e} | steady {dst.max():.2e} | 1 vs 5 yr: max {d15.max():.2e} median {np.median(d15):.2e}, {int((d15 > 0.01).sum())} of {int(mask.sum())} cells > 1 cm"
          f" | A: {LA.last('solves_done'):.0f} solves, {m.group(1) if m else '?'} s")

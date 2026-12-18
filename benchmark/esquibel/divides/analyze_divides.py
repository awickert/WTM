# analyze.py : the whole-basins Esquibel domain (benchmark/esquibel/domain_divides), 2 yr from the 100-yr table of
# the padded run. v18 / v9 = fixed steps of 18.25 / 9.125 d; tables every 18.25 d. Compared with edge/d18, edge/d9
# (the padded domain, same start, same steps). Land here = the new mask; edge = land with an outside 4-neighbor.
import glob, re, sys, numpy as np, rasterio
sys.path.insert(0, "/home/awickert/models/WTM/tests")
from wtm_log import RunLog
import wtm_volume as VOL
rd = lambda p: rasterio.open(p).read(1).astype(float)
B = "/home/awickert/models/WTM/benchmark/esquibel/"
m = rd(B + "domain_divides/Esquibel_010000_mask.tif") > 0; por = rd(B + "domain/Esquibel_porosity.tif"); z = rd(B + "domain/Esquibel_010000_topography.tif")
k = rd(B + "domain_divides/Esquibel_horizontal_ksat.tif"); outside = (~m) & (k == 0)
nb = np.zeros_like(m); nb[1:] |= outside[:-1]; nb[:-1] |= outside[1:]; nb[:, 1:] |= outside[:, :-1]; nb[:, :-1] |= outside[:, 1:]
edge = m & nb
def series(p):
    fs = sorted(glob.glob(p + "/e_*.tif"), key=lambda f: int(re.search(r"e_(\d+)_", f).group(1))); return np.array([rd(f) for f in fs])
S = {a: series(p) for a, p in (("v18", "div/v18"), ("v9", "div/v9"), ("d18", "edge/d18"), ("d9", "edge/d9"))}
sv = lambda w: VOL.stored_volume(w, por)
print(f"land {int(m.sum())}, edge cells {int(edge.sum())}")
print("largest change in wtd between consecutive saves (18.25 d), over the 2 yr (m): on edge cells | on all land")
for a in S:
    j = np.abs(np.diff(S[a], axis=0)).max(axis=0); print(f"   {a:4s} {j[edge].max():8.3f} | {j[m].max():8.3f}   (cells with a jump > 1 m: {int((j[m] > 1).sum())})")
print("the same over the LAST half year only:")
for a in S:
    j = np.abs(np.diff(S[a][-11:], axis=0)).max(axis=0); print(f"   {a:4s} {j[edge].max():8.3f} | {j[m].max():8.3f}   (cells with a jump > 0.1 m: {int((j[m] > 0.1).sum())})")
for a, b in (("v18", "v9"), ("d18", "d9")):
    d = np.abs(sv(S[a][-1]) - sv(S[b][-1])); print(f"end of the 2 yr, {a} against {b}, stored water per land cell: max {d[m].max():.3e} m, median {np.median(d[m]):.2e}, cells > 0.01 m: {int((d[m] > 0.01).sum())}; on edge cells max {d[edge].max():.3e}")
d = np.abs(sv(S["v18"][-1]) - sv(S["v18"][0])); print(f"v18, end against start (the adjustment to the new edge): max {d[m].max():.3e} m, cells > 0.01 m: {int((d[m] > 0.01).sum())}, > 1 m: {int((d[m] > 1).sum())}; edge cells > 0.01 m: {int((d[edge] > 0.01).sum())} of {int(edge.sum())}")
print("run log at the end of the 2 yr:")
for a, p in (("v18", "div/v18"), ("v9", "div/v9"), ("d18", "edge/d18"), ("d9", "edge/d9")):
    L = RunLog(p + ".txt"); R = L.last("total_recharge_added"); t = open(p + ".stdout", errors="replace").read().replace("\r", "\n")
    it = [int(x) for x in re.findall(r"Number of nonlinear iterations = (\d+)", t)]
    print(f"   {a:4s} exact_budget_residual/recharge {L.last('exact_budget_residual')/R:+.1e}; boundary_inflow_gw/recharge {L.last('boundary_inflow_gw')/R:.2e}; ocean outflow (gw)/recharge {L.last('total_ocean_outflow')/R:.4f}; "
          f"solves {len(it)}, iterations median {int(np.median(it))} max {max(it)}, last 24: {min(it[-24:])} to {max(it[-24:])}; {open(p+'.time').read().strip().splitlines()[-1]}")

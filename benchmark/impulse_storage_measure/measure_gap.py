# For an impulse-routing run that wrote the water table before (postgw) and after FillSpillMerge at every
# step: how much does FillSpillMerge change the run log's stored volume beyond what it changes its own?
#   S(w) = 0.5*(w*(1+por) + sqrt(w^2+eps^2)*(1-por))   the solver's stored water (smooth), eps = 0.01 m
#   F(w) = w if w > 0 else por*w                        FillSpillMerge's stored water (sharp corner)
#   delta(w) = S(w) - F(w) = 0.5*(1-por)*(sqrt(w^2+eps^2) - |w|)   (3.75 mm at w = 0 for por 0.25)
# predicted change of budget_residual in a step = - sum over land cells of area * [delta(post) - delta(pre)]
import sys, glob, re, numpy as np, rasterio
sys.path.insert(0, "/home/awickert/models/WTM/tests")
from wtm_log import RunLog
stem = sys.argv[1]; I = "/home/awickert/models/WTM/tests/fsm_consistency/inputs"
por = rasterio.open(f"{I}/fsm_test_porosity.tif").read(1).astype(float)
with rasterio.open(f"{I}/fsm_test_t0_mask.tif") as m:
    land = m.read(1) != 0; tr = m.transform; ny, nx = m.shape
R = 6371000.0
latN = np.deg2rad(tr.f + tr.e * np.arange(ny)); latS = np.deg2rad(tr.f + tr.e * (np.arange(ny) + 1))
area = (R * np.deg2rad(abs(tr.e))) * (R * np.deg2rad(tr.a) * 0.5 * (np.cos(latN) + np.cos(latS)))
A = np.repeat(area[:, None], nx, axis=1)
eps = 0.01
delta = lambda w: 0.5 * (1 - por) * (np.sqrt(w * w + eps * eps) - np.abs(w))
rd = lambda p: rasterio.open(p).read(1).astype(float)
L = RunLog(stem + ".txt"); b = L.col("budget_residual"); rech = L.last("total_recharge_added")
print(f"inputs: {stem}.txt and its rasters; {int(land.sum())} land cells; eps {eps} m; recharge over the run {rech:.5e} m^3")
print(f"{'step':>4} {'predicted':>12} {'measured':>12} {'cells FSM moved':>16} {'of them |w|<5cm after':>22}")
tp = tm = 0.0
for n in range(1, len(b) + 1):
    pre = rd(glob.glob(f"{stem}_postgw_{n:09d}_*.tif")[0]); post = rd(glob.glob(f"{stem}_{n:09d}_*.tif")[0])
    pred = -float((A * (delta(post) - delta(pre)))[land].sum())
    meas = b[n - 1] - (b[n - 2] if n > 1 else 0.0)
    moved = (np.abs(post - pre) > 1e-12) & land
    tp += pred; tm += meas
    if n <= 6 or n == len(b):
        print(f"{n:4d} {pred:12.4e} {meas:12.4e} {int(moved.sum()):16d} {int((moved & (np.abs(post) < 0.05)).sum()):22d}")
print(f" sum {tp:12.4e} {tm:12.4e}   (m^3; as a share of recharge: predicted {tp/rech:.3e}, measured {tm/rech:.3e})")

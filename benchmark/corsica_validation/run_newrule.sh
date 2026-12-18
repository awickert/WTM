#!/bin/bash
# Corsica, cold start, 1500 yr, 4 ranks each, three runs side by side: fixed 1 yr, fixed 5 yr, adaptive.
# Main build with the placement guess carried whole and the pass rule (a5b5f10).
cd /home/awickert/models/WTM/examples/island_equilibrium/_work_validate
for n in nr1 nr5 nra; do ( /usr/bin/time -f "WALL %e s" mpirun -n 4 /home/awickert/models/WTM/build/wtm.x newrule/$n.yaml > newrule/$n.stdout 2> newrule/$n.time ) & done; wait
python3 - <<'PY' | tee newrule/results.txt
# Final tables at 1500 yr over land (mask from the 1-yr run's inputs is not needed: all cells compared where finite).
import glob, numpy as np, rasterio, sys
sys.path.insert(0,'/home/awickert/models/WTM/tests'); import wtm_log
t={n: rasterio.open(sorted(glob.glob(f'newrule/{n}/*.tif'))[-1]).read(1) for n in ['nr1','nr5','nra']}
for a,b in [('nr5','nr1'),('nra','nr1')]:
    d=np.abs(t[a]-t[b]); print(f'|{a} - {b}| at 1500 yr, all cells: max {d.max():.3e} m, median {np.median(d):.3e} m, cells > 1 cm {(d>0.01).sum()}')
for n in ['nr1','nr5','nra']:
    L=wtm_log.read_log(f'newrule/{n}.txt')
    wall=[l.split()[1] for l in open(f'newrule/{n}.time') if l.startswith('WALL')][-1]
    print(f"{n}: wall {wall} s, solves {L.last('solves_done'):.0f}, rejects {L.last('rejects_done'):.0f}, passes {L.last('coupling_passes_total'):.0f}, exact budget residual / recharge {L.last('exact_budget_residual')/L.last('total_recharge_added'):+.2e}")
PY

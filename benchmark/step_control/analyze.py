"""Cold-start golden cases, 6 yr, one rank: adaptive stepping against a fixed-step truth (1/256 yr, 1536 steps).
Arms (acc/arms.txt): <control>_<norm><tol>. control: gate = committed code with grow_if_niter_leq 8;
free = committed code with the gate disabled (100000), so the error estimate alone sets the step;
cost = branch dt-cost-rule-v2 (growth by cost, growth by the full factor only).
norm/tol = solver.time_step.norm and error_tol, m of water per step (rms over cells, or the worst cell).
Columns: error = |wtd - truth| at 6 yr over cells that are land (truth table nonzero or arm nonzero):
max and median, m; solves, rejects, passes from the run log's last row; its2 = sum of the second-stage
solver iterations printed in the log (all passes)."""
import sys, glob, re, numpy as np, rasterio
sys.path.insert(0,'/home/awickert/models/WTM/tests'); import wtm_log
O='/tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/acc'
def tab(stem):
    f=sorted(glob.glob(f'{O}/{stem}_0*6yr.tif')); return rasterio.open(f[-1]).read(1)
for case in sys.argv[1:]:
    T=tab(f'{case}_truth'); print(f'\n{case}\n  arm             max_err_m   median_m   >1cm  >10cm  solves rejects passes  its2')
    for line in open(f'{O}/arms.txt'):
        n=line.split()[0]
        try: A=tab(f'{case}_{n}')
        except Exception as e: print('  %-14s  no output'%n); continue
        land=(T!=0)|(A!=0); d=np.abs(A-T)[land]
        L=wtm_log.read_log(f'{O}/{case}_{n}.txt'); S=open(f'{O}/{case}_{n}.log').read()
        its=sum(int(x) for x in re.findall(r'nonlinear iterations = (\d+)',S))
        print(f"  {n:14s}  {d.max():.3e}  {np.median(d):.3e} {(d>0.01).sum():5d} {(d>0.1).sum():5d}  {L.last('solves_done'):5.0f} {L.last('rejects_done'):6.0f} {L.last('coupling_passes_total'):6.0f} {its:6d}")

#!/bin/bash -l
#SBATCH --job-name=wtm-share-sweep
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=48gb
#SBATCH --time=3:00:00
#SBATCH --output=share-sweep-%j.out
#
# dev.solve_stop: resid_max with its tolerance as a SHARE of the accuracy the run asks for (dev.solve_stop_share),
# one run a job:
#   KIND=ad   Minneopa 30 m, saturated start, 12 yr, ADAPTIVE steps held to solver.time_step.error_tol = TOL (m of
#             water), the equilibrium stop off, so that the share is taken of TOL; reports every 2 yr
#   KIND=eq   Minneopa 30 m, saturated start, to equilibrium as in the scaling runs (stop at 1e-3 m, which the
#             share is taken of; error_tol 1.0); TOL ignored
#   KIND=red  benchmark/red_lakes, saturated, 20 yr at fixed 0.25-yr steps (the share is taken of its 0.1 m); TOL ignored
#     sbatch --export=ALL,KIND=ad,TOL=0.01,SHARE=1e-2 benchmark/minneopa/agate_share_sweep.sbatch
# SHARE=off is the reference. Each run writes <runs>/<KIND>_tol<TOL>_share<SHARE>.* ; summary lines: SHARESWEEP.
# A RECORD: ran at 91fce7f. dev.solve_stop and dev.solve_stop_share were trials and were taken out at 8159f15,
# when they became solver.convergence.residual_water_share (default 0.001); with SHARE=off it still runs, but
# then at that default, not with the test off.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_share}"
KIND="${KIND:?ad, eq or red}"; SHARE="${SHARE:?a share, or off}"; TOL="${TOL:-0}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
stem=${KIND}_tol${TOL}_share$SHARE
echo "SHARESWEEP node $(hostname), commit $(git rev-parse --short HEAD), KIND=$KIND TOL=$TOL SHARE=$SHARE"
case $KIND in
  ad) benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 12yr 2yr
      sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
             -e "s|^    error_tol: 0.01|    error_tol: $TOL|" -e "s|^    tol: 0.001 .*|    tol: 0|" "$RUNS/$stem.yaml"
      grep -q "^    error_tol: $TOL\$" "$RUNS/$stem.yaml"; grep -q "^    tol: 0\$" "$RUNS/$stem.yaml" ;;
  eq) benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
      sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
             -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose, as in the scaling runs|" "$RUNS/$stem.yaml" ;;
  red) sed -e "s|@INPUTS@|$WTM_ROOT/benchmark/red_lakes/inputs|g" -e "s|@WORK@|$RUNS|g" -e "s|@STEM@|$stem|g" -e "s|@DT@|7884000|" \
           -e "s|@REPORT@|4yr|" -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|@TOTAL@|20yr|" \
           benchmark/red_lakes/config.yaml > "$RUNS/$stem.yaml"
       if grep -q "@[A-Z_]*@" "$RUNS/$stem.yaml"; then echo "unfilled slot in $stem.yaml"; exit 1; fi ;;
esac
if [ "$SHARE" != off ]; then
  sed -i "s|^dev:|dev:\n  solve_stop: resid_max\n  solve_stop_share: $SHARE|" "$RUNS/$stem.yaml"
  grep -q "solve_stop_share: $SHARE" "$RUNS/$stem.yaml"
fi
t0=$(date +%s.%N)
( cd "$RUNS" && srun --mpi=pmi2 -n 16 "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
t1=$(date +%s.%N)
echo "SHARESWEEP KIND=$KIND TOL=$TOL SHARE=$SHARE exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out" || true); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a '^dev.solve_stop' "$RUNS/$stem.out" | paste -sd';' | cut -c1-170); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1)"

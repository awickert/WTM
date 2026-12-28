#!/bin/bash -l
#SBATCH --job-name=wtm-mn-first
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=1:00:00
#SBATCH --output=mn-first-%j.out
#
# DOES MINNEOPA TAKE ITS FIRST STEP UNDER THE ERROR TOLERANCE THE MODEL RESOLVES BY DEFAULT? (results.txt in this
# directory, section 4). Corsica from a saturated start with the 1-yr first step does not: every try of the first
# step is rejected and the run stops after 15. No Minneopa run on record used the resolved tolerance: make_config.sh
# there writes error_tol 0.01 and the standing jobs 1.0 with a 20-day first step. This is the Minneopa 30 m run to
# equilibrium from a saturated start (benchmark/minneopa/make_config.sh 3600) with error_tol left unstated, as the
# model resolves it (0.001), and the first step of config_fully_coupled.yaml (1 yr). One report of 50 yr; read the DTTRACE lines.
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-corsica,WTM=$HOME/models/WTM-final/build/wtm.x benchmark/corsica_default/agate_minneopa_first_step.sbatch
# Since 5542e5f4 make_config.sh writes dt 5184000 and no error_tol, so the check below stops this job: a record of the runs before.
set -uo pipefail
ROOT="${ROOT:?the worktree with benchmark/}"
WTM="${WTM:-$ROOT/build/wtm.x}"
RANKS="${RANKS:-16}"
here="${RUNS:-$HOME/models/WTM-data/corsica_default/minneopa_first_step}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
rm -rf "$here"; mkdir -p "$here"
"$ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" run 50yr 50yr
sed -i -e '/^    error_tol: 0.01$/d' "$here/run.yaml"
if grep -q "error_tol" "$here/run.yaml" || ! grep -q "^    dt: 31536000" "$here/run.yaml" || ! grep -q "^  initial_water_table: saturated" "$here/run.yaml"; then
  echo "MNFIRST the config is not what this job is for:"; grep -n "error_tol\|    dt:\|initial_water_table" "$here/run.yaml"; exit 1
fi
echo "MNFIRST job ${SLURM_JOB_ID:-none} node $(hostname) (load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores); model $WTM built $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}'); $RANKS ranks"
t0=$(date +%s.%N)
( cd "$here" && srun --mpi=pmi2 -n "$RANKS" "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
echo "MNFIRST exit $rc wall $(echo "$(date +%s.%N) - $t0" | bc) s; $(grep -a -c '^STEPTIME' "$here/run.out") steps accepted"
grep -a "adaptive dt: \|^ERROR\|-wtm_dt_adaptive" "$here/run.out" "$here/run.err" | cut -c1-260 | sed 's/^/MNFIRST /'
grep -a "^DTTRACE" "$here/run.out" | head -40 | cut -d' ' -f2-9 | sed 's/^/MNFIRST /'

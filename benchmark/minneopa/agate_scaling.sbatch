#!/bin/bash -l
#SBATCH --job-name=wtm-minneopa-scaling
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=64
# No whole node is asked for: on Agate that waits for hours ("This takes a very long time for us to be granted",
# Andy, 2026-12-22). On a shared node the timings are noisier; the STEPTIME lines of each run show a disturbed one.
# msilong allows a user 32 cores and 128 GB in all: there, pass --ntasks=16 --mem=64gb and RANKS="16 8 4 2 1".
#SBATCH --mem=120gb
#SBATCH --time=3:00:00
#SBATCH --output=minneopa-scaling-%j.out
#
# The Minneopa Creek HUC-10 at about 30 m to equilibrium from a saturated start (benchmark/minneopa/results.txt,
# section 9), once for each rank count, on one Agate node: how does the run scale with ranks?
# On the laptop (8 cores): 856 s on one rank, 627 s on eight (section 11).
#     sbatch benchmark/minneopa/agate_scaling.sbatch          (from the repository root, after ./scripts/build_msi.sh)
# Each run writes <runs>/agate_n<ranks>.* ; the summary lines begin with SCALING.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -euo pipefail
WTM_ROOT="${WTM_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/models/WTM}}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs}"
RANKS="${RANKS:-64 32 16 8 4 2 1}"
# OWNERS: which rank runs the extended FSM on each lake unit (dev.lake_owners), one run for each word at each rank count, e.g.
# OWNERS="cells catchment". Unset: the key is not written and the stems are as before.
OWNERS="${OWNERS:-default}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "SCALING node $(hostname), $(nproc) cores, commit $(git rev-parse --short HEAD), binary $(ls -l --time-style=+%F_%T build/wtm.x | awk '{print $6}')"
for n in $RANKS; do
 for o in $OWNERS; do
  stem=agate_n$n
  [ "$o" = default ] || stem=agate_${o}_n$n
  benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
  [ "$o" = default ] || { sed -i "s|^dev:|dev:\n  lake_owners: $o|" "$RUNS/$stem.yaml"; grep -q "lake_owners: $o" "$RUNS/$stem.yaml"; }
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
  t0=$(date +%s.%N)
  ( cd "$RUNS" && srun --mpi=pmi2 -n "$n" "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  echo "SCALING owners $o ranks $n exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^BUDGETTRACE' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-40); $(grep -a -o 'equilibrium reached' "$RUNS/$stem.out" | head -1)"
 done
done

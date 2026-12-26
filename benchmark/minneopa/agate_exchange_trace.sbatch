#!/bin/bash -l
#SBATCH --job-name=wtm-exch-trace
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=60gb
#SBATCH --time=2:00:00
#SBATCH --output=exch-trace-%j.out
#
# WHAT THE EXCHANGE OF THE EXTENDED FSM WAITS FOR (results.txt, 46). ROOT is a worktree of its own whose source has
# benchmark/minneopa/trial_exchange_trace.patch applied (applied and built here if it is not); the run is the
# Minneopa 30 m run to equilibrium of agate_chain_ab.sbatch, once for each of OWNERS, with WTM_EXCHTRACE set, and
# exchange_trace.py then reads what the ranks wrote. A TRIAL: nothing of it is in the model.
#     sbatch --ntasks=16 --export=ALL,ROOT=$HOME/models/WTM-exchange-trial,RANKS=16,OWNERS="catchment cells" benchmark/minneopa/agate_exchange_trace.sbatch
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the worktree with the trial patch}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_exchange/trace}"
RANKS="${RANKS:-16}"
OWNERS="${OWNERS:-catchment cells}"
source "$ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
for lib in fmt richdem yaml-cpp; do   # a worktree's vendored libraries are empty directories: use the main checkout's
  if [ -d "$ROOT/common/$lib" ] && [ -z "$(ls -A "$ROOT/common/$lib")" ]; then rmdir "$ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$ROOT/common/$lib"; fi
done
if ! grep -q "struct ExchTrace" "$ROOT/src/lake_network.hpp"; then
  ( cd "$ROOT" && git apply benchmark/minneopa/trial_exchange_trace.patch ); echo "EXCHTRACE patch applied: exit $?"
fi
if [ ! -x "$ROOT/build/wtm.x" ]; then
  "$ROOT/scripts/build_msi.sh" -j "$RANKS" > "$ROOT/build_msi.log" 2>&1
  echo "EXCHTRACE built $ROOT: exit $? ; $(ls -l --time-style=+%F_%T "$ROOT/build/wtm.x" 2>&1 | awk '{print $6, $7}')"
fi
echo "EXCHTRACE node $(hostname), $(nproc) cores of $(nproc --all); source $(git -C "$ROOT" rev-parse --short HEAD) with the trial patch"
for owners in $OWNERS; do
  stem=chain
  here="$RUNS/${owners}_n${RANKS}"; rm -rf "$here"; mkdir -p "$here/trace"
  "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" "$stem" 5000yr 50yr
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
         -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/$stem.yaml"
  if [ "$owners" != cells ]; then
    sed -i -e "s|^dev:|dev:\n  lake_owners: $owners|" "$here/$stem.yaml"
    grep -q "lake_owners: $owners" "$here/$stem.yaml" || echo "EXCHTRACE the owners key was not written"
  fi
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && WTM_EXCHTRACE="$here/trace" srun --mpi=pmi2 -n "$RANKS" "$ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
  t1=$(date +%s.%N)
  busiest=$(grep -a "^RANKTIME" "$here/$stem.out" | sed 's/.*rank=\([0-9]*\) .* \(efsm\|walk\)=\([0-9.]*\) .*/\3 \1/' | sort -n -r | head -1)
  b=${busiest#* }
  echo "EXCHTRACE $owners $RANKS ranks ($load before, load $(cut -d' ' -f1 /proc/loadavg) after) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/$stem.out" | cut -c1-34); busiest rank $b efsm ${busiest% *} s;$(grep -aE "^(EFSMTIME|WALKTIME) rank=$b " "$here/$stem.out" | grep -o ' quiet=[0-9.]*\| exchange=[0-9.]*' | tr '\n' ' ')"
  grep -a "^RANKTIME" "$here/$stem.out" | sed "s/^/EXCHTRACE $owners /" | cut -c1-400
  ( source "$ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$ROOT/benchmark/minneopa/exchange_trace.py" "$here/trace" 2>&1 ) | sed "s/^/EXCHTRACE $owners | /"
  du -sh "$here/trace" | sed "s/^/EXCHTRACE $owners trace size /"
done

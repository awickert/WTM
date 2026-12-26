#!/bin/bash -l
#SBATCH --job-name=wtm-series-trial
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40gb
#SBATCH --time=1:00:00
#SBATCH --output=series-trial-%j.out
# A TRIAL BUILD (its worktree ROOT, at a commit that carries a trial instrument): build, then the equilibrium run of
# agate_chain_ab.sbatch once on 16 ranks under each of OWNERS (default "catchment cells"); the trial's lines
# (stderr, TAG) are printed for the busiest and summed over the ranks.
# Since 5542e5f4 the dt and error_tol edits below match nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:?the trial worktree}"; RUNS="${RUNS:?where the runs go}"; TAG="${TAG:-SERIESPARTS}"; OWNERS="${OWNERS:-catchment cells}"
source "$ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
for lib in fmt richdem yaml-cpp; do
  if [ -d "$ROOT/common/$lib" ] && [ -z "$(ls -A "$ROOT/common/$lib")" ]; then rmdir "$ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$ROOT/common/$lib"; fi
done
if [ -d "$ROOT/build" ]; then make -C "$ROOT/build" -j16 wtm.x > "$ROOT/build_trial.log" 2>&1; else "$ROOT/scripts/build_msi.sh" -j 16 > "$ROOT/build_msi.log" 2>&1; fi
echo "TRIAL build exit $? at $(git -C "$ROOT" rev-parse --short HEAD); node $(hostname)"
grep -n -A5 "error" "$ROOT"/build_*.log | head -40 | cut -c1-300
for own in $OWNERS; do
  here="$RUNS/$own"; rm -rf "$here"; mkdir -p "$here"
  "$ROOT/benchmark/minneopa/make_config.sh" 3600 "$here" chain 5000yr 50yr
  sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the adaptive steps start|" \
         -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" \
         -e "s|^    residual_water_share: .*|    residual_water_share: 0.001|" "$here/chain.yaml"
  [ "$own" = cells ] || sed -i "s|^dev:|dev:\n  lake_owners: $own|" "$here/chain.yaml"
  load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
  t0=$(date +%s.%N)
  ( cd "$here" && srun --mpi=pmi2 -n 16 "$ROOT/build/wtm.x" chain.yaml > chain.out 2> chain.err ); rc=$?
  t1=$(date +%s.%N)
  echo "TRIAL $own ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; $(grep -a '^residual evaluations' "$here/chain.out" | cut -c1-34)"
  grep -aE "^(EFSMTIME|WALKTIME)" "$here/chain.out" | sed 's/.*rank=\([0-9]*\) .* quiet=\([0-9.]*\) .*/\2 rank \1/' | sort -n -r | head -3 | tr '\n' ';' | sed "s/^/TRIAL $own the three largest quiet parts: /"; echo
  grep -a "^$TAG" "$here/chain.err" | sort -t' ' -k7 -n -r | head -4 | cut -c1-600 | sed "s/^/TRIAL $own /"
  grep -a -c "^$TAG" "$here/chain.err" | sed "s/^/TRIAL $own lines: /"
done

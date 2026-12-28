#!/bin/bash -l
#SBATCH --job-name=fal-k3
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=4:00:00
# tests/lake_in_solve, arm k3_on_t (the twobasin fixture at conductivity 1e-3 m/s, from 3 m below ground, 40 yr, every
# tolerance tight, as run.sh's run_stiff makes it), on each tree of TREES ("name=tree ..."), at each step count of
# STEPS (the 40 yr in that many equal steps; 2 is the suite's arm), one rank, pinned. A table is written at 20 yr
# and at 40 yr in every arm. Then LONG: the same from 3 m below for LONG_TOTAL at LONG_DT-second steps (where each tree
# settles). TRACE=1: the 2-step arm alone, a table every step, with WTM_TRACE_GIVE and WTM_TRACE_GIVE_APPEND set (the
# trees must carry WTM_TRACE_GIVE_APPEND). The work is left in OUT/<name>/; k3_compare.py and k3_trace.py read it.
#     sbatch --output=<dir>/k3-%j.out --export=ALL,TREES="base=<tree> new=<tree>",OUT=<dir> k3_refine.sbatch
set -u
[ -n "${TREES:-}" ] && [ -n "${OUT:-}" ] || { echo "TREES and OUT needed"; exit 1; }
STEPS=${STEPS:-2 4 8 20 40 80 160 320}
LONG_TOTAL=${LONG_TOTAL:-2000yr}; LONG_DT=${LONG_DT:-157680000}; LONG_REPORT=${LONG_REPORT:-40}
TRACE=${TRACE:-0}
ROOT_RTOL=1e-12
FORTY=1261440000
export OMP_NUM_THREADS=1
first=${TREES%% *}
source "${first#*=}/scripts/msi_env.sh" test > /dev/null   # ONCE: sourced a second time in one shell it loses python's rasterio (job 11504361)
echo "K3 job ${SLURM_JOB_ID:-none} node $(hostname) steps '$STEPS' trace $TRACE"
for b in $TREES; do
  name=${b%%=*}; tree=${b#*=}
  [ -n "$name" ] && [ -x "$tree/build/wtm.x" ] || { echo "no binary in $tree"; exit 1; }
  W="$OUT/$name"; mkdir -p "$W" || exit 1
  cd "$tree" || exit 1
  echo "K3 tree $name = $tree $(git rev-parse HEAD) $(git diff --stat -- src | tail -1)"
  cd tests/lake_in_solve || exit 1
  [ -f inputs/twobasin_start_3m_below.tif ] || python3 make_inputs.py > /dev/null || exit 1
  d="$W/inputs_k1e-3"; mkdir -p "$d" || exit 1
  for f in inputs/*; do cp "$f" "$d/$(basename "$f")"; done
  python3 -c "
import rasterio, numpy as np
with rasterio.open('inputs/twobasin_horizontal_ksat.tif') as s: a = s.read(1); prof = s.profile
with rasterio.open('$d/twobasin_horizontal_ksat.tif', 'w', **prof) as o: o.write(np.full_like(a, 1e-3), 1)"
  arm() { # $1 stem, $2 dt (s), $3 report (steps), $4 total, $5 trace (0|1)
    sed -e "s|@INPUTS@|$d|g" -e "s|@WORK@|$W|g" -e "s|@STEM@|$1|g" -e "s|@DT@|$2|" -e "s|@REPORT@|$3|" \
        -e "s|@RATIO@|0|" -e "s|@START@|'$d/twobasin_start_3m_below.tif'|" -e "s|total: \"40yr\"|total: \"$4\"|" config.yaml > "$W/$1.yaml"
    sed -i -e "s|water_volume_tol: 1e-08|water_volume_tol: 1e-12|" -e "s|residual_gate: 1e-05|residual_gate: 1e-10|" \
        -e "s|^    tolerance_share: 1e-5 |    tolerance_share: 1e-8 |" -e "s|^    iterations: 12 |    iterations: 80 |" "$W/$1.yaml"
    grep -q "water_volume_tol: 1e-12" "$W/$1.yaml" && grep -q "residual_gate: 1e-10" "$W/$1.yaml" \
      && grep -q "^    tolerance_share: 1e-8 " "$W/$1.yaml" && grep -q "^    iterations: 80 " "$W/$1.yaml" \
      && grep -q "total: \"$4\"" "$W/$1.yaml" || { echo "SETUP FAILED: $1"; exit 2; }
    local t0=$SECONDS rc
    if [ "$5" = 1 ]; then
      rm -f "$W/$1.give"
      WTM_TRACE_GIVE="$W/$1.give" WTM_TRACE_GIVE_APPEND=1 srun --mpi=pmi2 --cpu-bind=cores -n 1 "$tree/build/wtm.x" "$W/$1.yaml" -snes_rtol "$ROOT_RTOL" > "$W/$1.err" 2>&1 < /dev/null; rc=$?
    else
      srun --mpi=pmi2 --cpu-bind=cores -n 1 "$tree/build/wtm.x" "$W/$1.yaml" -snes_rtol "$ROOT_RTOL" > "$W/$1.err" 2>&1 < /dev/null; rc=$?
    fi
    echo "K3 $name $1 dt $2 s exit $rc wall $((SECONDS - t0)) s; passes at the cap: $(grep -ac 'pass=80 ' "$W/$1.err"); $(grep -a '^solves not converged' "$W/$1.err" | cut -d'(' -f1)"
  }
  if [ "$TRACE" = 1 ]; then
    arm k3_2_trace $((FORTY / 2)) 1 40yr 1
  else
    for n in $STEPS; do
      [ $((n % 2)) -eq 0 ] && [ $((FORTY % n)) -eq 0 ] || { echo "steps $n: not an even divisor of 40 yr"; exit 1; }
      arm "k3_$n" $((FORTY / n)) $((n / 2)) 40yr 0
    done
    arm k3_long "$LONG_DT" "$LONG_REPORT" "$LONG_TOTAL" 0
  fi
done
echo "K3 done"

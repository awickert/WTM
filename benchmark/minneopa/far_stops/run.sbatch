#!/bin/bash -l
#SBATCH --job-name=wtm-farstops-run
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=16gb
#SBATCH --time=2:00:00
#SBATCH --output=run-%j.out
# The adaptive in_solve fixture (tests/lake_in_solve_adaptive's a1/a4 arms) with WTM_ITERDUMP (and WTM_ESTDUMP).
# ROOT: worktree; TAG: name; ARMS: "a1:1 a4:4"; TIGHT: solve id to run tight (optional);
# EXTRA_SED: one more sed expression on the config (optional).
set -uo pipefail
ROOT="${ROOT:?}"; TAG="${TAG:?}"; ARMS="${ARMS:-a1:1 a4:4}"
source "$ROOT/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
CH="$ROOT/tests/lake_in_solve_ranks"
[[ -f "$CH/inputs/chains_start_3m_below.tif" ]] || ( cd "$CH" && python3 make_inputs.py >/dev/null )
WORK="$HOME/models/WTM-data/farstops/RUN_${TAG}_${SLURM_JOB_ID}"; mkdir -p "$WORK"
echo "ROOT $ROOT HEAD $(git -C "$ROOT" rev-parse --short HEAD) host $(hostname) WORK $WORK TIGHT ${TIGHT:-none} EXTRA_SED ${EXTRA_SED:-none}"
ls -l --time-style=+%F_%T "$ROOT/build/wtm.x"; echo "src newer than binary: $(find "$ROOT/src" -newer "$ROOT/build/wtm.x" -name '*.?pp' | head -3)"
ADAPT='s|^    mode: fixed.*|    mode: adaptive\n    dt_min: "315s"\n    dt_max: "4yr"\n    grow: 1.5\n    shrink: 0.25\n    grow_if_niter_leq: 8\n    max_retries: 15\n    norm: rms|'
for arm in $ARMS; do
  stem=${arm%%:*}; n=${arm##*:}
  sed -e "s|@INPUTS@|$CH/inputs|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$stem|g" -e "s|@OWNERS@|cells|" -e "s|@CUT@|work|" \
      -e "$ADAPT" -e "s|^    dt: false|    dt: true|" -e "${EXTRA_SED:-s|^XXXX||}" "$CH/config.yaml" > "$WORK/$stem.yaml"
  export WTM_ITERDUMP="$WORK/$stem.iter" WTM_ESTDUMP="$WORK/$stem.est"
  if [ -n "${TIGHT:-}" ]; then export WTM_ITERDUMP_TIGHT="$TIGHT"; fi   # MPICH's mpirun passes the environment
  t0=$(date +%s.%N)
  if [ "$n" -gt 1 ]; then mpirun -n "$n" "$ROOT/build/wtm.x" "$WORK/$stem.yaml" > "$WORK/$stem.err" 2>&1
  else "$ROOT/build/wtm.x" "$WORK/$stem.yaml" > "$WORK/$stem.err" 2>&1; fi
  rc=$?
  echo "ARM $stem n=$n exit $rc wall $(echo "$(date +%s.%N) - $t0" | bc) s; DTTRACE $(grep -ac DTTRACE "$WORK/$stem.err"); iter lines $(grep -c '^I ' "$WORK/$stem.iter")"
done

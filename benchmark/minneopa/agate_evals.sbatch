#!/bin/bash -l
#SBATCH --job-name=wtm-evals
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32gb
#SBATCH --time=4:00:00
#
# CAN A RUN TO EQUILIBRIUM TAKE FEWER RESIDUAL EVALUATIONS WITHOUT CHANGING ITS ANSWER? (2026-12-26, item 5 of the
# pre-timing list.) The DEM watershed (inputs_3600_dem_outlet), section 90's config (REFYAML: one of its runs' .yaml, on
# hierarchy ranks), N ranks (default 8), one run per arm, each with ONE setting changed from the reference. Every arm's
# final water table is compared on land with the reference run's (REFSTEM in REFDIR); evaluations, attempts, rejected
# attempts, passes and the solves not converged come from the run's own closing lines. The arms start from REFYAML with
# STEP's step path set (step_path.sh), not from REFYAML's own: section 90's is STEP=old. An arm whose edit leaves that
# base unchanged (grow2 under STEP=new, for one) says so.
#   ARMS: names from the case below, in the order run (default: all of them).
#     sbatch --export=ALL,TREE=<built tree>,TOOLS=<tools tree>,EVT=<folder holding eval_ledger.py>,RUNS=<folder>,\
#         REFDIR=<folder>,REFSTEM=<stem>,REFYAML=<yaml> benchmark/minneopa/agate_evals.sbatch
# STEP: the step path, new (the default: 60 days, grow 2, error_tol 0.5 stated) or old (20 days, grow 1.5, error_tol 1.0,
# for comparisons with sections before 95); step_path.sh, and the header line says which.
set -uo pipefail
TREE="${TREE:?a built tree}"; TOOLS="${TOOLS:?the tools tree (settle_time.py)}"; EVT="${EVT:?eval_ledger.py folder}"
REFDIR="${REFDIR:?}"; REFSTEM="${REFSTEM:?}"; REFYAML="${REFYAML:?}"
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
N=${N:-8}
BIND=${BIND:-cores}   # srun --cpu-bind (as agate_critpath.sbatch): pinned ranks steady the wall
ARMS=${ARMS:-base trace grow2 grow3 dt60 dt365 share01 m5 m20 beta07 norestart}
source "$TOOLS/scripts/msi_env.sh" test
source "$TOOLS/benchmark/minneopa/step_path.sh" || { echo "no step_path.sh in TOOLS=$TOOLS"; exit 1; }
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
BASEYAML=$RUNS/base_config.yaml   # REFYAML with STEP's step path
cp "$REFYAML" "$BASEYAML" && step_path "$BASEYAML" || exit 1
echo "EVALS job $SLURM_JOB_ID, tree $(git -C "$TREE" rev-parse --short HEAD), $(hostname), $N ranks, reference $REFDIR/$REFSTEM; $STEP_SAYS"
run() {   # run <stem> <sed expression or -> [petsc options...]
    local stem=$1 ed=$2; shift 2
    local load t0 code
    sed -e "s|$REFDIR/$REFSTEM|$RUNS/$stem|g" "$BASEYAML" > "$RUNS/$stem.yaml"
    [ "$ed" = - ] || sed -i -e "$ed" "$RUNS/$stem.yaml"
    diff "$BASEYAML" "$RUNS/$stem.yaml" | grep '^>' | grep -v "$RUNS/$stem" | sed "s/^/EVALS $stem changed: /"
    [ "$ed" = - ] || diff "$BASEYAML" "$RUNS/$stem.yaml" | grep '^>' | grep -qv "$RUNS/$stem" \
        || echo "EVALS $stem: its edit leaves the base config unchanged ($STEP_SAYS)"
    [ $# -gt 0 ] && echo "EVALS $stem options: $*"
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind="$BIND" -n "$N" "$TREE/build/wtm.x" "$stem.yaml" "$@" > "$stem.out" 2> "$stem.err" ); code=$?
    echo "EVALS $stem exit $code wall $((SECONDS - t0)) s, load before $load;$(grep -a 'SOLVETIME rank=0 ' "$RUNS/$stem.out" | grep -oE ' (stepping|snes|attempts|rejected|passes|solves|iterations|evals)=[0-9.]+' | tr -d '\n')"
    grep -aE "^solves not converged|^steps rejected|^adaptive dt|^equilibrium reached" "$RUNS/$stem.out" | sed "s/^/    $stem: /"
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
    python3 "$EVT/eval_ledger.py" "$RUNS/$stem.out" | grep -E "^(LEDGER|BAND)" | sed "s/^/    $stem: /"
}
for arm in $ARMS; do
    # GRID ARMS: g<grow>_d<first dt, days>_s<residual_water_share>[_edef], e.g. g3_d120_s0.001_edef; _edef deletes
    # solver.time_step.error_tol, so the tree's own default applies (0.5 m at equilibrium from 5542e5f4 on; before it,
    # run.equilibrium_stop.tol). base_edef: the base with only error_tol deleted.
    if [[ $arm =~ ^g([0-9.]+)_d([0-9]+)_s([0-9.e-]+)(_edef)?$ ]]; then
        ed="s|^    grow: .*|    grow: ${BASH_REMATCH[1]}|;s|^    dt: [0-9][0-9]* .*|    dt: $(( BASH_REMATCH[2] * 86400 ))|"
        ed="$ed;s|^    residual_water_share: 0.001 .*|    residual_water_share: ${BASH_REMATCH[3]}|"
        [ -n "${BASH_REMATCH[4]}" ] && ed="$ed;/^    error_tol:/d"
        run "$arm" "$ed"
        continue
    fi
    case $arm in
        base_edef) run base_edef "/^    error_tol:/d" ;;
        base)      run base - ;;
        trace)     run trace "s|^    water_step: false|    water_step: true|" ;;
        grow2)     run grow2 "s|^    grow: .*|    grow: 2|" ;;
        grow3)     run grow3 "s|^    grow: .*|    grow: 3|" ;;
        dt60)      run dt60 "s|^    dt: [0-9][0-9]* .*|    dt: 5184000|" ;;
        dt365)     run dt365 "s|^    dt: [0-9][0-9]* .*|    dt: 31536000|" ;;
        share01)   run share01 "s|^    residual_water_share: 0.001 .*|    residual_water_share: 0.01|" ;;
        m5)        run m5 - -snes_anderson_m 5 ;;
        m20)       run m20 - -snes_anderson_m 20 ;;
        beta07)    run beta07 - -snes_anderson_beta 0.7 ;;
        norestart) run norestart - -snes_anderson_restart_type none ;;
        share003)  run share003 "s|^    residual_water_share: 0.001 .*|    residual_water_share: 0.003|" ;;
        grow2dt60) run grow2dt60 "s|^    grow: .*|    grow: 2|;s|^    dt: [0-9][0-9]* .*|    dt: 5184000|" ;;
        grow2beta07) run grow2beta07 "s|^    grow: .*|    grow: 2|" -snes_anderson_beta 0.7 ;;
        g2d60s003) run g2d60s003 "s|^    grow: .*|    grow: 2|;s|^    dt: [0-9][0-9]* .*|    dt: 5184000|;s|^    residual_water_share: 0.001 .*|    residual_water_share: 0.003|" ;;
        grow3dt60) run grow3dt60 "s|^    grow: .*|    grow: 3|;s|^    dt: [0-9][0-9]* .*|    dt: 5184000|" ;;
        *) echo "EVALS unknown arm $arm" ;;
    esac
done
python3 "$TOOLS/benchmark/minneopa/settle_time.py" "$RUNS"/*.out "$REFDIR/$REFSTEM.out" 2>&1 | sed 's/^/SETTLE /'
python3 - "$RUNS" "$REFDIR" "$REFSTEM" <<'PY'
import glob, sys
import numpy as np, rasterio
runs, refdir, refstem = sys.argv[1:]
def last(d, stem):
    paths = sorted(glob.glob(f"{d}/{stem}_0*.tif"))
    with rasterio.open(paths[-1]) as s:
        return s.read(1).astype(float), s.nodata, paths[-1].rsplit("/", 1)[1]
ref, nd, refname = last(refdir, refstem)
land = ref != nd
for stem in sorted({p.rsplit("/", 1)[1].rsplit("_", 2)[0] for p in glob.glob(f"{runs}/*_0*.tif")}):
    a, _, name = last(runs, stem)
    d = np.abs(a - ref)[land]
    print(f"EVALS TABLE {stem} ({name}) against {refstem} ({refname}) on {land.sum()} land cells: median {np.median(d):.3e} m,"
          f" max {d.max():.3e} m, over 1 mm {(d > 1e-3).sum()}")
PY

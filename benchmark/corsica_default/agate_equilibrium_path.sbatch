#!/bin/bash -l
#SBATCH --job-name=wtm-eqp-cors
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8gb
#SBATCH --time=4:00:00
#SBATCH --output=eqpath-corsica-%j.out
#
# THE SETTLED-STATE PATH ON CORSICA (equilibrium-path, 2026-12-24; benchmark/minneopa/results.txt section 67). The
# runs of agate_basincheck.sbatch (make_config.sh: the repository's config.yaml as a user gets it), from a saturated
# start (sat), from 20 m below ground (m20) and from the harmonic start (harm, benchmark/harmonic_start), arm after arm. An arm is <kind>[_<change>...]:
#   kind   base   today's equilibrium run          ramp   solver.time_step.mode: ramp on the Anderson path (WTM_TRIAL_RAMP=1)
#          ptc    the settled-state path (WTM_TRIAL_SETTLE=1)
#   change max    run.equilibrium_stop.metric: max     dt<s>  solver.time_step.dt: <s> seconds (the first step)
#          eta<x> WTM_SETTLE_ETA=<x>                    g<x>   WTM_SETTLE_GMAX=<x>
#     sbatch --export=ALL,ARMS="base_dt86400 ptc ptc_max" benchmark/corsica_default/agate_equilibrium_path.sbatch
set -uo pipefail
WTM_ROOT="${WTM_ROOT:-$HOME/models/WTM-equil}"
WTM="${WTM:-$WTM_ROOT/build/wtm.x}"
RUNS="${RUNS:-$HOME/models/WTM-data/corsica_default/runs_equilpath}"
RANKS="${RANKS:-1}"
ARMS="${ARMS:-base base_dt86400 base_dt86400_max ptc ptc_max ramp}"
STARTS="${STARTS:-sat m20}"
TLIM="${TLIM:-1800}"
D="$WTM_ROOT/benchmark/corsica_default"
source "$WTM_ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "EQPATH corsica node $(hostname), $(nproc) cores, commit $(git -C "$WTM_ROOT" rev-parse --short HEAD), binary $(ls -l --time-style=+%F_%T "$WTM" | awk '{print $6}')"
start20="$RUNS/corsica_start_20m_below.tif"
[ -f "$start20" ] || ( source "$WTM_ROOT/scripts/msi_env.sh" test > /dev/null; python3 "$D/make_start.py" "$start20" )
for start in $STARTS; do
  for arm in $ARMS; do
    stem=${arm}_${start}_n${RANKS}; here="$RUNS/$stem"; rm -rf "$here"; mkdir -p "$here"
    case $start in
      sat) "$D/make_config.sh" "$here" run eq 10000yr 50yr ;;
      m20) "$D/make_config.sh" "$here" run eq 10000yr 50yr "$start20" ;;
      harm) h="$RUNS/corsica_start_harmonic.tif"; I="$WTM_ROOT/benchmark/corsica_transient/inputs"
            [ -f "$h" ] || "$WTM_ROOT/benchmark/harmonic_start/harmonic_start.sh" "$I/corsica_wet_mask.tif" "$I/corsica_wet_topography.tif" 1e-4 "$h" | sed "s/^/EQPATH harmonic start: /"
            "$D/make_config.sh" "$here" run eq 10000yr 50yr "$h" ;;
    esac
    kind=${arm%%_*}; mods=""; [ "$arm" = "$kind" ] || mods=${arm#*_}
    envs=()
    case $kind in
      base) ;;
      ramp) envs=(WTM_TRIAL_RAMP=1)
            sed -i -e "s|^    mode: adaptive .*|    mode: ramp   # TRIAL (WTM_TRIAL_RAMP=1)|" \
                   -e "s|^  report_interval: .*|  report_interval: 1   # one step a report: the equilibrium test sees every step|" \
                   -e "s|^  save_every_n_reports: .*|  save_every_n_reports: 100000   # the end state only|" "$here/run.yaml"
            grep -q "^    mode: ramp" "$here/run.yaml" || { echo "EQPATH $stem: mode not written"; continue; } ;;
      ptc)  envs=(WTM_TRIAL_SETTLE=1) ;;
      *) echo "EQPATH unknown arm $arm"; continue ;;
    esac
    for m in ${mods//_/ }; do
      case $m in
        max)  sed -i "s|^    metric: frac .*|    metric: max   # this arm's change|" "$here/run.yaml"; grep -q "^    metric: max" "$here/run.yaml" || echo "EQPATH $stem: max not written" ;;
        dt*)  sed -i "s|^    dt: 31536000 .*|    dt: ${m#dt}   # this arm's change|" "$here/run.yaml"; grep -q "^    dt: ${m#dt} " "$here/run.yaml" || echo "EQPATH $stem: dt not written" ;;
        eta*) envs+=(WTM_SETTLE_ETA=${m#eta}) ;;
        g*)   envs+=(WTM_SETTLE_GMAX=${m#g}) ;;
        *) echo "EQPATH $stem: unknown change $m" ;;
      esac
    done
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$here" && env "${envs[@]}" timeout "$TLIM" srun --mpi=pmi2 -n "$RANKS" "$WTM" run.yaml > run.out 2> run.err ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    last=$(ls -1 "$here"/run_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
    echo "EQPATH arm $arm start $start ranks $RANKS ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$here/run.out"); rejected $(grep -a -c '^SETTLE reject\|accepted=0' "$here/run.out"); $(grep -a '^residual evaluations' "$here/run.out" | cut -c1-34); $(grep -a -o 'equilibrium reached[^;:]*' "$here/run.out" | head -1); last raster $(basename "$last")"
    grep -a "DROPPED\|^cells below every neighbor\|ERROR" "$here/run.out" "$here/run.err" | head -4 | cut -c1-300 | sed "s/^/EQPATH   $stem: /"
  done
done
echo "EQPATH done"

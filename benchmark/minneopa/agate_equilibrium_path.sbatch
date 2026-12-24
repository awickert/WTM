#!/bin/bash -l
#SBATCH --job-name=wtm-eqpath
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16gb
#SBATCH --time=8:00:00
#SBATCH --output=eqpath-%j.out
#
# THE SETTLED-STATE PATH, MEASURED (equilibrium-path, 2026-12-24; results.txt section 67). The Minneopa 30 m run to
# equilibrium, set up as agate_solvetime.sbatch sets it (20-day first step, error_tol 1.0, residual_water_share
# 0.001), from a saturated start (sat), from the table 2 m below ground (2m) or from the harmonic start (harm,
# benchmark/harmonic_start), one arm after another:
#   base      today's equilibrium run (adaptive steps); base_max the same with run.equilibrium_stop.metric: max
#   ramp      solver.time_step.mode: ramp as it is, on the Anderson path (WTM_TRIAL_RAMP=1); one step a report so
#             that the run's equilibrium test sees every step; dt0 the ramp's own default (deltat / 200)
#   ramp20    the same with the ramp started at 20 days (solver.newton.dt0)
#   ptc       the settled-state path (WTM_TRIAL_SETTLE=1): switched evolution relaxation, no error estimate
#   ptc_<changes>  ptc with changes joined by _: eta (WTM_SETTLE_ETA=$ETA, default 0.01) or eta<x>, g<G> (the most
#             a step may grow, WTM_SETTLE_GMAX), max (run.equilibrium_stop.metric: max)
#     sbatch --export=ALL,ARMS="base ptc",STARTS="sat 2m" benchmark/minneopa/agate_equilibrium_path.sbatch
#     sbatch --ntasks=16 --mem=40gb --export=ALL,RANKS=16,... benchmark/minneopa/agate_equilibrium_path.sbatch
# Each run writes <runs>/<arm>_<start>_n<ranks>.*; the summary lines begin with EQPATH. TLIM (s) bounds each run.
set -uo pipefail
WTM_ROOT="${WTM_ROOT:-$HOME/models/WTM-equil}"
RUNS="${RUNS:-$HOME/models/WTM-data/minneopa/runs_equilpath}"
RANKS="${RANKS:-1}"
ARMS="${ARMS:-base ptc}"
STARTS="${STARTS:-sat 2m}"
TLIM="${TLIM:-5400}"
ETA="${ETA:-0.01}"
source "$WTM_ROOT/scripts/msi_env.sh" > /dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
cd "$WTM_ROOT"
echo "EQPATH node $(hostname), $(nproc) cores, commit $(git rev-parse --short HEAD), binary $(ls -l --time-style=+%F_%T build/wtm.x | awk '{print $6}')"
for start in $STARTS; do
  for arm in $ARMS; do
    stem=${arm}_${start}_n${RANKS}
    benchmark/minneopa/make_config.sh 3600 "$RUNS" "$stem" 5000yr 50yr
    sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days: where the steps start|" \
           -e "s|^    error_tol: 0.01|    error_tol: 1.0   # loose on purpose: only the settled state is wanted|" "$RUNS/$stem.yaml"
    case $start in
      sat) ;;
      2m) sed -i "s|^  initial_water_table: saturated|  initial_water_table: $WTM_ROOT/benchmark/minneopa/inputs_3600/minneopa_start_2m_below.tif|" "$RUNS/$stem.yaml" ;;
      harm) h="$RUNS/minneopa_start_harmonic.tif"; I="$WTM_ROOT/benchmark/minneopa/inputs_3600"
            [ -f "$h" ] || "$WTM_ROOT/benchmark/harmonic_start/harmonic_start.sh" "$I/minneopa_t0_mask.tif" "$I/minneopa_t0_topography.tif" "$I/minneopa_horizontal_ksat.tif" "$h" | sed "s/^/EQPATH harmonic start: /"
            sed -i "s|^  initial_water_table: saturated|  initial_water_table: $h|" "$RUNS/$stem.yaml" ;;
    esac
    grep -q "^  initial_water_table: " "$RUNS/$stem.yaml"
    envs=()
    case $arm in
      base) ;;
      base_max) sed -i "s|^    metric: frac.*|    metric: max   # this arm's change|" "$RUNS/$stem.yaml" ;;
      ramp|ramp20)
        envs=(WTM_TRIAL_RAMP=1)
        sed -i -e "s|^    mode: adaptive.*|    mode: ramp   # TRIAL (WTM_TRIAL_RAMP=1)|" \
               -e "s|^  report_interval: .*|  report_interval: 1   # one step a report: the equilibrium test sees every step|" \
               -e "s|^  save_every_n_reports: .*|  save_every_n_reports: 100000   # the end state only|" "$RUNS/$stem.yaml"
        [ "$arm" = ramp20 ] && printf '  newton:\n    dt0: "1728000s"   # 20 days, as the other arms start\n' > /tmp/eqp_newton_$$ \
          && sed -i "/^  time_step:/e cat /tmp/eqp_newton_$$" "$RUNS/$stem.yaml" ;;
      ptc|ptc_*)
        envs=(WTM_TRIAL_SETTLE=1)
        for m in $(echo "${arm#ptc}" | tr '_' ' '); do
          case $m in
            eta) envs+=(WTM_SETTLE_ETA=$ETA) ;;
            eta*) envs+=(WTM_SETTLE_ETA=${m#eta}) ;;
            g*) envs+=(WTM_SETTLE_GMAX=${m#g}) ;;
            max) sed -i "s|^    metric: frac.*|    metric: max   # this arm's change|" "$RUNS/$stem.yaml" ;;
            *) echo "EQPATH $stem: unknown change $m" ;;
          esac
        done ;;
      *) echo "EQPATH unknown arm $arm"; continue ;;
    esac
    grep -q "^    mode:" "$RUNS/$stem.yaml"
    load="load $(cut -d' ' -f1 /proc/loadavg) on $(nproc --all) cores"
    t0=$(date +%s.%N)
    ( cd "$RUNS" && env "${envs[@]}" timeout "$TLIM" srun --mpi=pmi2 -n "$RANKS" "$WTM_ROOT/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" ) && rc=0 || rc=$?
    t1=$(date +%s.%N)
    last=$(ls -1 "$RUNS/${stem}"_[0-9]*yr.tif 2>/dev/null | sort | tail -1)
    echo "EQPATH arm $arm start $start ranks $RANKS ($load before) exit $rc wall $(echo "$t1 - $t0" | bc) s; steps $(grep -a -c '^STEPTIME' "$RUNS/$stem.out"); rejected $(grep -a -c '^SETTLE reject' "$RUNS/$stem.out"); $(grep -a '^residual evaluations' "$RUNS/$stem.out" | cut -c1-34); $(grep -a -o 'equilibrium reached[^;:]*' "$RUNS/$stem.out" | head -1); last raster $(basename "$last")"
    grep -a "^budget residual\|^lakes in the solve: water handed\|DROPPED\|^cells below every neighbor\|^WARNING step" "$RUNS/$stem.out" | head -12 | sed "s/^/EQPATH   $stem: /"
  done
done
echo "EQPATH done"

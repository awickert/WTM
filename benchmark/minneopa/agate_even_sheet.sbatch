#!/bin/bash -l
#SBATCH --job-name=wtm-sheet
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=32gb
#SBATCH --time=6:00:00
#
# THE EVEN SHEET AND THE SHARED FLAT CLOCK (2026-12-26, branch even-sheet). The 30 m DEM watershed
# (inputs_3600_dem_outlet_1m) on the coarse spin-up's 8 hierarchy ranks and section 90's config (the yamls of job
# 11228513), as agate_shed_rewrites.sbatch runs it: each build of BUILDS for each arm of ARMS, below2 (the start 2 m
# below ground) and sat (saturated), the builds alternated within an arm on one node. TOTAL: the run's length
# (5000yr with REPORT 50yr: to equilibrium). Per run: the wall time, the node's load before it, the steps, the
# extended FSM's line for every unit with over 100,000 shed_writes (EFSMUNIT) and every rank's EFSMTIME line (with
# sheet_starts, sheet_steps, sheet_declined on the branch), the solver's evaluations (its SOLVETIME line), and then every build's rasters against the first build's, band by band (table_diff.py, in
# SCRIPTS: median and largest |d|, cells over 1 mm).
#     sbatch --output=<dir>/sheet-%j.out --export=ALL,BUILDS="base=<tree> even=<tree>",ARMS="below2 sat",TOTAL=5000yr,REPORT=50yr,RUNS=<dir>,SCRIPTS=<dir> agate_even_sheet.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
SRC=$G/coarse_spinup/runs/11228513
BUILDS=${BUILDS:?name=tree ...}
ARMS=${ARMS:-below2 sat}
TOTAL=${TOTAL:-5000yr}
REPORT=${REPORT:-50yr}
RUNS="${RUNS:?where the runs go}/$SLURM_JOB_ID"
SCRIPTS=${SCRIPTS:?where table_diff.py is}
N=8
source "$G/WTM/scripts/msi_env.sh" test >/dev/null
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"
echo "SHEET job $SLURM_JOB_ID, $(hostname), $N ranks, total $TOTAL, report $REPORT, arms $ARMS"
for b in $BUILDS; do echo "SHEET build ${b%%=*} = $(git -C "${b#*=}" rev-parse --short HEAD)"; done
for arm in $ARMS; do
  case $arm in below2) yaml=$SRC/fine_below2.yaml;; sat) yaml=$SRC/fine_sat_r1.yaml;; *) echo "unknown arm $arm"; exit 1;; esac
  for b in $BUILDS; do
    name=${b%%=*}; tree=${b#*=}; stem=${arm}_$name
    sed -e "s|^  total: .*|  total: \"$TOTAL\"|" -e "s|^  report_interval: .*|  report_interval: \"$REPORT\"|" \
        -e "s|$SRC/fine_[a-z0-9_]*_prov|$RUNS/${stem}_prov|" -e "s|$SRC/fine_[a-z0-9_]*\.txt|$RUNS/$stem.txt|" \
        -e "s|outfile_prefix: '$SRC/fine_[a-z0-9_]*_'|outfile_prefix: '$RUNS/${stem}_'|" \
        -e "/^  fill_spill_merge: false/d" "$yaml" > "$RUNS/$stem.yaml"   # (removed 2026-12-26; false was the default)
    grep -q "$RUNS/${stem}_'" "$RUNS/$stem.yaml" || { echo "SHEET $stem: the output prefix is not set"; exit 1; }
    load=$(cut -d' ' -f1 /proc/loadavg); t0=$SECONDS
    ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n "$N" "$tree/build/wtm.x" "$stem.yaml" > "$stem.out" 2> "$stem.err" < /dev/null ); code=$?
    echo "SHEET $stem exit $code wall $((SECONDS - t0)) s, load before $load, steps $(grep -ac STEPTIME "$RUNS/$stem.out")"
    grep -aE "^EFSMUNIT " "$RUNS/$stem.out" | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^shed_writes=/) { split($i, a, "="); if (a[2] + 0 > 100000) print "    " $0 } }' | head -20
    grep -a "^EFSMTIME " "$RUNS/$stem.out" | sed 's/^/    /'
    grep -a "^SOLVETIME" "$RUNS/$stem.out" | tail -1 | sed 's/^/    /'      # the run's evaluations (evals = iterations + solves)
    [ "$code" = 0 ] || tail -5 "$RUNS/$stem.err"
  done
  first=${BUILDS%% *}; first=${first%%=*}
  for b in $BUILDS; do
    name=${b%%=*}; [ "$name" = "$first" ] && continue
    python3 "$SCRIPTS/table_diff.py" "$RUNS" "${arm}_$first" "${arm}_$name"
  done
done

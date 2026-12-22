#!/bin/bash -l
#SBATCH --job-name=wtm-v201-minneopa
#SBATCH --partition=msilong
#SBATCH --nodes=1
#SBATCH --ntasks=1                   # v2.0.1 faults at four ranks or more; it is run on one
#SBATCH --mem=16gb
#SBATCH --time=10-00:00:00
#SBATCH --output=v201-minneopa-%j.out
#
# The PUBLISHED v2.0.1 (KCallaghan/WTM, the worktree ~/models/WTM-kcallaghan) on the Minneopa Creek HUC-10 at
# about 30 m, from a saturated start, at one-week steps, for 300 yr, with a snapshot about every 10 yr: the
# long run for comparison with the current model (benchmark/minneopa/results.txt, sections 9 to 12). The
# current model settled within 50 yr and was stopped at 150; whether v2.0.1 settles is part of the question,
# so it is given twice that and can be ended early. On the laptop it took 13.2 s a step (section 10).
set -euo pipefail
V201="${V201:-$HOME/models/WTM-kcallaghan}"
INPUTS="${INPUTS:-$HOME/models/WTM/benchmark/minneopa/inputs_3600}"
RUN="${RUN:-$HOME/models/WTM-data/minneopa/runs/v201}"
source "$HOME/models/WTM/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
mkdir -p "$RUN/results"
cd "$RUN"
cat > long.cfg <<CFG
run_type           equilibrium
fsm_on             1
evap_mode          1
infiltration_on    0
runoff_ratio_on    1
cells_per_degree   3600
southern_edge      44.02
deltat             604800
total_cycles       15660
cycles_to_save     522
maxiter            50
fdepth_a           200
fdepth_b           150
fdepth_fmin        2
time_start         t0
time_end           t0
surfdatadir        $INPUTS/
region             minneopa
supplied_wt        0
textfilename       results/long.txt
outfile_prefix     results/long_
CFG
echo "V201 $(cd "$V201" && git describe --tags) on $(hostname), started $(date) = $(date +%s.%3N)"
# THE CLOCK TIME OF EVERY STEP, from outside the program (v2.0.1 is the fixed reference and is not touched):
# its log gets one line a step, and results/long_line_times.txt gets the same line with the time it appeared
# (seconds since 1970) in front.
rm -f results/long.txt results/long_line_times.txt
: > results/long.txt
srun --mpi=pmi2 -n 1 "$V201/build/wtm.x" long.cfg -snes_mf -snes_type anderson -snes_stol 1e-6 > long.out 2> long.err &
RUNPID=$!
tail -n +1 -F --pid=$RUNPID results/long.txt 2>/dev/null | while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%3N)" "$line"; done > results/long_line_times.txt || true
wait $RUNPID && rc=0 || rc=$?
echo "V201 ended $(date), exit $rc"

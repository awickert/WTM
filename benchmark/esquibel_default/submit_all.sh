#!/usr/bin/env bash
# submit_all.sh: THE WHOLE ESQUIBEL CHECK AGAIN, IN ONE COMMAND (on Agate, from a worktree of the fork):
#     WTM_BIN=<a wtm.x> benchmark/esquibel_default/submit_all.sh
# Four jobs of runs (agate_basin.sbatch), then one job of checks once they have all ended (whatever their exit):
# its output, esq-<id>.out, holds every BASINCHECK esquibel and TIMING esquibel line. RUNS is cleared arm by arm,
# so a run of this replaces the last one's arms. Shared nodes, no --exclusive (the walls are the node's).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S="$ROOT/benchmark/esquibel_default/agate_basin.sbatch"
E="ALL,ROOT=$ROOT,WTM_BIN=${WTM_BIN:-$HOME/models/WTM-final/build/wtm.x},RUNS=${RUNS:-$HOME/models/WTM-data/esquibel_default/runs}"
mkdir -p "$HOME/models/WTM-data/esquibel_default/jobs"
cd "$HOME/models/WTM-data/esquibel_default/jobs"
j1=$(sbatch --parsable --ntasks=16 --mem=40gb  --export="$E,CHECK=0,ARMS=eq_n16 eq_n16_equal eq_n16_land eq_n16_catchment" "$S")
j2=$(sbatch --parsable --ntasks=16 --mem=40gb  --export="$E,CHECK=0,ARMS=tr_n16 trA_n16 trB_n16 eq_n16_tight" "$S")
j3=$(sbatch --parsable --ntasks=4  --mem=16gb  --export="$E,CHECK=0,ARMS=eq_n4 eq_n1" "$S")
j4=$(sbatch --parsable --ntasks=64 --mem=120gb --export="$E,CHECK=0,ARMS=eq_n64" "$S")
jc=$(sbatch --parsable --ntasks=1  --mem=8gb --time=1:00:00 --dependency=afterany:$j1:$j2:$j3:$j4 --export="$E,CHECK=1,ARMS=none" "$S")
echo "submit_all.sh: runs $j1 $j2 $j3 $j4; checks $jc (output $PWD/esq-$jc.out)"

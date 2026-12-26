#!/bin/bash
#SBATCH --job-name=fdepth-held
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# minneopa_water_held.py over every arm of the Minneopa runs already made: jobs 11228200 (93 m, M0-M4), 11230072
# (185, 370, 741 m, 1.1 km), 11231084 (the a sweep), 11231947 (Callaghan's constants, 30" against 31 m). Each coarse run
# against the K x K means of the fine run it should reproduce. Full output (with the bands) in this job's .out.
#     sbatch --output=$G/fdepth_scale/held-%j.out benchmark/fdepth_scale/agate_water_held.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm; O=$G/fdepth_scale; M=$G/WTM-fdepth/benchmark/minneopa
P=${P:-$O/tools/minneopa_water_held.py}
source $G/WTM-fdepth/scripts/msi_env.sh test >/dev/null
snap() { ls "$1"/"$2"_[0-9]*yr.tif | sort | tail -1; }
pair() {   # pair <coarse runs> <coarse stem> <coarse inputs> <fine runs> <fine stem> <fine inputs> <K> <label>
    python3 "$P" "$(snap "$1" "$2")" "$3" "$1/$2.txt" "$(snap "$4" "$5")" "$6" "$4/$5.txt" "$7" 0.01 "$8"
}
F=$O/runs/11228200; I36=$M/inputs_3600_basin_outlet_1m
for m in M0 M2a M2b M3 M4; do pair $F c_$m $M/inputs_1200_basin_outlet_1m $F f_M0 $I36 3 "1200 $m vs f_M0"; done
pair $F c_M1 $M/inputs_1200_basin_outlet_1m $F f_M1 $I36 3 "1200 M1 vs f_M1"
R=$O/runs/11230072
for C in 600 300 150 100; do K=$((3600 / C))
    for m in M0 M2a M2b M3 M4; do pair $R c${C}_$m $M/inputs_${C}_basin_outlet_1m $F f_M0 $I36 $K "$C $m vs f_M0"; done
    pair $R c${C}_M1 $M/inputs_${C}_basin_outlet_1m $F f_M1 $I36 $K "$C M1 vs f_M1"
done
R=$O/runs/11231084
for C in 1200 600 300 150 100; do K=$((3600 / C))
    for A in 150 200 250 300 400 600 800 1200; do pair $R c${C}_a$A $M/inputs_${C}_basin_outlet_1m $F f_M0 $I36 $K "$C a$A vs f_M0"; done
done
R=$O/runs/11231947
for s in f_dir f_uni f_dist; do pair $R c30s $O/variants30s/inputs_120 $R $s $I36 30 "30s (a100) vs $s"; done

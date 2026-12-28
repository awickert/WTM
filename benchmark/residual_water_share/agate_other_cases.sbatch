#!/bin/bash -l
#SBATCH --job-name=wtm-share-cases
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=32gb
#SBATCH --time=1:00:00
#SBATCH --output=share-cases-%j.out
#
# solver.convergence.residual_water_share on what it was not measured on when it became the default: steep
# terrain (Corsica) and a small island, each under the sequentially coupled model with its coupling passes
# (ROUTING=continuous) and under the fully coupled model (ROUTING=in_solve, the name the recorded runs carry).
#   corsica  benchmark/corsica_transient/run.sh whole: 100 yr to settle, then two 300-yr legs of changing
#            precipitation in three arms (fixed 1-yr steps, fixed 5-yr steps, adaptive), 4 ranks each
#   island   benchmark/island/v201_vs_in_solve/current_default.yaml: 100 yr from saturated, adaptive, 4 ranks
#     sbatch --export=ALL,ROUTING=continuous,SHARE=0.001 benchmark/residual_water_share/agate_other_cases.sbatch
# SHARE=0 is the reference (the test off). WTM_ROOT: a checkout whose build/wtm.x is the model under test; it is
# read, not written. Everything is written under <OUT>/<ROUTING>_<SHARE>/ ; summary lines begin with SHARECASE.
set -uo pipefail
WTM_ROOT="${WTM_ROOT:?the checkout with build/wtm.x}"
OUT="${OUT:-$HOME/models/WTM-data/share_cases}"
ROUTING="${ROUTING:?continuous or in_solve}"; SHARE="${SHARE:?a share, or 0 for off}"
source "$WTM_ROOT/scripts/msi_env.sh"
export OMP_NUM_THREADS=1
W="$OUT/${ROUTING}_$SHARE"; rm -rf "$W"; mkdir -p "$W"
WTM="$WTM_ROOT/build/wtm.x"
echo "SHARECASE node $(hostname), commit $(git -C "$WTM_ROOT" rev-parse --short HEAD), ROUTING=$ROUTING SHARE=$SHARE"
set_keys() { # $1 config, $2 evaporation.method under the sequentially coupled model: the share and the model, each checked to have arrived
  local model want
  if [ "$ROUTING" = in_solve ]; then
    model=(fully_coupled surface_water.coupling.tolerance_share=1)   # x error_tol (0.01 m) = 0.01 m, as below
    want="^model: fully_coupled"
  else
    model=(sequentially_coupled "surface_water.routing=$ROUTING" surface_water.remove_after_step=false surface_water.infiltration_during_flow=false
           surface_water.collection.method=active_set surface_water.coupling.tolerance=0.01 "evaporation.method=$2"
           solver.method=anderson solver.time_integration=tr-bdf2)
    want="^  routing: $ROUTING"
  fi
  python3 "$WTM_ROOT/tests/to_model.py" "${model[@]}" "solver.convergence.residual_water_share=$SHARE" < "$1" > "$1.new" && mv "$1.new" "$1"
  grep -q "^    residual_water_share: $SHARE\$" "$1" && grep -q "$want" "$1" || { echo "SHARECASE keys did not arrive in $1"; exit 2; }
}
summary() { # $1 label, $2 stdout
  echo "SHARECASE $ROUTING $SHARE $1: $(grep -a '^residual evaluations' "$2" | cut -c1-34); $(grep -a '^solver.convergence.residual_water_share' "$2" | sed 's/.*= //'); $(grep -a -c 'ERROR' "$2") error line(s)"
}
# Corsica
cp -r "$WTM_ROOT/benchmark/corsica_transient" "$W/corsica_bench"
set_keys "$W/corsica_bench/config.yaml" iterated
( cd "$W/corsica_bench" && ./run.sh "$W/corsica" "$WTM" ) > "$W/corsica_run.out" 2>&1; echo "SHARECASE $ROUTING $SHARE corsica run.sh exit $?"
for s in settle fix1_leg1 fix1_leg2 fix5_leg1 fix5_leg2 adapt_leg1 adapt_leg2; do [ -f "$W/corsica/$s.stdout" ] && summary "corsica $s" "$W/corsica/$s.stdout"; done
# island
mkdir -p "$W/island"; cp -r "$WTM_ROOT/benchmark/island/domain" "$W/island/domain"
sed "s|@WORK@|$W/island|g" "$WTM_ROOT/benchmark/island/v201_vs_in_solve/current_default.yaml" > "$W/island/n_ad.yaml"
set_keys "$W/island/n_ad.yaml" netted
( cd "$W/island" && mpirun -n 4 "$WTM" n_ad.yaml > n_ad.stdout 2> n_ad.stderr ); echo "SHARECASE $ROUTING $SHARE island exit $?"
summary "island" "$W/island/n_ad.stdout"

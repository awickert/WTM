#!/bin/bash -l
#SBATCH --job-name=bvplim-bvp
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32gb
#SBATCH --time=1:00:00
# THE BVP GIVEN A SETTLED TIME RUN'S LAKES, ON MINNEOPA, AND WHERE THE TWO DIFFER (benchmark/BVP_DESIGN.md, 2026-12-29).
# After time_run.sbatch of the same CASE and OUT (its <OUT>/<CASE>/eq.yaml, settled table and eq.give.<rank>). The
# BVP's config is that run's, made a BVP config as $G/steady_consistency.sbatch made it on 2026-12-26 (Newton,
# tolerance_share 1e-6, from saturation; the keys of the time run that the BVP does not read taken out). 8 pinned ranks.
# The jobs this directory's README names ran it as run.type: bvp under model: fully_coupled; since 2026-12-29 the BVP
# is model: bvp, and config() below writes that form (the same answers: benchmark/BVP_DESIGN.md, section 7).
#   (1) the lake rasters from the settled table (lakeshore.py levels): wet, at1e-6 (the arm A3 of 2026-12-26), at1e-9
#       (raster:atground of tests/bvp_equals_equilibrium); a BVP run for each; its answer against the settled table
#       at the cells not held (lakeshore.py stats)
#   (2) ceqself: the BVP's cell equation (WTM_BVP_CELL_EQUATION) AT THE BVP's OWN ANSWER of the at1e-9 arm, which checks
#       the instrument: there F must be within the solve's tolerance at every cell not pinned. Then, for each of the two
#       widths of "at its ground" (hold = at1e-9, at1e-6):
#       ceq_<hold>: the cell equation evaluated AT THE SETTLED TABLE, the cells of <hold> held
#   (3) F against the extended FSM's give, cell by cell, and the lakes counted (lakeshore.py residual -> res_<hold>/)
#   (4) sheet_<hold>: the BVP of the <hold> arm with the give of the cells below their surface added to their
#       precipitation (the switch test; tests/bvp_equals_equilibrium's bowl_spilling_flat_sill_atground_sheet does this
#       on its fixture)
#     sbatch --output=<OUT>/bvp-%j.out --export=ALL,TREE=<built tree>,OUT=<dir>,CASE=landmark bvp_arms.sbatch
set -uo pipefail
TREE=${TREE:?a built tree}; OUT=${OUT:?where the runs are}; CASE=${CASE:-landmark}
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
export OMP_NUM_THREADS=1
RUNS="$OUT/${NAME:-$CASE}"; S=$TREE/benchmark/bvp_lakeshore_limit
[ -f "$RUNS/eq.yaml" ] || { echo "no $RUNS/eq.yaml: run time_run.sbatch first"; exit 1; }
IN=$(sed -n "s|^  source: '\(.*\)'|\1|p" "$RUNS/eq.yaml")
SAT=$(ls "$RUNS"/eq_0*.tif | tail -1); PREV=$(ls "$RUNS"/eq_0*.tif | tail -2 | head -1)
echo "BVP job $SLURM_JOB_ID $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) case $CASE tree $TREE $(git rev-parse HEAD) src diff '$(git diff --stat -- src | tail -1)' wtm.x built $(stat -c %y build/wtm.x | cut -c1-19)"
echo "BVP inputs $IN; settled table $SAT"
python3 "$S/lakeshore.py" settled "$SAT" "$PREV" "$IN"
python3 "$S/lakeshore.py" levels "$SAT" "$IN" "$RUNS" || exit 1

config() {   # config <stem> <levels .tif> <start: saturated or a table> [<inputs dir>]
  sed -e "s|$RUNS/eq|$RUNS/$1|g" "$RUNS/eq.yaml" > "$RUNS/$1.yaml"
  python3 - "$RUNS/$1.yaml" "$2" "$3" "${4:-}" <<'PY'
import sys, yaml
p, lv, start, inp = sys.argv[1:5]
c = yaml.safe_load(open(p))
c["model"] = "bvp"
c["run"] = {"initial_water_table": start}             # no run.type, no equilibrium_stop: the BVP has neither
for k in ("time", "dev"): c.pop(k, None)
c["surface_water"].pop("coupling", None)
c["solver"] = {"smoothing": c["solver"]["smoothing"]}
for k in ("trace", "extra_rasters"): c["output"].pop(k, None)   # written per step; the BVP takes none
c["bvp"] = {"lakes": "raster:" + lv, "solver": "newton", "tolerance_share": 1e-6, "max_iterations": 10000}
if inp: c["io"]["source"] = inp
yaml.safe_dump(c, open(p, "w"), default_flow_style=False, sort_keys=False)
PY
}
run() {   # run <stem>   (the environment as it stands: WTM_BVP_CELL_EQUATION for the instrument's runs)
  local t0=$SECONDS code
  ( cd "$RUNS" && srun --mpi=pmi2 --cpu-bind=cores -n 8 "$TREE/build/wtm.x" "$1.yaml" > "$1.out" 2> "$1.err" < /dev/null ); code=$?
  echo "BVP run $1 exit $code wall $((SECONDS - t0)) s"
  grep -a "^bvp: [A-Z0-9]\|^bvp: WTM_BVP\|^bvp: .* cells held\|^bvp budget\|^bvp: cells with no conducting" "$RUNS/$1.out" | sed "s/^/    /"
  [ "$code" = 0 ] || tail -3 "$RUNS/$1.err" | sed "s/^/    ERR /"
  return $code
}

for arm in wet at1e-6 at1e-9; do
  config "$arm" "$RUNS/$arm.tif" saturated
  run "$arm" && python3 "$S/lakeshore.py" stats "$RUNS/${arm}_000000000_0yr.tif" "$SAT" "$RUNS/$arm.tif" "$IN" "$arm" "$PREV"
done

config ceqself "$RUNS/at1e-9.tif" "$RUNS/at1e-9_000000000_0yr.tif"
WTM_BVP_CELL_EQUATION=1 run ceqself
python3 - "$RUNS" "$IN" <<'PY'
import sys
import numpy as np, rasterio
runs, inp = sys.argv[1:3]
rd = lambda p: rasterio.open(p).read(1).astype(float)
land = rasterio.open(f"{inp}/minneopa_t0_mask.tif").read(1) == 1
F, seep, w = rd(f"{runs}/ceqself_bvp_cell_equation.tif"), rd(f"{runs}/at1e-9_bvp_seepage.tif"), rd(f"{runs}/at1e-9_000000000_0yr.tif")
free = land & ~(rd(f"{runs}/at1e-9.tif") > -9000)
pinned = free & (seep > 0)
below = free & ~pinned
print(f"CEQSELF the instrument at the BVP's own answer (arm at1e-9; its tolerance: no cell over 1e-6 of the mean recharge): cells not held {int(free.sum())}; "
      f"of them shedding seepage in that answer {int(pinned.sum())}: max |F + seepage| {np.abs(F + seep)[pinned].max() if pinned.any() else 0.0:.3e} m/yr; "
      f"the others {int(below.sum())}: max |F| {np.abs(F[below]).max():.3e} m/yr, median |F| {np.median(np.abs(F[below])):.3e}, cells with |F| over 1e-4 m/yr {int((np.abs(F[below]) > 1e-4).sum())}")
PY


# (2) to (4) at both widths of "at its ground": the cells a width does not hold have an equation, and are in F
for hold in at1e-9 at1e-6; do
  echo; echo "BVP ===== the cell equation at the settled table, the give, and the switch test, with the hold $hold ====="
  config "ceq_$hold" "$RUNS/$hold.tif" "$SAT"
  WTM_BVP_CELL_EQUATION=1 run "ceq_$hold"
  python3 "$S/lakeshore.py" same "$RUNS/ceq_${hold}_000000000_0yr.tif" "$SAT" "$IN"
  python3 "$S/lakeshore.py" residual "$RUNS/ceq_${hold}_bvp_cell_equation.tif" "$RUNS/$hold.tif" "$SAT" "$IN" "$RUNS/res_$hold" "$RUNS"/eq.give.[0-9]* || exit 1
  config "sheet_$hold" "$RUNS/$hold.tif" saturated "$RUNS/res_$hold/sheet_inputs"
  run "sheet_$hold" && python3 "$S/lakeshore.py" stats "$RUNS/sheet_${hold}_000000000_0yr.tif" "$SAT" "$RUNS/$hold.tif" "$IN" "sheet_$hold" "$PREV"
done
echo "BVP done"

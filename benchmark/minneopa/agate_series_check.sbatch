#!/bin/bash -l
#SBATCH --job-name=wtm-series-check
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=24gb
#SBATCH --time=4:00:00
#SBATCH --output=series-check-%j.out
# The checks of the handed-on series that are not timing (results.txt, section 45), in a worktree of their own
# (ROOT, default ~/models/WTM-series-check, so that no other job's build is touched; BUILD_HPC.md): build; the
# lake unit cases; the bites of the two identity cases (bites_series.py; BITES=0 leaves them out); then the
# extended FSM of the build BEFORE (plain moments: the header of ~/models/WTM-chain) run beside the present one on one
# rank (old_walk_beside.py, read by dual_read.py) on the two-step Minneopa run and on Red Lakes, 20 yr. The run
# setups are those of the plain moments' check (section 43c, job 11006487).
#     sbatch --export=ALL,ROOT=$HOME/models/WTM-series-check,OUT=$HOME/models/WTM-data/minneopa/runs_series benchmark/minneopa/agate_series_check.sbatch
# Since 5542e5f4 the dt edit below matches nothing: runs take the new path (60 days, grow 2, error_tol 0.5).
set -uo pipefail
ROOT="${ROOT:-$HOME/models/WTM-series-check}"; OLD="$HOME/models/WTM-chain/src/lake_network.hpp"; TOOLS="$ROOT/benchmark/minneopa"
OUT="${OUT:-$HOME/models/WTM-data/minneopa/runs_series}"
BITES="${BITES:-1}"
source "$ROOT/scripts/msi_env.sh" test > /dev/null
export OMP_NUM_THREADS=1
for lib in fmt richdem yaml-cpp; do
  if [ -d "$ROOT/common/$lib" ] && [ -z "$(ls -A "$ROOT/common/$lib")" ]; then rmdir "$ROOT/common/$lib" && ln -s "$HOME/models/WTM/common/$lib" "$ROOT/common/$lib"; fi
done
echo "CHECK node $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc --all) cores"
if [ -d "$ROOT/build" ]; then make -C "$ROOT/build" -j8 > "$ROOT/build_all.log" 2>&1; else "$ROOT/scripts/build_msi.sh" -j 8 > "$ROOT/build_msi.log" 2>&1; fi
echo "CHECK build exit $? at $(git -C "$ROOT" rev-parse --short HEAD); the old extended FSM is $(git -C "$HOME/models/WTM-chain" rev-parse --short HEAD)'s"
source "$ROOT/scripts/msi_env.sh" test > /dev/null
( cd "$ROOT" && build/test_dmda.x -tc="lake*,storage law*" 2>&1 | grep -a "^LAKE \|^EXTENDED FSM \|test cases\|assertions\|ERROR\|values" | cut -c1-900 ) | sed 's/^/CHECK unit /'
if [ "$BITES" = 1 ]; then
  python3 "${BITES_PY:-$TOOLS/bites_series.py}" "$ROOT" 2>&1 | cut -c1-700 | sed 's/^/CHECK /'
  git -C "$ROOT" status --short --untracked-files=no | grep -v " common/" | sed 's/^/CHECK status after the bites: /'
  git -C "$ROOT" diff --stat -- src | sed 's/^/CHECK diff after the bites: /'
fi
# the older extended FSM beside the new, one rank
cp "$ROOT/src/transient_groundwater.cpp" "$ROOT/transient_groundwater.cpp.keep"
mkdir -p "$ROOT/dual_old"
python3 "$ROOT/benchmark/minneopa/old_walk_beside.py" "$ROOT/src/transient_groundwater.cpp" "$OLD" "$ROOT/dual_old"
make -C "$ROOT/build" -j8 wtm.x 2>&1 | grep -E "error|Built target wtm.x" | sed 's/^/CHECK dual build: /'
cp "$ROOT/build/wtm.x" "$ROOT/wtm_dual.x"
cp "$ROOT/transient_groundwater.cpp.keep" "$ROOT/src/transient_groundwater.cpp" && rm "$ROOT/transient_groundwater.cpp.keep"
git -C "$ROOT" diff --stat -- src | sed 's/^/CHECK diff after the dual build: /'
D="$OUT/dual_mp"; rm -rf "$D"; mkdir -p "$D"
"$ROOT/benchmark/minneopa/make_config.sh" 3600 "$D" mp 3456000s 1
sed -i -e "s|^    dt: 31536000.*|    dt: 1728000   # 20 days|" -e "s|^    mode: adaptive.*|    mode: fixed|" -e "/^    dt_min:/d" -e "/^    grow:/d" -e "/^    shrink:/d" -e "/^    grow_if_niter_leq:/d" -e "/^    max_retries:/d" -e "/^    norm: rms/d" -e "s|^    residual_water_share: .*|    residual_water_share: 0|" "$D/mp.yaml"
( cd "$D" && WTM_DUAL="$D" srun --mpi=pmi2 -n 1 "$ROOT/wtm_dual.x" mp.yaml > mp.out 2> mp.err; echo "CHECK dual minneopa exit $?; $(grep -a '^residual evaluations' mp.out | cut -c1-34)" )
R="$OUT/dual_rl"; rm -rf "$R"; mkdir -p "$R"
( cd "$ROOT/benchmark/red_lakes" && { [ -f inputs/redlakes_t0_topography.tif ] || python3 make_inputs.py > /dev/null; } && sed -e "s|@INPUTS@|$(readlink -f inputs)|g" -e "s|@WORK@|$R|g" -e "s|@STEM@|rl|g" -e "s|@DT@|7884000|" -e "s|@REPORT@|8|" -e "s|@RATIO@|0|" -e "s|@START@|saturated|" -e "s|@TOTAL@|20yr|" config.yaml > "$R/rl.yaml" )
( cd "$R" && WTM_DUAL="$R" srun --mpi=pmi2 -n 1 "$ROOT/wtm_dual.x" rl.yaml > rl.out 2> rl.err; echo "CHECK dual red lakes exit $?; $(grep -a '^residual evaluations' rl.out | cut -c1-34)" )
python3 "$TOOLS/dual_read.py" "$D/dual.txt" "$R/dual.txt" 2>&1 | cut -c1-400 | sed 's/^/CHECK /'
for f in "$D/mp.out" "$R/rl.out"; do grep -aE "^(EFSMTIME|WALKTIME)" "$f" | grep -o "quiet_[a-z]*=[0-9]*" | tr '\n' ' ' | sed "s|^|CHECK counts $(basename $f): |"; echo; done

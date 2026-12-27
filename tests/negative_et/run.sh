#!/usr/bin/env bash
# NEGATIVE LAND EVAPOTRANSPIRATION IS REFUSED AT THE INPUT (2026-12-27).
#
# WHY THIS EXISTS. Andy, 2026-12-27, on what a negative land ET could mean: "This would be an error in the input, I
# think, unless it somehow represents condensation." The likeliest source is a sign convention: a product that stores
# evaporation as a negative (upward) flux, read as it is. Until now such a raster ran without a word, and the model's
# two land rates disagreed about it (wtm::land_rate and the BVP took L A on the ramp; the line ramp took 0). The model
# now refuses it where the raster is read (src/irf.cpp, require_nonnegative_land_et), naming the file, the count and
# the first cell. No input in use has one: Minneopa 0.6407 m/yr everywhere, Australia 0.1277 to 1.5291 m/yr, and no
# fixture.
#
# The fixture is tests/ghost_cell's (one row of 10 land cells in an ocean ring; make_inputs.py there), written here into
# the work directory for t0 and t1 alike, with one evaporation value made negative.
# Each assertion with (1) the quantity the code touches, (2) the quantity the test reads, (3) whether they are one
# object:
#   REFUSE_EQ   an equilibrium run whose land ET is -0.1 m/yr at row 1, column 5 aborts, and its message names the
#               file, "1 land cell(s)" and that row and column. (1) the evaporation raster as read; (2) the refusal's
#               message, which prints the cell the check found; (3) yes. It is also the positive control: with the
#               check compiled out the run goes on, and this arm fails.
#   REFUSE_TR   a transient run whose START raster (t0) is clean and whose END raster (t1) has the same negative cell
#               aborts, naming the t1 file: both of a transient run's rasters are checked. (1)-(3) as REFUSE_EQ.
#   OCEAN       the same negative value on an ocean cell (row 0, column 5) does not refuse the run, and the run
#               finishes: only the land is checked, so a raster may hold anything off the land. (1) the mask's 0
#               cells; (2) the run's exit and the absence of the refusal; (3) yes.
#
# Usage:  tests/negative_et/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
make_work negative_et
export OMP_NUM_THREADS=1

echo "=== negative land evapotranspiration is refused at the input ==="
echo "WTM binary: $WTM"
fail=0

# inputs_<arm>: the ghost_cell fixture at t0 and t1 alike, with evaporation -0.1 m/yr at one cell of one time.
# $2 that time, $3 row, $4 column.
make_inputs() {
    local d="$WORK/inputs_$1"
    mkdir -p "$d"
    PYTHONPATH="$(readlink -f ..)" python3 -W ignore - "$d" "$2" "$3" "$4" <<'EOF'
import sys
import numpy as np
from wtm_testgrid import write_tif
d, when, row, col = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
NX, NY, REGION = 12, 3, "ghost_cell_test"
def grid(value): return np.full((NY, NX), value, dtype=np.float32)
mask = grid(1.0); mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 0
ksat = grid(1e-4); ksat[:, NX // 2:] = 1e-3
for t in ("t0", "t1"):
    evap = grid(0.0)
    if t == when: evap[row, col] = -0.1
    for name, a in (("topography", grid(100.0)), ("slope", grid(0.0)), ("mask", mask), ("precipitation", grid(0.3)),
                    ("evaporation", evap), ("open_water_evaporation", grid(0.4)), ("winter_temperature", grid(0.0))):
        write_tif(f"{d}/{REGION}_{t}_{name}.tif", a, 10.0, -45.0)
write_tif(f"{d}/{REGION}_horizontal_ksat.tif", ksat, 10.0, -45.0)
write_tif(f"{d}/{REGION}_porosity.tif", grid(0.25), 10.0, -45.0)
EOF
}

# The suite's config: ghost_cell's, on the arm's inputs, 1 yr. $1 arm, $2 run type, $3 time_end.
make_cfg() {
    sed -e "s|^  source: inputs|  source: $WORK/inputs_$1|" \
        -e "s|^  type: equilibrium|  type: $2|" \
        -e "s|^  time_end: t0|  time_end: $3|" \
        -e "s|^  total: 5yr|  total: 1yr|" \
        -e "s|^  outfile_prefix: out_|  outfile_prefix: $WORK/out_$1_|" \
        -e "s|^  run_log: run.txt|  run_log: $WORK/run_$1.txt|" \
        ../ghost_cell/ghost_cell.yaml > "$WORK/$1.yaml"
}

# The run's stdout and stderr, through an inner shell so an abort's job-control notice stays out of this output.
run() { sh -c '"$0" "$1" 2>&1; echo "EXIT $?"' "$WTM" "$WORK/$1.yaml" 2>/dev/null > "$WORK/$1.out"; }

check_refused() {   # $1 arm, $2 the file the message must name
    local want="is negative at 1 land cell(s), the first at row 1, column 5"
    if grep -q "the land evapotranspiration .*$2 $want" "$WORK/$1.out" && ! grep -q '^EXIT 0$' "$WORK/$1.out"; then
        echo "PASS $1: refused, naming $2 and row 1, column 5"
    else
        echo "FAIL $1: expected a refusal naming $2 and row 1, column 5; the run said:"; tail -5 "$WORK/$1.out"; fail=1
    fi
}

make_inputs eq t0 1 5;    make_cfg eq equilibrium t0;  run eq
check_refused eq ghost_cell_test_t0_evaporation.tif

make_inputs tr t1 1 5;    make_cfg tr transient t1;    run tr
check_refused tr ghost_cell_test_t1_evaporation.tif

make_inputs ocean t0 0 5; make_cfg ocean equilibrium t0; run ocean
if ! grep -q 'the land evapotranspiration' "$WORK/ocean.out" && grep -q '^EXIT 0$' "$WORK/ocean.out"; then
    echo "PASS ocean: a negative value off the land is not refused, and the run finishes"
else
    echo "FAIL ocean: the run was refused or did not finish:"; tail -5 "$WORK/ocean.out"; fail=1
fi

[ $fail -eq 0 ] && echo "NEGATIVE ET PASSED" || echo "NEGATIVE ET FAILED (work kept: $WORK)"
exit $fail

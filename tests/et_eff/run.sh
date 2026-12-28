#!/usr/bin/env bash
# ASSUMES: fixed-dt, adaptive-dt, pass-invariance, rank-invariance, conservation, phreatic-et, surface-water-routing, distributed-recharge-path, serial-recharge-path   (tests/ASSUMES_VOCABULARY.md -- what a change must re-check)
# ET_eff (#137): is phreatic ET, taken as ET_eff = ET_input * A(wtd) BEFORE the runoff split, booked
# as it is applied, conserved, bounded by its ramp, and split in the right order?
#
# WHY THIS SUITE EXISTS. evaporation.method: iterated nets ET_eff out of the recharge grid in the build
# (src/WTM.cpp, distributed_recharge), before the infiltration-excess split, and books it in column
# 18. Until 2026-12-10 no fixture had land evaporation above precipitation anywhere, so on every
# fixture ET_eff never entered the ramp and NOTHING exercised it. The first measurement on an arid
# fixture found the exact budget open by exactly the ET booked (-2.616717e+09 against 2.616717e+09,
# fixed in e87c951). make_inputs.py builds that fixture: a humid half with a pit lake (A = 1), an arid
# half where ET = 4 P (0 < A < 1), and a hill drained below the extinction depth (A = 0).
#
# ARMS, all but `ad` at FIXED dt (0.25 yr, 160 steps), so every arm takes the same steps, and all but
# `sr` and `di` under `continuous` routing:
#   e1    method: iterated, ONE coupling pass. ET_eff is evaluated once per step, at the table the step
#         starts from, which at one pass is the same thing as per pass.
#   cmp   the COMPARATOR: method: implicit_sink (taper 2) with extinction.acts_on: none (taper 3 OFF) -- ET with no extinction ramp at
#         all. The arm that should run away. It is what BOUNDED separates from.
#   k2 k4 k8  method: iterated at coupling caps 2, 4 and 8. ET_eff is then a FOURTH ITERATED TERM: updated
#         at the end of every pass from the table that pass solved, at the same pace as the skim and
#         FillSpillMerge (ET_EFF_DESIGN.md sec 5), and the infiltration-excess split moves with it.
#         e1 is the cap-1 arm of the same series.
#   ad    e1 under ADAPTIVE dt, at an error_tol tight enough that the controller REJECTS steps. The
#         only arm not at fixed dt, and it exists for one bug: a rejected attempt is retried, the retry
#         rebuilds the recharge grid and books again, so whatever the first attempt booked must be
#         rolled back. Until 2026-12-10 only two of the eleven accumulators were.
#   sr    e1 on the SERIAL rank-0 recharge build: infiltration_during_flow: true with routing on, which
#         also forces `impulse` routing (the serial path refuses `continuous`).
#   di    sr's distributed comparator: identical but for infiltration_during_flow: false. The fixture's
#         vertical_ksat is zero, so FillSpillMerge infiltrates nothing in either, and the two are the same
#         model built by two loops.
#   sr4   sr and di at FOUR steps per report. Until 2026-12-24 the serial path handed FillSpillMerge's table
#   di4   to the solve only at the start of a report, which one step per report cannot see: what was placed
#         at every other step was lost, and the two parted by 2.409e+00 m of water.
#   k4n4  k4 on four MPI ranks.
#   df    k4 with evaporation.method, evaporation.extinction.acts_on and surface_water.remove_after_step
#         DELETED, so the model's defaults decide them: the method, the default of acts_on under that
#         method, and the disposal. Until 2026-12-10 the third was refused when omitted with taper 2 off;
#         until 2026-12-27 where the config stated tapers.surface_transition: false, a key now refused by
#         name (tests/taper_off pins that).
#
# FOR EVERY ASSERTION, the three questions (CLAUDE.md, "assert where the mechanism acts"):
#   (1) the quantity the code touches, (2) the quantity the test reads, (3) the same object?
#
# AREA       (1) the cell areas WTM uses (src/grid_geometry.cpp). (2) Python's copy of that formula,
#            checked against a known answer: col 19 + col 27 per step is the gross precipitation over
#            land, which does not depend on the water table. (Until 2026-12-24 it was that plus the
#            infiltration excess over the ocean ring, because the split was taken on ocean cells too; the
#            split is now taken on land only, build_cell, src/WTM.cpp.) (3) No -- it is a CONTROL on the
#            instrument the next two checks use. It is
#            row-ORIENTATION-sensitive because the humid precipitation varies by row: the true
#            orientation matches to 1.313e-12, the mirrored one misses by 2.733e-04 (2026-12-10, after the
#            geometry fix; before it the model matched the mirrored copy, benchmark/GRID_ROW_ORIENTATION.md).
# CLASSES    non-vacuity. The table ET_eff reads must hold cells at A = 1 (including standing water,
#            which takes the open-water rate), inside the ramp, and below the extinction depth, or the
#            checks below assert nothing about the ramp or the switch.
# BOOKED     (1) the build's ET booking, sum over land cells of the ET_eff level times area, added to
#            total_evap_removed. The level is open_water_evaporation * dt where the table the build
#            reads is above the surface (wtd > 0), else ET_input * A(starting_wtd) * dt (Andy,
#            2026-12-10: standing water evaporates at the open-water rate). (2) column 18, cumulative,
#            against the same sum recomputed in Python from the post-groundwater raster -- under
#            `continuous` with remove_after_step off, that raster IS the starting_wtd the next build
#            reads (measured: the step-0 raster equals the supplied initial table exactly). (3) The same
#            table and the same booking; A is recomputed independently from src/et_access_ramp.hpp's
#            formula, and the wtd > 0 test is the build's own.
# OPEN_WATER (1) the ET_eff level on PONDED land cells, et_eff_depth's wtd > 0 branch. (2) step by step,
#            column 18's increment minus the land-ramp ET recomputed over every land cell whose read
#            table is at or below the surface, against sum open_water_evaporation * dt * area over the
#            ponded cells. (3) The same booking, restricted to the ponded cells by subtracting the rest:
#            the per-cell level itself is not written out, so this is the nearest the log can get, and it
#            reads only the cells the switch acts on. BOOKED alone could pass with the two rates swapped
#            on a fixture where they happened to balance; this cannot.
# CONSERVES  (1) the exact budget: solver source (gross of ET_eff) - storage - ocean - surface -
#            evaporation. (2) column 17 over column 9, at every report. (3) The same object; this is
#            the identity the model computes, and the one e87c951 repaired.
# ORDER      (1) the infiltration-excess debit: r * max(0, P*dt - ET_eff) per cell, land cells (all cells
#            until 2026-12-24, when the split on the ocean ring was the books' fault; see AREA).
#            (2) column 27, cumulative, against that sum recomputed from the same raster -- and,
#            printed beside it, the same sum with r acting on P alone, which is what a split taken
#            BEFORE ET would book. (3) The same object.
# ONE_DEBIT  (1) the debit at the build and the deposit at the handoff. (2) columns 27 and 20.
#            (3) The same objects; an identity, as in tests/runoff_split.
# BOUNDED    (1) the drawdown the ramp exists to stop. (2) the mean water lost per arid land cell over
#            the LAST year of the run, from the water-table rasters converted to stored water
#            (wtm_volume), e1 against cmp. (3) Yes: the table is the object the ramp acts on, read
#            directly from the rasters. A hand-derived balance depth is NOT
#            asserted -- with lateral flow there is none to derive exactly (an isolated cell would sit
#            at A(w*) = P/ET; these cells are not isolated).
#
# THE PER-PASS CHECKS, on k2, k4 and k8. The per-pass update books nothing itself: the scalar
# accumulators are rolled back to their post-build values at the top of every later pass, and take_step
# re-books them with the CUMULATIVE change since the build. Confusing that with the per-pass increment is
# the likeliest bug, so most of what follows is aimed at it.
# CHANGES    THE DESIGN'S REQUIRED CHECK (ET_EFF_DESIGN.md sec 5). (1) the per-pass change in the ET_eff
#            level, per cell. (2) ETTRACE's d_et_max, the largest |L_new - L_old| of any cell on any pass,
#            printed by the update itself. (3) The same object. If it were identically zero the fourth
#            term would be iterated for nothing.
# RAN        the passes happen: coupling_passes_total / solves_done > 1 at cap 4.
# BOOKED_LEVEL  (1) the ET level the LAST solve of each step integrated -- et_eff_dist summed at the end
#            of the pass, before it is updated (ETTRACE `level`). (2) that against the step's booked
#            ET, BUDGETTRACE d_evap. (3) Two DIFFERENT computations of the same quantity: one sums the
#            array, the other is the build's booking plus the cumulative re-booking. They part the moment
#            the re-booking books an increment instead of a cumulative change, or books a change that no
#            solve integrated.
# IE_GAP     (1) the infiltration excess the grid carries after an update. (2) ETTRACE's ie_gap: max over
#            cells of how far IE sits BELOW r * max(0, P*dt - ET_eff), read back from the two arrays.
#            (3) The same objects. ORDER checks the split RULE independently at one pass; this checks
#            that the split RISES with a falling ET_eff on every later pass. Exactly 0 when it does.
#            ONE-SIDED since the routed share became once-per-step: where ET_eff rises after the share
#            was handed to FillSpillMerge the level is held, because routed water cannot be recalled.
#            ETTRACE's ie_held is how far above the rule that leaves it; it is printed, not bounded.
# CONSERVES and ONE_DEBIT, as above, on every multi-pass arm.
# ET_RATIO   ET booked over the run, k4 against e1: the table moves a little between them, so the two
#            differ slightly; booking the level once per pass would make it ~4.
# CAP CONVERGENCE  the answer stops moving as the cap rises: max |V(k8) - V(k4)| is small, and smaller
#            than max |V(k4) - V(k2)|. Read from the final water tables in stored water, per land cell.
#
# THE REJECT CHECKS, on ad. The build books the infiltration-excess debit (col 27) and ET_eff (col 18)
# before the solve runs, so a solve that then rejects has already booked both.
# REJECTED   non-vacuity: rejects_done > 0, or the two checks below never meet a reject.
# ONE_DEBIT (ad)  (1) the debit booked by every build, accepted or rejected. (2) col 27 against col 20,
#            the deposit, which is made only at the handoff after an ACCEPTED step. (3) The same objects,
#            as in e1: an identity. A rejected attempt's debit left booked shows up as col 27 > col 20.
# CONSERVES (ad)  (1) ET_eff booked by every build. (2) |col 17| / col 9. (3) The same object: ET booked
#            on an attempt whose solve was thrown away never left storage, so the exact budget opens by it.
#
# THE SERIAL CHECKS, on sr. Both builds now call one per-cell function (build_cell, src/WTM.cpp), so the
# serial path applies ET_eff, books it and publishes its level to the exact budget as the distributed one
# does. Each check below is the same check as on e1, on the serial arm:
# PATH       non-vacuity: the model's own serial-path notice is in sr's log and not in di's.
# CONSERVES, ONE_DEBIT   as on e1. ONE_DEBIT here also pins that the serial build books its debit at all
#            (it booked none until 2026-12-10).
# BOOKED, ORDER  as on e1, recomputed from the table the SERIAL build reads: arp.wtd on rank 0, the
#            post-FillSpillMerge table, which is what each cycle's snapshot raster holds.
# CHANGES    does not apply: the serial path runs only under `impulse`, which refuses more than one pass.
# SAME BOOKINGS, SAME TABLE  (1) the recharge each loop builds. (2) cols 18, 19, 27 and the water table
#            in stored water, sr against di. (3) The same objects, produced by two loops: an identity on
#            this fixture, because the two arms are one model (see di above).
#
# DEFAULT RESOLVES  (1) the defaults in src/parameters.hpp, and the refusal in parameters.cpp that an
#            omitted remove_after_step used to meet. (2) full_config.yaml of the arm that omits all three
#            keys -- the record the model writes of what it resolved; a refused config writes none and
#            the arm stops at RUN FAILED. (3) The same object.
# DEFAULT IS k4  every raster and run-log row of df against k4, which states method: iterated,
#            extinction.acts_on: all and remove_after_step: false: an identity. Before the default
#            moved (2026-12-10) this arm ran taper 2.
#
# RANK INVARIANCE, k4 against k4n4: col 18 and the water table, one rank against four, at cap 4 -- where
# ET_eff is updated per pass, the path most exposed to an owned-range fault.
#
# Usage:  tests/et_eff/run.sh [path/to/wtm.x]
set -uo pipefail
cd "$(dirname "$0")"
. ../lib.sh                            # make_work: keeps the work dir when a test FAILS
WTM="${1:-$(readlink -f ../../build/wtm.x)}"
[ -x "$WTM" ] || { echo "ERROR: WTM binary not found at $WTM"; exit 1; }
# vertical_ksat joined the fixture with the serial-path arm; an older inputs/ lacks it.
[[ -f inputs/et_eff_t0_topography.tif && -f inputs/et_eff_vertical_ksat.tif ]] || python3 make_inputs.py >/dev/null
INP=$(readlink -f inputs)
make_work eteff
export OMP_NUM_THREADS=1

# SPREAD: 0   fixed dt, serial, OMP_NUM_THREADS=1. Exactly reproducible.
# DERIVED 2026-12-10, from the RUN LOG'S PRINT PRECISION: the model's cumulative columns carry 12
#   significant digits, so a recomputation that is arithmetically the same sum can only differ from
#   them by ~5e-12 relative. Measured: AREA 1.313e-12 at step 0 (9.5e-13 before the row-geometry fix) and BOOKED 4.269e-12 / ORDER 4.584e-12
#   at worst over 160 cumulative reports -- at the print floor. Broken values, each MEASURED on this
#   fixture: the mirrored area orientation 2.733e-04; ET booked on ocean cells too (the pre-e87c951
#   build) BOOKED 2.269e-01 and AREA 1.979e-02; the split taken BEFORE ET_eff, ORDER 3.083e-01; the
#   ramp replaced by 1, BOOKED 5.231e-01. The bound sits 4x above the print floor and >= 7 orders
#   below the nearest broken value.
#   ALSO ONE_DEBIT on the adaptive arm `ad`: measured 0.000e+00 with every accumulator rolled back on a
#   reject; 7.062e-02 with only recharge_direct and loss_to_ocean_gw rolled back (the binary of 62088d3,
#   8 rejects), the rejected attempts' debits left booked.
PRINT_TOL="${PRINT_TOL:-2e-11}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: |col 17| / col 9, worst over every report of the e1 arm. Measured
#   2.687e-09; the solve is converged to water_volume_tol = 1e-08 per step, which is the scale of what
#   a step can leave unexplained. Broken, measured: 6.075e-01 with the ET_eff add-back removed from
#   accumulate_budget_terms (the pre-e87c951 identity, which subtracts the booked ET twice), and
#   1.178e-01 with ET booked on the ocean ring. The bound sits 37x above the healthy value and six
#   orders below the nearest broken one. The SAME BOUND on k2 / k4 / k8, measured 3.276e-09 / 3.409e-09 /
#   4.006e-09; broken on k4, measured: 8.901e-03 when the re-booking holds the last pass's increment
#   instead of the cumulative change, 1.397e+00 when it re-books the whole level every pass. Not a
#   check on the GRID's ET leg: with the grid taking the level each pass the budget still closes,
#   because the solve conserves whatever source it is given. CAP CONVERGENCE catches that one.
#   ALSO on the adaptive arm `ad`: measured 2.355e-09 with every accumulator rolled back on a reject;
#   5.051e-02 with the rejected attempts' ET_eff left booked (the binary of 62088d3, 8 rejects).
CONS_TOL="${CONS_TOL:-1e-7}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: the mean water lost per arid land cell over the final year, in
#   metres of water (wtm_volume). Measured 2.7269e-03 m under ET_eff (e1) against 1.1460e-01 m with no
#   ramp (cmp), and 1.0101e-01 m with ET_eff built with the ramp replaced by 1. The bound sits between
#   the MEASURED values, 7x above the healthy one and 5x below the nearest broken one. cmp must ALSO
#   exceed it, asserted below, or the fixture is not arid enough for the ramp to have anything to stop.
#   BLUNT for small changes by design: it asks whether the drawdown stops, not where. (First written in
#   head, 2fb06c3, where the same three read 1.0908e-02 / 4.5841e-01 / 4.0404e-01 m and the bound was
#   0.1; tests/lint_norms.sh refuses a head norm, and in water 0.1 left the ramp-less build only 1.01x
#   clear, so the bound moved with the units.)
FALL_MAX="${FALL_MAX:-0.02}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: the largest per-pass change in the ET_eff level, any cell, any pass,
#   on k4. Measured 2.1936e-02 m; with the update frozen (L_new = L_old, i.e. ET_eff per STEP), exactly
#   0.000e+00. The floor sits 22x below the healthy value and the broken value is exactly zero.
ETCHANGE_MIN="${ETCHANGE_MIN:-1e-3}"
# IE_GAP has no bound to derive: the update assigns IE = max(r * max(0, P*dt - ET_eff), the level already
#   routed) and the gap re-forms the rule from the arrays, so a healthy run is never below it: exactly
#   0.000e+00 on every update.
#   Broken, measured: 3.355e-03 m with the infiltration excess left at the build's level.
# SPREAD: 0   as above.
# DERIVED 2026-12-10, from BUDGETTRACE's PRINT PRECISION (%.9e, ten significant digits, so 5e-10
#   relative): ETTRACE's level against BUDGETTRACE's d_evap, worst step. Measured 2.222e-10, the worst
#   of k2 / k4 / k8. Broken, measured: 2.235e-02 on k4 with the re-booking holding the last pass's
#   increment instead of the cumulative change. k2 cannot see that bug: with only one update before its
#   last pass, an increment and a cumulative change are the same number. The bound is 4x the print floor.
BT_PRINT_TOL="${BT_PRINT_TOL:-2e-9}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: |ET booked over the run at k4 / at cap 1 - 1|. Measured 4.614e-04 --
#   the table moves between the two, so the ET it supports does too. Broken, measured: 2.944e+00 (a
#   ratio of 3.943843, against 3.96 passes per step) with the whole level re-booked on every pass. The
#   bound sits between the two. Since ponds take the open-water rate (2026-12-10) the healthy value is
#   4.312e-04, and this is also the check that sees the per-pass update keep the switch: with the update
#   alone left at the land rate, measured 5.164e-02.
RATIO_TOL="${RATIO_TOL:-1e-2}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: max over land cells of |V(k8) - V(k4)| on the final tables, metres
#   of water. Measured 2.741e-06 m, with cap 2 -> 4 at 4.444e-04 m: the answer converges geometrically
#   with the cap. Broken, measured: 4.446e-01 m with the grid taking the LEVEL each pass instead of the
#   change. The bound sits 36x above the healthy value. The outer stop itself fires on few steps here
#   (33 of 160 at cap 8), and the same fixture with taper 2 off and no ET_eff fires on 0 of 160, so this
#   is asserted on the cap, not on the stop.
CAP_TOL="${CAP_TOL:-1e-4}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING: max |V(sr) - V(di)| per land cell over all 161 snapshots, meters of
#   water -- the serial rank-0 build against the distributed one, the same model on this fixture.
#   Measured 6.182e-12 m. Broken, measured: 1.389e+00 m with the serial build ignoring et_iterated (method: iterated)
#   (ET_eff off on that path, which is what accepting the flag there without implementing it would do).
#   The bound is the per-solve water tolerance, water_volume_tol = 1e-08: two builds of the same
#   recharge may legitimately differ by what a solve leaves unresolved, and by nothing larger. 1600x
#   above the healthy value, eight orders below the broken one.
SERIAL_TOL="${SERIAL_TOL:-1e-8}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, SEPARATING, after tests/mpi_consistency's convention (a bound well above the
#   decompositions' agreement and orders below a real MPI fault): max |V(k4, n=4) - V(k4, n=1)| per land
#   cell over all 161 snapshots, meters of water. Measured 3.456e-12 m (8.367e-13 m on the final table).
#   Broken, measured: 5.471e-02 m with the per-pass ET_eff update skipped on every rank whose block does
#   not start at column 0 -- an owned-range fault. Same reasoning and value as SERIAL_TOL: 2900x above the
#   healthy value, six orders below the broken one. Column 18 is compared at PRINT_TOL: identical in the
#   healthy run (0.000e+00), 5.000e-04 in the broken one.
RANK_TOL="${RANK_TOL:-1e-8}"
# SPREAD: 0   as above.
# DERIVED 2026-12-10, from the RUN LOG'S PRINT PRECISION: OPEN_WATER differences two cumulative col-18
#   values to get one step's increment, so the print floor (~5e-13 of the cumulative total) is amplified
#   by the ratio of the total to the ponded share of one step. Measured on e1: 2.698e-09, worst of 158
#   steps with standing water (up to 30 cells). Broken, measured: 4.000e-01 with ponded cells at the LAND
#   rate (the binary of 44f9d00, before the open-water switch), which is |0.3 - 0.5| / 0.5 exactly, since
#   this fixture's ponds lie in the humid half. The bound sits 37x above the healthy value and six orders
#   below the broken one, as CONS_TOL does.
#   THE PER-PASS HALF of the switch (update_et_eff_for_next_pass) is not read here: e1 runs one pass. With
#   the update alone left at the land rate, measured, every check above passes and ET_RATIO fails at
#   5.164e-02 (cap 4 / cap 1 = 0.948357): from pass 2 on the ponds lose the land rate.
OW_TOL="${OW_TOL:-1e-7}"

emit() {   # stem method acts_on iter [adaptive|serial|impulse|default]
  # ROUTING and the recharge PATH: `continuous` and the distributed build on every arm except two.
  # `serial` (arm sr) selects the serial rank-0 build, which needs routing on AND
  # infiltration_during_flow: true, and accepts only `impulse` routing; `impulse` (arm di) is its
  # distributed comparator, identical but for infiltration_during_flow.
  local routing=continuous infil=false
  case "${5:-}" in serial*) routing=impulse; infil=true ;; impulse*) routing=impulse ;; esac
  # implicit_sink takes the curve and the surface_transition section; every other method the line and no section.
  local ramp=line keep='/@IMPLICIT_SINK@/d'; [ "$2" = implicit_sink ] && { ramp=curve; keep='s| @IMPLICIT_SINK@||'; }
  sed -e "s|@INPUTS@|$INP|g" -e "s|@WORK@|$WORK|g" -e "s|@STEM@|$1|g" -e "$keep" -e "s|@METHOD@|$2|g" \
      -e "s|@RAMP@|$ramp|g" \
      -e "s|@ACTS_ON@|$3|g" -e "s|@ITER@|$4|g" -e "s|@ROUTING@|$routing|g" \
      -e "s|@INFIL@|$infil|g" -e "$(ratio_of_sed 0.3 "$( [ "$2" = implicit_sink ] && echo precipitation || echo surplus )")" \
      config.yaml > "$WORK/$1.yaml"
  # THE ADAPTIVE ARM swaps config.yaml's three fixed-dt lines for an adaptive block, here rather than
  # as tokens, so the file every other arm runs stays a plain fixed-dt config. error_tol 0.001 is chosen
  # to make the controller REJECT on this fixture: the first step's estimate at the nominal dt is
  # 1.93e-03 m, so any tolerance below that rejects at startup (measured 2026-12-15: 0 rejects at
  # 0.05, 0.02, 0.01, 0.005 and 0.002; 8 at 0.0005; 10 at 0.001). It was 0.05, with 8 rejects,
  # until the routing fixes of 2026-12-15, after which that tolerance rejects nothing here.
  # dt_min is required
  # on an explicit adaptive mode (#109) and is 1e-5 x dt, the scale-free choice tests/serial_recharge
  # documents; the rest are tests/CONFIG_BASELINE.md's baseline values.
  # THE COMPARATOR (implicit_sink) OMITS extinction.shape, so the method's own default decides it: the curve it
  # requires (Andy, 2026-12-27). Marked OPTIONAL like df's keys; SHAPE DEFAULT below holds full_config.yaml to it.
  # The comparator ran on a stated curve until then, so its numbers are the same either way.
  if [ "$2" = implicit_sink ]; then
    python3 - "$WORK/$1.yaml" <<'SHPY'
import sys
p = sys.argv[1]; lines = open(p).read().splitlines(True)
i = [k for k, l in enumerate(lines) if l.startswith("    shape:")]
assert len(i) == 1, i
j = i[0] + 1
while j < len(lines) and lines[j].startswith(" " * 20 + "#"):
    j += 1
out = ["# OPTIONAL: evaporation.extinction.shape -- resolved automatically when not declared: the shape the\n",
       "# method requires. Expect: curve\n"] + lines[:i[0]] + lines[j:]
open(p, "w").write("".join(out))
SHPY
  fi
  # THE DEFAULT ARM (df) OMITS the key that picks the ET model and the one whose default follows from it, so
  # the model's own defaults decide them. Marked OPTIONAL for tests/config_identity.py, with the value each must
  # resolve to: here the resolution IS the subject, and stating the keys would delete it.
  if [ "${5:-}" = default ]; then
    python3 - "$WORK/$1.yaml" <<'DFPY'
import sys
p = sys.argv[1]; lines = open(p).read().splitlines(True)
# Each line is dropped only in its own section: solver.method has the same indent as evaporation.method.
want = {"evaporation": ("  method:", "    acts_on:"), "surface_water": ("  remove_after_step:",)}
drop, section = [], None
for l in lines:
    if l[:1] not in (" ", "#", "\n", ""): section = l.split(":")[0]
    if l.startswith(want.get(section, ())): drop.append(l)
assert len(drop) == 3, drop
out = ["# OPTIONAL: evaporation.method -- resolved automatically when not declared; the default is the\n",
       "# subject of this arm. Expect: iterated\n",
       "# OPTIONAL: evaporation.extinction.acts_on -- likewise, its default under that method. Expect: all\n",
       "# OPTIONAL: surface_water.remove_after_step -- likewise; refused when omitted until 2026-12-10. Expect: false\n"]
out += [l for l in lines if l not in drop]
open(p, "w").write("".join(out))
DFPY
  fi
  case "${5:-}" in *4)   # FOUR steps per report, saved at every report (sr4, di4)
    python3 - "$WORK/$1.yaml" <<'S4PY'
import sys
p = sys.argv[1]; s = open(p).read()
rep = [l for l in s.splitlines(True) if l.startswith("  report_interval: ")]
assert len(rep) == 1, rep
s = s.replace(rep[0], '  report_interval: "4"   # THESE ARMS ONLY: what a step inside a report hands to the next is the subject\n')
open(p, "w").write(s)
S4PY
  esac
  if [ "${5:-}" = adaptive ]; then
    python3 - "$WORK/$1.yaml" <<'ADPY'
import sys
p = sys.argv[1]; s = open(p).read()
old = [l for l in s.splitlines(True) if l.startswith(("    mode: fixed", "    error_tol: 0.1 "))]
rep = [l for l in s.splitlines(True) if l.startswith(("  report_interval: ", "  save_every_n_reports: "))]
assert len(old) == 2 and len(rep) == 2, (old, rep)
# FOUR steps per report: with one, every cycle is a single nominal step that the controller simply
# clamps to, and it never rejects (measured: 0 rejects over 160 steps).
s = s.replace(rep[0], '  report_interval: "4"   # THIS ARM ONLY: room inside a report for the controller to reject\n')
s = s.replace(rep[1], "  save_every_n_reports: 9999   # THIS ARM ONLY: no per-report rasters are read from it\n")
s = s.replace(old[0], "    mode: adaptive   # THIS ARM ONLY: the reject path is the subject\n")
s = s.replace(old[1], "    dt_min: \"78.84s\"   # 1e-5 x dt, required on an explicit adaptive mode (#109)\n"
                      "    error_tol: 0.001   # tight enough that the controller rejects steps here\n"
                      "    grow: 1.5   # baseline (tests/CONFIG_BASELINE.md)\n"
                      "    shrink: 0.25   # baseline (tests/CONFIG_BASELINE.md)\n"
                      "    grow_if_niter_leq: 8   # baseline (tests/CONFIG_BASELINE.md)\n"
                      "    max_retries: 15   # baseline (tests/CONFIG_BASELINE.md)\n"
                      "    norm: rms   # baseline (tests/CONFIG_BASELINE.md)\n")
open(p, "w").write(s)
ADPY
  fi; }
run() { emit "$@"
        "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
          || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.log"; exit 2; }; }
# THE SAME ARM ON FOUR RANKS. The arm's config is k4's, rendered under its own stem.
run4() { emit "$@"
         mpirun -n 4 "$WTM" "$WORK/$1.yaml" > "$WORK/$1.log" 2>&1 \
           || { echo "RUN FAILED: $1"; tail -3 "$WORK/$1.log"; exit 2; }; }

echo "=== ET_eff on an arid fixture ==="
run e1  iterated all  1
run cmp implicit_sink none 1
run k2  iterated all  2
run k4  iterated all  4
run k8  iterated all  8
run ad  iterated all  1 adaptive
run sr  iterated all  1 serial
run di  iterated all  1 impulse
run sr4 iterated all  1 serial4
run di4 iterated all  1 impulse4
run4 k4n4 iterated all 4
run df  DEFAULT DEFAULT 4 default   # the ET keys are deleted; DEFAULT marks the tokens they replace

WORK="$WORK" INP="$INP" PRINT_TOL="$PRINT_TOL" CONS_TOL="$CONS_TOL" FALL_MAX="$FALL_MAX" \
ETCHANGE_MIN="$ETCHANGE_MIN" BT_PRINT_TOL="$BT_PRINT_TOL" RATIO_TOL="$RATIO_TOL" CAP_TOL="$CAP_TOL" \
SERIAL_TOL="$SERIAL_TOL" RANK_TOL="$RANK_TOL" OW_TOL="$OW_TOL" python3 - <<'PY'
import glob, os, sys
import numpy as np, rasterio
sys.path.insert(0, "..")
from wtm_log import read_log, read_trace
import wtm_volume   # water-table differences in WATER VOLUME, not head (tests/lint_norms.sh, #61)
W, INP = os.environ["WORK"], os.environ["INP"]
print_tol, cons_tol, fall_max = (float(os.environ[k]) for k in ("PRINT_TOL", "CONS_TOL", "FALL_MAX"))
ow_tol = float(os.environ["OW_TOL"])
ok = True
def check(name, cond, detail):
    global ok
    print(f"  {'OK  ' if cond else 'FAIL'} {name}: {detail}"); ok = ok and cond

rd = lambda f: rasterio.open(f).read(1)
P = rd(f"{INP}/et_eff_t0_precipitation.tif").astype(np.float32)
E = rd(f"{INP}/et_eff_t0_evaporation.tif").astype(np.float32)
OWE = rd(f"{INP}/et_eff_t0_open_water_evaporation.tif").astype(np.float32)
LAND = rd(f"{INP}/et_eff_t0_mask.tif") > 0
W0 = rd(f"{INP}/et_eff_t0_starting_wt.tif").astype(float)
ARID = LAND & (E > P)
# The run's own constants, read from what it was given rather than restated: dt and d_ext from the
# arm's config, r from the same. seconds_in_a_year is WTM.cpp's.
import yaml
cfg = yaml.safe_load(open(f"{W}/e1.yaml"))
DT = float(cfg["solver"]["time_step"]["dt"]); DEXT = float(cfg["evaporation"]["extinction_depth"])
R = float(np.float32(cfg["surface_water"]["runoff_ratio"]))   # the ratio vec holds double(float)
SYR = 31536000.0

# AREAS -- a COPY of src/grid_geometry.cpp's cell_size_area: row j of the array is raster row j, read
# north-first, and is given its own latitude band, j cells DOWN from the north edge. AREA below checks it
# against the model. (Until 2026-12-10 the model gave row j the band j cells up from the SOUTH edge, and
# this copy followed it: benchmark/GRID_ROW_ORIENTATION.md.)
tr = rasterio.open(f"{INP}/et_eff_t0_mask.tif").transform
ny, nx = LAND.shape
mpd = 6371000.0 * np.pi / 180.0
ns, ew = abs(tr.e), tr.a
north = tr.f
def band_area(k):
    latN, latS = np.radians(north - k * ns), np.radians(north - (k + 1) * ns)
    return mpd * ns * (mpd * ew * np.cos(latN) + mpd * ew * np.cos(latS)) / 2.0
AREA = np.array([band_area(j) for j in range(ny)])[:, None] * np.ones((1, nx))

# A COPY of src/et_access_ramp.hpp, depthRamp: the shape the arm's config names. `line` is straight in
# STORED WATER from 0 at the extinction depth to 1 at the surface (etAccessRampLine); `curve` is the
# quintic (etAccessRampCurve).
RAMP_SHAPE = cfg["evaporation"]["extinction"]["shape"]
POR_RAMP = rd(f"{INP}/et_eff_porosity.tif").astype(float)
SMOOTH = float(cfg["solver"]["smoothing"]["storativity_surface"])
def ramp(w):
    if RAMP_SHAPE == "line":
        dry = wtm_volume.stored_volume(-DEXT, POR_RAMP, SMOOTH)
        a = (wtm_volume.stored_volume(w, POR_RAMP, SMOOTH) - dry) / (wtm_volume.stored_volume(0.0, POR_RAMP, SMOOTH) - dry)
        return np.where(w >= 0.0, 1.0, np.where(w <= -DEXT, 0.0, a))
    u = np.clip((w + DEXT) / DEXT, 0.0, 1.0)
    return np.where(w >= 0.0, 1.0, np.where(w <= -DEXT, 0.0, u * u * u * (u * (6.0 * u - 15.0) + 10.0)))

def table_read_by_step(stem, c):
    """The table step c's build evaluated A at: the supplied initial table at c = 0, else the
    post-groundwater raster written at the start of cycle c."""
    if c == 0: return W0
    f = glob.glob(f"{W}/{stem}_postgw_{c:09d}_*.tif")
    if len(f) != 1: sys.exit(f"expected one post-groundwater raster for {stem} cycle {c}, found {f}")
    return rd(f[0]).astype(float)

G = P.astype(np.float64) / SYR * DT                                    # P * dt, every cell
L = read_log(f"{W}/e1.txt")
c17, c9 = np.array(L.col("exact_budget_residual")), np.array(L.col("total_recharge_added"))
c18, c19 = np.array(L.col("total_evap_removed")), np.array(L.col("recharge_direct"))
c20, c27 = np.array(L.col("runoff_to_surface")), np.array(L.col("infiltration_excess_debited"))
n = len(c18)

# AREA -- the known answer, which does not depend on the water table.
known = (np.where(LAND, G, 0.0) * AREA).sum()
got0 = c19[0] + c27[0]
check("AREA (the test's cell areas reproduce the model's)", abs(got0 - known) / known < print_tol,
      f"col 19 + col 27 at step 0 = {got0:.12e} vs gross P over land = {known:.12e}, "
      f"|rel| = {abs(got0 - known) / known:.3e} (tol PRINT_TOL={print_tol})")

# CLASSES -- on the table the LAST step's build read, and on the arid half specifically.
wl = table_read_by_step("e1", n - 1)
n1, nr, n0 = int((wl[LAND] >= 0).sum()), int(((wl < 0) & (wl > -DEXT))[LAND].sum()), int((wl[LAND] <= -DEXT).sum())
npond, nar = int((wl[LAND] > 0).sum()), int(ARID.sum())
check("CLASSES (all three regions of the ramp are populated)",
      min(n1, nr, n0, npond, nar) >= 1,
      f"{n1} land cells at A = 1 ({npond} with standing water), {nr} inside the ramp, {n0} below -{DEXT:g} m, "
      f"{nar} arid land cells (ET > P) -- each must be at least 1")

# BOOKED and ORDER -- cumulative, against the recomputation, at every report. `table(c)` is the table
# step c's build evaluated A at; which raster holds it depends on the arm's routing (see each caller).
def et_level(w):   # src/WTM.cpp, et_eff_depth: open water where the table is above the surface
    return np.where(LAND, np.where(w > 0, OWE.astype(np.float64), E.astype(np.float64) * ramp(w)) / SYR * DT, 0.0)
def booked_order(log, table):
    k18, k27 = np.array(log.col("total_evap_removed")), np.array(log.col("infiltration_excess_debited"))
    cet = cie = cieP = 0.0; w_et = w_ie = 0.0
    for c in range(len(k18)):
        w = table(c)
        et = et_level(w)
        net = G - et
        cet  += (et * AREA).sum()
        cie  += (np.where(LAND & (net > 0), R * net, 0.0) * AREA).sum()
        cieP += (np.where(LAND & (G > 0), R * G, 0.0) * AREA).sum()
        w_et = max(w_et, abs(cet - k18[c]) / abs(k18[c]))
        w_ie = max(w_ie, abs(cie - k27[c]) / abs(k27[c]))
    return w_et, w_ie, cieP, abs(cieP - k27[-1]) / abs(k27[-1])
w_et, w_ie, cieP, ieP_rel = booked_order(L, lambda c: table_read_by_step("e1", c))
check("BOOKED (col 18 is the ET_eff the builds applied: OWE where w > 0, else ET * A(w); * dt * area over land)", w_et < print_tol,
      f"worst over {n} reports |rel| = {w_et:.3e} (tol PRINT_TOL={print_tol})")
check("ORDER (the runoff ratio acts on P - ET_eff)", w_ie < print_tol,
      f"col 27 vs r * max(0, P - ET_eff), worst over {n} reports |rel| = {w_ie:.3e} (tol PRINT_TOL={print_tol})")
print(f"       [r acting on P alone would book {cieP:.6e} against col 27 = {c27[-1]:.6e}: |rel| {ieP_rel:.3e}]")

# OPEN_WATER -- step by step, the share of col 18's increment that the PONDED land cells booked: the
# increment minus the land-ramp ET of every land cell whose read table is at or below the surface.
ow_worst = ow_land = 0.0; ow_steps = 0; ow_cells = 0
for c in range(n):
    w = table_read_by_step("e1", c)
    pond = LAND & (w > 0)
    if not pond.any(): continue
    d18 = c18[c] - (c18[c - 1] if c > 0 else 0.0)
    rest = (np.where(LAND & ~pond, E.astype(np.float64) * ramp(w), 0.0) / SYR * DT * AREA).sum()
    want = (np.where(pond, OWE.astype(np.float64), 0.0) / SYR * DT * AREA).sum()
    land = (np.where(pond, E.astype(np.float64), 0.0) / SYR * DT * AREA).sum()
    ow_worst = max(ow_worst, abs((d18 - rest) - want) / want)
    ow_land  = max(ow_land, abs(land - want) / want)
    ow_steps += 1; ow_cells = max(ow_cells, int(pond.sum()))
check("OPEN_WATER (ponded land cells lose open_water_evaporation, not the land rate)",
      ow_steps > 0 and ow_worst < ow_tol,
      f"{ow_steps} steps with standing water (up to {ow_cells} cells): worst |(d col 18 - unponded ET) - "
      f"sum OWE * dt * area over ponded| / that sum = {ow_worst:.3e} (tol OW_TOL={ow_tol}); "
      f"the land rate there would miss by {ow_land:.3e}")

# CONSERVES and ONE_DEBIT.
cons = float(np.max(np.abs(c17) / np.abs(c9)))
check("CONSERVES (the exact budget closes with ET_eff booked as evaporation)", cons < cons_tol,
      f"worst |col 17| / col 9 over {n} reports = {cons:.3e} (tol CONS_TOL={cons_tol})")
dep, deb = c20[-1], c27[-1]
rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb))
check("ONE_DEBIT (deposited == debited)", rel < print_tol and deb > 0.0,
      f"col 20 {dep:.12e} vs col 27 {deb:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")

# BOUNDED -- the water the arid half lost over the LAST year, e1 against the no-ramp comparator. In
# WATER, per unit area (wtm_volume mirrors storedVolume), so a deep cell's head swing is weighted by the
# porosity it actually drains, as every other water-table comparison in the suite is.
POR = rd(f"{INP}/et_eff_porosity.tif").astype(float)
def last_year_loss(stem):
    snaps = sorted(glob.glob(f"{W}/{stem}_0*.tif"))
    steps_per_year = int(round(SYR / DT))
    a, b = rd(snaps[-1 - steps_per_year]).astype(float), rd(snaps[-1]).astype(float)
    return float((wtm_volume.stored_volume(a, POR) - wtm_volume.stored_volume(b, POR))[ARID].mean())
f_e1, f_cmp = last_year_loss("e1"), last_year_loss("cmp")
check("BOUNDED (with the ramp, the arid drawdown stops)", f_e1 < fall_max,
      f"mean water lost per arid cell over the last year = {f_e1:.4e} m (tol FALL_MAX={fall_max})")
check("BOUNDED, the comparator (without the ramp it does not)", f_cmp > fall_max,
      f"same quantity, implicit_sink with no extinction taper = {f_cmp:.4e} m (min FALL_MAX={fall_max})")

# ---------------------------------------------------------------------------------------------
# PER PASS: k2, k4, k8.
etchange_min, bt_tol, ratio_tol, cap_tol = (float(os.environ[k]) for k in
                                            ("ETCHANGE_MIN", "BT_PRINT_TOL", "RATIO_TOL", "CAP_TOL"))
print("  -- per coupling pass --")
for stem in ("k2", "k4", "k8"):
    Lk = read_log(f"{W}/{stem}.txt")
    k17, k9 = np.array(Lk.col("exact_budget_residual")), np.array(Lk.col("total_recharge_added"))
    cons = float(np.max(np.abs(k17) / np.abs(k9)))
    check(f"CONSERVES ({stem})", cons < cons_tol,
          f"worst |col 17| / col 9 = {cons:.3e} (tol CONS_TOL={cons_tol})")
    dep, deb = Lk.last("runoff_to_surface"), Lk.last("infiltration_excess_debited")
    rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb))
    check(f"ONE_DEBIT ({stem})", rel < print_tol and deb > 0.0,
          f"col 20 {dep:.12e} vs col 27 {deb:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")
    bt, et = read_trace(f"{W}/{stem}.log", "BUDGETTRACE"), read_trace(f"{W}/{stem}.log", "ETTRACE")
    last = {}
    for r in et: last[int(r["step"])] = r                     # the last pass of each step wins
    worst, nstep = 0.0, 0
    for r in bt:
        st = int(r["step"])
        if st in last:
            lv, de = float(last[st]["level"]), float(r["d_evap"])
            worst = max(worst, abs(lv - de) / abs(de)); nstep += 1
    check(f"BOOKED_LEVEL ({stem}: the ET booked is the ET the last solve integrated)",
          nstep > 0 and worst < bt_tol,
          f"{nstep} iterated steps, worst |level - d_evap| / d_evap = {worst:.3e} (tol BT_PRINT_TOL={bt_tol})")
    gap = max(float(r["ie_gap"]) for r in et) if et else float("nan")
    held = max(float(r["ie_held"]) for r in et) if et else float("nan")
    check(f"IE_GAP ({stem}: the infiltration excess is never below the split rule)", len(et) > 0 and gap == 0.0,
          f"max (r max(0, P dt - ET_eff) - IE) over {len(et)} updates = {gap:.3e} m -- must be exactly 0; "
          f"held above the rule by at most {held:.3e} m where ET_eff rose after the share was routed")
    if stem == "k4":
        Lk4 = Lk
        chg = max(float(r["d_et_max"]) for r in et) if et else 0.0
        l1s = [float(r["d_et_l1"]) for r in et]
        print(f"       [k4: {len(et)} updates; per-pass change in ET_eff summed over cells: max {max(l1s):.3e} m, "
              f"median {float(np.median(l1s)):.3e} m]")
        check("CHANGES (ET_eff genuinely changes between passes)", chg > etchange_min,
              f"largest per-cell per-pass change = {chg:.4e} m (min ETCHANGE_MIN={etchange_min})")
        steps, passes = Lk.last("solves_done"), Lk.last("coupling_passes_total")
        check("RAN (cap 4 takes more than one pass per step)", passes > steps,
              f"{passes:.0f} passes over {steps:.0f} steps ({passes / steps:.2f} per step)")
        ratio = Lk.last("total_evap_removed") / L.last("total_evap_removed")
        print(f"       [ET booked over the run: cap 4 / cap 1 = {ratio:.6f}]")
        check("ET_RATIO (iterating does not multiply the ET booked)", abs(ratio - 1.0) < ratio_tol,
              f"|cap 4 / cap 1 - 1| = {abs(ratio - 1.0):.3e} (tol RATIO_TOL={ratio_tol})")

final = {s: rd(sorted(glob.glob(f"{W}/{s}_0*.tif"))[-1]).astype(float) for s in ("k2", "k4", "k8")}
c24 = float(wtm_volume.volume_diff(final["k4"], final["k2"], POR)[LAND].max())
c48 = float(wtm_volume.volume_diff(final["k8"], final["k4"], POR)[LAND].max())
print(f"       [max |dV| per land cell: cap 2 -> 4 = {c24:.3e} m, cap 4 -> 8 = {c48:.3e} m of water]")
check("CAP CONVERGENCE (raising the cap stops moving the answer)", c48 < cap_tol and c48 < c24,
      f"max |V(k8) - V(k4)| = {c48:.3e} m (tol CAP_TOL={cap_tol})")

# ---------------------------------------------------------------------------------------------
# THE REJECT PATH: ad.
print("  -- adaptive dt, with rejected steps --")
La = read_log(f"{W}/ad.txt")
nrej = La.last("rejects_done")
check("REJECTED (the adaptive arm really rejects, so the two checks below meet a reject)", nrej > 0,
      f"rejects_done = {nrej:.0f} over {La.last('solves_done'):.0f} accepted steps -- must be at least 1")
dep, deb = La.last("runoff_to_surface"), La.last("infiltration_excess_debited")
rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb))
check("ONE_DEBIT (ad: a rejected attempt leaves no debit behind)", rel < print_tol and deb > 0.0,
      f"col 20 {dep:.12e} vs col 27 {deb:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")
a17, a9 = np.array(La.col("exact_budget_residual")), np.array(La.col("total_recharge_added"))
cons = float(np.max(np.abs(a17) / np.abs(a9)))
check("CONSERVES (ad: a rejected attempt leaves no ET_eff booked)", cons < cons_tol,
      f"worst |col 17| / col 9 over {len(a17)} reports = {cons:.3e} (tol CONS_TOL={cons_tol})")

# ---------------------------------------------------------------------------------------------
# THE SERIAL RANK-0 RECHARGE PATH: sr, and its distributed comparator di.
serial_tol, rank_tol = (float(os.environ[k]) for k in ("SERIAL_TOL", "RANK_TOL"))
print("  -- the serial rank-0 recharge path --")
logtxt = lambda stem: open(f"{W}/{stem}.log", errors="ignore").read()
check("PATH (sr takes the serial build, di the distributed one)",
      "serial (rank-0) path" in logtxt("sr") and "serial (rank-0) path" not in logtxt("di"),
      "the model's own serial-path notice is in sr.log and not in di.log")
Ls = read_log(f"{W}/sr.txt")
s17, s9 = np.array(Ls.col("exact_budget_residual")), np.array(Ls.col("total_recharge_added"))
cons = float(np.max(np.abs(s17) / np.abs(s9)))
check("CONSERVES (sr)", cons < cons_tol, f"worst |col 17| / col 9 over {len(s17)} reports = {cons:.3e} (tol CONS_TOL={cons_tol})")
dep, deb = Ls.last("runoff_to_surface"), Ls.last("infiltration_excess_debited")
rel = 0.0 if dep == deb else abs(dep - deb) / max(abs(dep), abs(deb))
check("ONE_DEBIT (sr)", rel < print_tol and deb > 0.0,
      f"col 20 {dep:.12e} vs col 27 {deb:.12e}, |rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")
# The table the SERIAL build reads is arp.wtd on rank 0 -- the post-FillSpillMerge table, which is exactly
# what the snapshot at the start of each cycle writes (one step per cycle here). Under `impulse` that is
# also what starting_wtd holds, so the same raster serves di.
def snapshot(stem):
    def t(c):
        f = glob.glob(f"{W}/{stem}_{c:09d}_*.tif")
        if len(f) != 1: sys.exit(f"expected one snapshot for {stem} cycle {c}, found {f}")
        return rd(f[0]).astype(float)
    return t
s_et, s_ie, _, _ = booked_order(Ls, snapshot("sr"))
check("BOOKED (sr)", s_et < print_tol, f"col 18 vs sum (OWE where w > 0, else ET * A(w)) * dt * area over land, worst |rel| = {s_et:.3e} (tol PRINT_TOL={print_tol})")
check("ORDER (sr)", s_ie < print_tol, f"col 27 vs r * max(0, P - ET_eff), worst |rel| = {s_ie:.3e} (tol PRINT_TOL={print_tol})")
print("       [CHANGES does not apply: the serial path is reached only under `impulse`, which refuses more than"
      " one coupling pass, so ET_eff is evaluated once per step there]")
# SAME MODEL. vertical_ksat is zero on this fixture, so infiltration_during_flow moves no water, and sr and
# di differ only in which loop built the recharge.
Ld = read_log(f"{W}/di.txt")
worst_col = max(abs(Ls.last(c) - Ld.last(c)) / abs(Ld.last(c))
                for c in ("total_evap_removed", "recharge_direct", "infiltration_excess_debited"))
check("SAME BOOKINGS (sr vs di: cols 18, 19, 27)", worst_col < print_tol,
      f"worst |rel| = {worst_col:.3e} (tol PRINT_TOL={print_tol})")
def worst_dv(a, b):
    fa = sorted(glob.glob(f"{W}/{a}_0*.tif"))
    if not fa: sys.exit(f"no snapshots for {a}")
    return max(float(np.abs(wtm_volume.volume_diff(rd(f).astype(float), rd(f.replace(f"/{a}_", f"/{b}_")).astype(float),
                                                     POR))[LAND].max()) for f in fa), len(fa)
dv, nf = worst_dv("sr", "di")
check("SAME TABLE (sr vs di)", dv < serial_tol,
      f"max |dV| per land cell over {nf} snapshots = {dv:.3e} m of water (tol SERIAL_TOL={serial_tol})")
dv, nf = worst_dv("sr4", "di4")
check("SAME TABLE, four steps per report (sr4 vs di4)", dv < serial_tol,
      f"max |dV| per land cell over {nf} snapshots = {dv:.3e} m of water (tol SERIAL_TOL={serial_tol})")

# ---------------------------------------------------------------------------------------------
# RANK INVARIANCE at four coupling passes: k4 on one rank and on four.
print("  -- one rank against four, at cap 4 --")
L4 = read_log(f"{W}/k4n4.txt")
rel = abs(L4.last("total_evap_removed") - Lk4.last("total_evap_removed")) / abs(Lk4.last("total_evap_removed"))
check("RANKS: ET booked (col 18, k4 at n=1 vs n=4)", rel < print_tol, f"|rel| = {rel:.3e} (tol PRINT_TOL={print_tol})")
dv, nf = worst_dv("k4", "k4n4")
check("RANKS: water table (k4 at n=1 vs n=4)", dv < rank_tol,
      f"max |dV| per land cell over {nf} snapshots = {dv:.3e} m of water (tol RANK_TOL={rank_tol})")

# ---------------------------------------------------------------------------------------------
# THE DEFAULT: df omits evaporation.method and evaporation.extinction.acts_on.
print("  -- the default ET model --")
import yaml as _y
fcall = _y.safe_load(open(f"{W}/df_prov/full_config.yaml"))
fc = fcall["evaporation"]
got = (fc["method"], fc["extinction"]["acts_on"], fcall["surface_water"]["remove_after_step"])
check("DEFAULT RESOLVES (an absent key gives method iterated, acts_on all, remove_after_step false)",
      got[0] == "iterated" and got[1] == "all" and bool(got[2]) is False,
      f"full_config.yaml records method = {got[0]}, extinction.acts_on = {got[1]}, "
      f"remove_after_step = {got[2]}")
# THE SAME RUN AS k4, which states those two values: every raster and every run-log data row identical.
fk, fd = sorted(glob.glob(f"{W}/k4_0*.tif")), sorted(glob.glob(f"{W}/df_0*.tif"))
same_r = len(fk) == len(fd) > 0 and all(np.array_equal(rd(a), rd(b)) for a, b in zip(fk, fd))
rows = lambda f: [l for l in open(f) if l[:1].isdigit()]
same_l = rows(f"{W}/k4.txt") == rows(f"{W}/df.txt")
check("DEFAULT IS k4 (omitting the keys runs exactly the stated method: iterated, acts_on: all)",
      same_r and same_l, f"{len(fd)} rasters identical: {same_r}; run-log data rows identical: {same_l}")

# THE SHAPE'S DEFAULT under implicit_sink: cmp omits extinction.shape (emit, above).
fcmp = _y.safe_load(open(f"{W}/cmp_prov/full_config.yaml"))["evaporation"]
check("SHAPE DEFAULT (implicit_sink with no extinction.shape runs on the curve it requires)",
      fcmp["method"] == "implicit_sink" and fcmp["extinction"]["shape"] == "curve",
      f"full_config.yaml records method = {fcmp['method']}, extinction.shape = {fcmp['extinction']['shape']}")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -eq 0 ] && echo "ET_EFF TESTS PASSED"
exit $rc

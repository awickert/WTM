// Unit tests for the FillSpillMerge WATER LEDGER -- what FSM does to arp.wtd, arp.runoff and
// arp.total_loss_to_ocean, and the conservation identity that relates them.
//
// WHY THIS EXISTS. The GW<->FSM handoff has repeatedly been mis-read (the FSM-delta-source work):
// the recurring error is to expect FSM's per-cell volume change to sum to
// ZERO over the domain, and then to read the (correct, non-zero) sum as evidence of a double-count.
// It is not zero. FSM is handed water in arp.runoff that was already debited from aquifer storage
// earlier in the step (the exfiltration constraint), and it RETURNS that water to the
// domain -- so the sum of its volume changes equals the runoff it consumed minus what it spilled to
// the ocean. These tests pin that identity so the contract is checkable instead of remembered.
//
// The three facts pinned here:
//   1. TRANSFER, NOT DUPLICATION. For a cell holding above-surface water, FSM does
//      `arp.runoff += arp.wtd; arp.wtd = 0` (fill_spill_merge.hpp:341-343). The cell's standing water
//      and its pre-existing runoff are SUMMED and routed once. Neither is counted twice, neither is
//      dropped.
//   2. THE LEDGER IDENTITY (the one that gets mis-remembered):
//         sum_cells [ v(wtd_post) - v(wtd_pre) ] * area
//              == sum_cells [ runoff_pre - runoff_post ] * area  -  delta(total_loss_to_ocean)
//      i.e. FSM's net volume change is (water handed in) - (water spilled to sea). NOT zero.
//   3. OCEAN cells absorb runoff into total_loss_to_ocean and are left holding nothing
//      (fill_spill_merge.hpp:348-351).
//
// Pure serial rank-0 logic (FillSpillMerge is serial by construction); compiled into test_dmda.x
// alongside the other unit TUs and run by tests/run_unit_tests.sh. doctest's main + PetscInitialize
// live in test_dmda_gather.cpp; this TU only registers TEST_CASEs.

#include "doctest.h"

#include "ArrayPack.hpp"
#include "raster_arrays.hpp"
#include "fill_spill_merge.hpp"
#include "network_of_cells.hpp"   // wtm::hierarchy_of_raster, wtm::write_hierarchy_to_raster
#include "network_of_study_area.hpp"   // wtm::network_of_map: the study area with an outlet
#include "parameters.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace rd = richdem;
namespace dh = richdem::dephier;

namespace {

constexpr int    W    = 9;      // grid width (x = 0 is ocean)
constexpr int    H    = 5;      // grid height
constexpr double AREA = 1.0e6;  // m^2 per cell; uniform, so every row has the same cell_area
constexpr double PORO = 0.25;   // uniform porosity

// FSM's stored-volume convention, per unit area: above the land surface water STANDS (slope 1);
// below it fills pore space (slope porosity) -- see the wtd_vol accumulation at
// fill_spill_merge.hpp:581. NOTE this is the UNSMOOTHED corner. storedVolume() in
// update_effective_storativity.hpp smooths it over g_storativity_surface_smoothing_width; FSM does
// not, so the ledger must be evaluated with this exact form, not with storedVolume().
double vol_per_area(double wtd) {
  return wtd > 0.0 ? wtd : PORO * wtd;
}

// East-west topography. Topography depends on x only, so the depression is a one-cell-wide trench
// spanning all H rows, which makes every volume below hand-checkable.
//
//   x      0      1     2     3     4     5     6     7     8
//  topo  -10.0   1.0   5.0   2.0   6.0   7.0   8.0   9.0  10.0
//        OCEAN         rim   PIT   <----- ground rising to the east ----->
//
// The trench at x=3 (floor 2.0) is closed by the rim at x=2 (5.0), so it holds PIT_DEPTH = 3.0 m of
// standing water over H cells before it overflows west, over the rim, down x=1 and into the ocean.
const double TOPO_X[W]   = {-10.0, 1.0, 5.0, 2.0, 6.0, 7.0, 8.0, 9.0, 10.0};
constexpr int    PIT_X     = 3;
constexpr double PIT_DEPTH = 3.0;

struct Fixture {
  Parameters                     params;
  ArrayPack                      pack = make_pack();
  wtm::RasterArrays              arp{pack};   // the pack's fields, by (x, y)
  wtm::DepressionHierarchy       deps;

  static ArrayPack make_pack() {
    ArrayPack p;
    p.frame.columns       = W;
    p.frame.rows          = H;
    p.topo                = rd::Array2D<float>(W, H, 0.0f);
    p.porosity            = rd::Array2D<float>(W, H, static_cast<float>(PORO));
    p.wtd                 = rd::Array2D<double>(W, H, 0.0);
    p.runoff              = rd::Array2D<double>(W, H, 0.0);
    p.infiltration_array  = rd::Array2D<double>(W, H, 0.0);
    p.vert_ksat           = rd::Array2D<float>(W, H, 0.0f);   // read only with infiltration on
    p.slope               = rd::Array2D<float>(W, H, 0.01f);
    p.label               = rd::Array2D<dh::dh_label_t>(W, H, dh::NO_DEP);
    p.final_label         = rd::Array2D<dh::dh_label_t>(W, H, dh::NO_DEP);
    p.flowdirs            = rd::Array2D<rd::flowdir_t>(W, H, rd::NO_FLOW);
    p.cell_area           = std::vector<double>(H, AREA);
    p.cellsize_e_w_metres = std::vector<double>(H, 1000.0);
    return p;
  }

  Fixture() {
    params.infiltration_on     = false;  // the branch WTM production runs use (infiltration_during_flow)
    params.cellsize_n_s_metres = 1000.0;

    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        arp.topo(x, y) = static_cast<float>(TOPO_X[x]);
        if (x == 0)
          arp.label(x, y) = dh::OCEAN;
      }
  }

  // The depression hierarchy must be rebuilt whenever topo changes; topo is fixed here, so once.
  void build() {
    deps = wtm::hierarchy_of_raster(arp.topo, arp.cell_area, arp.label, arp.final_label, arp.flowdirs);
  }

  double sum_volume() const {
    double v = 0.0;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) v += vol_per_area(arp.wtd(x, y)) * arp.cell_area[y];
    return v;
  }

  double sum_runoff() const {
    double r = 0.0;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) r += arp.runoff(x, y) * arp.cell_area[y];
    return r;
  }
};

}  // namespace

TEST_CASE("FSM ledger: net volume change == runoff consumed - ocean spill (NOT zero)") {
  Fixture f;
  f.build();

  // Hand FSM water two ways at once, exactly as a production step does: standing water left in the
  // table by the solve (wtd > 0) AND water already collected into the runoff array by the exfiltration
  // collector.
  f.arp.wtd(7, 2)    = 2.0;  // standing water high on the eastern slope
  f.arp.runoff(6, 1) = 3.0;  // already debited from storage, handed to FSM to route
  f.arp.runoff(5, 3) = 1.5;

  const double vol_pre    = f.sum_volume();
  const double runoff_pre = f.sum_runoff();
  const double ocean_pre  = f.arp.total_loss_to_ocean;

  dh::FillSpillMerge(f.params, f.deps, f.arp);

  const double vol_post    = f.sum_volume();
  const double runoff_post = f.sum_runoff();
  const double spill       = f.arp.total_loss_to_ocean - ocean_pre;

  // THE IDENTITY. Everything FSM did to the water table is accounted for by the runoff it consumed
  // and the water it sent to sea.
  CHECK((vol_post - vol_pre) == doctest::Approx(runoff_pre - runoff_post - spill).epsilon(1e-9));

  // With infiltration off, FSM consumes the runoff array completely (it zeroes each cell as it goes,
  // fill_spill_merge.hpp:351/358), so the identity reduces to (volume change) = (runoff in) - (spill).
  CHECK(runoff_post == doctest::Approx(0.0));

  // ...and the net change is NOT zero: FSM returned 4.5 m x AREA of collected runoff to the domain.
  // This is the line that keeps getting mis-read as a double-count. It is conservation, not a leak.
  CHECK(spill == doctest::Approx(0.0));  // far too little water to overflow the 3 m trench
  CHECK((vol_post - vol_pre) == doctest::Approx(4.5 * AREA).epsilon(1e-9));
  CHECK((vol_post - vol_pre) > 0.0);
}

TEST_CASE("FSM ledger: standing water and runoff in the SAME cell are summed, not doubled") {
  Fixture f;
  f.build();

  // One cell carries both: 2 m standing in the table and 3 m already in the runoff array. The
  // transfer at fill_spill_merge.hpp:341-343 is `runoff += wtd; wtd = 0`, so exactly 5 m x AREA must
  // reach the trench -- not 4 (wtd counted twice), not 6 (runoff counted twice), not 3 (wtd dropped).
  f.arp.wtd(7, 2)    = 2.0;
  f.arp.runoff(7, 2) = 3.0;

  dh::FillSpillMerge(f.params, f.deps, f.arp);

  // The source cell gave up all of its standing water.
  CHECK(f.arp.wtd(7, 2) <= 0.0);
  CHECK(f.arp.runoff(7, 2) == doctest::Approx(0.0));

  // The trench (H cells of area AREA, floor at 2.0, rim at 5.0) received 5 m x AREA and stands at a
  // uniform 5/H = 1.0 m -- comfortably below the 3 m rim, so nothing overflows.
  const double expect_depth = 5.0 / H;
  for (int y = 0; y < H; y++)
    CHECK(f.arp.wtd(PIT_X, y) == doctest::Approx(expect_depth).epsilon(1e-6));
  CHECK(expect_depth < PIT_DEPTH);
  CHECK(f.arp.total_loss_to_ocean == doctest::Approx(0.0));
}

TEST_CASE("FSM ledger: below-surface space is filled at porosity, cell by cell (not as a level)") {
  Fixture f;
  // Dry out the trench so the arriving water must first fill pore space. 4 m of unsaturated column
  // at porosity PORO holds 4 * PORO = 1.0 m x AREA of water per cell, so the H-cell trench can take
  // 5.0 m x AREA before any standing water appears.
  const double DRY = -4.0;
  for (int y = 0; y < H; y++) f.arp.wtd(PIT_X, y) = DRY;
  f.build();

  const double supplied = 2.5;  // half the trench's 5.0 m x AREA of pore space
  f.arp.runoff(7, 2)    = supplied;

  const double vol_pre = f.sum_volume();
  dh::FillSpillMerge(f.params, f.deps, f.arp);

  // (1) CONSERVATION -- the derived contract. Volume is measured at porosity below the surface, and
  // the total rise across the trench accounts for exactly the water supplied.
  CHECK((f.sum_volume() - vol_pre) == doctest::Approx(supplied * AREA).epsilon(1e-9));

  // (2) No standing water was created: less water arrived than the available pore space.
  double rise_volume = 0.0;
  int    n_saturated = 0, n_untouched = 0;
  for (int y = 0; y < H; y++) {
    const double w = f.arp.wtd(PIT_X, y);
    CHECK(w <= 0.0);
    rise_volume += (w - DRY) * PORO;
    if (w == doctest::Approx(0.0)) n_saturated++;
    if (w == doctest::Approx(DRY)) n_untouched++;
  }
  CHECK(rise_volume == doctest::Approx(supplied).epsilon(1e-9));

  // (3) BEHAVIOUR, recorded rather than endorsed: FSM does NOT raise a uniform water level across
  // the depression's pore space. It saturates cells one at a time in the hierarchy's fill order, so
  // with half the pore space worth of water some trench cells come all the way up to the land
  // surface while others are left completely dry. All H cells here sit at the same elevation (2.0),
  // so which ones fill is set by traversal order, not by topography. If this ever becomes a
  // level-raise, this assertion is the tripwire -- and see the note in the header comment.
  CHECK(n_saturated > 0);
  CHECK(n_untouched > 0);
}

TEST_CASE("FSM ledger: runoff on an ocean cell leaves the domain and the cell holds nothing") {
  Fixture f;
  f.build();

  f.arp.runoff(0, 2) = 7.0;  // water routed onto an OCEAN cell
  const double ocean_pre = f.arp.total_loss_to_ocean;

  dh::FillSpillMerge(f.params, f.deps, f.arp);

  // fill_spill_merge.hpp:348-351: the volume is booked to total_loss_to_ocean and the cell is zeroed.
  CHECK((f.arp.total_loss_to_ocean - ocean_pre) == doctest::Approx(7.0 * AREA).epsilon(1e-9));
  CHECK(f.arp.runoff(0, 2) == doctest::Approx(0.0));
}

TEST_CASE("FSM ledger: overflow to the ocean shows up as spill, and the identity still closes") {
  Fixture f;
  f.build();

  // Far more than the trench can hold (H cells x 3 m depth = 15 m x AREA), so the excess must
  // overflow the rim and reach the ocean.
  const double supplied = 40.0;
  f.arp.runoff(7, 2)    = supplied;

  const double vol_pre   = f.sum_volume();
  const double ocean_pre = f.arp.total_loss_to_ocean;

  dh::FillSpillMerge(f.params, f.deps, f.arp);

  const double spill = f.arp.total_loss_to_ocean - ocean_pre;
  CHECK(spill > 0.0);  // it really did overflow
  // The identity holds with a non-zero spill term: volume change = runoff in - spill.
  CHECK((f.sum_volume() - vol_pre) == doctest::Approx(supplied * AREA - spill).epsilon(1e-9));
  CHECK(f.sum_runoff() == doctest::Approx(0.0));
}

// The two losses below were found on 2026-12-24 through the run log's budget_residual under routing: impulse with
// infiltration_during_flow. No test here had infiltration on. Quantity touched: FSM's water table and
// total_loss_to_ocean. Quantity read: the same two, in the identity of case 1.
TEST_CASE("FSM ledger, infiltration on: water that flows into the ocean is booked as spill") {
  for (const float ksat : {0.0f, 1.0e-6f, 1.0e-4f}) {
    CAPTURE(ksat);
    Fixture f;
    f.params.infiltration_on = true;
    f.arp.vert_ksat.set_all(ksat);
    for (int y = 0; y < H; y++) f.arp.wtd(1, y) = -0.4;  // 0.1 m x AREA of dry ground a cell, on the way to the sea
    f.build();
    f.arp.runoff(1, 2) = 7.0;   // on the ocean's side of the rim: it all goes to sea but what infiltrates

    const double vol_pre = f.sum_volume();
    dh::FillSpillMerge(f.params, f.deps, f.arp);

    const double spill = f.arp.total_loss_to_ocean;
    CHECK(spill > 6.0 * AREA);
    CHECK((f.sum_volume() - vol_pre) == doctest::Approx(7.0 * AREA - spill).epsilon(1e-9));
    if (ksat > 0.0f) CHECK((f.sum_volume() - vol_pre) > 0.0);  // some of it did go into the ground
  }
}

TEST_CASE("FSM ledger, infiltration on: a full lake's overflow into the lake that contains it is kept") {
  // Two trenches inside one basin: x=3 (floor 2.0) and x=5 (floor 3.0), the sill between them at 4.0 and the rim at
  // 6.0. They hold 10 and 5 m x AREA below the sill and the sill's dry ground 5 more: 20, and 50 to the rim. The sill is dry, so the basin that contains both has
  // groundwater space when the second of them fills: the case whose water was dropped.
  const double topo_x[W] = {-10.0, 1.0, 6.0, 2.0, 4.0, 3.0, 8.0, 9.0, 10.0};
  for (const float ksat : {0.0f, 1.0e-6f, 1.0e-4f})
    for (const double supplied : {25.0, 30.0, 80.0}) {  // into the shared basin twice, and over its rim
      CAPTURE(ksat);
      CAPTURE(supplied);
      Fixture f;
      f.params.infiltration_on = true;
      f.arp.vert_ksat.set_all(ksat);
      for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) f.arp.topo(x, y) = static_cast<float>(topo_x[x]);
        f.arp.wtd(4, y) = -4.0;
        f.arp.wtd(7, y) = -0.4;
      }
      f.build();
      f.arp.runoff(8, 2) = supplied;

      const double vol_pre = f.sum_volume();
      dh::FillSpillMerge(f.params, f.deps, f.arp);

      const double spill = f.arp.total_loss_to_ocean;
      CHECK((spill > 0.0) == (supplied > 60.0));
      CHECK((f.sum_volume() - vol_pre) == doctest::Approx(supplied * AREA - spill).epsilon(1e-9));
      CHECK(f.sum_runoff() == doctest::Approx(0.0));
      CHECK(f.arp.wtd(4, 2) > 0.0);  // the two lakes have merged over the sill
    }
}

// AN EXIT WHOSE LEVEL STANDS ABOVE THE LAND BESIDE IT (2026-12-27; tests/sequential_outlet, sep_pond, hung on Agate jobs
// 11425341 and 11426249). model: sequentially_coupled with an outlet runs FillSpillMerge on the study area's network
// (network_of_study_area.hpp). Here one row of land, x = 1 to 4, between an outlet at x = 0 (ground 2.5 m, its level)
// and cells without data all round. The land beside the outlet (x = 1, 1.0 m) and x = 2 (2.0 m) lie below the outlet's
// level: a depression whose sill is the exit, and whose sill cell is x = 1 itself, below the sill (dephier/sill.hpp,
// SillAtExit). It holds (2.5 - 1) + (2.5 - 2) = 2 m x AREA.
// (1) The quantity the code touches: FillDepressions' flood of that depression, which must count x = 1 and reach the
//     sill's level. (2) The quantity read: the water table of x = 1 and x = 2, and total_loss_to_ocean. (3) The same.
// NEARLY FULL is the case that hung: the depression's cells are used up below the water's level, so the flood must go
// on to the sill. Before the fix, the fallback that does so pushed x = 1 again at its own ground, which added nothing,
// and the loop never ended: run tests/run_unit_tests.sh, whose timeout reports such a hang as a failure.
TEST_CASE("FSM ledger: a pond below an exit that stands above the land beside it fills level, and spills through it") {
  constexpr int    w = 6, h = 3;
  constexpr double area = 1.0e6;
  const float      ground[w] = {2.5f, 1.0f, 2.0f, 3.0f, 4.0f, 0.0f};   // row 1; x = 0 the outlet's ground
  const auto cover = [&](const std::size_t c) {
    const int x = static_cast<int>(c % w), y = static_cast<int>(c / w);
    if (y != 1 || x == w - 1) return wtm::OUTSIDE;
    return x == 0 ? wtm::OUTLET_COVER : wtm::LAND;
  };
  for (const double supplied : {1.999, 2.0 - 1.0e-9, 2.5}) {   // nearly full twice, and over the sill
    CAPTURE(supplied);
    ArrayPack p;
    p.frame.columns       = w;
    p.frame.rows          = h;
    p.topo                = rd::Array2D<float>(w, h, 0.0f);
    p.porosity            = rd::Array2D<float>(w, h, 0.25f);
    p.wtd                 = rd::Array2D<double>(w, h, 0.0);
    p.runoff              = rd::Array2D<double>(w, h, 0.0);
    p.infiltration_array  = rd::Array2D<double>(w, h, 0.0);
    p.vert_ksat           = rd::Array2D<float>(w, h, 0.0f);
    p.slope               = rd::Array2D<float>(w, h, 0.01f);
    p.label               = rd::Array2D<dh::dh_label_t>(w, h, dh::NO_DEP);
    p.final_label         = rd::Array2D<dh::dh_label_t>(w, h, dh::NO_DEP);
    p.flowdirs            = rd::Array2D<rd::flowdir_t>(w, h, rd::NO_FLOW);
    p.cell_area           = std::vector<double>(h, area);
    p.cellsize_e_w_metres = std::vector<double>(h, 1000.0);
    wtm::RasterArrays arp{p};
    for (int x = 0; x < w; x++) arp.topo(x, 1) = ground[x];
    Parameters params;
    params.infiltration_on     = false;
    params.cellsize_n_s_metres = 1000.0;

    wtm::NetworkHierarchy hy = wtm::hierarchy_of_network(
        wtm::network_of_map(w, h, arp.topo.data(), p.cell_area, cover, wtm::Across::CATCHMENT_BOUNDARY));
    wtm::write_hierarchy_to_raster(hy, arp.topo, arp.label, arp.final_label, arp.flowdirs);
    wtm::DepressionHierarchy deps = wtm::records_and_order(std::move(hy));
    // GUARD: the fixture is the case it is for: x = 1 is the depression's sill cell, below its sill at 2.5 m.
    const auto& dep = deps.deps.at(arp.label(1, 1));
    REQUIRE(dep.out_cell == static_cast<decltype(dep.out_cell)>(arp.topo.xy_to_i(1, 1)));
    REQUIRE(dep.out_elev == doctest::Approx(2.5));
    REQUIRE(arp.label(2, 1) == arp.label(1, 1));

    arp.runoff(3, 1) = supplied;   // on the slope above the pond: it runs into it
    dh::FillSpillMerge(params, deps, arp);

    const double held  = std::min(supplied, 2.0);
    const double level = (held + 1.0 + 2.0) / 2.0;   // two cells of equal area: (V + sum of grounds) / 2
    CHECK(arp.wtd(1, 1) == doctest::Approx(level - 1.0).epsilon(1e-9));
    CHECK(arp.wtd(2, 1) == doctest::Approx(level - 2.0).epsilon(1e-9));
    CHECK(arp.wtd(3, 1) <= 0.0);
    CHECK(arp.total_loss_to_ocean == doctest::Approx((supplied - held) * area).epsilon(1e-9));
  }
}

// A CELL THAT FLOWS INTO THE GRID'S FIRST CELL (2026-12-30). With infiltration during flow, MoveWaterIntoPits asked the
// receiver's ADDRESS whether a cell was a pit, and address 0, the first (north-west) cell, is also NO_FLOW. So a cell
// that flows into the first cell was taken for a pit, its water skipped the infiltration of its last leg, and the first
// cell itself was never taken from the queue: what stood in its runoff stayed there.
// (1) The quantity the code touches: where MoveWaterIntoPits sends each cell's runoff (on to the receiver's runoff, with
//     infiltration into arp.wtd on the way; or into its depression; or to the ocean). (2) The quantity read: arp.wtd,
//     arp.runoff and total_loss_to_ocean after FillSpillMerge. (3) The same arrays.
// THE IDENTITY: one landscape in its four mirrorings. Elevations are all different, the cells are squares of one area,
// and the ground is dry enough that no cell saturates, so nothing depends on the order of the cells: the four must
// give the same water, mirrored. Only in one of the four is the receiving corner the cell with address 0.
// Two landscapes, for the ways the hierarchy can give the first cell a giver. A corner cell that has a receiver never
// has a giver: its receiver also touches each cell that touches it, and the flood reached the receiver first
// (dephier/network_hierarchy.hpp: a cell drains to the first neighbor that reaches it). So the corner is a PIT of the
// land, or it is the OCEAN (the sea, a cell without data, an outlet; a land cell whose water leaves by an exit is
// written the same way, label OCEAN and no flow, and is not built here). In both, ground rises away from the corner:
// 2 + u + 0.3 v at u columns and v rows from it.
TEST_CASE("FSM ledger, infiltration on: water that flows into the grid's first cell is routed as into any other cell") {
  constexpr int    w = 6, h = 5;
  constexpr double area = 1.0e6;
  constexpr double dry  = -40.0;   // 10 m x area of space a cell at porosity 0.25: nothing here saturates
  struct Result {
    std::vector<double> wtd;       // by (u, v), the corner's own frame: index u + w v
    double              runoff_left = 0.0, spill = 0.0, dvolume = 0.0;
  };
  for (const bool corner_is_ocean : {false, true})
    for (const float ksat : {0.0f, 1.0e-4f}) {
      CAPTURE(corner_is_ocean);
      CAPTURE(ksat);
      std::vector<Result> results;
      for (const int mirror : {3, 2, 1, 0}) {   // bit 0: east-west, bit 1: north-south. 0 puts the corner at address 0
        CAPTURE(mirror);
        const auto at = [&](const int u, const int v) {   // the raster cell (x, y) of the corner's (u, v)
          return std::pair<int, int>{(mirror & 1) ? w - 1 - u : u, (mirror & 2) ? h - 1 - v : v};
        };
        ArrayPack p;
        p.frame.columns       = w;
        p.frame.rows          = h;
        p.topo                = rd::Array2D<float>(w, h, 0.0f);
        p.porosity            = rd::Array2D<float>(w, h, 0.25f);
        p.wtd                 = rd::Array2D<double>(w, h, dry);
        p.runoff              = rd::Array2D<double>(w, h, 0.0);
        p.infiltration_array  = rd::Array2D<double>(w, h, 0.0);
        p.vert_ksat           = rd::Array2D<float>(w, h, ksat);
        p.slope               = rd::Array2D<float>(w, h, 0.01f);
        p.label               = rd::Array2D<dh::dh_label_t>(w, h, dh::NO_DEP);
        p.final_label         = rd::Array2D<dh::dh_label_t>(w, h, dh::NO_DEP);
        p.flowdirs            = rd::Array2D<rd::flowdir_t>(w, h, rd::NO_FLOW);
        p.cell_area           = std::vector<double>(h, area);
        p.cellsize_e_w_metres = std::vector<double>(h, 1000.0);
        wtm::RasterArrays arp{p};
        Parameters params;
        params.infiltration_on     = true;
        params.cellsize_n_s_metres = 1000.0;
        for (int v = 0; v < h; v++)
          for (int u = 0; u < w; u++) {
            const auto xy = at(u, v);
            arp.topo(xy.first, xy.second) = 2.0f + static_cast<float>(u) + 0.3f * static_cast<float>(v);
          }
        // The one ocean cell: the corner itself, or the corner opposite a pit (the hierarchy needs a way out).
        const auto ocean = corner_is_ocean ? at(0, 0) : at(w - 1, h - 1);
        arp.topo(ocean.first, ocean.second)        = -10.0f;
        arp.wtd(ocean.first, ocean.second)         = 0.0;
        arp.label(ocean.first, ocean.second)       = dh::OCEAN;
        arp.final_label(ocean.first, ocean.second) = dh::OCEAN;
        wtm::DepressionHierarchy deps =
            wtm::hierarchy_of_raster(arp.topo, arp.cell_area, arp.label, arp.final_label, arp.flowdirs);

        // GUARD: the fixture is the case it is for. The corner has no flow direction, each of the three cells that
        // touch it flows into it, and the corner's address is 0 in mirroring 0 and in no other.
        const auto corner = at(0, 0);
        const int  cx = corner.first, cy = corner.second;
        constexpr auto ddx = rd::get_dx_for_topology<rd::Topology::D8>();
        constexpr auto ddy = rd::get_dy_for_topology<rd::Topology::D8>();
        REQUIRE(arp.flowdirs(cx, cy) == rd::NO_FLOW);
        const std::pair<int, int> beside[3] = {{1, 0}, {0, 1}, {1, 1}};
        for (const auto& uv : beside) {
          const auto xy = at(uv.first, uv.second);
          const auto d  = arp.flowdirs(xy.first, xy.second);
          REQUIRE(d != rd::NO_FLOW);
          REQUIRE(xy.first + ddx[d] == cx);
          REQUIRE(xy.second + ddy[d] == cy);
        }
        const auto corner_address = arp.topo.xy_to_i(cx, cy);
        REQUIRE((corner_address == 0) == (mirror == 0));
        if (corner_is_ocean) {
          REQUIRE(arp.label(cx, cy) == dh::OCEAN);
        } else {
          const auto& dep = deps.deps.at(arp.label(cx, cy));
          REQUIRE(dep.pit_cell == static_cast<decltype(dep.pit_cell)>(corner_address));
        }

        // The water: 7 m on the slope, which runs down to the corner, and water on the corner itself (2 m on a pit; 1 m
        // on the ocean cell, which leaves).
        const double on_slope = 7.0, on_corner = corner_is_ocean ? 1.0 : 2.0;
        const auto   slope_cell = at(3, 2);
        arp.runoff(slope_cell.first, slope_cell.second) = on_slope;
        arp.runoff(cx, cy)                              = on_corner;
        const auto volume = [&] {
          double s = 0.0;
          for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) s += (arp.wtd(x, y) > 0.0 ? arp.wtd(x, y) : 0.25 * arp.wtd(x, y)) * area;
          return s;
        };
        const double before = volume();
        dh::FillSpillMerge(params, deps, arp);

        Result r;
        for (int v = 0; v < h; v++)
          for (int u = 0; u < w; u++) {
            const auto xy = at(u, v);
            r.wtd.push_back(arp.wtd(xy.first, xy.second));
            r.runoff_left += arp.runoff(xy.first, xy.second) * area;
          }
        r.spill   = arp.total_loss_to_ocean;
        r.dvolume = volume() - before;
        if (std::getenv("WTM_FIRST_CELL_PRINT"))   // the numbers of the report, on request (every rank prints the same)
          std::printf("FIRSTCELL corner=%s ksat=%g mirror=%d corner_address=%d runoff_left_m3=%.9e spill_m3=%.9e "
                      "dvolume_m3=%.9e wtd_corner_m=%.9e wtd_u1v0_m=%.9e wtd_u0v1_m=%.9e wtd_u1v1_m=%.9e\n",
                      corner_is_ocean ? "ocean" : "pit", static_cast<double>(ksat), mirror,
                      static_cast<int>(corner_address), r.runoff_left, r.spill, r.dvolume, r.wtd[0], r.wtd[1], r.wtd[w],
                      r.wtd[w + 1]);

        // Each mirroring on its own: nothing is left in the runoff, and the ledger closes on all the water handed in.
        CHECK(r.runoff_left == doctest::Approx(0.0));
        CHECK(r.dvolume == doctest::Approx((on_slope + on_corner) * area - r.spill).epsilon(1e-9));
        if (corner_is_ocean) {
          CHECK(r.spill > (on_corner + 6.0) * area);   // the corner's own water, and the slope's but what infiltrates
        } else {
          CHECK(r.spill == doctest::Approx(0.0));
        }
        results.push_back(std::move(r));
      }
      // THE IDENTITY: every mirroring against the first one run (mirroring 3, the corner at the last address).
      for (std::size_t k = 1; k < results.size(); k++) {
        CAPTURE(k);   // results[k] is mirroring 3 - k; the last is the corner at address 0
        CHECK(results[k].spill == doctest::Approx(results[0].spill).epsilon(1e-9));
        for (std::size_t i = 0; i < results[0].wtd.size(); i++) {
          CAPTURE(i);   // u = i % 6, v = i / 6
          CHECK(results[k].wtd[i] == doctest::Approx(results[0].wtd[i]).epsilon(1e-9));
        }
      }
    }
}

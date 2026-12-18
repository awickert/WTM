// Unit tests for UpdateTransientArrays (src/irf.cpp): the per-report interpolation of a transient
// run's inputs between their start and end rasters.
//
// InitialiseBoth sets arp.topo to 0 on ocean and undefined cells. UpdateTransientArrays rewrites
// arp.topo from the rasters on every report, and until 2026-12-18 that put those cells back at their
// raster elevation: a transient run and an equilibrium run then solved different problems
// (tests/transient_fixed_inputs is the model-run check; benchmark/transient_ocean_elevation/README.md
// is the record). These tests read arp.topo directly after the call, which is the array the fix
// writes.
//
// Pure work over the Parameters/ArrayPack structs (no PETSc/MPI/IO); compiled into test_dmda.x and run
// by tests/run_unit_tests.sh. doctest's main lives in test_dmda_gather.cpp.

#include "doctest.h"
#include "irf.hpp"

namespace {

constexpr int kNx = 4, kNy = 3;
constexpr float kUndefRaster = -1.0e9f;   // well below irf.cpp's UNDEF (-1e7), as a nodata raster value is

// A 4 x 3 domain. Cell 0 is ocean, cell 1 is undefined at the START only, cell 2 at the END only;
// the rest is land. Land elevation runs from 100 m (start) to 200 m (end). The ocean cell carries a
// raster elevation of 50 m at both times, which is what a real raster does.
void build(Parameters& p, ArrayPack& a) {
  p.fdepth_a = 200; p.fdepth_b = 150; p.fdepth_fmin = 2;
  p.total_reports = 4;
  const auto f = [](float v) { return richdem::Array2D<float>(kNx, kNy, v); };
  a.topo_start = f(100); a.topo_end = f(200); a.topo = f(100);
  a.land_mask  = f(1);
  a.land_mask(0)  = 0;  a.topo_start(0) = 50;           a.topo_end(0) = 50;
  a.topo_start(1) = kUndefRaster;
  a.topo_end(2)   = kUndefRaster;
  a.slope_start = f(0); a.slope_end = f(0); a.slope = f(0);
  a.precip_start = f(1); a.precip_end = f(3); a.precip = f(1);
  a.runoff_ratio_start = f(0); a.runoff_ratio_end = f(0); a.runoff_ratio = f(0);
  a.evap_start = f(0); a.evap_end = f(0); a.evap = f(0);
  a.open_water_evap_start = f(0); a.open_water_evap_end = f(0); a.open_water_evap = f(0);
  a.winter_temp_start = f(0); a.winter_temp_end = f(0); a.winter_temp = f(0);
  a.fdepth      = richdem::Array2D<double>(kNx, kNy, 0.0);
  a.label       = richdem::Array2D<richdem::dephier::dh_label_t>(kNx, kNy, richdem::dephier::NO_DEP);
  a.final_label = richdem::Array2D<richdem::dephier::dh_label_t>(kNx, kNy, richdem::dephier::NO_DEP);
  a.flowdirs    = richdem::Array2D<richdem::flowdir_t>(kNx, kNy, richdem::NO_FLOW);
}

}  // namespace

TEST_CASE("UpdateTransientArrays: ocean cells stay at sea level on every report") {
  Parameters p; ArrayPack a; build(p, a);
  for (int report = 0; report <= p.total_reports; report++) {
    p.cycles_done = report;
    UpdateTransientArrays(p, a);
    CHECK(a.topo(0) == 0.0f);                                  // not the raster's 50 m
    CHECK(a.label(0) == richdem::dephier::OCEAN);
  }
}

TEST_CASE("UpdateTransientArrays: a cell undefined at either end time stays at 0") {
  Parameters p; ArrayPack a; build(p, a);
  for (int report = 0; report <= p.total_reports; report++) {
    p.cycles_done = report;
    UpdateTransientArrays(p, a);
    CHECK(a.topo(1) == 0.0f);                                  // undefined at the start
    CHECK(a.topo(2) == 0.0f);                                  // undefined at the end
  }
}

TEST_CASE("UpdateTransientArrays: land cells are interpolated linearly between the two rasters") {
  Parameters p; ArrayPack a; build(p, a);
  for (int report = 0; report <= p.total_reports; report++) {
    p.cycles_done = report;
    UpdateTransientArrays(p, a);
    const double f = static_cast<double>(report) / p.total_reports;
    for (int i = 3; i < kNx * kNy; i++) {
      CHECK(a.topo(i) == doctest::Approx(100.0 + 100.0 * f));
      CHECK(a.precip(i) == doctest::Approx(1.0 + 2.0 * f));
    }
  }
}

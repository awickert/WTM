#include <cstdlib>
#include "resolved_config.hpp"
#include "resolve_defaults.hpp"
#include "fill_spill_merge.hpp"
#include "git_version.hpp"  // baked-in git commit + clean/dirty state (provenance)
#include "irf.hpp"
#include "coupling_snapshot.hpp"
#include "neighbor_heads.hpp"   // a cell's head against its neighbors'
#include "et_access_ramp.hpp"  // A(wtd), the ET extinction ramp (#137)
#include "recharge_build.hpp"   // build_cell, et_eff_depth: one cell of the recharge build (wtm::split_rain)
#include "transient_groundwater.hpp"
#include "lake_evaporation.hpp"
#include "restart.hpp"   // the state a run carries from step to step, saved so a run can continue
#include "carried_state.hpp"   // the carried-state table: what a step hands to the next, iterated by the snapshot
#include "tr_bdf2_coefficients.hpp"  // trbdf2::SkimDebit: the skim debit, per stage
#include "extended_fsm.hpp"
#include "extended_fsm_from_hierarchy.hpp"
#include "network_of_study_area.hpp"   // model: fully_coupled: how the surface water runs, over the cells the model has
#include "extended_fsm_parts.hpp"  // model: fully_coupled: the lakes the solve follows, read off the depression hierarchy
#include "owner_map.hpp"           // parallel.layout: regions: the cells of each rank from a raster
#include "study_area.hpp"          // the mask, and the cells outside the study area
#include "raster_arrays.hpp"       // rank 0's fields as rasters, for hierarchy_of_raster
#include "raster_fields.hpp"       // from the files to the fields, and back
#include "share_cell_list.hpp"     // the list of cells, the same on every rank
#include "rank_cut.hpp"            // parallel.rank_cut: land: the grid cut among the ranks by its land cells
#include "update_effective_storativity.hpp"  // per-cycle pure-water-depth metric (S*Δwtd)

#include "CreateSNES.cpp"
#include "fill_vectors.cpp"

#include <fmt/core.h>
#include <petscdm.h>
#include <petscdmda.h>
#include <petscerror.h>
#include <petscsnes.h>
#include <richdem/common/timer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>

#include <yaml-cpp/yaml.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <unistd.h>  // gethostname (provenance)

static void warn_if_padded_inputs(const ArrayPack& arp);   // defined beside FlowPlacement, below

// Defined below, next to the config bridge it belongs with; declared here because the cycle loop
// calls it after the first cycle.
static void check_unconsumed_wtm_options();


namespace dh = richdem::dephier;
namespace rd = richdem;

constexpr double seconds_in_a_year = 31536000.;

// Snapshot output filename: report number _ elapsed simulated years, underscore-separated (e.g.
// "<prefix>000000015_1yr.tif"). The report index keeps the files uniquely ordered; the year is the
// physically meaningful label (essential for transient runs, informative for spin-up progress).
//
// THE YEAR IS REPORTED, NOT PREDICTED, and that is the whole point of this helper.
//
// It used to be `cycles_done * report_seconds`, which asserts that every report spans exactly the
// nominal report duration. That holds under `fixed` by construction, and under `adaptive`, which is
// CLAMPED to the report span -- there the controller varies the sub-step, not the report. It does NOT
// hold under `mode: ramp`, the Newton path's pseudo-transient continuation, which config_sequentially_coupled.yaml
// documents as UNCLAMPED: it grows the step on solve-ease and nothing holds it to a report boundary.
//
// MEASURED (examples/island_equilibrium, newton/ramp, spectral, run to equilibrium): the derived
// label said 1140 yr where the model's own clock said 37670.6 yr -- a factor of 33. The filename is
// the ONLY time label a raster carries, so anyone opening "<prefix>_15yr.tif" from two solvers and
// comparing them was comparing different times without being told.
//
// The model already sums the true value: transient_groundwater.cpp does
// `params.elapsed_time_s += user_context.deltat`, commented "TRUE elapsed time: summed, never
// derived". So the label now reports that number instead of recomputing it from an assumption about
// how the step behaved. A label computed by anything other than the code that did the work can
// disagree with it, and here it did.
//
// Both filename builders below go through this, so they cannot drift apart -- they carried identical
// copies of the wrong expression, and fixing one would have left the other lying.
static double snapshot_years(const Parameters& params) {
  return params.elapsed_time_s / seconds_in_a_year;
}

static std::string snapshot_filename(const Parameters& params) {
  return fmt::format("{}{:09}_{:.0f}yr.tif", params.outfile_prefix, params.cycles_done,
                     snapshot_years(params));
}

// THE POST-GROUNDWATER SNAPSHOT, and the reason it is a SEPARATE FILE rather than a second band or a
// replacement. It carries the table after the groundwater solve and before FillSpillMerge, matched
// step-for-step with the ordinary snapshot beside it. The two answer different questions and must never
// be mistaken for one another:
//     <prefix><n>_<T>yr.tif          the model's answer   -> an error against it is the WTM ERROR
//     <prefix>postgw_<n>_<T>yr.tif   the solve's answer   -> ... the POST-GROUNDWATER ERROR
// The `postgw_` infix sits AFTER the user's prefix and before the index, so a glob for the ordinary
// snapshots (`<prefix>0*.tif`) cannot match it -- the two sets stay separable by pattern alone, which is
// what stops a test picking up the wrong one and reporting a plausible number.
static std::string post_groundwater_filename(const Parameters& params) {
  return fmt::format("{}postgw_{:09}_{:.0f}yr.tif", params.outfile_prefix, params.cycles_done,
                     snapshot_years(params));
}

std::string get_current_time_and_date_as_str() {
  const auto now       = std::chrono::system_clock::now();
  const auto in_time_t = std::chrono::system_clock::to_time_t(now);

  std::stringstream ss;
  ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d %H:%M:%S");
  return ss.str();
}

static constexpr char help[] = "trying petsc method to solve the problem using Newton";

// A LAND CELL'S WORK IN A RANK'S PASS OVER ITS CELLS, counted in cells outside the mask (parallel.rank_cut: work).
// A MEASURED RATIO (2026-12-24), on the Minneopa run to equilibrium: the seconds of the ranks' passes fitted to
// a x land cells + b x cells outside the mask, when the pass computed each row from its first
// land cell to its last: a / b = 31.9 at 16 ranks, 25.3 and 28.2 at 64 (by cut 24.4 to 36.3; results.txt, section
// 50), and 23.6 at 16, 27.4 at 64 (section 52). Measured as cuts on one build, a land cell as 30 and as 14 gave
// slowest passes that could not be told apart (16 ranks 9.559 and 9.582 s; 64 ranks 2.540 and 2.556 s; section
// 52), so the weight is the ratio, rounded. It was 14 until then, the ratio measured before the pass skipped
// the cells outside each row's stretch (13.8 to one; section 47). Since 2026-12-25 the pass goes over the land cells
// alone, and the ratio has not been measured again. It is one case's, and it moves with what a
// land cell's residual does (the evaporation law, the lakes); the cut it gives moves little with it.
constexpr unsigned char kLandCellWork = 30;
// The weight of every cell for the cut: under `land`, 1 on land and 0 elsewhere; under `work`, kLandCellWork and 1.
static std::vector<unsigned char> rank_cut_weights(const ArrayPack& arp, const std::size_t cells, const bool work) {
  std::vector<unsigned char> w(cells);
  for (std::size_t c = 0; c < cells; c++)
    w[c] = arp.land_mask.data()[c] != 0 ? (work ? kLandCellWork : static_cast<unsigned char>(1)) : static_cast<unsigned char>(work ? 1 : 0);
  return w;
}

// parallel.rank_cut: land | work. THE CUT IS MADE HERE, ON RANK 0, BEFORE THE DMDA EXISTS: the mask is read into the
// ArrayPack on rank 0 before make_rectangle_layout makes the DMDA (it always was), so nothing had to be reordered. Rank
// 0 works out the columns' widths and the rows' heights (src/rank_cut.hpp, the one place they are computed)
// and sends them to every rank; make_rectangle_layout hands them to DMDACreate2d. Under `equal` nothing is done here
// and PETSc cuts the grid as it always has.
// THE SHAPE (how many columns and rows of rectangles): PETSc's own options -da_processors_x and
// -da_processors_y fix it under any cut. Left alone, these cuts take the shape whose fullest rectangle holds
// the least (rank_cut.hpp), where the equal cut takes PETSc's squarish one.
static void choose_rank_cut(Parameters& params, const ArrayPack& arp) {
  params.rank_cut_lx.clear(); params.rank_cut_ly.clear();
  if (params.rank_cut == "equal") return;
  const std::string key = "parallel.rank_cut: " + params.rank_cut;
  PetscMPIInt rank, nranks;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
  PetscInt  px = 0, py = 0;
  PetscBool px_set = PETSC_FALSE, py_set = PETSC_FALSE;
  PetscOptionsGetInt(nullptr, nullptr, "-da_processors_x", &px, &px_set);
  PetscOptionsGetInt(nullptr, nullptr, "-da_processors_y", &py, &py_set);
  const int nx = params.ncells_x, ny = params.ncells_y;
  const int least = static_cast<int>(kStencilWidth);
  // What cannot be cut is refused here, on every rank alike (each has the grid's size and the options).
  const bool given = px_set || py_set;
  const int  gm = !given ? 0 : px_set ? static_cast<int>(px) : (py > 0 ? nranks / static_cast<int>(py) : 0);
  const int  gn = !given ? 0 : py_set ? static_cast<int>(py) : (px > 0 ? nranks / static_cast<int>(px) : 0);
  if (given && (gm < 1 || gn < 1 || gm * gn != nranks))
    throw std::runtime_error(fmt::format("{}: -da_processors_x and -da_processors_y ask for {} columns "
                                         "by {} rows of rectangles, which is not the {} ranks of this run", key, gm, gn, nranks));
  if (given ? (gm * least > nx || gn * least > ny) : wtm::rank_shapes(nx, ny, nranks, least).empty())
    throw std::runtime_error(fmt::format("{}: {} ranks{} cannot each hold a rectangle at least {} cell(s) wide "
                                         "of a grid of {} by {} cells", key, nranks,
                                         given ? fmt::format(" as {} columns by {} rows", gm, gn) : std::string(), least, nx, ny));
  int shape[2] = {0, 0};
  if (rank == 0) {
    const bool                       work   = params.rank_cut == "work";
    const std::vector<unsigned char> weight = rank_cut_weights(arp, static_cast<std::size_t>(nx) * ny, work);
    wtm::RankCut cut;
    std::string  shapes;
    if (given) {
      cut    = wtm::balanced_cut(weight, nx, ny, gm, gn, least);
      shapes = "given by -da_processors_x / -da_processors_y";
    } else {
      std::vector<wtm::RankShapeTried> tried;
      cut = wtm::balanced_cut(weight, nx, ny, static_cast<int>(nranks), least, &tried);
      shapes = "the shape with the least of:";
      for (const auto& t : tried) shapes += fmt::format(" {} by {}: {};", t.m, t.n, t.fullest);
    }
    PetscPrintf(PETSC_COMM_WORLD, "rank cut: %s: the %s in the fullest rectangle, %s\n", params.rank_cut.c_str(),
                work ? fmt::format("work (a land cell {}, any other 1)", static_cast<int>(kLandCellWork)).c_str() : "land cells",
                shapes.c_str());
    params.rank_cut_lx = cut.lx; params.rank_cut_ly = cut.ly;
    shape[0] = cut.m; shape[1] = cut.n;
  }
  MPI_Bcast(shape, 2, MPI_INT, 0, PETSC_COMM_WORLD);
  params.rank_cut_lx.resize(static_cast<std::size_t>(shape[0]));
  params.rank_cut_ly.resize(static_cast<std::size_t>(shape[1]));
  MPI_Bcast(params.rank_cut_lx.data(), shape[0], MPI_INT, 0, PETSC_COMM_WORLD);
  MPI_Bcast(params.rank_cut_ly.data(), shape[1], MPI_INT, 0, PETSC_COMM_WORLD);
}

// THE CUT THE RUN HAS, under any setting, read back from the DMDA: its shape, the widths and heights, and the
// land cells and the work of the rectangles (summed by the function the cut itself uses), so that a run says
// how uneven its ranks are. One line, rank 0.
static void report_rank_cut(const Parameters& params, const ArrayPack& arp, AppCtx& user_context) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  if (rank != 0) return;
  PetscInt M, N, m, n;
  DMDAGetInfo(user_context.da, nullptr, &M, &N, nullptr, &m, &n, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  const PetscInt *lx, *ly;
  DMDAGetOwnershipRanges(user_context.da, &lx, &ly, nullptr);
  const std::vector<int> wx(lx, lx + m), wy(ly, ly + n);
  const std::size_t cells = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  const auto   count = wtm::rank_loads(rank_cut_weights(arp, cells, false), static_cast<int>(M), static_cast<int>(N), wx, wy);
  const auto   work  = wtm::rank_loads(rank_cut_weights(arp, cells, true), static_cast<int>(M), static_cast<int>(N), wx, wy);
  const long   most = *std::max_element(count.begin(), count.end()), fewest = *std::min_element(count.begin(), count.end());
  const double mean = static_cast<double>(std::accumulate(count.begin(), count.end(), 0L)) / static_cast<double>(count.size());
  const double work_most = static_cast<double>(*std::max_element(work.begin(), work.end()));
  const double work_mean = static_cast<double>(std::accumulate(work.begin(), work.end(), 0L)) / static_cast<double>(work.size());
  std::string  widths, heights;
  for (const int w : wx) widths += fmt::format(" {}", w);
  for (const int h : wy) heights += fmt::format(" {}", h);
  PetscPrintf(PETSC_COMM_WORLD,
              "rank cut: %s (parallel.rank_cut): %d columns by %d rows of rectangles; land cells in a rank: most %ld, mean %.1f, "
              "fewest %ld; most / mean %.3f; work (a land cell %d, any other 1): most / mean %.3f; widths%s; heights%s\n",
              params.rank_cut.c_str(), static_cast<int>(m), static_cast<int>(n), most, mean, fewest,
              mean > 0.0 ? static_cast<double>(most) / mean : 0.0, static_cast<int>(kLandCellWork),
              work_mean > 0.0 ? work_most / work_mean : 0.0, widths.c_str(), heights.c_str());
}

// The same for ranks that hold regions. One line, rank 0.
static void report_regions(const Parameters& params, const wtm::Layout& layout) {
  PetscMPIInt nranks;
  MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
  const long mine = layout.own();
  long       most = 0, fewest = 0, all = 0;
  MPI_Reduce(&mine, &most, 1, MPI_LONG, MPI_MAX, 0, PETSC_COMM_WORLD);
  MPI_Reduce(&mine, &fewest, 1, MPI_LONG, MPI_MIN, 0, PETSC_COMM_WORLD);
  MPI_Reduce(&mine, &all, 1, MPI_LONG, MPI_SUM, 0, PETSC_COMM_WORLD);
  const double mean = static_cast<double>(all) / static_cast<double>(nranks);
  PetscPrintf(PETSC_COMM_WORLD,
              "rank cut: %s (parallel.%s) from %s; land cells in a rank: most %ld, mean %.1f, fewest %ld; most / mean %.3f; "
              "parallel.rank_cut is not used\n",
              Parameters::kRegions, Parameters::kLayoutKey, params.owner_map.empty() ? "no owner map (one rank)" : params.owner_map.c_str(),
              most, mean, fewest,
              mean > 0.0 ? static_cast<double>(most) / mean : 0.0);
}

// WHICH CELLS EACH RANK HOLDS, decided here and nowhere else.
static void make_layout(Parameters& params, const ArrayPack& arp, AppCtx& user_context) {
  if (params.regions()) {
    // They fix the shape of a cut into rectangles, which this run does not have.
    for (const char* option : {"-da_processors_x", "-da_processors_y"}) {
      PetscBool given = PETSC_FALSE;
      PetscOptionsHasName(nullptr, nullptr, option, &given);
      if (given) throw std::runtime_error(fmt::format("{} cuts the grid into rectangles, which parallel.{}: {} does not have",
                                                      option, Parameters::kLayoutKey, Parameters::kRegions));
    }
    PetscMPIInt nranks;
    MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
    if (nranks > 1 && params.owner_map.empty())
      throw std::runtime_error(fmt::format(
          "config: parallel.{}: {} on more than one rank needs parallel.{}, the raster that says which rank has each land cell "
          "(benchmark/region_partition/partition.py writes one)",
          Parameters::kLayoutKey, Parameters::kRegions, Parameters::kOwnerMapKey));
    user_context.layout = arp.cells ? wtm::layout_from_owner_map(PETSC_COMM_WORLD, params.owner_map, params.ncells_y,
                                                                 params.ncells_x, *arp.cells)
                                    : wtm::layout_from_owner_map(PETSC_COMM_WORLD, params.owner_map, params.ncells_y,
                                                                 params.ncells_x, arp.land_mask.data());
    report_regions(params, *user_context.layout);
    return;
  }
  choose_rank_cut(params, arp);
  make_rectangle_layout(user_context, params);
  report_rank_cut(params, arp, user_context);
}

// THE RUN'S CELLS ARE THE MASK'S LAND CELLS AND NO OTHERS (parallel.layout: regions under model: fully_coupled). The mask is
// read and still a raster; the list is made of it and given to every rank, and from here on rank 0's fields have one value
// for each cell of the list. An edge of the list is a coast where the mask has sea, and a catchment boundary everywhere
// else, the raster's own border included: beyond it the inputs say nothing of the ground, and parameters.cpp takes no other
// boundaries.land for such a run. Where the mask has an outlet (2), the edge towards it is an OUTLET at the outlet's ground,
// read here from the starting topography, once: in a transient run the outlets keep these levels.
static void list_the_cells(const Parameters& params, ArrayPack& arp) {
  const wtm::RowGeometry by_row(arp);
  const auto list = [&] {
    const auto cover = [&](const std::int64_t k) { return cover_of(arp, static_cast<std::size_t>(k)); };
    if (!has_outlet(arp))
      return wtm::CellList::from_raster(params.ncells_y, params.ncells_x, cover, by_row, params.land_edge);
    const std::string             path = params.run_type == "test" ? params.get_path("topography")
                                                                   : params.get_path(params.time_start, "topography");
    const richdem::Array2D<float> topo(path);
    wtm::require_frame_size(arp.frame, topo.width(), topo.height(), "the topography " + path);
    return wtm::CellList::from_raster(params.ncells_y, params.ncells_x, cover, by_row, params.land_edge,
                                      [&](const std::int64_t k) -> double {
                                        const float z = topo.data()[k];
                                        if (!(z > params.UNDEF))
                                          throw std::runtime_error("the outlet at row " + std::to_string(k / params.ncells_x) +
                                                                   ", column " + std::to_string(k % params.ncells_x) +
                                                                   " of the mask has no defined ground in " + path +
                                                                   ", and its ground is its water level.");
                                        return z;
                                      });
  };
  arp.cells = std::make_shared<const wtm::CellList>(wtm::share_cell_list(PETSC_COMM_WORLD, list, by_row));
  PetscPrintf(PETSC_COMM_WORLD, "cells: the run holds the %lld land cells of the mask, of the %lld places of the raster\n",
              static_cast<long long>(arp.cells->cells()),
              static_cast<long long>(params.ncells_x) * static_cast<long long>(params.ncells_y));
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  if (rank != 0) return;
  arp.land_mask = wtm::of_the_cells(arp, arp.land_mask.data());
  arp.outside_study_area.clear();   // no cell of the list is outside
  arp.outside_study_area.shrink_to_fit();
}

void initialise(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  resolve_defaults(params);
  std::ofstream textfile(params.textfilename, std::ios_base::app);
  // Text file to save outputs of how much is changing and
  // min and max wtd at various times

  // Load the ArrayPack on rank 0 only, so its arrays are never
  // allocated on non-root ranks (the memory win: 2f-C). ncells_x/y are set from
  // the topography on rank 0 and broadcast to all ranks (the DMDA needs
  // them everywhere). cell_size_area computes only 1-D Class-C arrays and runs
  // on all ranks. InitialiseBoth (labels/runoff/etc. for FSM) and arp.check
  // (size checks) are rank-0 only. See DISTRIBUTED_ARP_DESIGN.md.
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);

  // Provenance: record which code produced this run -- the git commit + clean/dirty state baked into the
  // binary at build time. Printed on rank 0; a dirty tree is flagged loudly (results are not reproducible
  // from the hash alone). Referencing these accessors also keeps git_version in the linked binary.
  if (rank == 0) {
    std::cout << "c WTM git commit         = " << wtm_git_commit() << " (" << wtm_git_state() << ")"
              << std::endl;
    if (wtm_git_dirty())
      std::cerr << "WARNING: this WTM binary was built from a DIRTY git tree; its results are not "
                   "reproducible from the commit hash alone."
                << std::endl;
  }

  // Taper 2/3: read -wtm_evap_taper / -wtm_extinction now, BEFORE the initial recharge (InitialiseBoth
  // below), so its explicit recharge sees the same flags as the per-cycle path. update() re-reads them
  // (idempotent). Warn once (rank 0) about configurations other than the blessed smooth transition.
  FanDarcyGroundwater::read_evap_taper_options(params);
  if (rank == 0)
    FanDarcyGroundwater::warn_taper_configuration(params);

  // The per-cycle recharge is distributed across ranks except when FSM is on AND
  // infiltration_on is set (then it stays on the serial rank-0 path, because the
  // cell-crossing runoff it produces feeds FSM; see benchmark/DISTRIBUTED_ARP_DESIGN.md).
  // Warn once so the user is not surprised that this configuration is slower than an
  // infiltration_on 0 run at high rank counts. The groundwater solve itself still runs
  // in parallel; only the recharge step is serial here.
  if (rank == 0 && params.fsm_on && params.infiltration_on) {
    std::cerr << "WARNING: infiltration_on is set with FSM on -- the per-cycle recharge runs on "
                 "the serial (rank-0) path and is NOT parallel-accelerated. Expect slower per-cycle "
                 "times at high MPI-rank counts than an equivalent infiltration_on 0 run. The "
                 "groundwater solve is still parallel." << std::endl;
  }

  if (params.run_type != "transient" && params.run_type != "equilibrium" && params.run_type != "test" && params.run_type != "bvp")
    throw std::runtime_error("That was not a recognised run type! Please choose transient or equilibrium. (The BVP is "
                             "a model of its own: model: bvp.)");
  textfile << "Initialise " << params.run_type << std::endl;

  // The grid's size and geometry from the topography's raster (#124), read on rank 0 and broadcast, so that all ranks build
  // the same 1-D Class-C geometry.
  if (rank == 0) ReadFrame(params, arp);
  MPI_Bcast(&params.ncells_x, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  MPI_Bcast(&params.ncells_y, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  if (rank == 0) derive_grid_geometry(params, arp);
  MPI_Bcast(&params.ns_deg_per_cell, 1, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
  MPI_Bcast(&params.ew_deg_per_cell, 1, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
  MPI_Bcast(&params.southern_edge, 1, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
  cell_size_area(params, arp);
  textfile << "computed distances, areas, and latitudes" << std::endl;

  // The mask says which cells there are. After the list every field is read onto it.
  if (rank == 0) ReadMask(params, arp);
  if (params.cells_in_a_list()) list_the_cells(params, arp);
  if (rank == 0) {
    if (params.run_type == "transient") InitialiseTransient(params, arp);
    else if (params.run_type == "equilibrium" || params.run_type == "bvp") InitialiseEquilibrium(params, arp);   // model: bvp: the same inputs
    else InitialiseTest(params, arp);
    if (params.run_type != "test") {
      InitialiseBoth(params, arp);
      if (!arp.cells) warn_if_padded_inputs(arp);   // after it: it reads horizontal_ksat
    }
  }

  if (rank == 0)
    arp.check();

  make_layout(params, arp, user_context);   // needs the mask, which rank 0 has read by now
  InitialiseSNES(user_context, params);

  // model: fully_coupled: the storage law with the surface taper (update_effective_storativity.hpp). Set
  // here, before any stored water is counted, so that the budget's baseline uses the law the run uses.
  g_surface_taper = params.evaporation_path;
  // evaporation.extinction.shape: the shape of the depth ramp (et_access_ramp.hpp), likewise set before use.
  wtm::g_depth_ramp = params.depth_ramp_line ? wtm::DepthRamp::line : wtm::DepthRamp::curve;
  // Budget baseline at t=0, before a single step is taken. See CaptureInitialStoredVolume (irf.cpp).
  // NOT for a run continued from a snapshot: its baseline includes the water in transit, which is read with the
  // rest of the snapshot's state at the first report (continue_books_from_restart). Taking it here, from the water
  // table alone, is what left such a run's books short of that water (benchmark/minneopa/restart_transit_design.md).
  if (!wtm::RestartFile::is_restart(params.start_table_path)) {
    CaptureInitialStoredVolume(params, arp);
    PetscPrintf(PETSC_COMM_WORLD, "budget baseline: %.17g m3 stored at the start of the run (the starting water table)\n",
                params.stored_volume_initial);
  }

  // Print column headings to textfile to match data that will be printed after each time step.
  textfile << "Cycles_done Total_wtd_change Change_in_GW_only Change_in_SW_only absolute_value_total_wtd_change "
              "abs_change_in_GW abs_change_in_SW change_in_infiltration total_recharge_added total_loss_to_ocean "
              "sum_of_water_tables total_surface_removed total_ocean_outflow "
              "stored_volume ocean_loss_closing budget_residual exact_budget_residual total_evap_removed "
              "recharge_direct runoff_to_surface elapsed_time_s solves_done rejects_done "
              // Columns 24-25: the per-cycle change in WATER VOLUME. APPENDED, so every existing index
              // stays put. The head column 5 (absolute_value_total_wtd_change) is kept beside them --
              // it is still what a reader wants when asking "how far did the TABLE move", and the two
              // together are the head-vs-volume contrast the suite now measures in.
              "abs_change_volume_max abs_change_volume_rms "
              // Column 26: the #105 off-map ghost flux under boundaries.land: neumann_toposlope,
              // signed + for INFLOW. Reported because the model BOOKS it as a mass source: an
              // unreported source term can only be checked through a residual that might be
              // cancelling it against another error. With a column, the null case is directly
              // assertable -- flat ground, or an ocean-ringed domain, must read exactly 0.
              "boundary_inflow_gw "
              // Column 27: the DEBIT side of the infiltration-excess channel -- the volume taken OUT
              // of the recharge grid for it. Column 20 (runoff_to_surface) is the DEPOSIT side. The
              // debit-once-per-parcel invariant says the two are equal, and tests/runoff_split
              // asserts exactly that. APPENDED, so every existing index stays put.
              "infiltration_excess_debited "
              // Column 28: the coupling passes actually TAKEN, summed over accepted steps. The
              // counter existed and NOTHING read it -- parameters.hpp claimed it was "Reported so the
              // COST of iterating is visible in the run rather than inferred", which it was not.
              //
              // WHY IT HAS TO BE THIS QUANTITY and not the solver-call count the suites had been
              // using: a solver call is spent on a REJECTED step too, so on an adaptive run the call
              // count mixes passes with rejects and the pass cap changes both. This column counts the
              // decision the lag-chain guard actually makes (WTM.cpp, `if
              // (!params.coupling_prev_step_consumed_delta) passes = 1;`), so passes/step is readable
              // directly instead of being inferred from a proxy. APPENDED, so every existing index
              // stays put.
              "coupling_passes_total "
              // Column 29: the water the table of record does not show, which stored_volume includes: what
              // the leveling of the table sent over a sill and the next step's solve will shed, and, under
              // surface_water.remove_after_step, the owed water the deletion took from the table and the next
              // step still delivers (ArrayPack::water_in_transit). APPENDED, so every existing index stays put.
              "water_in_transit "
              // Column 30: the water surface_water.remove_after_step took out of the model, a loss of the
              // books (ArrayPack::total_removed_after_step). APPENDED.
              "total_removed_after_step "
              // Column 31: the surface water that left over a catchment boundary; total_loss_to_ocean is what went
              // to the sea (ArrayPack::total_loss_over_boundary, total_shed_over_boundary). APPENDED.
              "total_loss_over_boundary "
              // Column 32: the ET not applied where a cell's precipitation cannot meet it, the part of that deficit the
              // extinction-depth taper turns off below ground (ArrayPack, same name; model: fully_coupled). Not water and
              // in no balance. APPENDED. Named by Andy, 2026-12-27.
              "total_et_not_applied_in_local_water_deficit "
           << std::endl;
  textfile.close();
}

// Distributed recharge for fsm-off runs. Computes the per-cell recharge over each
// rank's OWNED cells, reading forcing from the DMDA-distributed vecs and the water
// table from the distributed carrier (starting_wtd), writing rech_source and (evap
// mode 0) zeroing surface water in starting_wtd. This is the same computation the
// serial rank-0 loop in update() does, but with no full-grid work and no arp -- so
// the O(N) serial recharge is removed at scale. It also writes the runoff
// (runoff_ratio*rech) into the distributed infiltration_excess_dist_vec carrier; the caller gathers that
// to rank-0 arp.runoff for the next FSM when runoff_ratio_on (else it stays 0 and FSM's
// own cleanup keeps arp.runoff at 0). The caller (update()) gates this via
// distribute_recharge and, when fsm is on, resyncs starting_wtd from post-FSM arp.wtd
// first. Used for fsm-off and for fsm-on with infiltration off. See DISTRIBUTED_ARP_DESIGN.md.
//
// Forcing is read into float locals so the arithmetic is bit-identical to the arp
// (float) loop: the surface-water branch subtracts precip-open_water_evap in float;
// the below-surface branch subtracts in double via the explicit cast -- exactly as there.
//
// et_eff_depth, BuiltCell and build_cell: src/recharge_build.hpp (moved 2026-12-26, so the unit tests reach the split).
using wtm::BuiltCell;
using wtm::build_cell;
using wtm::et_eff_depth;


static void distributed_recharge(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto precip          = layout.read_own(user_context.precip_vec);
  const auto evap            = layout.read_own(user_context.evap_vec);
  const auto open_water_evap = layout.read_own(user_context.open_water_evap_vec);
  const auto runoff_ratio    = layout.read_own(user_context.runoff_ratio_vec);
  const auto mask            = layout.read_own(user_context.mask);
  const auto rech            = layout.write_own(user_context.rech_source);
  const auto et_eff          = layout.write_own(user_context.et_eff_vec);
  const auto inf_excess      = layout.write_own(user_context.infiltration_excess_dist_vec);
  const auto start_wtd       = layout.read_own(user_context.starting_wtd);
  const auto porosity        = layout.read_own(user_context.porosity_vec);

  // Taper 2: when the smooth ET->open-water transition is on, evaporation is the implicit E_eff in
  // the solve, so the explicit recharge here is just the precip source (runoff still partitions it).
  // ★ WHERE IS ET APPLIED? ONE PREDICATE, and gating on taper 2 alone would be a mass error (#137).
  // The build either nets ET into the forcing itself, or hands over bare precipitation because ET is
  // applied somewhere else. "Somewhere else" now has TWO forms:
  //    method: implicit_sink            ET is an implicit sink inside the solve's residual
  //    method: iterated (#137)     ET_eff = ET_input * A(wtd) is a term in the coupling's recharge
  //                                grid, updated once per pass alongside the skim and FSM
  // Gating on the first alone would let the build net ET while the iterated term removed it again --
  // the same water evaporated twice. The two are values of one key, evaporation.method (parameters.cpp), so
  // this is an OR over alternatives that cannot both be true, not a precedence.
  const bool et_applied_elsewhere = FanDarcyGroundwater::evap_taper_on() || params.et_iterated || params.evaporation_path;
  // ET_eff's two constants, hoisted so the loop body reads as arithmetic rather than lookups.
  const bool   et_iter = params.et_iterated;
  const double d_ext   = params.extinction_depth;
  const bool          integrated = params.evaporation_path;   // which model's split (wtm::split_rain)
  const wtm::RunoffOf runoff_of  = params.runoff_of;          // surface_water.runoff_ratio_of
  const bool          taper_deficit = params.taper_deficit;   // extinction.acts_on: deficit (the July rule)
  // THE STEP'S ACTUAL dt. See build_step_recharge's note: the grid is a depth for THIS step.
  const double dt_step = user_context.deltat;
  // THE DEBIT, accumulated under a REDUCTION rather than straight into the arp accumulator: this loop
  // is omp-parallel, so a shared += is a race. Volume, so it carries the cell area.
  double debit_vol = 0.0;
  double et_vol    = 0.0;   // ET_eff's volume this step; same reduction discipline as the debit
#pragma omp parallel for default(none) \
    shared(layout, faces, dt_step, precip, evap, open_water_evap, runoff_ratio, mask, rech, et_eff, inf_excess, \
           start_wtd, porosity, et_applied_elsewhere, et_iter, d_ext, integrated, runoff_of, taper_deficit) \
    reduction(+ : debit_vol, et_vol)
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    // The DMDA vecs hold double(float) values scattered from the (float) arp
    // arrays, so narrowing back to float is lossless and recovers the exact arp
    // operands -- required to reproduce the arp loop's float arithmetic bit-for-bit.
    const float precip_f = static_cast<float>(precip[c]);
    const float evap_f   = static_cast<float>(evap[c]);
    const float owe_f    = static_cast<float>(open_water_evap[c]);
    const float rratio_f = static_cast<float>(runoff_ratio[c]);

    // TAPER OFF. Two decisions that used to be one (#130): the EVAPORATION rule (in build_cell) is the
    // taper's, the DISPOSAL is not decided here. This comment used to name a `discard` collector that
    // deleted standing water; that collector is gone, and the deletion is now
    // surface_water.remove_after_step, once per accepted step in take_step, booked in
    // total_surface_removed. Otherwise the collector and FSM manage the water. See the serial twin in
    // build_step_recharge.
    //
    // ★ ET_eff, SUBTRACTED IN build_cell -- BEFORE the runoff split and BEFORE the solve that produces the
    // skim (#137, Andy 2026-10-03: "ET_eff should be prescribed before the skim", and "the runoff
    // ratio must then be applied to P-ET_eff"). The chain is
    //     P  ->  - ET_eff  ->  x r  ->  solve  ->  - skim  ->  + FSM
    // and it is physical: evaporation claims its water before anything can saturate and be shed.
    //
    //     ET_eff(w) = ET_input * A(w)
    //
    // A is the extinction ramp (src/et_access_ramp.hpp): 1 at/above the surface, C2 quintic, 0 at
    // -d_ext. That is the LAND rate, and it applies wherever the table is at or below the surface.
    // Where water STANDS above it (wtd > 0) the level is open_water_evaporation instead (Andy,
    // 2026-12-10; et_eff_depth above). The name stays ET_eff, not E_eff (Andy's naming, to stop the
    // ramped land term being conflated with taper 2's blended E_eff).
    //
    // THE RAMP IS WHAT BOUNDS THE DRAWDOWN. As a cell deepens A -> 0, so the net source -> +P: pure
    // recharge, and a falling table recovers on its own. Without it an arid cell mines the aquifer
    // indefinitely, and lateral inflow cannot be relied on to stop it, because transmissivity decays
    // exponentially with depth -- inflow can die faster than the demand.
    //
    // EVALUATED HERE AT starting_wtd, the table the step begins from -- and then UPDATED ON EVERY
    // FURTHER COUPLING PASS from that pass's solved table, at the same pace as the skim and FSM (Andy,
    // 2026-10-03). The update is update_et_eff_for_next_pass, below; it moves the grid by the CHANGE in
    // the level, never by the level, because subtracting a level once per pass would multiply it by
    // the pass count. At iterations: 1 there is no further pass and this value is the step's ET_eff.
    //
    // THE LEVEL IS RECORDED, in et_eff_vec, ASSIGNED here on every cell so it can never carry a
    // previous step's value. It is what the exact budget adds back to the solve's source and what the
    // column-19 booking below adds back to the grid: ET is booked as its OWN outflow (col 18), so the
    // input side must be counted GROSS of it -- the same footing taper 2 has, where the source is bare
    // precipitation and ET is a sink. Without that, the budget subtracts the same water twice.
    //
    // LAND CELLS ONLY. An ocean cell is a Dirichlet boundary: the solve never reads its source, so ET
    // "removed" there leaves nothing and must not be booked. It was, until 2026-12-10, and on a fixture
    // whose evaporation raster covers the ocean ring that alone left the exact budget open by the ring's
    // ET (5.642e+08 of 2.617e+09 booked). The budget's add-back and the column-19 booking both skip
    // mask == 0, so this keeps the three on the same cells.
    const BuiltCell built = build_cell(precip_f, evap_f, owe_f, rratio_f, start_wtd[c],
                                       mask[c] != 0, et_applied_elsewhere, et_iter, d_ext, dt_step,
                                       porosity[c], integrated, runoff_of, taper_deficit);
    rech[c]       = built.rech;
    et_eff[c]     = built.et_eff;
    inf_excess[c] = built.ie;
    et_vol    += built.et_eff * faces.area(c);
    // If there is positive recharge, some of it may run off: built.ie, held in infiltration_excess_dist_vec so the
    // caller can gather it to rank-0 arp.runoff for the next FSM when runoff_ratio_on. NOT booked into col
    // 20 here: infiltration_excess_dist_vec holds the NOMINAL depth; both the DELIVERY to FillSpillMerge and the
    // col-20 booking happen together at the handoff (gather_infiltration_excess_to_zero), scaled by the dt
    // the step actually took. Booking at preparation and delivering at the handoff would let the
    // diagnostic and the physics disagree. The DEBIT is booked here, as col 27.
    debit_vol += built.ie * faces.area(c);
  }

  arp.total_infiltration_excess_debited += debit_vol;   // owned cells only, so a per-rank partial
  // ET_eff IS BOOKED, which is the half of #129 that was missing: under the taper-off netting the ET
  // applied was invisible, so the column read 0.00e+00 while evaporation ran. As an explicit term it
  // has an explicit total. Per-rank partial, reduced in PrintValues like the others.
  arp.total_evap_removed += et_vol;
}

// What one per-pass ET_eff update moved, as this rank's partial sums. VOLUMES (depth x area), signed as
// the change in the LEVEL: et_vol > 0 means more ET than the pass before. l1 and max are per-cell DEPTH
// diagnostics for the trace, which is where the design's required check -- does ET_eff change between
// passes at all? -- is read.
struct EtPassChange {
  double et_vol  = 0.0;   // sum (L_new - L_old) * area
  double ie_vol  = 0.0;   // sum (IE_new - IE_old) * area
  double level   = 0.0;   // sum L_old * area: the ET the pass just solved actually integrated
  double l1      = 0.0;   // sum |L_new - L_old|, depth
  double max_abs = 0.0;   // max |L_new - L_old|, depth
  // The split rule, checked on the levels the grid now carries, read back from the two ARRAYS after the
  // update, max over land. ONE-SIDED since the routed share became once-per-step:
  //   ie_gap   how far IE sits BELOW r * max(0, P*dt - L). Exactly 0: the split always rises with a
  //            falling ET_eff.
  //   ie_held  how far IE sits ABOVE it. Nonzero where ET_eff rose after the share was routed; routed
  //            water cannot be recalled, so the level is held for the rest of the step.
  double ie_gap  = 0.0;
  double ie_held = 0.0;
};

// THE GRAPH DIRECTS FLOW, NOT A STEP (2026-12-18; benchmark/FLOW_DIRECTED_ROUTING_DESIGN.md).
//
// Under routing: continuous, FillSpillMerge used to settle in ONE INSTANT per step how much each
// depression keeps, from the room it had at that instant, and send the rest on. A lake leaks through
// the whole step, so a leaky lake could never be given more than one instant's room per step and the
// settled water table depended on the step size: on Corsica 4.7 m at the worst cell for a 1-yr step
// against 0.25 yr, 17.3 m for 5 yr, with the budget closing throughout
// (benchmark/corsica_validation/README.md).
//
// Now each coupling pass asks FillSpillMerge for the WHOLE STEP'S PLACEMENT. It is offered all the
// surface water the step has produced so far, on the table as it would stand had none of this
// step's placements been delivered. A lake that leaked what it was given shows room for it again
// and keeps more of the offer. The grid receives the CHANGE in the placement, and the passes repeat
// until it stops changing. FillSpillMerge itself is untouched: it still levels and merges lakes.
// Measured on Corsica: 5-yr against 1-yr step 15.67 m -> 2.6e-03 m; adaptive against fixed from a
// cold start 0.90 m -> 6.2e-03 m; 1 rank against 4 ranks 7.3e-02 m -> 2.8e-06 m.
//
// The state below lives on rank 0, where FillSpillMerge runs. All arrays are row-major like arp.wtd.
struct FlowPlacement {
  std::vector<double> P;        // the placement the grid currently carries, this step (m of water)
  std::vector<double> offer;    // surface water produced so far this step, where it arose (m)
  std::vector<double> base;     // the table FillSpillMerge was run on: the solve's, less P
  std::vector<double> owed;     // the latest change in P, which no solve has delivered yet
  std::vector<double> pending;  // the latest whole-step placement: the next step's starting guess
  std::vector<double> guess;    // the last ACCEPTED step's placement
  std::vector<double> report;   // the solve's table with the owed water on it: the table of record
  std::vector<double> stage;    // the lake ceiling FillSpillMerge's last call left (m above the land surface)
  std::vector<double> stage_acc, stage_acc_prev;   // ...at the end of the last two ACCEPTED steps
  double pending_dt = 0.0, guess_dt = 0.0;   // the step lengths those two were worked out for
  double ocean0     = 0.0;      // total_loss_to_ocean before this step booked anything
  double boundary0  = 0.0;      // ...and total_loss_over_boundary
  bool   commit     = false;    // the last attempt was accepted: pending becomes the guess
  // The largest change at one cell that the last accepted step's second pass found (m of water);
  // < 0: not known. The pass rule's forecast reads it (take_step).
  double second_pass_change = -1.0;
  // ...and its FIRST pass (model: fully_coupled, where pass 1 is measured; take_step). Forecasts only
  // whether the next step's first pass is solved in full; it decides nothing about passes.
  double first_pass_change = -1.0;
  // For the secant step between passes (accelerate_placement): what each cell kept through the
  // pass just solved (the placement on the grid less the surface water that arose there), and
  // through the one before it, with what FillSpillMerge then asked to add (`owed` is the latest).
  std::vector<double> x_now, x_prev, g_prev, trust;
  // Skim that the pass just solved gave back to cells it had left below their ceiling (take_step,
  // THE SKIM CAN BE GIVEN BACK), m of water; empty when no cell was given any. No solve has
  // delivered it yet, so it is owed like `owed`.
  std::vector<double> returned;
  bool   have_prev  = false;
  // This run was started from a snapshot that carries the state (src/restart.hpp), so its first step is not a first
  // step: there is no initial condition to dispose of, and the passes iterate from the start.
  bool   continued  = false;
};
static FlowPlacement g_flow;

// DEPRECATED INPUT LAYOUT: a ring of masked cells at elevation 0 around the data, with high land
// standing directly beside it. Older WTM inputs were padded that way. A masked cell is ocean, held
// at sea level, so the ring drains the land beside it: on Esquibel the cells along it stood up to
// 450 m below where a no-flow edge leaves them (benchmark/esquibel/divides). Real ocean around an
// island looks the same except that a coast is low, so the test is height: the whole grid edge is
// masked at elevation exactly 0, and land higher than PADDING_HIGH_M touches a masked cell at
// elevation exactly 0 that conducts (horizontal_ksat > 0; a cell with none passes no water and is
// how a domain cut along drainage divides marks its outside). The height is a choice (Andy agreed
// to the warning on 2026-12-19). Measured on Esquibel: the padded inputs have 738 such cells above
// 100 m, the highest at 892 m; the same data cut along drainage divides has 20 real coastal cells
// between 100 and 165 m. 200 m separates the two there. Higher sea cliffs will trip it, and the
// message says so. The ocean's own elevation is 0 once the inputs are read, so a real coast and
// a padding ring cannot be told apart by the masked cell itself.
// Rank 0, once, at startup. It changes nothing in the run.
static void warn_if_padded_inputs(const ArrayPack& arp) {
  constexpr double PADDING_HIGH_M = 200.0;
  const int nx = arp.frame.columns, ny = arp.frame.rows;
  if (nx < 3 || ny < 3) return;
  const auto at        = [&](int x, int y) { return static_cast<std::size_t>(y) * nx + x; };
  const auto ring_cell = [&](int x, int y) {   // a cell outside the study area drains nothing
    return cover_of(arp, at(x, y)) == wtm::SEA && arp.topo(at(x, y)) == 0.0;
  };
  long   n = 0;
  double highest = 0.0;
  const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
  for (int y = 1; y < ny - 1; y++)
    for (int x = 1; x < nx - 1; x++) {
      if (arp.land_mask(at(x, y)) == 0 || !(arp.topo(at(x, y)) > PADDING_HIGH_M)) continue;
      for (int k = 0; k < 4; k++)
        if (ring_cell(x + dx[k], y + dy[k]) && arp.ksat(at(x + dx[k], y + dy[k])) > 0.0) {
          n++; highest = std::max(highest, static_cast<double>(arp.topo(at(x, y)))); break;
        }
    }
  if (n == 0) return;
  std::cerr << "DEPRECATION WARNING: these inputs look padded. The whole grid edge is masked at elevation 0, and "
            << n << " land cells higher than " << PADDING_HIGH_M << " m (the highest at " << highest
            << " m) touch a masked cell at elevation 0. A masked cell is ocean, held at sea level, so such a "
               "ring drains the land beside it. Padding the data this way is deprecated. Either cut the domain "
               "along drainage divides and give the cells outside it no data in the mask, which makes the edge "
               "a no-flow boundary, or let the land reach the grid edge and choose "
               "boundaries.land. If these cells really are sea cliffs higher than "
            << PADDING_HIGH_M << " m, nothing is wrong and this can be ignored." << std::endl;
}

// model: fully_coupled: HOW SURFACE WATER RUNS, AND WHERE IT STANDS. Rank 0. Made from the surface network of the model's
// cells (src/network_of_study_area.hpp), by cell number, on a list of cells and on a full raster alike:
//   hierarchy   the depressions, the leaf each cell drains to, and how water leaves the model from a depression's sill
//               (wtm::hierarchy_of_network). The raster's hierarchy (wtm::hierarchy_of_raster) is model: sequentially_coupled's,
//               but where the mask has an outlet, where it takes this same network (build_depressions).
//   leaves_by   how the water of each cell leaves in the end: to the sea or over a catchment boundary.
//   g_lakeset   the lakes the solve follows (src/extended_fsm_from_hierarchy.hpp).
// Rebuilt whenever the topography is (topography and the evaporation rasters move together in a transient run). The
// solve reads the last two through AppCtx::lakes and AppCtx::leaves_by.
struct SurfaceDrainage {
  wtm::NetworkHierarchy      hierarchy;
  std::vector<wtm::ExitKind> leaves_by;
};
static SurfaceDrainage  g_drainage;
static wtm::ExtendedFsm g_lakeset;

// WHERE THE MASK HAS AN OUTLET (study_area.hpp): the outlets beside the land, each with its level, and the water that will
// stand against the closed outline, from the hierarchy `h` just made of the model's cells. The depressions that hold a
// cell touching the closed outline, when they are full, are those whose water stands against it before it spills on
// towards an outlet or the coast; of nested ones the outermost is counted. Rank 0. Says nothing where there is no outlet.
static void report_outlets_and_ponding(const Parameters& params, const ArrayPack& arp, const wtm::NetworkHierarchy& h) {
  namespace dh = richdem::dephier;
  std::map<std::pair<int, int>, double> outlets;   // by column and row: the level (m)
  std::vector<std::size_t>              touching;  // the land cells beside the closed outline
  if (arp.cells) {
    for (const wtm::CellList::Edges& e : arp.cells->parts().edges) {
      const auto p      = arp.cells->place(e.cell);
      bool       closed = false;
      for (std::size_t k = 0; k < wtm::WAYS.size(); k++) {
        if (e.kind[k] == wtm::Across::OUTLET) outlets[{p.x + wtm::WAYS[k].dx, p.y + wtm::WAYS[k].dy}] = e.level[k];
        closed = closed || e.kind[k] == wtm::Across::CATCHMENT_BOUNDARY;
      }
      if (closed) touching.push_back(static_cast<std::size_t>(e.cell));
    }
  } else {
    const int  nx = arp.frame.columns, ny = arp.frame.rows;
    const auto at = [&](const int x, const int y) { return static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x); };
    for (int y = 0; y < ny; y++)
      for (int x = 0; x < nx; x++) {
        const std::size_t c = at(x, y);
        if (is_outlet_cell(arp, c)) outlets[{x, y}] = arp.topo.data()[c];
        if (arp.land_mask.data()[c] == 0) continue;
        bool closed = false;
        for (const wtm::Way way : wtm::WAYS) {
          const int bx = x + way.dx, by = y + way.dy;
          if (bx < 0 || bx >= nx || by < 0 || by >= ny) closed = closed || params.land_edge == wtm::Across::CATCHMENT_BOUNDARY;
          else closed = closed || (wtm::is_outside(cover_of(arp, at(bx, by))) && !is_outlet_cell(arp, at(bx, by)));
        }
        if (closed) touching.push_back(c);
      }
  }
  if (outlets.empty()) return;
  double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
  for (const auto& [place, level] : outlets) { lowest = std::min(lowest, level); highest = std::max(highest, level); }
  PetscPrintf(PETSC_COMM_WORLD, "outlets: %zu outlet cells beside the land, at levels %.3f to %.3f m (their own ground)\n",
              outlets.size(), lowest, highest);

  const auto name = [&](const std::size_t c) {
    if (arp.cells) return arp.cells->name(static_cast<std::int64_t>(c));
    return wtm::at_row_and_column(static_cast<std::int64_t>(c / static_cast<std::size_t>(arp.frame.columns)),
                                  static_cast<std::int64_t>(c % static_cast<std::size_t>(arp.frame.columns)));
  };
  std::set<dh::dh_label_t> holding;
  std::size_t              standing = 0, deepest_at = 0;
  double                   deepest  = 0.0;
  for (const std::size_t c : touching) {
    const dh::dh_label_t d = h.final_label[c];
    if (d == dh::OCEAN || d == dh::NO_DEP) continue;
    standing++;
    holding.insert(d);
    const double depth = static_cast<double>(h.deps[d].out_elev) - arp.topo.data()[c];
    if (depth > deepest) { deepest = depth; deepest_at = c; }
  }
  // The outermost of nested depressions: one whose parent, up to the ocean, is also in the set is inside it.
  std::vector<dh::dh_label_t> outermost;
  for (const dh::dh_label_t d : holding) {
    bool inside = false;
    for (dh::dh_label_t up = d; !inside && !h.deps[up].ocean_parent && h.deps[up].parent != dh::NO_PARENT && h.deps[up].parent != dh::OCEAN;) {
      up     = h.deps[up].parent;
      inside = holding.count(up) > 0;
    }
    if (!inside) outermost.push_back(d);
  }
  // The lowest ground of a depression is its lowest leaf's pit: a depression formed by merging has no pit of its own.
  const auto lowest_pit = [&](const dh::dh_label_t d) {
    double                      low = std::numeric_limits<double>::infinity();
    std::vector<dh::dh_label_t> open{d};
    while (!open.empty()) {
      const auto& dep = h.deps[open.back()];
      open.pop_back();
      if (dep.lchild == dh::NO_VALUE && dep.rchild == dh::NO_VALUE) low = std::min(low, static_cast<double>(dep.pit_elev));
      if (dep.lchild != dh::NO_VALUE) open.push_back(dep.lchild);
      if (dep.rchild != dh::NO_VALUE) open.push_back(dep.rchild);
    }
    return low;
  };
  double volume = 0.0, largest = 0.0, depth_of_largest = 0.0;
  for (const dh::dh_label_t d : outermost) {
    volume += h.deps[d].dep_vol;
    if (h.deps[d].dep_vol > largest) {
      largest          = h.deps[d].dep_vol;
      depth_of_largest = static_cast<double>(h.deps[d].out_elev) - lowest_pit(d);
    }
  }
  PetscPrintf(PETSC_COMM_WORLD, "closed outline: %zu land cells touch it, and %zu of them stand in a depression\n", touching.size(),
              standing);
  if (standing > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "closed outline: water ponds against it in %zu depressions before they spill: %.6g m3 in all, the largest "
                "%.6g m3 and %.3f m deep at its pit; at the outline it stands up to %.3f m deep, %s, when they are full\n",
                outermost.size(), volume, largest, depth_of_largest, deepest, name(deepest_at).c_str());
}

// HOW MANY LAND CELLS DRAIN WHICH WAY, from each cell's way out (wtm::cells_leave_by), and with what the water that leaves
// through an outlet is booked: `outlet_booked_with` finishes the sentence "what leaves through an outlet is booked ...".
// Rank 0.
static void report_ways_out(const ArrayPack& arp, const std::vector<wtm::ExitKind>& leaves_by, const char* outlet_booked_with) {
  size_t to_sea = 0, over_boundary = 0, through_outlet = 0;
  for (size_t k = 0; k < leaves_by.size(); k++) {
    if (arp.land_mask.data()[k] == 0) continue;
    const wtm::ExitKind by = leaves_by[k];
    (by == wtm::ExitKind::OUTLET ? through_outlet : wtm::booked_over_boundary(by) ? over_boundary : to_sea)++;
  }
  if (through_outlet == 0)
    PetscPrintf(PETSC_COMM_WORLD, "surface water: %zu land cells drain to the sea and %zu over a catchment boundary\n", to_sea,
                over_boundary);
  else
    PetscPrintf(PETSC_COMM_WORLD,
                "surface water: %zu land cells drain through an outlet, %zu to the sea and %zu over a catchment boundary; what "
                "leaves through an outlet is booked %s\n",
                through_outlet, to_sea, over_boundary, outlet_booked_with);
}

// THE SURFACE NETWORK OF THE STUDY AREA (src/network_of_study_area.hpp): of the model's cells, a list or a full raster,
// cut off by the outline the groundwater has, with an exit at each outlet at its own ground and the rest of the outline
// closed where the mask has one. Rank 0.
static wtm::SurfaceNetwork network_of_the_study_area(const Parameters& params, const ArrayPack& arp) {
  if (arp.cells) return wtm::network_of_list(*arp.cells, arp.topo.values());
  return wtm::network_of_map(arp.frame.columns, arp.frame.rows, arp.topo.data(), arp.cell_area,
                             [&](const size_t c) { return cover_of(arp, c); }, params.land_edge);
}

static void build_lake_set(const Parameters& params, const ArrayPack& arp, AppCtx& user_context) {
  const size_t n = arp.topo.size();
  g_drainage.hierarchy = wtm::hierarchy_of_network(network_of_the_study_area(params, arp));
  g_drainage.leaves_by = wtm::cells_leave_by(g_drainage.hierarchy);
  g_lakeset = wtm::ExtendedFsm{};
  g_lakeset.z.resize(n); g_lakeset.area.resize(n); g_lakeset.porosity.resize(n);
  g_lakeset.open.resize(n); g_lakeset.land.resize(n); g_lakeset.precip.resize(n);
  for (size_t k = 0; k < n; k++) {
    g_lakeset.z[k]        = arp.topo.data()[k];
    g_lakeset.area[k]     = arp.area_of(k);
    g_lakeset.porosity[k] = arp.porosity.data()[k];
    g_lakeset.open[k]     = static_cast<double>(arp.open_water_evap.data()[k]) / seconds_in_a_year;
    g_lakeset.land[k]     = static_cast<double>(arp.evap.data()[k]) / seconds_in_a_year;
    // the cell path's met share (wtm::split_rain under surface_water.runoff_ratio_of), the P of wtm::land_rate
    g_lakeset.precip[k]   = wtm::split_rain(static_cast<double>(arp.precip.data()[k]) / seconds_in_a_year, g_lakeset.land[k],
                                            static_cast<double>(arp.runoff_ratio.data()[k]), params.runoff_of).met;
  }
  const wtm::HierarchyCounts made = wtm::lakes_from_hierarchy(
      g_drainage.hierarchy.deps, g_drainage.hierarchy.filling_order, g_drainage.hierarchy.label.data(),
      [&](const size_t c) { return arp.land_mask.data()[c] != 0; }, g_lakeset);
  user_context.lakes     = &g_lakeset;
  user_context.leaves_by = &g_drainage.leaves_by;
  user_context.lakes_version++;
  PetscPrintf(PETSC_COMM_WORLD, "%s\n", made.said().c_str());
  report_ways_out(arp, g_drainage.leaves_by, "with what leaves over a catchment boundary");
  report_outlets_and_ponding(params, arp, g_drainage.hierarchy);
}

// The depressions, of the model that runs: the raster's hierarchy in `deps`, which the fully coupled model leaves empty, or
// g_drainage and the lakes. Rank 0.
//
// MODEL: SEQUENTIALLY_COUPLED WITH AN OUTLET (2026-12-27) takes the fully coupled model's network of the study area, so that its
// surface water meets the outline the groundwater meets: an exit at each outlet, at the outlet's own ground, and the
// rest of the outline closed, water standing against it until it spills towards an outlet or the coast. Its hierarchy
// is written into the raster's arrays as the raster's own is, and FillSpillMerge runs on it unchanged: a land cell whose
// water leaves by an outlet is labeled OCEAN with no flow, as a cell beside the sea is, so what leaves through an outlet
// is booked where all this model's surface water that leaves is booked, in total_loss_to_ocean (run log column 10).
// Without an outlet the hierarchy is the raster's as before (hierarchy_of_raster), the cells outside the study area
// with the sea, so that every run without one is unchanged.
static void build_depressions(const Parameters& params, ArrayPack& arp, wtm::DepressionHierarchy& deps,
                              AppCtx& user_context) {
  if (params.lake_path) {
    build_lake_set(params, arp, user_context);
    return;
  }
  wtm::RasterArrays raster(arp);
  if (!has_outlet(arp)) {
    deps = wtm::hierarchy_of_raster(raster.topo, arp.cell_area, raster.label, raster.final_label, raster.flowdirs);
    return;
  }
  wtm::NetworkHierarchy h = wtm::hierarchy_of_network(network_of_the_study_area(params, arp));
  wtm::write_hierarchy_to_raster(h, raster.topo, raster.label, raster.final_label, raster.flowdirs);
  report_ways_out(arp, wtm::cells_leave_by(h), "with the loss to the ocean (model: sequentially_coupled books all its surface water that leaves there)");
  report_outlets_and_ponding(params, arp, h);
  deps = wtm::records_and_order(std::move(h));
}

// MOVE THE SURFACE WATER BETWEEN SOLVES (model: sequentially_coupled): arp.runoff and the water standing in arp.wtd run down to
// the depressions, fill them, spill from one to the next, and leave the model, by FillSpillMerge on the hierarchy
// build_depressions wrote into the raster's arrays. Rank 0. arp.wtd becomes the table afterwards, arp.runoff keeps only what was negative and not covered by
// standing water, and what leaves is booked by the way it goes. The fullness census (fsm_n_*) is this call's. Where a
// comment of this file says FillSpillMerge, it is this call.
//
// It is the one door to serial FillSpillMerge: the coupling's call, the leveling of the table of record
// (level_table_of_record), the leveling of a supplied table (level_supplied_table) and a restart's check all come
// through here. So its seconds are counted here, into g_fsm_seconds, and update() prints what a report added.
// model: fully_coupled never comes here (2026-12-26): its surface water is moved by the extended FSM in the solve, and a
// supplied table is taken up by the extended FSM too (take_up_supplied_table).
static double g_fsm_seconds = 0.0;   // rank 0: wall seconds in serial FillSpillMerge, every call, since the start
static void move_surface_water(Parameters& params, wtm::DepressionHierarchy& deps, ArrayPack& arp) {
  richdem::Timer fsm_timer;
  fsm_timer.start();
  dh::FillSpillMerge(params, deps, arp);
  g_fsm_seconds += fsm_timer.lap();
}

// THE LAKE CEILING OF EVERY CELL (AppCtx::lake_stage: how deep water may stand on it), from the depth of standing
// water FillSpillMerge's table has there, on rank 0. A cell with a ceiling above the ground holds a lake as far as the
// solve is concerned, and evaporates as open water. FillSpillMerge's table can say so of a cell that no lake can stand
// on: it moves its water down the slopes in volumes, and a rounding of one is left on the way, 9.8e-14 m deep on one
// rank count and none on the next. With model: fully_coupled the depressions the solve follows say where a lake may be,
// so a cell that none of them holds has the ground as its ceiling. (One such cell of tests/landscapes/chain, for one
// step: 2.3e-4 of the run's evaporation.) Collective.
static void set_lake_ceiling(const Parameters& params, AppCtx& user_context, std::vector<double> standing) {
  if (params.lake_path && user_context.lakes)
    for (size_t k = 0; k < standing.size(); k++)   // empty but on rank 0, which has the lakes
      if (!user_context.lakes->may_hold_a_lake(k)) standing[k] = 0.0;
  user_context.layout->from_zero(standing.data(), user_context.lake_stage);
}

// EACH LAKE CELL'S EVAPORATION, CARRIED TO THE NEXT STEP as a fraction between the land rate (0) and
// the open-water rate (1); NaN where the cell was in no lake or was left dry. Rank 0. The lake
// equation (src/lake_evaporation.hpp) writes `pending` whenever it runs; an accepted step makes it
// `frac`, and the next step's build starts its lake cells there instead of at the either-or rule.
// Without it every step began with the either-or rule and was put right only after its first pass
// (a correction of 1.5 m at a cell on tests/marginal_lake; 1e-10 m with it). A step that takes ONE
// coupling pass does not use it; see the call.
struct LakeCarry {
  std::vector<double> frac, pending;
};
static LakeCarry g_lake;

// The lake equation for every lake, on rank 0 (see update_et_eff_for_next_pass for what it is for).
// Collective: every rank must call it. Returns, on rank 0, the evaporation over the step per cell
// (row-major, NaN where the cell is in no lake); empty elsewhere. Also records each lake cell's
// fraction between the land and open-water rates in g_lake.pending, for the next step's build.
//   lake cell     FillSpillMerge left it ponded (the ceiling record), or the pass just solved
//                 charged it more than the land rate
//   its budget    standing water + water still owed + evaporation charged
//   its deficit   empty pore space under it, counted only if the lake reaches the cell
static std::vector<double> solve_lake_rates(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                            const double dt_step, const double d_ext) {
  std::vector<double> charged;
  user_context.layout->to_zero(user_context.et_eff_vec, charged);
  PetscMPIInt rank0;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank0);
  std::vector<double> answer;
  if (rank0 != 0) return answer;
  const size_t n   = arp.topo.size();
  const double NaN = std::numeric_limits<double>::quiet_NaN();
  answer.assign(n, NaN);
  g_lake.pending.assign(n, NaN);
  if (g_flow.stage.size() != n || g_flow.owed.size() != n) return answer;
  std::vector<char>          in_lake(n, 0);
  std::vector<wtm::LakeCell> cell(n);
  const auto* wsolved = arp.wtd_mid.data();     // the table the pass just solved
  const auto* por     = arp.porosity.data();
  for (size_t k = 0; k < n; k++) {
    if (arp.land_mask(k) == 0) continue;
    const double open = static_cast<double>(arp.open_water_evap(k)) / seconds_in_a_year * dt_step;
    const double land = static_cast<double>(arp.evap(k)) / seconds_in_a_year * dt_step;
    if (!(g_flow.stage[k] > 0.0 || charged[k] > land * (1.0 + 1e-9) + 1e-14)) continue;
    if (!(open > land)) continue;              // no switch to resolve where the two rates agree
    in_lake[k] = 1;
    // Standing water goes to the budget; empty pore space is the cell's deficit, charged to the
    // lake only if the lake reaches the cell (src/lake_evaporation.hpp).
    const double above = storedVolume(wsolved[k], por[k]) - storedVolume(0.0, por[k]);
    cell[k] = {k, static_cast<double>(arp.topo(k)), arp.area_of(k), open, land,
               std::max(0.0, above) + g_flow.owed[k] + charged[k], std::max(0.0, -above)};
  }
  if (arp.cells) {
    const wtm::CellList& list = *arp.cells;
    const auto around = [&](const size_t k, const auto& visit) {
      const auto at = list.place(static_cast<std::int64_t>(k));
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
          if (const std::int64_t m = list.at(at.x + dx, at.y + dy); m >= 0) visit(static_cast<size_t>(m));
    };
    answer = wtm::solve_lakes(n, around, in_lake, cell);
  } else {
    answer = wtm::solve_lakes_on_grid(params.ncells_x, params.ncells_y, in_lake, cell);
  }
  for (size_t k = 0; k < n; k++) {
    if (!in_lake[k]) continue;
    if (answer[k] <= cell[k].land * (1.0 + 1e-12)) {
      // Left ABOVE the level: it is land. The land rate, reduced with depth like any other cell.
      // (Its met share as et_eff_depth takes it: none under extinction.acts_on: all, split_rain's under acts_on: deficit.)
      const double met = params.taper_deficit
                             ? wtm::split_rain(static_cast<double>(arp.precip(k)) / seconds_in_a_year * dt_step, 0.0,
                                               static_cast<float>(arp.runoff_ratio(k)), params.runoff_of).met
                             : 0.0;
      answer[k] = wtm::land_rate(cell[k].land, met).at(wtm::depthRamp(std::min(static_cast<double>(wsolved[k]), 0.0), d_ext, por[k]));
    } else {
      g_lake.pending[k] = std::min(1.0, (answer[k] - cell[k].land) / (cell[k].open - cell[k].land));
    }
  }
  return answer;
}

// START THIS STEP'S LAKE CELLS AT THE RATE THE LAKE EQUATION LAST GAVE THEM (see LakeCarry). The build
// has just set every cell by the either-or rule; a lake cell with a carried fraction is moved to
// land + fraction x (open - land), and the recharge grid, the runoff split and the three bookings
// the build made follow, exactly as update_et_eff_for_next_pass does at the end of a pass. Nothing
// has been routed yet this step, so the split is retaken by its rule, up or down. Collective.
static void apply_carried_lake_rates(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  PetscMPIInt rank0;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank0);
  const size_t ncells = arp.topo.size();   // rank 0's
  int have = (rank0 == 0 && g_lake.frac.size() == ncells) ? 1 : 0;
  MPI_Bcast(&have, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  if (!have) return;
  user_context.layout->from_zero(g_lake.frac.data(), user_context.wtd_global);
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto frac            = layout.read_own(user_context.wtd_global);
  const auto precip          = layout.read_own(user_context.precip_vec);
  const auto evap            = layout.read_own(user_context.evap_vec);
  const auto open_water_evap = layout.read_own(user_context.open_water_evap_vec);
  const auto runoff_ratio    = layout.read_own(user_context.runoff_ratio_vec);
  const auto mask            = layout.read_own(user_context.mask);
  const auto rech            = layout.write_own(user_context.rech_source);
  const auto et_eff          = layout.write_own(user_context.et_eff_vec);
  const auto inf_excess      = layout.write_own(user_context.infiltration_excess_dist_vec);
  const double dt_step = user_context.deltat;   // the dt the build just used
  double et_vol = 0.0, ie_vol = 0.0;
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (mask[c] == 0 || std::isnan(frac[c])) continue;
    const float precip_f = static_cast<float>(precip[c]);   // as the build reads them
    const float evap_f   = static_cast<float>(evap[c]);
    const float owe_f    = static_cast<float>(open_water_evap[c]);
    const float rratio_f = static_cast<float>(runoff_ratio[c]);
    const double open  = static_cast<double>(owe_f) / seconds_in_a_year * dt_step;
    const double land  = static_cast<double>(evap_f) / seconds_in_a_year * dt_step;
    const double l_old = et_eff[c];
    const double l_new = land + frac[c] * (open - land);
    const double ie_old = inf_excess[c];
    const double ie_new = wtm::split_rain(precip_f / seconds_in_a_year * dt_step, l_new, rratio_f, params.runoff_of).runoff;
    rech[c] += (l_old - l_new) + (ie_old - ie_new);
    et_eff[c]     = l_new;
    inf_excess[c] = ie_new;
    et_vol += (l_new - l_old) * faces.area(c);
    ie_vol += (ie_new - ie_old) * faces.area(c);
  }
  arp.total_evap_removed                += et_vol;   // the build's bookings, moved with the level
  arp.total_infiltration_excess_debited += ie_vol;
  arp.total_recharge_direct             -= ie_vol;
}

// ★ ET_eff PER COUPLING PASS (#137, benchmark/ET_EFF_DESIGN.md sec 5-6). Called at the END of a pass, after
// FillSpillMerge, when another pass may follow -- the same point at which the skim and FSM legs update the
// recharge grid, so all four terms of
//     recharge = P - ET_eff - infiltration_excess - saturation_excess + FSM
// are resolved at ONE pace (Andy, 2026-10-03: "ET_eff(w) is just like skim and FSM: it cannot be known until
// a prior pass is complete and is iterated over").
//
// A IS EVALUATED AT THE TABLE THIS PASS SOLVED. starting_wtd holds it now, and only now: the restore at the
// top of the next pass rolls it back to the step's start. Under `continuous` the coupling leaves starting_wtd
// as the solved, pre-FillSpillMerge table -- the same table the NEXT STEP's build will read if this pass
// turns out to be the last, so per-pass and per-step evaluate A at the same kind of state.
//
// ET_eff IS A LEVEL, NOT AN INCREMENT, and that is the trap this function exists to avoid. The skim is a
// per-pass increment (zero_sink() clears it each pass, so `rech_source -= skim` is right as written). ET_eff is
// the step's total ET depth. So the grid receives the CHANGE in its post-split forcing,
//     F(L) = (P*dt - L) - IE(L),     IE(L) = r * (P*dt - L)  where P*dt - L > 0, else 0
//     rech_source += F(L_new) - F(L_old) = (L_old - L_new) + (IE_old - IE_new)
// and et_eff_vec / infiltration_excess_dist_vec are ASSIGNED the new levels. Those two arrays are therefore always
// the levels the grid carries -- one meaning each, one lifetime -- and the next pass's handoff to FillSpillMerge
// deposits the new infiltration excess, so the deposit stays equal to the debit (tests/runoff_split's ONE_DEBIT).
//
// THE RUNOFF SPLIT MOVES WITH IT, because r acts on P - ET_eff (Andy). That is the consequence the design
// accepted in sec 5: the infiltration-excess split becomes an iterated term too.
//
// THE BOOKINGS ARE NOT TOUCHED HERE. The scalar accumulators are rolled back to their post-build values at the
// top of every later pass, so they need the CUMULATIVE change since the build, applied after that restore --
// not this pass's increment, which the restore would wipe or a second application would double. The caller
// holds the running sums and applies them (take_step). If no pass follows, nothing applies them, which is
// right: no solve integrated this pass's change. The changed arrays are then rebuilt from scratch by the next
// step's build, so nothing computed here reaches the next step -- in particular it is NOT in coupling_handoff.
//
// dt IS THE STEP'S, user_context.step.dt -- the dt this step's build used. user_context.deltat is no longer that
// number by now: an accepted solve under adaptive dt replaces it with the NEXT step's proposal.
//
// LAND CELLS ONLY, like the build. An ocean cell carries no ET_eff, so its split cannot change.
static EtPassChange update_et_eff_for_next_pass(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const double d_ext   = params.extinction_depth;
  const double dt_step = user_context.step.dt;
  // ONE EQUATION PER LAKE (src/lake_evaporation.hpp; benchmark/marginal_lake_evaporation/README.md).
  // Chosen cell by cell, the open-water rate was charged for a whole step on lake-edge cells that
  // held centimeters of water; they dried, were called land, stayed wet, and were called open water
  // again, so a lake at a 1-yr step saw-toothed by 0.4 m for ever (GitHub issue 6's bowl). Each lake
  // is now solved as one unknown, its level, from its own budget for the step, and its cells get
  // rates that are consistent with one another: open water below the level, land above it, and a
  // partial rate on the cells the level sits on. Worked out on rank 0, where the whole table and
  // FillSpillMerge's record live, and scattered; a cell in no lake keeps the rule below.
  //   lake cell     FillSpillMerge left it ponded (the ceiling record), or the pass just solved
  //                 charged it more than the land rate
  //   its budget    stored water above "exactly at the surface" + water still owed + evaporation charged
  // BEFORE THE VIEWS BELOW: it gathers et_eff_vec, which this pass's loop writes.
  const bool lake_rule = params.fsm_coupling_continuous && params.fsm_on;
  wtm::OwnView<const double> lake_rate;   // per cell: the lake's answer, or NaN; empty without the rule
  if (lake_rule) {
    const std::vector<double> answer = solve_lake_rates(params, arp, user_context, dt_step, d_ext);
    user_context.layout->from_zero(answer.data(), user_context.wtd_global);
    lake_rate = layout.read_own(user_context.wtd_global);
  }
  const auto precip          = layout.read_own(user_context.precip_vec);
  const auto evap            = layout.read_own(user_context.evap_vec);
  const auto open_water_evap = layout.read_own(user_context.open_water_evap_vec);
  const auto runoff_ratio    = layout.read_own(user_context.runoff_ratio_vec);
  const auto mask            = layout.read_own(user_context.mask);
  const auto rech            = layout.write_own(user_context.rech_source);
  const auto et_eff          = layout.write_own(user_context.et_eff_vec);
  const auto inf_excess      = layout.write_own(user_context.infiltration_excess_dist_vec);
  const auto start_wtd       = layout.read_own(user_context.starting_wtd);
  const auto porosity        = layout.read_own(user_context.porosity_vec);
  double et_vol = 0.0, ie_vol = 0.0, level = 0.0, l1 = 0.0, max_abs = 0.0, ie_gap = 0.0, ie_held = 0.0;
  const wtm::RunoffOf runoff_of = params.runoff_of;   // surface_water.runoff_ratio_of (wtm::split_rain)
  const bool          taper_deficit = params.taper_deficit;   // extinction.acts_on: deficit (the July rule)
  // Same reduction discipline as the build: this loop is omp-parallel, so no shared +=.
#pragma omp parallel for default(none) \
    shared(layout, faces, precip, evap, open_water_evap, runoff_ratio, mask, rech, et_eff, inf_excess, start_wtd, \
           porosity, d_ext, dt_step, lake_rate, runoff_of, taper_deficit) \
    reduction(+ : et_vol, ie_vol, level, l1) reduction(max : max_abs, ie_gap, ie_held)
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (mask[c] == 0) continue;
    const float precip_f = static_cast<float>(precip[c]);   // as the build reads them
    const float evap_f   = static_cast<float>(evap[c]);
    const float owe_f    = static_cast<float>(open_water_evap[c]);
    const float rratio_f = static_cast<float>(runoff_ratio[c]);
    const double P       = precip_f / seconds_in_a_year * dt_step;   // the build's P*dt, operand for operand
    const double l_old  = et_eff[c];
    const double ie_old = inf_excess[c];
    // The same switch as the build: open water where this pass's solved table stands above the surface.
    const double l_new  = (lake_rate && !std::isnan(lake_rate[c]))
                              ? lake_rate[c]
                              : et_eff_depth(evap_f, owe_f, dt_step, start_wtd[c], d_ext,
                                             porosity[c], taper_deficit ? wtm::split_rain(P, 0.0, rratio_f, runoff_of).met : 0.0);
    // The build's split, on the new level (wtm::split_rain: under surplus r (P*dt - L) where > 0, as before; under
    // precipitation r P*dt, which the level does not move).
    // NEVER BELOW WHAT HAS BEEN ROUTED. ie_old has just been handed to FillSpillMerge by this pass's
    // coupling call and cannot be recalled, so where a higher ET_eff would lower the split the level
    // is held and the difference stays in the routed share for this step. Without this the grid
    // would be credited water FillSpillMerge has already placed.
    // THIS IS CORRECT AND INTENDED (Andy, 2026-12-18), not a stopgap: a pass adds water and then
    // computes on it, so the routed share can rise within a step and cannot fall. Water is
    // conserved (the held share comes out of this cell's infiltration). The alternative, routing
    // once after the passes converge, was declined: it delays the runoff by a step.
    // benchmark/ET_EFF_DESIGN.md, amendment of 2026-12-15.
    const double ie_new = std::max(wtm::split_rain(P, l_new, rratio_f, runoff_of).runoff, ie_old);
    rech[c] += (l_old - l_new) + (ie_old - ie_new);
    et_eff[c]     = l_new;
    inf_excess[c] = ie_new;
    et_vol  += (l_new - l_old) * faces.area(c);
    ie_vol  += (ie_new - ie_old) * faces.area(c);
    level   += l_old * faces.area(c);
    l1      += std::fabs(l_new - l_old);
    max_abs  = std::max(max_abs, std::fabs(l_new - l_old));
    const double above_rule = inf_excess[c] - wtm::split_rain(P, et_eff[c], rratio_f, runoff_of).runoff;
    ie_gap   = std::max(ie_gap, 0.0 - above_rule);
    ie_held  = std::max(ie_held, above_rule);
  }
  return {et_vol, ie_vol, level, l1, max_abs, ie_gap, ie_held};
}

// ADD a rank-0 full-grid array (row-major) onto a vector's owned cells (+=), through the wtd_global scratch;
// layout->from_zero is the one that assigns. Used to fold the FSM per-step delta into rech_source as a source
// (-wtm_fsm_continuous, the continuous coupling work). Collective, and no view of either vector may be out.
// Templated on the source type; from_zero converts to PetscScalar.
template <typename T>
static void accumulate_into_owned(AppCtx& user_context, const T* full_r0, Vec dest) {
  const wtm::Layout& layout = *user_context.layout;
  user_context.layout->from_zero(full_r0, user_context.wtd_global);
  const auto scratch = layout.read_own(user_context.wtd_global);
  const auto to      = layout.write_own(dest);
  for (int n = 0; n < layout.own(); n++) to[wtm::OwnCell{n}] += scratch[wtm::OwnCell{n}];
}

// Does the HANDOFF hold anything for this step to consume? It reads coupling_handoff, which is what
// a step actually consumes at build. It read fsm_delta_vec until 2026-10-02 -- correct while that
// array WAS the source, wrong once it became a per-pass diagnostic that is nonzero whenever
// FillSpillMerge did anything at all. Reading the wrong array made the #112 guard inert: it never
// declined a step, so the equilibrium arms iterated on all 131 steps instead of the 1 with a real
// lag, caught by tests/coupling_iteration's NO LAG NO COST.
//
// Read cell by cell, and the test is against exact zero and needs no tolerance: the carrier is VecSet to 0.0 at
// startup and is only ever written by FillSpillMerge's delta. (Until 2026-12-25 every such array was held checked
// out for the whole run, so PETSc never learned that it had been written and VecNorm handed back a stale cached
// value: measured returning 0.0 while the carrier plainly held -7.55e+02.)
static bool coupling_carrier_is_nonzero(AppCtx& user_context) {
  const wtm::Layout& layout  = *user_context.layout;
  const auto         handoff = layout.read_own(user_context.coupling_handoff);
  int local_any = 0;
  for (int n = 0; n < layout.own() && !local_any; n++)
    if (handoff[wtm::OwnCell{n}] != 0.0) local_any = 1;
  int global_any = 0;
  MPI_Allreduce(&local_any, &global_any, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
  if (std::FILE* const estdump = FanDarcyGroundwater::estimate_dump()) {   // WTM_ESTDUMP: diagnostic only
    double loc[2] = {0.0, 0.0}, glob[2];   // cells with owed water, the largest |owed|
    for (int n = 0; n < layout.own(); n++)
      if (handoff[wtm::OwnCell{n}] != 0.0) {
        loc[0] += 1.0;
        loc[1] = std::max(loc[1], std::fabs(handoff[wtm::OwnCell{n}]));
      }
    MPI_Allreduce(&loc[0], &glob[0], 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    MPI_Allreduce(&loc[1], &glob[1], 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
    std::fprintf(estdump, "H %.0f %.17g\n", glob[0], glob[1]);
    std::fflush(estdump);
  }
  return global_any != 0;
}

// One distributed array, gathered to rank 0 as a full row-major field (empty on the other ranks).
// Collective.
static std::vector<double> gather_owned_to_zero(AppCtx& user_context, Vec src) {
  std::vector<double> full;
  user_context.layout->to_zero(src, full);
  return full;
}

static const char* step_mode_name(const AppCtx& uc) {
  return uc.use_dt_adaptive ? "adaptive" : (uc.use_newton_continuation ? "ramp" : "fixed");
}

// THE CARRIED-STATE TABLE: everything a step reads that the step before it left, one row per item (the form, and
// what it does and does not guarantee, is in src/carried_state.hpp). write_snapshot and continue_from_restart
// iterate it; a new carrier is one row here. Rows in band order (band 1 is the water table).
//   where: "cells" every rank its own cells; "rank 0" a whole field or value on rank 0; "every rank" a value each
//   rank holds alike. budget: the stored-water term of ModelStoredVolume the item is (irf.cpp), or none.
// The carried placement and lake state are written AS THE NEXT STEP WOULD TAKE THEM UP: an accepted step leaves them
// pending, and the next step's first act is to commit them (take_step).
static std::vector<wtm::CarriedItem> carried_table(Parameters& params, ArrayPack& arp, AppCtx& uc) {
  using CI = wtm::CarriedItem;
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  const size_t n = static_cast<size_t>(uc.cell_supply->cells());   // the length of a field on rank 0, known on every rank
  const auto cells = [&](Vec a) {   // a field every rank holds on its own cells
    return std::make_pair([&uc, a] { return gather_owned_to_zero(uc, a); },
                          [&uc, a, rank](const wtm::RestartFile& r, const std::string& name) {
                            const std::vector<double>* f = rank == 0 ? r.field(name) : nullptr;
                            uc.layout->from_zero(f ? f->data() : static_cast<const double*>(nullptr), a);
                          });
  };
  const auto num = [](double& x) { return [&x](const wtm::RestartFile& r, const std::string& k) { x = r.num(k); }; };
  const auto c       = [] { return g_flow.commit; };
  const auto guess   = [c]() -> const std::vector<double>& { return c() ? g_flow.pending : g_flow.guess; };
  const auto now     = [c]() -> const std::vector<double>& { return c() ? g_flow.stage : g_flow.stage_acc; };
  const auto prev    = [c]() -> const std::vector<double>& { return c() ? g_flow.stage_acc : g_flow.stage_acc_prev; };
  const auto frac    = [c]() -> const std::vector<double>& { return c() ? g_lake.pending : g_lake.frac; };
  // The step controller's memory is taken up only by a run that steps the same way; a run with a fixed step keeps
  // the step its own configuration states.
  const auto same_mode = [&uc](const wtm::RestartFile& r) {
    return r.text("step_mode") == step_mode_name(uc) && std::string(step_mode_name(uc)) != "fixed";
  };
  const auto ctl = [same_mode](auto& x) {
    return [&x, same_mode](const wtm::RestartFile& r, const std::string& k) {
      if (same_mode(r)) x = static_cast<std::remove_reference_t<decltype(x)>>(r.num(k));
    };
  };
  const auto has_history = [&uc] { return uc.bdf2_have_history && uc.starting_wtd_prev; };
  struct Row { std::string name; CI::Kind kind; std::string lives; const char* budget;
               std::function<bool()> held; std::function<std::vector<double>()> field;
               std::function<void(wtm::RestartFile&, const std::string&)> scalar;
               std::function<void(const wtm::RestartFile&, const std::string&)> in; };
  const auto always = [] { return true; };
  const auto sized  = [n](auto get) { return [n, get] { return get().size() == n; }; };
  const auto put = [](auto get) { return [get](wtm::RestartFile& r, const std::string& k) { r.set(k, get()); }; };
  const auto [solve_out, solve_in] = cells(uc.starting_wtd);
  const auto [owed_out, owed_in]   = cells(uc.coupling_handoff);
  const auto [plc_out, plc_in]     = cells(uc.fsm_delta_vec);
  const auto [ceil_out, ceil_in]   = cells(uc.lake_stage);
  std::vector<Row> rows = {
      // FIELDS
      {wtm::RestartFile::kTable, CI::kRank0Field, "arp.wtd, rank 0: the table of record (band 1); taken up by the "
       "ordinary start, which loads band 1", "water_table", always,
       [&arp, n] { return std::vector<double>(arp.wtd.data(), arp.wtd.data() + n); }, nullptr, nullptr},
      {"solve_table", CI::kCells, "uc.starting_wtd (a Vec), cells: the table the solve holds", nullptr, always,
       solve_out, nullptr, solve_in},
      {"owed", CI::kCells, "uc.coupling_handoff (a Vec), cells: water owed to the next step (m of water)", nullptr,
       always, owed_out, nullptr, owed_in},
      {"placement", CI::kCells, "uc.fsm_delta_vec (a Vec), cells: the step's whole placement", nullptr, always,
       plc_out, nullptr, plc_in},
      {"lake_ceiling", CI::kCells, "uc.lake_stage (a Vec), cells: how high the solve may fill each cell", nullptr,
       always, ceil_out, nullptr, ceil_in},
      {"placement_guess", CI::kRank0Field, "g_flow.guess (or .pending), rank 0: the next step's starting placement, "
       "a rate", nullptr, sized(guess), [guess] { return guess(); }, nullptr,
       [](const wtm::RestartFile& r, const std::string& k) { if (const auto* f = r.field(k)) g_flow.guess = *f; }},
      {"ceiling_now", CI::kRank0Field, "g_flow.stage_acc, rank 0: the ceiling at the end of the last accepted step",
       nullptr, sized(now), [now] { return now(); }, nullptr,
       [](const wtm::RestartFile& r, const std::string& k) { if (const auto* f = r.field(k)) g_flow.stage_acc = *f; }},
      {"ceiling_before", CI::kRank0Field, "g_flow.stage_acc_prev, rank 0: ...and at the end of the one before",
       nullptr, sized(prev), [prev] { return prev(); }, nullptr,
       [](const wtm::RestartFile& r, const std::string& k) { if (const auto* f = r.field(k)) g_flow.stage_acc_prev = *f; }},
      {"lake_evap_fraction", CI::kRank0Field, "g_lake.frac, rank 0: each lake cell's evaporation between the land "
       "and open-water rates", nullptr, sized(frac), [frac] { return frac(); }, nullptr,
       [](const wtm::RestartFile& r, const std::string& k) { if (const auto* f = r.field(k)) g_lake.frac = *f; }},
      {"table_before", CI::kCells, "uc.starting_wtd_prev (a Vec), cells: the table one step back, where the time "
       "integration keeps a history; taken up with bdf2_prev_dt when the file's bdf2_have_history is 1", nullptr,
       has_history,
       [&uc] { std::vector<double> v; uc.layout->to_zero(uc.starting_wtd_prev, v); return v; },
       nullptr,
       [&uc, rank](const wtm::RestartFile& r, const std::string& k) {
         if (r.integer("bdf2_have_history") == 0 || !uc.starting_wtd_prev) return;
         uc.layout->from_zero(rank == 0 ? r.field(k)->data() : nullptr, uc.starting_wtd_prev);
         uc.bdf2_have_history = true;
         uc.bdf2_prev_dt      = r.num("bdf2_prev_dt");
       }},
      // SCALARS
      {"water_in_transit", CI::kScalar, "arp.water_in_transit, rank 0 (m3): owed water the leveling of the table of "
       "record sent over a sill; the continued run's budget baseline starts with it", "water_in_transit", always,
       nullptr, put([&arp] { return arp.water_in_transit; }),
       [&arp, rank](const wtm::RestartFile& r, const std::string& k) { if (rank == 0) arp.water_in_transit = r.num(k); }},
      {"guess_dt", CI::kScalar, "g_flow.guess_dt (or .pending_dt), rank 0: the step placement_guess was made for",
       nullptr, sized(guess), nullptr, put([c] { return c() ? g_flow.pending_dt : g_flow.guess_dt; }),
       [rank](const wtm::RestartFile& r, const std::string& k) { if (rank == 0) g_flow.guess_dt = r.num(k); }},
      {"prev_step_consumed_owed", CI::kScalar, "params.coupling_prev_step_consumed_delta, every rank: the last step "
       "left owed water (the old couplings iterate only then)", nullptr, always, nullptr,
       put([&params] { return static_cast<long>(params.coupling_prev_step_consumed_delta ? 1 : 0); }),
       [&params](const wtm::RestartFile& r, const std::string& k) { params.coupling_prev_step_consumed_delta = r.integer(k) != 0; }},
      {"second_pass_change", CI::kScalar, "g_flow.second_pass_change, every rank: the last second pass's largest "
       "change at one cell (m of water; < 0 not known)", nullptr, always, nullptr,
       put([] { return g_flow.second_pass_change; }), num(g_flow.second_pass_change)},
      {"first_pass_change", CI::kScalar, "g_flow.first_pass_change, every rank: the last first pass's (model: "
       "fully_coupled), which forecasts whether the next first pass is solved in full", nullptr, always, nullptr,
       put([] { return g_flow.first_pass_change; }), num(g_flow.first_pass_change)},
      // The solver's stopping test is relative to it once it is known (VolumeStepConverged), so a run without it
      // stops its solves at other iterations: 4.5e-08 m on tests/restart_continues, which is how it was found.
      {"solver_floor_reference", CI::kScalar, "uc.snes_floor_ref, every rank: the residual this run's solves settle "
       "at", nullptr, always, nullptr, put([&uc] { return static_cast<double>(uc.snes_floor_ref); }),
       num(uc.snes_floor_ref)},
      {"step_mode", CI::kScalar, "adaptive, ramp or fixed: decides whether the step controller's memory below is "
       "taken up", nullptr, always, nullptr, put([&uc] { return std::string(step_mode_name(uc)); }), nullptr},
      {"deltat", CI::kScalar, "uc.deltat, every rank: the next step's length", nullptr, always, nullptr,
       put([&uc] { return static_cast<double>(uc.deltat); }), ctl(uc.deltat)},
      {"dt_prev_est", CI::kScalar, "uc.dt_prev_est, every rank: the last accepted step's error estimate", nullptr,
       always, nullptr, put([&uc] { return uc.dt_prev_est; }), ctl(uc.dt_prev_est)},
      {"bdf2_prev_dt", CI::kScalar, "uc.bdf2_prev_dt, every rank: the step before; taken up with table_before",
       nullptr, always, nullptr, put([&uc] { return uc.bdf2_prev_dt; }), nullptr},
      {"bdf2_have_history", CI::kScalar, "uc.bdf2_have_history, every rank: table_before is a history; taken up "
       "with it", nullptr, always, nullptr, put([&uc] { return static_cast<long>(uc.bdf2_have_history ? 1 : 0); }),
       nullptr},
      {"dtc_len_n", CI::kScalar, "uc.dtc_len_n, every rank (the step controller)", nullptr, always, nullptr,
       put([&uc] { return static_cast<long>(uc.dtc_len_n); }), ctl(uc.dtc_len_n)},
      {"dtc_len_its", CI::kScalar, "uc.dtc_len_its, every rank", nullptr, always, nullptr,
       put([&uc] { return static_cast<long>(uc.dtc_len_its); }), ctl(uc.dtc_len_its)},
      {"dtc_trial_left", CI::kScalar, "uc.dtc_trial_left, every rank", nullptr, always, nullptr,
       put([&uc] { return static_cast<long>(uc.dtc_trial_left); }), ctl(uc.dtc_trial_left)},
      {"dtc_trial_from_dt", CI::kScalar, "uc.dtc_trial_from_dt, every rank", nullptr, always, nullptr,
       put([&uc] { return uc.dtc_trial_from_dt; }), ctl(uc.dtc_trial_from_dt)},
      {"dtc_trial_from_rate", CI::kScalar, "uc.dtc_trial_from_rate, every rank", nullptr, always, nullptr,
       put([&uc] { return uc.dtc_trial_from_rate; }), ctl(uc.dtc_trial_from_rate)},
      {"dtc_hold", CI::kScalar, "uc.dtc_hold, every rank", nullptr, always, nullptr,
       put([&uc] { return static_cast<long>(uc.dtc_hold); }), ctl(uc.dtc_hold)},
      {"dtc_backoff", CI::kScalar, "uc.dtc_backoff, every rank", nullptr, always, nullptr,
       put([&uc] { return static_cast<long>(uc.dtc_backoff); }), ctl(uc.dtc_backoff)},
      // FOR THE READER OF THE FILE, not for the run: written and required, taken up by nothing.
      {"written_by_commit", CI::kScalar, "the build that wrote the file", nullptr, always, nullptr,
       put([] { return std::string(wtm_git_commit()); }), nullptr},
      {"elapsed_years_of_that_run", CI::kScalar, "the writing run's clock (a continued run's starts at 0)", nullptr,
       always, nullptr, put([&params] { return params.elapsed_time_s / seconds_in_a_year; }), nullptr},
      // A run continued from this file prints its budget baseline, which must be this number exactly (BASELINE).
      {"stored_volume_of_that_run", CI::kScalar, "ModelStoredVolume at writing, rank 0 (m3)", nullptr, always,
       nullptr, put([&params, &arp] { return ModelStoredVolume(params, arp); }), nullptr},
  };
  std::vector<CI> table;
  for (auto& row : rows) {
    CI it;
    it.name   = row.name;
    it.kind   = row.kind;
    it.lives  = row.lives;
    it.stored = row.budget ? wtm::stored_term(row.budget) : nullptr;
    it.held   = row.held;
    it.out_field = row.field;
    const std::string name = row.name;
    if (row.scalar) it.out_scalar = [f = row.scalar, name](wtm::RestartFile& r) { f(r, name); };
    if (row.in) it.in = [f = row.in, name](const wtm::RestartFile& r) { f(r, name); };
    table.push_back(std::move(it));
  }
  return table;
}

// WRITE A SNAPSHOT: the water table and, with it, everything else the run carries from step to step, in one file
// (src/restart.hpp has what it is and why; the items are the carried-state table above). Called for every saved
// report and when the run ends. Collective: every rank gathers, rank 0 writes.
// BEFORE THE FIRST STEP there is nothing carried yet, and the file holds the table alone; the table is still built
// and its budget column checked, so a run whose table is malformed stops before its first step.
// The file holds rasters, whatever cells the run holds: put_on_the_raster and take_the_cells are the two ways across.
// A place the run holds no cell for has kNoCell in every field of the file.
constexpr double kNoCell = -9999.0;   // the file's own no-data value (restart.hpp)
static void put_on_the_raster(const ArrayPack& arp, wtm::RestartFile& r) {
  if (arp.cells)
    for (auto& field : r.fields) field.second = wtm::on_the_raster(arp, field.second, kNoCell);
  r.nx = arp.frame.columns;
  r.ny = arp.frame.rows;
}
static void take_the_cells(const ArrayPack& arp, wtm::RestartFile& r, const std::string& path) {
  wtm::require_frame_size(arp.frame, r.nx, r.ny, "the starting water table " + path);
  for (auto& field : r.fields) {
    if (arp.cells) field.second = arp.cells->take_from(field.second.data(), arp.frame.columns);
    for (size_t k = 0; k < field.second.size(); k++) {
      if (field.second[k] != kNoCell) continue;
      if (arp.land_mask(k) != 0)
        throw std::runtime_error("the starting water table " + path + " has no " + field.first + " at the land cell in " +
                                 wtm::at_row_and_column(arp.cells ? arp.cells->place(k).y : k / arp.frame.columns,
                                                        arp.cells ? arp.cells->place(k).x : k % arp.frame.columns) +
                                 ": the run that wrote it had no cell there.");
      field.second[k] = 0.0;   // the ocean of a run on the whole raster
    }
  }
  if (!arp.cells) return;
  r.nx = static_cast<int>(arp.cells->cells());
  r.ny = 1;
}
static void write_snapshot(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  const auto table = carried_table(params, arp, user_context);
  wtm::check_budget_column(table);
  wtm::RestartFile r;
  r.nx = static_cast<int>(user_context.cell_supply->cells());   // one value a cell until the file is written
  r.ny = 1;
  if (params.solves_done == 0) {   // the same on every rank
    if (rank == 0) {
      r.add(wtm::RestartFile::kTable, arp.wtd.values());
      put_on_the_raster(arp, r);
      r.write(snapshot_filename(params), arp.frame.geotransform, arp.frame.projection, false);
    }
    return;
  }
  wtm::write_carried(table, r, rank);   // collective
  if (rank != 0) return;
  put_on_the_raster(arp, r);
  r.write(snapshot_filename(params), arp.frame.geotransform, arp.frame.projection, true);
}

// THE FULLY COUPLED MODEL TAKES UP A SUPPLIED TABLE WITH THE EXTENDED FSM ITSELF (2026-12-26): one stage of zero length
// on the whole landscape (g_lakeset, rank 0), with nothing flowing in. A stage begins with its first phase, the
// standing water settled by itself at t = 0 (extended_fsm_margin): each leaf's lake gathers the water standing above
// its cells' surface and rises; what is above its sill is a lump handed to the lake it spills into or out of the model;
// two full neighbors merge. A stage of no length is that phase and nothing else: no inflow, no evaporation, no ground
// filling from a lake that reaches it (that takes time, and the first step gives it). It is the phase every call of the
// extended FSM in the solve begins with, made once, before the first step, on the supplied water. Without any taking
// up, the first step of tests/lake_in_solve_transient (5 m of water on each of its 196 cells) was rejected down to
// 4.9e+03 s and the run stopped (Agate job 11230192). Water standing on a cell in no depression has the ground as its ceiling
// (set_lake_ceiling): it leaves by the cell's way out, as the solve sheds it. What leaves is booked by that way, as the
// leveling of the sequentially coupled model books it. Rank 0.
static void take_up_supplied_table(const Parameters& params, ArrayPack& arp) {
  const size_t n    = arp.wtd.size();
  auto*        w    = arp.wtd.data();
  const auto*  por  = arp.porosity.data();
  const auto*  land = arp.land_mask.data();
  std::vector<double> stored0(n), inflow(n, 0.0);
  for (size_t k = 0; k < n; k++) stored0[k] = storedVolume(w[k], por[k]);
  const wtm::ExtendedFsmResult r =
      wtm::extended_fsm_stage(g_lakeset, stored0, inflow, 0.0, wtm::LineRamp{params.extinction_depth});
  long   moved = 0;
  double most = 0.0, to_sea = 0.0, over = 0.0, before = 0.0, after = 0.0;   // m^3, land cells
  for (size_t k = 0; k < n; k++) {
    if (land[k] == 0) continue;
    const double surface = storedVolume(0.0, por[k]);
    const bool   lake    = g_lakeset.may_hold_a_lake(k);
    const double end     = lake ? r.stored_end[k] : std::min(stored0[k], surface);
    const double out     = (lake ? r.shed[k] : stored0[k] - end) * arp.area_of(k);   // m^3 that leave
    (wtm::booked_over_boundary(g_drainage.leaves_by[k]) ? over : to_sea) += out;
    before += stored0[k] * arp.area_of(k);
    after  += end * arp.area_of(k);
    if (end == stored0[k]) continue;
    w[k] = wtdFromStoredVolume(end, por[k]);
    moved++;
    most = std::max(most, std::fabs(end - stored0[k]));
  }
  arp.total_loss_to_ocean      += to_sea;
  arp.total_loss_over_boundary += over;
  if (moved > 0 || r.ran_out || r.dropped != 0.0 || r.outside_prefix != 0)
    std::cerr << "The supplied water table was taken up before the first step by the extended FSM (a stage of no length): "
              << moved << " cells changed, at most " << most << " m of water at one cell; " << to_sea << " m3 left to the sea and "
              << over << " m3 over a catchment boundary; " << r.spills << " spills, " << r.merges << " merges; ran out "
              << (r.ran_out ? "YES" : "no") << ", dropped " << r.dropped << " m3, cells outside the prefix rule "
              << r.outside_prefix << "; stored water before less after less what left " << before - after - to_sea - over
              << " m3 of " << before << " m3." << std::endl;
}

// LEVEL THE SUPPLIED TABLE, ONCE, BEFORE THE FIRST STEP (2026-12-19). A supplied starting table
// may hold surface water where it cannot stand: on a slope, or above a sill. This is the model's
// deliberately abrupt departure from an unphysical initial condition, and it happens at time zero
// and nowhere else. It used to be folded into the first step, which is why the first step could not
// be iterated and needed a rule of its own.
// model: fully_coupled takes the table up with the extended FSM (take_up_supplied_table, above).
// model: sequentially_coupled runs FillSpillMerge on it with nothing offered, which lets that water run to where it
// belongs and to the ocean. Each cell FillSpillMerge moves is written through the solve's count of
// stored water, as under impulse routing, and what it sends to the ocean is booked there, so the
// budget sees it.
// Not done for a table that carries the model's state (src/restart.hpp): that table is already
// the model's own, and leveling it again would cost the exact continuation.
// Rank 0 only; arp.runoff is put back as it was (the first report still reads the initial split).
static void level_supplied_table(Parameters& params, ArrayPack& arp,
                                 wtm::DepressionHierarchy& deps) {
  if (!params.start_table_path.empty() && wtm::RestartFile::is_restart(params.start_table_path)) return;
  if (params.lake_path) {
    take_up_supplied_table(params, arp);
    return;
  }
  const size_t n = arp.wtd.size();
  auto*       w   = arp.wtd.data();
  const auto* por = arp.porosity.data();
  const std::vector<double> before(w, w + n);
  const auto runoff_kept = arp.runoff;
  arp.runoff.setAll(0);
  move_surface_water(params, deps, arp);
  const auto fsm_volume = [](const double wtd, const double porosity) { return wtd > 0.0 ? wtd : porosity * wtd; };
  long   moved = 0;
  double most  = 0.0;
  for (size_t k = 0; k < n; k++) {
    if (w[k] == before[k]) continue;
    if (arp.land_mask.data()[k] == 0) { w[k] = before[k]; continue; }
    const double dv = fsm_volume(w[k], por[k]) - fsm_volume(before[k], por[k]);
    w[k] = wtdFromStoredVolume(storedVolume(before[k], por[k]) + dv, por[k]);
    moved++;
    most = std::max(most, std::fabs(dv));
  }
  arp.runoff = runoff_kept;
  if (moved > 0)
    std::cerr << "The supplied water table was leveled before the first step: FillSpillMerge moved water at "
              << moved << " cells, at most " << most << " m of water at one cell." << std::endl;
}

// CONTINUE FROM A SNAPSHOT THAT CARRIES THE STATE, if the starting water table was read from one. Called once, in the
// first report, after the ordinary start has loaded the table (band 1 of the same file) and seeded the ceiling from
// it; what the file holds replaces that, item by item through the carried-state table (read_carried refuses, by
// name, a file lacking an item). Collective. Returns whether it did.
static bool continue_from_restart(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  int have = 0;
  wtm::RestartFile r;
  if (rank == 0 && !params.start_table_path.empty() && wtm::RestartFile::is_restart(params.start_table_path)) {
    r    = wtm::RestartFile::read(params.start_table_path);
    take_the_cells(arp, r, params.start_table_path);
    have = 1;
    g_flow.commit = false;
  }
  MPI_Bcast(&have, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  if (!have) return false;
  wtm::read_carried(carried_table(params, arp, user_context), r, rank, PETSC_COMM_WORLD,
                    params.start_table_path);
  // EVERY RANK reads the pass changes when it decides how many passes to take and how far to solve each (the
  // table's rows put them on every rank). Left on rank 0 alone, the ranks disagreed about when a solve had converged
  // and the run stopped advancing.
  g_flow.continued = true;
  PetscPrintf(PETSC_COMM_WORLD, "The starting water table carries the model's state: the run continues from it.\n");
  return true;
}

// WTM_PLACEMENT_DUMP=<file>: diagnostic only, off unless asked. The placement the next pass's solve is given, every
// cell, one line per pass that another follows. Rank 0.
static void dump_placement(const long long step, const int pass) {
  const char* path = std::getenv("WTM_PLACEMENT_DUMP");
  if (!path) return;
  static std::FILE* out = std::fopen(path, "w");
  if (!out) return;
  std::fprintf(out, "P %lld %d", step, pass);
  for (const double p : g_flow.P) std::fprintf(out, " %.17g", p);
  std::fprintf(out, "\n");
  std::fflush(out);
}

// A SECANT STEP BETWEEN PASSES, cell by cell (2026-12-19; benchmark/first_steps).
//
// A pass solves the step with a placement x on the grid, and FillSpillMerge then answers with the
// placement it wants, A. The plain iteration carries A into the next pass. Where a cell leaks,
// most of what it is given within a long step is gone by the end of it, so A exceeds x by only
// the deficit that remains, and the passes creep: on a settled Corsica table at 5-yr steps one
// cell, 5.7 m below the surface in a pit that the routing keeps filling, gained 1.42 m of water
// in the twelfth pass, 0.93 of what it gained in the eleventh. Each pass was adding one more
// term of a geometric series.
//
// Two passes are enough to see the rate. With g = A - x at this pass and the one before, the
// slope dg/dx says how much of an added meter the cell keeps (-0.07 at that cell), and the secant
// step puts on the grid x + g / (-slope) and not x + g: the sum of the series, at once.
// THE SLOPE IS TAKEN AGAINST WHAT THE CELL KEPT, not against the placement alone. A cell given
// too much is skimmed by the solve, the skim is surface water the routing must place again, and
// the placement then carries water that is only going round. Measured before this was done: a
// one-cell lake at its sill was overfilled by a secant step, 11.7 m was skimmed, and the passes
// cycled with corrections of 13 m. A slope
// outside (-2, 0) says the cell is not behaving that way (it is supply-limited, or its lake is
// rearranging) and the cell takes the plain step.
// THE SLOPE IS TRUSTED ONLY SO FAR. It is measured below the surface and the cell answers
// differently as it fills, so a full secant step from two early passes can overfill a lake cell
// by meters. The step is at most twice the plain one at first, twice as far again each time the
// cell is still short in the same direction, and twice again from the start once it has gone
// past; never more than SECANT_MAX times. Measured on the settled Corsica table at 5-yr steps
// (benchmark/first_steps): the first step's last pass changed one cell by 1.39 m with plain
// passes and by 0.11 m with this; fixed caps of 4, 8, 16 and 32 gave 0.43, 0.008, 0.51, 0.63 m.
//
// IT CANNOT MAKE OR LOSE WATER. It changes only what the NEXT pass's solve is given to work with;
// that pass ends with FillSpillMerge's own answer again, and a step is accepted only on such an
// answer, with the change from the pass before it under the tolerance. So it is called only when
// another pass will follow. Collective. Returns whether any cell took more than the plain step.
//
// NOT UNDER model: fully_coupled (Andy, 2026-12-24). There the solve levels a lake itself, so FillSpillMerge places
// -P in the first pass and nothing in the second, and the slope is then this step's own bound of -2 EXACTLY:
// rounding decided whether the cell was given half its placement, and 1 and 4 ranks parted
// (benchmark/minneopa/results.txt, 69 and 70). Every cell it ever admitted there was such a cell.
static bool accelerate_placement(ArrayPack& arp, AppCtx& user_context,
                                 const double cell_tol, int mpi_rank) {
  constexpr double SECANT_MAX = 32.0;   // the outer bound: a cell that keeps 3 % of what it is given. My choice.
  std::vector<double> extra;
  int any = 0;
  if (mpi_rank == 0) {
    const size_t n = g_flow.P.size();
    if (g_flow.x_now.size() == n && g_flow.owed.size() == n) {
      extra.assign(n, 0.0);
      if (g_flow.trust.size() != n) g_flow.trust.assign(n, 1.0);
      if (g_flow.have_prev && g_flow.x_prev.size() == n) {
        const auto* msk = arp.land_mask.data();
        for (size_t k = 0; k < n; k++) {
          const double g = g_flow.owed[k];
          if (msk[k] == 0 || std::fabs(g) <= cell_tol) continue;
          const double dx = g_flow.x_now[k] - g_flow.x_prev[k];
          if (dx == 0.0) continue;
          const double slope = (g - g_flow.g_prev[k]) / dx;
          if (!(slope > -2.0 && slope < 0.0)) continue;
          // How far the slope is trusted at this cell: twice the plain step at first, twice as
          // far again each time the cell is still short in the same direction, and back to twice
          // when it has gone past.
          const bool same_way = (g > 0.0) == (g_flow.g_prev[k] > 0.0);
          g_flow.trust[k] = same_way ? std::min(SECANT_MAX, 2.0 * g_flow.trust[k]) : 2.0;
          const double m = std::min(g_flow.trust[k], -1.0 / slope);
          extra[k] = (m - 1.0) * g;
          if (extra[k] != 0.0) any = 1;
        }
      }
      // WTM_SECANT_TRACE: diagnostic only. Per call: the cells the step admitted, the water it added, and the slopes
      // at or within 1e-9 of the two bounds, -2 and 0 (near, exact, admitted).
      if (std::getenv("WTM_SECANT_TRACE") && g_flow.have_prev && g_flow.x_prev.size() == n) {
        static long secant_call = 0;
        ++secant_call;
        long adm = 0, t2 = 0, t2x = 0, t2a = 0, t0 = 0, t0x = 0, t0a = 0;
        double added = 0.0;
        const auto* msk = arp.land_mask.data();
        for (size_t k = 0; k < n; k++) {
          if (extra[k] != 0.0) { adm++; added += std::fabs(extra[k]); }
          const double g = g_flow.owed[k], dx = g_flow.x_now[k] - g_flow.x_prev[k];
          if (msk[k] == 0 || std::fabs(g) <= cell_tol || dx == 0.0) continue;
          const double slope = (g - g_flow.g_prev[k]) / dx;
          if (std::fabs(slope + 2.0) <= 1e-9) { t2++; if (slope == -2.0) t2x++; if (extra[k] != 0.0) t2a++; }
          if (std::fabs(slope) <= 1e-9) { t0++; if (slope == 0.0) t0x++; if (extra[k] != 0.0) t0a++; }
        }
        // A value that begins with '/' is a file the lines are appended to, each with the process id (a suite's arms
        // run one after another, so the lines of one run share it); anything else prints to stdout.
        const char* where = std::getenv("WTM_SECANT_TRACE");
        static std::FILE* out = (where[0] == '/') ? std::fopen(where, "a") : stdout;
        if (out) {
          std::fprintf(out, "SECANTTRACE pid=%ld call=%ld admitted=%ld added=%.6e ties2=%ld ties2_exact=%ld "
                       "ties2_admitted=%ld ties0=%ld ties0_exact=%ld ties0_admitted=%ld\n",
                       static_cast<long>(getpid()), secant_call, adm, added, t2, t2x, t2a, t0, t0x, t0a);
          std::fflush(out);
        }
      }
      g_flow.x_prev = g_flow.x_now;
      g_flow.g_prev = g_flow.owed;
      g_flow.have_prev = true;
      if (any) for (size_t k = 0; k < n; k++) g_flow.P[k] += extra[k];
    }
  }
  MPI_Bcast(&any, 1, MPI_INT, 0, PETSC_COMM_WORLD);
  if (any) accumulate_into_owned(user_context, extra.data(), user_context.rech_source);
  return any != 0;
}

// BUILD THE STEP'S RECHARGE GRID. Called ONCE per step, before the coupling passes, and never again
// inside the step -- which is what makes `recharge = recharge - skim + FSM` an iteration rather than a
// restatement. It used to run at the END of every coupling call, i.e. once per PASS, so each pass reset
// the grid to the raw forcing and discarded the previous pass's correction; the coupling then had
// nothing to converge and its map's multiplier sat at ~ -1 (measured: an alternation damped at 0.99916
// per two-pass cycle, never terminating).
//
// IT NOW READS THE STATE AT THE START OF THE STEP rather than the post-FSM state of the previous one.
// That is the definition of R_0 -- the step's forcing, before anything the step does to it -- and it is
// what the evaporation rule below needs: whether there is surface water to evaporate from is a property
// of the state the step begins with.
//
// Also prepares the INFILTRATION EXCESS. It is HELD, not delivered: infiltration_excess_dist_vec and
// arp.infiltration_excess_nominal carry the nominal depth, and the handoff to FillSpillMerge (scaled by the dt the
// step actually took) happens at the top of the coupling call. Preparing here and delivering there keeps the booking
// and the physics on the same number.
//
// BUILT AT params.deltat -- THE NOMINAL STEP -- DELIBERATELY, not for want of the actual one. Three
// sites would have to change together to build at user_context.deltat instead: this one, the handoff
// below (which divides by params.deltat), and the once-per-cycle arp.rech -> rech_source scatter on the
// serial path. Doing only this one was measured and reverted; the evidence is at rech_dt_scale in
// transient_groundwater.cpp and the decision is task #133.
static void build_step_recharge(Parameters& params, ArrayPack& arp, AppCtx& user_context, int mpi_rank,
                                bool distribute_recharge) {
  if (mpi_rank == 0) arp.runoff.setAll(0);

  // Set recharge for the NEXT step. Adjust evaporation where there is surface water, and ADD the
  // INFILTRATION EXCESS (runoff_ratio*rech) into the freshly-zeroed carrier for the next step's FSM.
  // Serial rank-0 form when the recharge is not distributed; otherwise distributed over owned cells.
  PetscMPIInt rech_rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rech_rank);
  // ET_eff ON THE SERIAL PATH (#137): the level each cell carries, on rank 0, so it can be scattered to
  // et_eff_vec below -- the array the exact budget adds back and the column-19 booking reads, exactly as
  // on the distributed path. Empty unless et_iterated, and on every rank but 0.
  std::vector<double> et_r0;
  if (!distribute_recharge && rech_rank == 0) {
    // ONE PREDICATE, as in distributed_recharge -- see the note there for why taper 2 alone is wrong.
    const bool et_applied_elsewhere = FanDarcyGroundwater::evap_taper_on() || params.et_iterated || params.evaporation_path;
    const bool   et_iter  = params.et_iterated;
    const double d_ext    = params.extinction_depth;
    const double dt_step  = user_context.deltat;   // the step's ACTUAL dt; see the note above
    const bool          integrated = params.evaporation_path;   // which model's split (wtm::split_rain)
    const wtm::RunoffOf runoff_of  = params.runoff_of;          // surface_water.runoff_ratio_of
    const bool          taper_deficit = params.taper_deficit;   // extinction.acts_on: deficit (the July rule)
    if (et_iter) et_r0.assign(arp.topo.size(), 0.0);
    double* const et_level = et_r0.data();          // nullptr unless et_iterated; written only then
    double debit_vol = 0.0;   // reduction, not a shared +=; see the distributed twin
    double et_vol    = 0.0;   // ET_eff's volume this step, as in the distributed twin
#pragma omp parallel for default(none) shared(arp, dt_step, et_applied_elsewhere, et_iter, d_ext, et_level, integrated, runoff_of, taper_deficit) \
    reduction(+ : debit_vol, et_vol)
    for (unsigned int i = 0; i < arp.topo.size(); i++) {
      // THE EVAPORATION RULE is the taper's (in build_cell); THE DISPOSAL is not decided here (#130).
      // This branch used to carry only the first, while its own comment claimed it carried both and
      // that distributed_recharge() was its twin. It was not: the distributed path deleted standing
      // water and THIS ONE NEVER DID, so under taper-off the disposal depended on which recharge path
      // the configuration selected -- measured on tests/fsm_consistency, the serial path left +2.119 m
      // of standing water where the distributed path left +0.093 m and deleted. mpi_consistency never
      // caught it because every MPI-comparing suite runs the taper ON.
      //
      // build_cell is the distributed twin's own function, so the two can no longer differ in the rule,
      // in ET_eff, or in the split. The table is arp.wtd, the post-FillSpillMerge table on rank 0, which
      // is what this path's evaporation rule has always read -- and, because the serial path is reached
      // only under `impulse` routing (resolve_defaults.cpp refuses `continuous` with
      // infiltration_during_flow), the same table the distributed twin reads there: impulse rescatters
      // the post-FSM table into starting_wtd every step.
      //
      // THE SOLVE READS THAT TABLE TOO, at every step, on this path as on the distributed one (the impulse
      // resync in couple_surface_and_recharge). Until 2026-12-24 the resync was made only where the recharge
      // was distributed, so here the solve received FillSpillMerge's table only at the start of each report,
      // and what FillSpillMerge placed at every other step was lost: with four steps per report the two
      // paths parted by up to 2.409e+00 m (tests/et_eff, SAME TABLE).
      //
      // ET_eff ONCE PER STEP, and that is all the serial path can need: `impulse` refuses more than one
      // coupling pass (resolve_defaults.cpp), so update_et_eff_for_next_pass -- which works on the
      // distributed carriers -- is never reached from here.
      const BuiltCell c = build_cell(arp.precip(i), arp.evap(i), arp.open_water_evap(i), arp.runoff_ratio(i),
                                     arp.wtd(i), arp.land_mask(i) != 0, et_applied_elsewhere, et_iter, d_ext,
                                     dt_step, arp.porosity(i), integrated, runoff_of, taper_deficit);
      arp.rech(i) = c.rech;
      if (et_iter) et_level[i] = c.et_eff;
      et_vol += c.et_eff * arp.area_of(i);
      // ASSIGNED ON EVERY CELL, every step, as the distributed twin assigns infiltration_excess_dist_vec. It
      // used to be written only where rech > 0, so a cell whose recharge went non-positive kept an
      // EARLIER step's share and the handoff deposited it again with no debit behind it -- water
      // created. Unreachable while the build is bare precipitation (taper 2) under a static forcing;
      // reachable under taper-off on ponded cells with P < open_water_evaporation, and under ET_eff.
      //
      // HELD, not delivered. Same reasoning as the distributed path: this is a NOMINAL step's depth,
      // and the dt of the step it will be routed over is not final yet. Handed to FillSpillMerge --
      // and booked into col 20 -- at the top of the next coupling call, scaled by the elapsed interval.
      arp.infiltration_excess_nominal(i) = c.ie;
      // DEBIT 1 of 2, infiltration excess -- the serial twin of the distributed debit in
      // distributed_recharge. See the invariant in couple_surface_and_recharge.
      debit_vol += c.ie * arp.area_of(i);
    }
    // BOOK THE DEBIT. The reduction above was computed and then dropped: this path never added it to
    // the accumulator, so column 27 read 0 on every serial-path run while column 20 booked the deposit
    // (tests/serial_recharge: 0 against 6.807411028e+09). Rank 0 holds the whole grid here and every
    // other rank contributes 0, so PrintValues' reduction gives the global total, as it does for col 20.
    arp.total_infiltration_excess_debited += debit_vol;
    // ET_eff IS BOOKED, land only, as in the distributed twin. Rank 0 holds the whole grid here; the other
    // ranks add 0, and PrintValues reduces.
    arp.total_evap_removed += et_vol;
  }
  // PUBLISH THE SERIAL ET_eff LEVEL. COLLECTIVE, so outside the rank-0 guard. et_eff_vec is otherwise 0
  // on this path (VecSet at startup, never written), so without this the exact budget's add-back and the
  // column-19 booking would read 0 while the grid carried -ET_eff, and the budget would subtract it twice
  // (the defect e87c951 fixed on the distributed path).
  if (!distribute_recharge && params.et_iterated) user_context.layout->from_zero(et_r0.data(), user_context.et_eff_vec);
  // PUBLISH THE SERIAL GRID THE SOLVE WILL READ. The serial branch above writes rank-0 arp.rech;
  // the solve reads rech_source. Scattering here, per step, is what keeps "the grid the solve
  // consumes" and "the grid this step built" the same object -- see the cadence note at the
  // per-cycle load. COLLECTIVE, so it is called by every rank, outside the rank-0 guard above.
  if (!distribute_recharge) user_context.layout->from_zero(arp.rech.data(), user_context.rech_source);

  if (distribute_recharge) distributed_recharge(params, arp, user_context);

  // BOOK THE EXTERNAL RECHARGE HERE, from the grid as just built -- i.e. from the forcing, before any
  // skim or FillSpillMerge term has touched it. This moved out of set_starting_values, which booked
  // `rech_source * rech_dt_scale` at every pass. That was correct while rech_source held only external
  // recharge; once rech_source became the coupling's ITERATE it was not, and the external-input column
  // started reporting `external - skim + FSM`. Measured on tests/fsm_consistency: recharge_direct went
  // -2.895535e+08 -> -7.153388e+10 across the first cycle, i.e. the column reported a large NEGATIVE
  // external input, and every budget built on it was wrong by that amount.
  //
  // ★ IT NOW RUNS BEFORE THE HANDOFF IS CONSUMED (2026-10-03, #136 step 6), which is what makes the
  // sentence above true rather than merely intended. It used to run AFTER, so the booking saw
  // `forcing - skim + FSM` and reported it as external input. MEASURED on tests/fsm_consistency at
  // runoff_ratio 0: col 19 read -7.178879e+10 at cycle 0, essentially all of it arriving in ONE step
  // (step 2: d_rech = -7.193357e+10, against +1.447768e+08 at steps 1 and 3). That was FSM's first
  // pass spilling the supplied initial standing water to the ocean -- 7.213808e+10, booked correctly
  // in total_loss_to_ocean -- handed to the next step as its source under `continuous`. A one-time
  // ocean export is neither recharge nor an input, so it had no business in this column. See
  // benchmark/WATER_BUDGET.md sec 4b.
  //
  // THE BUDGET NEEDS THE TOTAL, NOT THE FIELD, which is why one grid still suffices: a scalar booked
  // once per step carries the whole external-input term.
  //
  // UNVERIFIED UNDER ADAPTIVE dt. rech_dt_scale is exactly 1 on every fixed-dt path, and that is where
  // this was measured. Under adaptive stepping user_context.deltat can still change after this point
  // (a rejected step retries smaller), so whether the booking matches the dt the step finally took has
  // NOT been checked. See task #133.
  {
    const wtm::Layout&    layout = *user_context.layout;
    const wtm::FaceTable& faces  = *user_context.faces;
    const auto            mask   = layout.read_own(user_context.mask);
    const auto            rech   = layout.read_own(user_context.rech_source);
    const auto            et_eff = layout.read_own(user_context.et_eff_vec);
    for (int n = 0; n < layout.own(); n++) {
      const wtm::OwnCell c{n};
      if (!wtm::in_the_books(mask[c])) continue;
      // GROSS OF ET_eff (#137). ET_eff is booked as an outflow in total_evap_removed, so the external
      // input must not also have it netted out -- that subtracts the same water twice and moves
      // columns 9 and 16 by the whole ET volume. et_eff_vec is 0 unless et_iterated is on, so every
      // other configuration books exactly what it did. Under et_iterated the gross depth is
      // P*dt - infiltration_excess >= 0 everywhere, so the clip below never fires for it.
      // NOT CLIPPED, since 2026-12-19, because the solve does not clip. Until 2026-10-03
      // add_recharge limited a ponded cell's net loss to its standing water, and this booking
      // mirrored it; add_recharge stopped (src/add_recharge.hpp: the sign of the recharge is the
      // whole story) and this did not, so on a ponded cell with open-water evaporation above
      // precipitation and less standing water than the difference, with the taper off, the
      // budget booked less loss than the solve took.
      const double rech_step = rech[c] + et_eff[c];   // this step's depth
      arp.total_recharge_direct += rech_step * faces.area(c);
    }
  }

  // CONSUME THE PREVIOUS STEP'S UNCONSUMED INCREMENT, and note it comes AFTER the booking above --
  // that order is the whole point. This is what makes `iterations: 1` the lagged coupling rather than
  // an inert one: with a single pass the grid update lands after the only solve, so the next step is
  // where it can be delivered. The increment is FillSpillMerge's placement, which is NOT external
  // input, so the booking must already be done before it lands. It used to be added FIRST, and the comment here
  // claimed the opposite of what the code did.
  //
  // ON EVERY PATH (2026-12-24). Only the continuous coupling and the fully coupled model write a hand-off, but a
  // snapshot carries one into a run under any routing (coupling_handoff is the row `owed`). It used to be delivered
  // only where the recharge is distributed, so impulse with infiltration_during_flow: true lost it. A run started
  // from no such snapshot has zeros here.
  {
    const wtm::Layout& layout  = *user_context.layout;
    const auto         mask    = layout.read_own(user_context.mask);
    const auto         handoff = layout.read_own(user_context.coupling_handoff);
    const auto         rech    = layout.write_own(user_context.rech_source);
    for (int n = 0; n < layout.own(); n++)
      if (mask[wtm::OwnCell{n}] != 0) rech[wtm::OwnCell{n}] += handoff[wtm::OwnCell{n}];
  }
}

// THE TABLE OF RECORD, ONE CELL: the solve's table with the water owed to it laid on (`due`, m of water), written
// through the solve's count of stored water. Land cells only; elsewhere, and where nothing is owed, the solve's
// table as it is. The coupling makes the table of record with it, and a restart's check (continue_books_from_restart)
// makes it again from the snapshot with it, so the two cannot differ in the arithmetic.
static inline double record_cell(const double solve, const double due, const double porosity, const bool land) {
  return (due != 0.0 && land) ? wtdFromStoredVolume(storedVolume(solve, porosity) + due, porosity) : solve;
}

// LEVEL THE TABLE OF RECORD, in place, and return what the leveling sent over a sill (m3): the water in transit
// (ArrayPack::water_in_transit). FillSpillMerge is run on `record` with nothing offered, which only spreads the
// water already there; each cell it moves is written through the solve's count of stored water. Rank 0. What it
// borrows is put back: arp.wtd (FillSpillMerge's own table, which the lake ceiling reads), arp.runoff and
// total_loss_to_ocean and total_loss_over_boundary (the spill by either way is returned, not booked as leaving). It
// leaves the fullness census (fsm_n_*) as the leveling set it. One function for the coupling and for a restart's check.
static double level_table_of_record(Parameters& params, wtm::DepressionHierarchy& deps,
                                    ArrayPack& arp, std::vector<double>& record) {
  const size_t n = arp.wtd.size();
  auto*        wr  = arp.wtd.data();
  const auto*  por = arp.porosity.data();
  const auto fsm_volume = [](const double wtd, const double porosity) { return wtd > 0.0 ? wtd : porosity * wtd; };
  const std::vector<double> post(wr, wr + n);
  const auto   runoff_kept  = arp.runoff;
  const double ocean_booked = arp.total_loss_to_ocean, boundary_booked = arp.total_loss_over_boundary;
  std::copy(record.begin(), record.end(), wr);
  arp.runoff.setAll(0);
  move_surface_water(params, deps, arp);
  for (size_t k = 0; k < n; k++) {
    const double before = record[k];
    if (wr[k] != before && arp.land_mask.data()[k] != 0)
      record[k] = wtdFromStoredVolume(storedVolume(before, por[k]) + fsm_volume(wr[k], por[k]) - fsm_volume(before, por[k]), por[k]);
    wr[k] = post[k];
  }
  arp.runoff = runoff_kept;
  const double spill = (arp.total_loss_to_ocean - ocean_booked) + (arp.total_loss_over_boundary - boundary_booked);
  arp.total_loss_to_ocean      = ocean_booked;
  arp.total_loss_over_boundary = boundary_booked;
  return spill;
}

// HAND OVER THE INFILTRATION EXCESS (runoff_ratio's share of P-ET) of the step that just ran, SCALED by the dt that
// step actually took: to FillSpillMerge, or, with routing: off, out of the model (gather_infiltration_excess_to_zero
// books it). It used to be handed over at the END of the coupling call, at nominal
// step size and never scaled -- so under sub-stepping the model routed an amount proportional to the
// SOLVE COUNT rather than to elapsed time. Measured on tests/fsm_consistency at runoff_ratio 0.3:
// 1.36148e10 over 20 solves (fixed dt) against 9.53038e09 over 14 (adaptive), a ratio of 0.700
// against a solve-count ratio of 0.700. That was a MASS error, not a reporting one -- adaptive and
// fixed diverged 6.6% in stored volume with the routed channel on, against 0.16% with it off.
//
// Scaling here rather than at preparation is what makes it exact: at preparation the next step's dt
// is not final (the loop can still clamp it to the cycle remainder, and a rejected step re-runs
// smaller), whereas user_context.step brackets the interval that has been ACCEPTED. On fixed-dt runs
// step.dt == params.deltat, so the scale is exactly 1.
//
// EVERY STEP, WITH OR WITHOUT ROUTING (2026-12-24). With routing: off the coupling call is made once per REPORT, and
// this was made there: the LAST step's depth times the steps of the report. Where the excess depends on the water
// table that is not what the steps took out of the recharge, and total_loss_to_ocean and total_runoff_to_surface
// were wrong by the difference (the ground's own water was right). take_step now calls it beside
// shed_unrouted_surface_water. Collective.
static void hand_over_infiltration_excess(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                          int mpi_rank, bool distribute_recharge) {
  if (!params.runoff_ratio_on) return;
  // Scale by the interval since the LAST handoff: the step just accepted, on every path.
  const double interval = params.elapsed_time_s - params.runoff_booked_upto_s;
  params.runoff_booked_upto_s = params.elapsed_time_s;
  // DIVIDE BY THE dt THE HELD DEPTH WAS BUILT AT, which is the step just accepted --
  // user_context.step.dt, the field CreateSNES.hpp:325 exists for and which until now nothing read.
  // It was params.deltat while the build was NOMINAL; the build is now at the step's actual dt, so
  // the divisor has to follow or the two disagree the moment nominal != actual. Identical on every
  // fixed-dt path (step.dt == params.deltat there).
  //
  // A ZERO INTERVAL ROUTES NOTHING, not a whole step. The old `: 1.0` fallback sent a full step's
  // worth for no elapsed time; it was measured UNREACHABLE (0 of 142 handoffs on
  // tests/runoff_split, because the clock advances inside the solve and this runs after it), so
  // this is a correctness-of-the-degenerate-case change with no live effect.
  const double dt_built = user_context.step.dt;
  const double dt_scale = (dt_built > 0.0 && interval > 0.0) ? interval / dt_built : 0.0;
  if (distribute_recharge) {
    FanDarcyGroundwater::gather_infiltration_excess_to_zero(arp, user_context, dt_scale,
                                               params.fsm_on != 0);
  } else if (mpi_rank == 0) {
    // Serial rank-0 recharge path: same handoff, same scale, from arp.infiltration_excess_nominal instead of the
    // distributed carrier. Rank 0 holds the whole grid and every other rank contributes 0, so the
    // Allreduce in PrintValues still yields the correct global total for col 20.
    for (size_t k = 0; k < arp.runoff.size(); k++) {
      const double routed = arp.infiltration_excess_nominal(k) * dt_scale;
      if (params.fsm_on) {
        arp.runoff(k) += routed;
      } else {
        arp.total_loss_to_ocean += routed * arp.area_of(k);  // it leaves; see the gather
      }
      arp.total_runoff_to_surface += routed * arp.area_of(k);
    }
  }
}

// Per-timestep surface-water coupling (tight coupling: FillSpillMerge runs EVERY step -- see
// benchmark/FSM_EVERY_STEP_DESIGN.md). Assemble the water table on rank 0, hand this step's above-surface
// removal to FSM, run FillSpillMerge (timed in move_surface_water), scatter the post-FSM table back, then set the
// recharge for the NEXT step -- which also re-arms arp.runoff (= runoff_ratio*rech) that the next step's FSM
// consumes (so recharge must run per step, not just per report). With fsm_on this is called after every
// ACCEPTED groundwater step; with fsm_off it is called once per report and only assembles the table
// (the FSM/scatter parts are skipped; what the steps shed is booked step by step, in take_step).
static void couple_surface_and_recharge(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                        wtm::DepressionHierarchy& deps, int mpi_rank,
                                        bool distribute_recharge) {
  // output.trace.timing: the parts of `couple` (src/solve_timing.hpp), end to end.
  using ST = wtm::SolveTiming;
  ST::Phases part(user_context.solve_timing, ST::COUPLE_GATHER);
  // Assemble the full wtd on rank 0 (the intermediate solves only touch each rank's owned cells).
  FanDarcyGroundwater::gather_wtd_to_all(arp, user_context);

  // The infiltration-excess share of (P-ET), for the step that just ran. BEFORE the exfiltration gather, so the
  // accumulation order into arp.runoff is unchanged.
  // With the routing off take_step has made it, step by step.
  if (params.fsm_on)
    hand_over_infiltration_excess(params, arp, user_context, mpi_rank, distribute_recharge);

  // -wtm_fsm_continuous (the continuous coupling): rank-0 buffer for FSM's per-cell volume change V(post-FSM)-V(pre-FSM),
  // row-major (matching arp.wtd.data()). Populated below in the FSM block; injected into rech_source further down.
  const bool fsm_continuous = params.fsm_coupling_continuous && params.fsm_on && distribute_recharge;
  std::vector<double> fsm_delta_r0;

  // Hand this step's above-surface removal (sink / extended-soil / exfiltration / direct-to-runoff) into
  // rank-0 arp.runoff so FillSpillMerge routes it. No-op when all are off (stays 0).
  if (params.fsm_on && (FanDarcyGroundwater::extended_soil_on()
                        || FanDarcyGroundwater::surface_exfiltration_to_runoff_on()
                        || FanDarcyGroundwater::direct_to_runoff_on()
                        || FanDarcyGroundwater::active_set_on()))
    FanDarcyGroundwater::gather_saturation_excess_to_zero(arp, user_context);

  if (mpi_rank == 0) arp.wtd_mid = arp.wtd;  // table after GW, before FSM (GW-vs-FSM change diagnostic)
  part.to(ST::COUPLE_RANK0);

  // THE WHOLE STEP'S OFFER, ON THE TABLE WITHOUT THIS STEP'S PLACEMENTS (see FlowPlacement).
  const bool flux = fsm_continuous;
  if (flux && mpi_rank == 0) {
    const size_t n = arp.wtd.size();
    auto* w = arp.wtd.data(); auto* ro = arp.runoff.data(); const auto* por = arp.porosity.data();
    const auto* msk = arp.land_mask.data();
    g_flow.base.resize(n);
    for (size_t k = 0; k < n; k++) {
      g_flow.offer[k] += ro[k];            // this pass's skim and runoff share, where they arose
      ro[k] = g_flow.offer[k];
      if (msk[k] != 0 && g_flow.P[k] != 0.0)
        w[k] = wtdFromStoredVolume(storedVolume(w[k], por[k]) - g_flow.P[k], por[k]);
      g_flow.base[k] = w[k];
    }
    // THE NEXT STEP'S GUESS IS THE WHOLE PLACEMENT. Until 2026-12-19 a run's first step was an
    // exception: FillSpillMerge sweeps up every bit of standing water and puts it down again,
    // level, and on a supplied table that is the one-time disposal of the initial condition's
    // surface water (5 m over 196 cells on tests/newton_solver's fixture), which must not be
    // carried forward as a rate. So the first step ran FillSpillMerge once more with nothing
    // offered and took what that moved out of the guess. The disposal is now made once, BEFORE the
    // first step, on the supplied table itself (level_supplied_table), so no step has an initial
    // condition to dispose of and there is no exception. (Before 2026-12-18 the subtraction was
    // made on every step, which took a leaky lake cell's own supply out of the guess; measuring it
    // on the solve's own table was tried and made 1 rank and 4 differ by 8.2e-05 m on tests/et_eff.)
    // The main call re-books the whole step's spill, to the sea and over a catchment boundary.
    arp.total_loss_to_ocean      = g_flow.ocean0;
    arp.total_loss_over_boundary = g_flow.boundary0;
  }

  if (params.fsm_on) {
    // output.trace: [fsm] -- FillSpillMerge's WATER LEDGER for this call, part 1 of 2: the surface water
    // handed to it, before it runs. Rank 0, answer-neutral. See FSMLEDGER below.
    double ledger_runoff_in = 0.0;
    const double ledger_ocean0 = arp.total_loss_to_ocean, ledger_boundary0 = arp.total_loss_over_boundary;
    if (user_context.fsm_trace && mpi_rank == 0)
      for (size_t k = 0; k < arp.runoff.size(); k++) ledger_runoff_in += arp.runoff(k) * arp.area_of(k);
    // A global serial algorithm, in either model; run it on rank 0, which holds the full arp.
    part.to(ST::COUPLE_FSM);
    if (mpi_rank == 0) move_surface_water(params, deps, arp);
    part.to(ST::COUPLE_RANK0);
    // output.trace: [fsm] -- the LAKE CONFIGURATION, immediately after FillSpillMerge. Answer-neutral;
    // rank 0 only, which is where FSM runs and where the full table lives.
    //
    // WHY THIS EXISTS. The lake configuration is the quantity whose DISCRETE changes make the answer
    // non-monotone in the time step: which cells are wet, and where water spills, depend on how much
    // water arrives per step, so two step sizes can settle on different lakes. Measured on
    // tests/golden transient_test, fixed-step: the error has a local minimum at N=20 and then RISES
    // ~26% through N=32 before converging again, while the same sweep with fsm_on 0 is monotone
    // (benchmark/BDF2_ADAPTIVE_DESIGN.md sec. 3.5). Without this line the only symptom a user sees is
    // that refining dt made the answer worse, with nothing to point at. With it, the differing lake
    // configuration is visible directly.
    if (user_context.fsm_trace && mpi_rank == 0) {
      long   wet = 0;
      double vol = 0.0, deepest = 0.0;
      for (size_t k = 0; k < arp.wtd.size(); k++) {
        if (arp.land_mask(k) == 0) continue;  // ocean cells are not lakes
        const double w = arp.wtd(k);
        if (w > 0.0) {
          wet++;
          vol += w * arp.area_of(k);
          if (w > deepest) deepest = w;
        }
      }
      PetscPrintf(PETSC_COMM_WORLD, "FSMTRACE wet_cells=%ld lake_volume=%.10e max_depth=%.10e\n",
                  wet, vol, deepest);
    }
    if (fsm_continuous) {
      // -wtm_fsm_continuous (the continuous coupling): instead of overwriting the carrier with the post-FSM table (an IC jump
      // that breaks 2nd-order accuracy on TR-BDF2/adaptive), KEEP the smooth pre-FSM GW result as starting_wtd
      // and record FSM's per-cell volume change V(post)-V(pre) to fold into the next step's recharge below.
      if (mpi_rank == 0) {
        const size_t n = arp.wtd.size();
        fsm_delta_r0.resize(n);
        const auto* w   = arp.wtd.data();       // post-FSM
        const auto* wm  = arp.wtd_mid.data();   // pre-FSM (== starting_wtd this step)
        const auto* por = arp.porosity.data();
        // MEASURED IN FILLSPILLMERGE'S OWN VOLUME, not the solver's. FillSpillMerge counts standing
        // water at slope 1 and pore space at slope porosity, with a sharp corner at the land surface
        // (fill_spill_merge.hpp, the wtd_vol accumulation; pinned in test_fsm_water_ledger.cpp).
        // storedVolume() smooths that corner and sits 0.5 * width * (1 - porosity) above it at the
        // surface -- 3.75 mm at the default width and porosity 0.25 -- so a delta taken with
        // storedVolume() disagreed with the water FillSpillMerge actually moved by that much for
        // every cell it filled from, or emptied to, the surface. The delta is a SOURCE: the solve adds
        // exactly what it is given, so it must be given exactly what FillSpillMerge placed. With this
        // measure, sum(delta x area) = runoff in - ocean spill for every call (FSMLEDGER, below).
        // Continuous in the water table, so it carries no switch for the rank count to trip over.
        const auto fsm_volume = [](const double wtd, const double porosity) {
          return wtd > 0.0 ? wtd : porosity * wtd;
        };
        for (size_t k = 0; k < n; k++)
          fsm_delta_r0[k] = fsm_volume(w[k], por[k]) - fsm_volume(g_flow.base[k], por[k]);
        // To here fsm_delta_r0 is the WHOLE step's placement (the ledger below reads it as such);
        // after the ledger it becomes the change in it, which is what the grid has not yet received.
        // output.trace: [fsm] -- THE LEDGER, part 2 of 2. FillSpillMerge neither makes nor loses water,
        // so what it placed on land must equal what it was handed less what it spilled, to the ocean and over a
        // catchment boundary.
        // `placed` is the area-weighted sum of the delta the solve will be given; `open` is the
        // difference, which is round-off when the delta is measured in FillSpillMerge's own volume.
        if (user_context.fsm_trace) {
          double placed = 0.0, left = 0.0;
          for (size_t k = 0; k < n; k++) {
            left += arp.runoff(k) * arp.area_of(k);
            if (arp.land_mask(k) != 0) placed += fsm_delta_r0[k] * arp.area_of(k);
          }
          const double spill = arp.total_loss_to_ocean - ledger_ocean0, over = arp.total_loss_over_boundary - ledger_boundary0;
          PetscPrintf(PETSC_COMM_WORLD,
                      "FSMLEDGER runoff_in=%.12e ocean_spill=%.12e placed=%.12e runoff_left=%.12e open=%.6e boundary_spill=%.12e\n",
                      ledger_runoff_in, spill, placed, left, placed - (ledger_runoff_in - spill - over - left), over);
        }
        // The next step's guess: the whole placement.
        g_flow.pending.assign(fsm_delta_r0.begin(), fsm_delta_r0.end());
        g_flow.pending_dt = user_context.step.dt;    // ...and it was worked out for a step of this length
        g_flow.owed.resize(n);
        g_flow.report.resize(n);
        // What each cell KEPT of the surface exchange through the pass just solved: the placement
        // the grid carried, less the surface water that arose at the cell (its skim above all).
        g_flow.x_now.resize(n);
        for (size_t k = 0; k < n; k++) g_flow.x_now[k] = g_flow.P[k] - g_flow.offer[k];
        for (size_t k = 0; k < n; k++) {
          const double inc = fsm_delta_r0[k] - g_flow.P[k];   // what no solve has delivered yet
          g_flow.P[k]      = fsm_delta_r0[k];
          g_flow.owed[k]   = inc;
          fsm_delta_r0[k]  = inc;
          // THE TABLE OF RECORD: the solve's table with the owed water on it. The solve's table has
          // received the placement through the step, leak and all, so it is the state the model is
          // in; the owed water is assigned and will be delivered by the next solve, so leaving it
          // off would make the run log's stored volume miss water that has not left. The table
          // FillSpillMerge just wrote (the base with the whole placement dropped on at once) is not
          // a state the model was ever in.
          const double due = inc + (g_flow.returned.size() == n ? g_flow.returned[k] : 0.0);   // owed, with skim given back
          g_flow.report[k] = record_cell(wm[k], due, por[k], arp.land_mask.data()[k] != 0);
        }
        // ...AND IT IS LEVELED BEFORE IT IS REPORTED (Andy, 2026-12-18: either run the leveling
        // and then look for level lakes, or do not expect them). The solve's table is always one
        // leveling behind: what FillSpillMerge works out reaches it only as a source in the next
        // solve, so lakes in it are level to millimeters, not exactly (1.7e-03 m on tests/multilake).
        // The standing rule is that the output state is the table AFTER FillSpillMerge, so
        // FillSpillMerge is run on the table of record with nothing offered. That only spreads the
        // water already there. Each cell it moves is written through the solve's count of stored
        // water, as under impulse, so the reported volume is unchanged. It touches the reported
        // table alone; the solve's state is not affected. Its ocean spill is not booked as leaving: it is the
        // water owed to the next step where it stands on a lake at its sill, which the next solve receives
        // and sheds. It is kept as ArrayPack::water_in_transit, which the run log adds to the table's volume.
        {
          // FillSpillMerge's own table stays in arp.wtd (the lake ceiling reads it below).
          part.to(ST::COUPLE_LEVEL);
          // AN INSTRUMENT, NOT A BEHAVIOR (2026-12-29, branch sopond-sill-trace): with WTM_TRACE_PLACE_CELL=<row>,<column>
          // set, every FillSpillMerge call of the continuous coupling prints that one cell: the solve's table (solve),
          // the table FillSpillMerge was run on (base: the solve's less the placement the grid carries), the table
          // FillSpillMerge left (post), the surface water offered at the cell (offer), the whole step's placement in
          // FillSpillMerge's volume (placed = fsm_volume(post) - fsm_volume(base)), its part no solve has delivered
          // (owed), the table of record before the leveling (record), and the solve's count of stored water at the
          // solve's table and at the base (V_solve, V_base). It reads only; it changes no number.
          static const char* place_cell = std::getenv("WTM_TRACE_PLACE_CELL");
          double record_before_leveling = 0.0, post_before_leveling = 0.0;
          long   place_k = -1;
          if (place_cell) {
            int prow = -1, pcol = -1;
            if (std::sscanf(place_cell, "%d,%d", &prow, &pcol) == 2 && prow >= 0 && pcol >= 0 && prow < arp.frame.rows
                && pcol < arp.frame.columns) {
              place_k                = static_cast<long>(prow) * arp.frame.columns + pcol;
              record_before_leveling = g_flow.report[place_k];
              post_before_leveling   = w[place_k];
            }
          }
          const double spill = level_table_of_record(params, deps, arp, g_flow.report);
          if (place_k >= 0) {
            const size_t k = static_cast<size_t>(place_k);
            PetscPrintf(PETSC_COMM_WORLD,
                        "PLACECELL solve_no=%lld dt=%.17g solve=%.17g base=%.17g post=%.17g offer=%.17g placed=%.17g owed=%.17g "
                        "record=%.17g record_leveled=%.17g V_solve=%.17g V_base=%.17g\n",
                        static_cast<long long>(params.solves_done) + 1, user_context.step.dt, wm[k], g_flow.base[k], post_before_leveling,
                        g_flow.offer[k], g_flow.P[k], g_flow.owed[k], record_before_leveling, g_flow.report[k],
                        storedVolume(wm[k], por[k]), storedVolume(g_flow.base[k], por[k]));
          }
          part.to(ST::COUPLE_RANK0);
          arp.runoff.setAll(0);
          // output.trace: budget -- WHAT THE TABLE OF RECORD HOLDS AGAINST THE SOLVE'S, and what the leveling
          // FillSpillMerge above sent to the ocean unbooked (OWEDTRACE, every coupling call). Answer-neutral.
          if (user_context.budget_trace) {
            double placed = 0.0, given = 0.0, owed = 0.0, rec = 0.0;
            // HOW MUCH WATER FILLSPILLMERGE MOVES, not only its net (2026-12-25): the net placement sums to the
            // runoff less the spill and can be small while water is carried from cell to cell. `moved` is the
            // sum of the absolute placement (m^3) and `moved_max` the largest at one cell (m); `owed_moved` and
            // `owed_max` the same for this pass's increment, what no solve has delivered yet.
            double moved = 0.0, moved_max = 0.0, owed_moved = 0.0, owed_max = 0.0;
            for (size_t k = 0; k < arp.land_mask.size(); k++) {
              if (arp.land_mask(k) == 0) continue;
              const double area = arp.area_of(k);
              placed += (g_flow.pending[k]) * area;
              given  += (g_flow.P[k] - g_flow.owed[k]) * area;
              owed   += g_flow.owed[k] * area;
              rec    += (storedVolume(g_flow.report[k], por[k]) - storedVolume(wm[k], por[k])) * area;
              moved      += std::fabs(g_flow.pending[k]) * area;
              moved_max   = std::max(moved_max, std::fabs(g_flow.pending[k]));
              owed_moved += std::fabs(g_flow.owed[k]) * area;
              owed_max    = std::max(owed_max, std::fabs(g_flow.owed[k]));
            }
            PetscPrintf(PETSC_COMM_WORLD,
                        "OWEDTRACE step=%lld placed=%.12e delivered=%.12e owed=%.12e record_minus_solve=%.12e "
                        "level_spill=%.12e moved=%.6e moved_max=%.6e owed_moved=%.6e owed_max=%.6e\n",
                        static_cast<long long>(params.solves_done) + 1, placed, given, owed, rec, spill, moved, moved_max,
                        owed_moved, owed_max);
          }
          // What the leveling sent over a sill is still the model's water (ArrayPack::water_in_transit): the
          // owed water, which the next step's solve receives and sheds. Kept with the table it was taken from.
          arp.water_in_transit = spill;
        }
      }
    } else {
      // IMPULSE: FillSpillMerge has written its answer straight into the table. WRITE IT THROUGH THE
      // SOLVE'S COUNT OF STORED WATER. FillSpillMerge counts water with a sharp corner at the land
      // surface (depth above, porosity x depth below), as the solve also did in v2.0.1. Since the
      // BDF2-on-V work (31e802c) the solve counts it with storedVolume(), the same corner rounded over
      // solver.smoothing.storativity_surface, which is up to 0.5 x width x (1 - porosity) larger near
      // the surface (3.75 mm at the defaults). Left as FillSpillMerge wrote it, every cell it parked
      // near the surface was worth that much MORE to the next solve than FillSpillMerge had put there,
      // and the solve drained and evaporated the difference as real water, every step: -8.115e-03 of
      // recharge over 20 solves on tests/dt_invariance with runoff_ratio 0.3, predicted from the two
      // counts and measured from the run log to within 25 m^3 per step
      // (benchmark/impulse_storage_measure/README.md). So each cell FillSpillMerge moved is given the
      // depth whose storedVolume() is the pre-FillSpillMerge storedVolume() plus the change
      // FillSpillMerge made in its OWN count. The water is then the same in both, which is what
      // `continuous` has done since 419c76e by handing that change to the solve as a source. Cells
      // FillSpillMerge did not move are left bit-identical. A lake surface ends within the rounding of
      // flat: the two counts differ by less than 0.04 mm one meter above the surface.
      if (mpi_rank == 0) {
        auto*       w   = arp.wtd.data();       // post-FSM, rewritten here
        const auto* wm  = arp.wtd_mid.data();   // pre-FSM
        const auto* por = arp.porosity.data();
        const auto  fsm_volume = [](const double wtd, const double porosity) {
          return wtd > 0.0 ? wtd : porosity * wtd;
        };
        double placed = 0.0, left = 0.0;
        for (size_t k = 0; k < arp.wtd.size(); k++) {
          left += arp.runoff(k) * arp.area_of(k);
          if (arp.land_mask(k) == 0 || w[k] == wm[k]) continue;
          const double before = storedVolume(wm[k], por[k]);
          w[k] = wtdFromStoredVolume(before + fsm_volume(w[k], por[k]) - fsm_volume(wm[k], por[k]), por[k]);
          placed += (storedVolume(w[k], por[k]) - before) * arp.area_of(k);
        }
        // output.trace: [fsm] -- the same ledger line `continuous` prints, read from the table just
        // written: what the solve will find placed, against what FillSpillMerge was handed less what
        // it spilled to the ocean. `open` is round-off when the table is written through storedVolume().
        if (user_context.fsm_trace) {
          const double spill = arp.total_loss_to_ocean - ledger_ocean0;
          PetscPrintf(PETSC_COMM_WORLD,
                      "FSMLEDGER runoff_in=%.12e ocean_spill=%.12e placed=%.12e runoff_left=%.12e open=%.6e\n",
                      ledger_runoff_in, spill, placed, left, placed - (ledger_runoff_in - spill - left));
        }
      }
    }
    if (!fsm_continuous) {
      // FSM changed rank-0 arp.wtd; resync the distributed carrier so the next solve starts from it. On BOTH
      // recharge paths: which loop builds the recharge does not decide what the solve starts from.
      //
      // THIS LINE ALSO RESETS CROSS-RANK DRIFT, and that is worth knowing because it is invisible from the
      // line itself. It overwrites EVERY rank's starting_wtd from RANK 0's array, for EVERY cell -- not just
      // the ones FSM touched. So under `impulse` any divergence the distributed solve accumulates is wiped
      // once per step. `continuous` does not run this line at all (it is the branch above), so its drift
      // compounds. Measured n=1 vs n=6 on tests/golden's runoff fixture, max|dwtd| per report:
      //     continuous  8.212e-10 -> 1.284e-09 -> 7.137e-09     grows
      //     impulse     8.981e-12 -> 8.995e-12 -> 1.576e-11     flat
      // It does NOT track snes_stol (floors at 2.243e-08 for both 1e-10 and 1e-12), which is the signature
      // of accumulation-with-periodic-reset rather than round-off. The excess lands in a handful of DEEP
      // cells (wtd -14.5 m, -24.7 m) where low storativity turns a small volume difference into a large head
      // difference; the MEDIAN land cell is ~2e-12 under both couplings.
      //
      // The corollary matters more than the finding: impulse's tight cross-rank agreement is partly an
      // ARTEFACT of this broadcast, not evidence that the parallel solve agrees. Any cross-rank tolerance
      // calibrated under impulse was measuring a resynchronised system. See task #39.
      user_context.layout->from_zero(arp.wtd.data(), user_context.starting_wtd);
    }

    // LAKE STAGE, write site B of two, and the reason the array exists. FSM has just decided where the
    // lake surfaces are; record that as a DEPTH above topo for the active-set obstacle to read next step.
    // Done in BOTH couplings: under overwrite it merely reproduces max(0, starting_wtd) (so this is
    // bit-identical), but under fsm_continuous starting_wtd deliberately stays PRE-FSM, and this is then
    // the only surviving record of the stage. That is exactly what used to collapse the obstacle to the
    // land surface and drain every lake (island fixture: 5.6986 m -> 0.0000 m).
    part.to(ST::COUPLE_CEILING);
    {
      std::vector<double> stage_r0;
      if (mpi_rank == 0) {
        stage_r0.resize(arp.wtd.size());
        const auto* w = arp.wtd.data();
        const auto* wm = arp.wtd_mid.data();  // pre-FSM (== starting_wtd under continuous)
        for (size_t k = 0; k < stage_r0.size(); k++) {
          double stage = std::max(0.0, static_cast<double>(w[k]));
          // EXPERIMENT: under continuous, do not demand removal of water the delta already moves.
          if (fsm_continuous) stage = std::max(stage, std::max(0.0, static_cast<double>(wm[k])));
          stage_r0[k] = stage;
        }
      }
      if (mpi_rank == 0 && fsm_continuous) g_flow.stage = stage_r0;   // for the next step's ceiling, below
      set_lake_ceiling(params, user_context, std::move(stage_r0));
    }
  }
  part.to(ST::COUPLE_SCATTER);

  // Carrier reset (approach B). FillSpillMerge has now CONSUMED this step's runoff (routed it to lakes/ocean),
  // so zero the rank-0 arp.runoff carrier explicitly before the next step's contributors accumulate into it.
  // Every writer of arp.runoff is ADDITIVE -- the infiltration-excess arm below, the saturation-excess gather
  // (gather_saturation_excess_to_zero), and FSM's own ponded `+= wtd`. So the carrier's lifecycle is one clean loop:
  // zero here -> += all contributors -> one FSM consumes -> zero. This replaces the prior scheme (the arm
  // OVERWRITING, relying on FSM to leave exactly 0), which left stale runoff on the runoff_ratio-off / rech<=0
  // paths where the overwrite was skipped.
  //
  // ★★ FILLSPILLMERGE HAS THREE INPUTS, AND THE SKIM IS ONLY ONE OF THEM. This surprises people
  // (Andy, 2026-10-03), because the skim is the route one thinks of -- water the solve sheds, handed
  // over for routing. The carrier arp.runoff actually receives:
  //   1. INFILTRATION EXCESS      the runoff_ratio share, debited at the build. Zero when r = 0.
  //   2. SATURATION EXCESS        the skim: water that entered the ground and came back up.
  //   3. FSM'S OWN PONDED WATER   `runoff += wtd; wtd = 0` -- surface water taken DIRECTLY, with no
  //                               collector involved, because it is already above the surface.
  //
  // ROUTE 3 CAN DWARF ROUTE 2 BY FOUR OR FIVE ORDERS, and the first step of a run with a supplied
  // initial water table is where it does. MEASURED on tests/fsm_consistency's fixture at r = 0,
  // routing: continuous, initial_water_table: supplied:
  //       saturation excess, step 1   1.492220e+06   (total_surface_removed)
  //       FSM's ponded input          ~8.6e+10       (inferred: 7.21e+10 spilled + 1.39e+10 left)
  //       spilled to ocean, cycle 0   7.213808e+10   (total_loss_to_ocean, and it NEVER changes again)
  //
  // WHY THE SKIM DOES NOT TAKE IT, which is the part worth knowing: the active-set constraint is
  // `w <= lake_stage` (transient_groundwater.cpp, PROJECT ONTO THE FEASIBLE SET), and lake_stage is
  // seeded at startup to max(0, initial_wtd) -- i.e. AT the supplied lake level. So on step 1 that
  // water sits exactly at its ceiling, nothing is above the obstacle, and there is nothing to skim.
  // The seeding is not an oversight: seeding lake_stage to zero instead drained every supplied lake
  // for one step and moved five golden fixtures (see the LAKE STAGE note at the per-cycle load).
  // So a supplied initial lake has exactly one way out -- route 3 -- and FSM decides from the terrain
  // whether to keep it. On this fixture it kept 16% and sent the rest to sea, in ONE pass.
  //
  // THE CONSEQUENCE FOR READING A RUN LOG: under `continuous` that one-time export also arrives as
  // the NEXT step's source, so d_rech reads -7.193357e+10 at step 2 and +1.4478e+08 at steps 1 and 3.
  // The water is correctly booked in total_loss_to_ocean; it is the SOURCE column that is mislabelled,
  // which is the open item at the booking below. Steady state is route 2's trickle, not route 3.
  //
  // ★★ THE DEBIT-ONCE-PER-PARCEL INVARIANT. This is the one place it is stated; the sites that
  // implement it point here. Everything above describes the DEPOSIT side -- what accumulates into
  // arp.runoff for FillSpillMerge to route. The invariant ties that to the recharge grid:
  //
  //     EVERY PARCEL DEPOSITED INTO arp.runoff IS SUBTRACTED FROM THE RECHARGE GRID EXACTLY ONCE.
  //
  // Equivalently, the grid the solver sees is
  //
  //     recharge = forcing - infiltration_excess - saturation_excess + FSM
  //
  // TWO DEBIT TERMS, ONE DEBIT PER PARCEL. The "once" counts parcels of water, not terms -- the two
  // terms cover DISJOINT sets, and their disjointness is the substance of the invariant rather than a
  // happy accident:
  //   infiltration_excess  rain that never enters the ground. Knowable from the FORCING alone, so it
  //                        is debited when the grid is BUILT (build_step_recharge, both paths), before
  //                        the solve ever sees that water. COMPUTED ONCE PER STEP, from that step's
  //                        forcing -- Andy's decision, 2026-10-03: "runoff_ratio should in general be
  //                        allowed to change, so the infiltration-excess split should be computed once
  //                        per step." It is not a constant of the run. arp.runoff_ratio is
  //                        interpolated start->end once per CYCLE by UpdateTransientArrays, exactly as
  //                        precip is, and re-scattered to runoff_ratio_vec each cycle for the
  //                        distributed path (the serial path reads arp directly). So the ratio has
  //                        CYCLE resolution while the split has STEP resolution: within a cycle every
  //                        step uses the same ratio but its own recharge, which is as fine-grained as
  //                        the forcing allows. The two readings only differ for a transient run; under
  //                        a static forcing, which every fixture here uses, they coincide.
  //                        EXCEPT UNDER evaporation.method: iterated AT MORE THAN ONE PASS (#137): the split
  //                        acts on P - ET_eff, and ET_eff is re-evaluated at the end of every pass, so
  //                        the split is re-taken there too (update_et_eff_for_next_pass) and the grid
  //                        debited by its CHANGE. It is still removed before the next solve runs, which
  //                        is what keeps it disjoint from the saturation excess below.
  //   saturation_excess    water that entered, reached the surface, and was shed. Knowable only from a
  //                        SOLVED state, so it is debited PER PASS, after the solve produces it.
  // A parcel cannot be in both: the infiltration share is removed from the grid before the solve runs,
  // so it cannot also surface as saturation excess. The two timings exist because the physics differs
  // in WHEN each becomes knowable -- not because they are different kinds of bookkeeping.
  //
  // THE TWO FAILURES IT FORBIDS, and both have happened in this code:
  //   a deposit with NO debit      -- water created. #15/#16's class: a share routed to FSM, or
  //                                   discarded, while the grid still carried it.
  //   a parcel debited TWICE       -- water destroyed. #47's class: an obstacle removing water the FSM
  //                                   delta was already moving.
  // The ordering that makes it hold today is load-bearing and is noted at each site. It is ASSERTED
  // nowhere yet; tests/runoff_split is the intended home (#136 step 5), as a per-step identity
  // between what arp.runoff received and what the grid gave up -- which needs no derived expectation
  // and would have caught both failures above.
  if (distribute_recharge) {
    // -wtm_fsm_continuous (the continuous coupling): fold FSM's per-cell volume change onto the recharge source for the next
    // step. Added AFTER distributed_recharge so the runoff ratio does not take a second cut of water FSM has
    // already routed -- that ordering is load-bearing.
    //
    // KNOWN DEFECT (why this is still opt-in). SumDV is NOT zero: it is rr + s - spill, where rr is the
    // infiltration excess (genuinely new water, correctly booked here), s the saturation excess (already
    // booked once as recharge, and again in total_surface_removed) and spill FSM's discharge to sea (already
    // booked in total_loss_to_ocean). Because total_added_recharge counts ALL of rech_source
    // (transient_groundwater.cpp, set_starting_values), s is double-counted as an input and the spill is
    // double-subtracted, so the water budget stops closing: measured on the dome fixture at 18.5% of recharge
    // vs 1.09% for the overwrite path, with storage/evap/ocean fluxes identical to 5-6 figures. The physics
    // may be unaffected -- but the diagnostic that would prove it is what this breaks, so do not default this
    // on until rech_source's solve role and total_added_recharge's budget role are separated.
    //
    // Also unverified: keeping the pre-FSM table as the step baseline leaves above-surface water in the
    // column for one more step, where the exfiltration rule sees it while this term also removes it.
    // Into its OWN carrier, not rech_source. rech_source is BOTH the solve's source and the quantity
    // set_starting_values books as EXTERNAL input (total_recharge_direct, columns 19/9), and the delta is
    // internal redistribution, not external water. Keeping them separate lets the SOLVE see both -- the
    // exact budget is defined on the full source -- while the external columns report only what entered
    // the domain. A scatter (assign, not +=) is deliberate: the delta belongs to ONE step, so assigning
    // makes the carrier self-clearing.
    if (fsm_continuous) {
      // THE ITERATED RECHARGE GRID (Andy, 2026-10-01):
      //
      //     recharge = recharge - skim + FSM
      //
      // applied IN PLACE to the one recharge grid, every pass. rech_source IS that grid: it is built
      // once per step from the forcing (build_step_recharge, before the pass loop) and is excluded
      // from the per-pass snapshot restore, because it is the ITERATE of a fixed-point iteration and
      // rolling it back between iterations would destroy the iteration.
      //
      // WHY THIS REPLACED A SEPARATE CARRIER SUMMED INTO THE SOURCE. The old form left the source as
      // `rech_source + fsm_delta_vec` with rech_source rewound every pass, so the map was
      // F -> V_target - V(solve(S, R_0+F)). A lake absorbs added source almost one-for-one, so
      // dV/dF ~ 1 and the multiplier is ~ -1: measured as an alternation 1.208e+07 / 6.240e+06 damped
      // at only 0.99916 per two-pass cycle, i.e. an iteration that never converged. Updating the grid
      // itself makes the map act on the running source, with derivative 1 - dV/dR ~ 0.
      //
      // AND WHY ONE GRID RATHER THAN AN ACCUMULATING CARRIER. Accumulating into the carrier was tried
      // and fails two ways, both measured: cleared per step it discards the final pass's correction
      // (iterations: 1 then books FSM's work without delivering it -- loss_to_ocean 7.87e+10 ->
      // 5.92e+12), and never cleared it parks the one-time disposal of the initial condition's surface
      // water at -7.91e+10 forever, which add_recharge then clips away at 92% of cells (99.85% of the
      // carrier discarded) while the run loses 1.427e+10 m^3 -- 99.9% of its external recharge. Both
      // failures come from one array holding two quantities: a within-step running correction and a
      // cross-step handoff. There is now one quantity, and it is the recharge.
      //
      // THE SKIM IS ONE-WAY. It only ever removes, and cells it removes from may receive water back
      // through the FSM term -- that is the redistribution, and both legs are local: debited where the
      // water left, credited where it landed.
      const wtm::Layout& layout = *user_context.layout;
      const auto         mask   = layout.read_own(user_context.mask);
      const auto         excess = layout.read_own(user_context.saturation_excess_dist_vec);
      {
        const auto rech = layout.write_own(user_context.rech_source);
        for (int n = 0; n < layout.own(); n++)
          // DEBIT 2 of 2, saturation excess. PER PASS, because this water only exists once a solve
          // has produced it -- see the debit-once-per-parcel invariant above. Disjoint from debit 1 by
          // construction: the infiltration share left the grid before the solve ran.
          if (mask[wtm::OwnCell{n}] != 0) rech[wtm::OwnCell{n}] -= excess[wtm::OwnCell{n}];
      }
      accumulate_into_owned(user_context, fsm_delta_r0.data(), user_context.rech_source);
      // THE HANDOFF: this pass's FillSpillMerge leg, ASSIGNED. If another pass follows, its solve
      // absorbs the increment and this value is overwritten by that pass's own -- so what survives
      // the loop is always the one no solve has seen. One expression serves every pass count.
      //
      // THE FSM LEG ALONE, WITHOUT THE SKIM DEBIT, and the difference from the grid update just above
      // is the step boundary. Inside a step the state is rolled back before the next pass, so the
      // skimmed water is back in the table and the grid must stop supplying it: `- skim` there is
      // right. Across the boundary the state is KEPT. The solve that produced the skim has already
      // taken that water out of the table (the active set holds the cell at its ceiling), and
      // FillSpillMerge has routed it; the only thing no solve has seen is where FillSpillMerge put it.
      // Handing over `FSM - skim` took the skim out a second time. Measured on a filling lake
      // (tests/lake_fill): 44 to 52 % of the recharge unaccounted with the debit, 1e-09 without.
      // The debit came in with the handoff itself (a039257, 2026-10-02), copied from the line above,
      // and was checked only on a lake at its sill, where the surplus spills whatever the path.
      user_context.layout->from_zero(fsm_delta_r0.data(), user_context.coupling_handoff);
      // ...and the skim this pass gave back (a negative saturation excess; take_step), which no
      // solve has delivered either.
      {
        const auto handoff = layout.write_own(user_context.coupling_handoff);
        for (int n = 0; n < layout.own(); n++) {
          const wtm::OwnCell c{n};
          if (mask[c] != 0 && excess[c] < 0.0) handoff[c] -= excess[c];
        }
      }
      // The delta ALSO lands in its own array, ASSIGNED not accumulated, as a PER-PASS DIAGNOSTIC and
      // nothing else: the adaptive estimator reads it to identify the cells FillSpillMerge touched
      // (transient_groundwater.cpp, the COUPLING population), and the outer convergence measure reads
      // it to report what moved. It is no longer part of the solver's source, so it carries no state
      // between passes and has no lifetime to get wrong.
      user_context.layout->from_zero(mpi_rank == 0 ? g_flow.P.data() : fsm_delta_r0.data(),
                                      user_context.fsm_delta_vec);
      // The table of record replaces the one FillSpillMerge wrote (see g_flow.report above). The lake
      // ceiling has already been read from FillSpillMerge's table, which is where the sill shows.
      if (mpi_rank == 0) std::copy(g_flow.report.begin(), g_flow.report.end(), arp.wtd.data());
    }
    // OUTPUT STATE = the immediate post-FSM table, ALWAYS. This gather copies starting_wtd back into
    // rank-0 arp.wtd -- the array saveGDAL writes, for both the snapshots and the final answer. Under
    // `impulse` starting_wtd was overwritten WITH the post-FSM table above, so the gather is a round trip
    // and the levelled lakes survive it. Under `continuous` starting_wtd deliberately stays PRE-FSM, so
    // gathering here would DISCARD FillSpillMerge's levelling one line after it was computed, and every
    // raster the run writes would show the model mid-thought: mass balance worked through, but the water
    // not yet spread across the lakes. Lakes are unlevelled by construction in that state, so it is not a
    // physically consistent thing to report. The round trip therefore belongs to the impulse path only --
    // under continuous, arp.wtd already holds the post-FSM table (gathered at the TOP of this function,
    // then modified in place by FillSpillMerge on rank 0) and must be left alone. arp.wtd is rank-0-only
    // by design, so skipping the collective here costs no other rank anything.
    if (!fsm_continuous)
      FanDarcyGroundwater::gather_wtd_to_all(arp, user_context);
    // The INFILTRATION EXCESS is NO LONGER handed over here. infiltration_excess_dist_vec is left holding the NOMINAL
    // depth and is gathered at the TOP of the next call, scaled by the dt that step actually took --
    // see the note there.
  }
}


// PER-STEP BUDGET TRACE (output.trace: [budget]). Answer-neutral: prints, changes nothing.
//
// WHY IT IS PERMANENT rather than a probe. The exact identity is reported ONCE PER CYCLE (col 17), and
// a cycle is many steps -- so a defect confined to ONE step is diluted by everything around it, and a
// defect that only appears at a coarse step vanishes under refinement before it can be seen. The
// wtd=0 crossing defect (#52) is exactly that shape: 1.88e+07 on the single step where surface water
// first appears, invisible in the cycle sum at finer dt. It was found with a throwaway probe, which
// meant every follow-up question cost a rebuild.
//
// It emits TWO INDEPENDENT computations of the storage change:
//   d_stor_acc    what the solver ACCUMULATED (arp.total_storage_change)
//   d_stor_state  recomputed from the STATE, sum of storedVolume(starting_wtd)*area
// Their agreement is the sharpest available check that the model's story matches what it actually did.
// Measured at 1.8e-14 relative, INCLUDING across the crossing step -- which is how #52 was established
// as a FLUX-REPORTING defect and not a state error.
// SPLIT INTO SAMPLE AND EMIT (#112). The trace describes ONE step, and with the coupling iteration
// a step may take several passes whose count is not known until the outer stop fires -- so the
// values are SAMPLED at the same point as before (post-solve, PRE-coupling) on every pass, and the
// last sample is EMITTED once the step is done. At iterations: 1 this is arithmetically identical
// to the single call it replaces: same sample point, same order (increment solves_done, then print),
// and the running previous-values live in emit so they advance exactly once per step.
struct BudgetTraceSample {
  double v_before = 0, v_after = 0, r = 0, st = 0, o = 0, x = 0, e = 0, b = 0;
  bool   valid    = false;
};

static BudgetTraceSample budget_trace_sample(ArrayPack& arp, AppCtx& user_context, double v_before) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto mask      = layout.read_own(user_context.mask);
  const auto start_wtd = layout.read_own(user_context.starting_wtd);
  const auto porosity  = layout.read_own(user_context.porosity_vec);
  BudgetTraceSample s;
  s.v_before = v_before;
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (wtm::in_the_books(mask[c])) s.v_after += storedVolume(start_wtd[c], porosity[c]) * faces.area(c);
  }
  // THE WHOLE GRID, NOT THIS RANK'S SHARE (2026-12-23). The stored volume above is summed over
  // this rank's own cells, and the five accumulators are each rank's part, which PrintValues adds
  // over the ranks for the run log. Until now the trace printed rank 0's numbers as they stood, so
  // on more than one rank a line described about one rank's share of the grid: on
  // tests/serial_recharge, step 1, d_rech was 1.216124808e+09 on 1 rank and 3.058372930e+08 on 4.
  // The sums are made from the vectors and the arp the solve itself reads and writes.
  double mine[7] = {s.v_after,
                    arp.total_solver_recharge,
                    arp.total_storage_change,
                    arp.total_ocean_outflow_gw,
                    arp.total_surface_removed,
                    arp.total_evap_removed,
                    arp.total_boundary_inflow_gw};
  double all[7]  = {0, 0, 0, 0, 0, 0, 0};
  MPI_Allreduce(mine, all, 7, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  s.v_after = all[0];
  s.r       = all[1];
  s.st      = all[2];
  s.o       = all[3];
  s.x       = all[4];
  s.e       = all[5];
  s.b       = all[6];
  s.valid = true;
  return s;
}

// d_resid is the solve's ledger over the step, the same function the run log's exact_budget_residual is over a
// report (solver_ledger_residual, irf.hpp). Until 2026-12-25 it was written out here by hand and left out the
// off-map inflow (`b`); d_inflow is printed so that term is seen.
static void budget_trace_emit(const Parameters& params, const BudgetTraceSample& s) {
  if (!s.valid) return;
  static double p_r = 0, p_s = 0, p_o = 0, p_x = 0, p_e = 0, p_b = 0;
  PetscPrintf(PETSC_COMM_WORLD,
              "BUDGETTRACE step=%d d_rech=%.9e d_stor_acc=%.9e d_stor_state=%.9e d_ocean=%.9e "
              "d_surf=%.9e d_evap=%.9e d_inflow=%.9e d_resid=%.9e\n",
              params.solves_done, s.r - p_r, s.st - p_s, s.v_after - s.v_before, s.o - p_o,
              s.x - p_x, s.e - p_e, s.b - p_b,
              solver_ledger_residual(s.r - p_r, s.b - p_b, s.st - p_s, s.o - p_o, s.x - p_x, s.e - p_e));
  p_r = s.r; p_s = s.st; p_o = s.o; p_x = s.x; p_e = s.e; p_b = s.b;
}

// THE WATER HANDED ACROSS RANK LINKS IN A STEP (model: fully_coupled; src/lake_link_tally.hpp). Each stage's tally is
// taken at its accepted state (AppCtx::link_stage), in m^3 over that stage. The step is composed from them as the
// water one lake moves to another enters the lakes' step balance: the plain sum of the two stages
// (trbdf2::lake_moved_step). NOT as the step's shed to the ocean, C1*E1 + E2: stage 2 carries C2 x stage 1's shed
// away from a lake cell and nothing of its moves (trbdf2::lake_stage2_carried), so the two compose differently.
// Composed as the shed, a steady overflow q across a link read (C1*gamma + 1 - gamma) q dt = 1.1213 q dt.
// Sampled after every coupling pass like the budget trace; the accepted pass's sample is booked once the step is
// accepted.
static wtm::LakeLinkTally link_step_sample(const AppCtx& uc) {
  const wtm::LakeLinkTally& a = uc.link_stage[0];
  const wtm::LakeLinkTally& b = uc.link_stage[1];
  wtm::LakeLinkTally s;
  s.sent           = trbdf2::lake_moved_step(a.sent, b.sent);
  s.received       = trbdf2::lake_moved_step(a.received, b.received);
  s.largest        = std::max(a.largest, b.largest);
  s.links          = a.links + b.links;
  s.links_received = a.links_received + b.links_received;
  return s;
}

// THE SAME WATER COUNTED AT BOTH ENDS, OVER THE RANKS, FOR AN ACCEPTED STEP. A call to all the ranks; every rank books
// the same sums. A step whose two counts differ by more than rounding is counted, and the end of the run says so
// (run()); it changes nothing. LINK_ROUNDING, a share of what was sent, is a PROPOSAL: the two sums add the same
// records' volumes on different ranks in different orders, so they part by a few ulps of the total.
static constexpr double LINK_ROUNDING = 1e-12;
static void link_step_book(const Parameters& params, AppCtx& uc, const wtm::LakeLinkTally& s) {
  double mine[4] = {s.sent, s.received, static_cast<double>(s.links), static_cast<double>(s.links_received)}, all[4];
  double largest = 0.0;
  MPI_Allreduce(mine, all, 4, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(&s.largest, &largest, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
  uc.link_run_sent += all[0];
  uc.link_run_received += all[1];
  const double apart = std::fabs(all[0] - all[1]);
  if (apart > LINK_ROUNDING * std::max(all[0], all[1])) {
    uc.link_steps_apart++;
    uc.link_worst_apart = std::max(uc.link_worst_apart, all[0] > 0.0 ? apart / all[0] : std::numeric_limits<double>::infinity());
  }
  // output.trace: budget. `sent` and `received` in m^3 over the step; `diff` = sent - received; `links` and
  // `links_received`, the records over both stages; `largest_link`, the largest one record's share of `sent`.
  if (uc.budget_trace)
    PetscPrintf(PETSC_COMM_WORLD,
                "LINKTRACE step=%lld sent=%.17e received=%.17e diff=%.3e links=%.0f links_received=%.0f largest_link=%.9e\n",
                static_cast<long long>(params.solves_done), all[0], all[1], all[0] - all[1], all[2], all[3], largest);
}

// THE OUTER CONVERGENCE MEASURE: the fixed-point residual on the RECHARGE GRID.
//
// The coupling iteration's variable is the recharge grid. A pass updates it in place --
// `recharge -= skim; recharge += FSM` -- and "the iteration converged" means THAT STOPS MOVING. So
// the residual is the change in the grid itself between consecutive passes:
//
//     residual = sum_cells | R_pass - R_{pass-1} | * area
//
// MEASURED ON THE ITERATE, NOT ASSEMBLED FROM ITS TERMS, and that is the whole reason for the form.
// Until 2026-10-02 this read fsm_delta_vec -- FillSpillMerge's leg ALONE -- which is a SUBSET of the
// change: it omits the skim. The two agree wherever the skim is zero, which is every fixture that
// runs runoff_ratio: 0, so nothing showed the difference. A residual taken on the iterate cannot
// become a subset; one assembled from terms can, silently, the moment a term is added. (Andy,
// 2026-10-02: "It's tracking the terms that give change in recharge ... Either way, variable naming
// and comments/docstrings should be written to reflect what we are doing.")
//
// L1 OVER CELLS, not the change in the total. The coupling REDISTRIBUTES water -- FSM takes it from
// one place and puts it in another -- so a pass can move a great deal while the domain total is
// unchanged. A scalar total would call such a pass converged.
//
// RECHARGE, NOT THE WATER TABLE, and the reason is definitional rather than empirical (Andy,
// 2026-09-29: the iterations converge as recharge converges; volume is for the convergence of the
// full simulation). Write V for the post-FSM stored volume, P for the pre-FSM table and D = V - P.
// Then always, verified per cell at max|dV - (dD + dP)| = 0.000e+00:
//
//     dV = dD + dP
//
// so a state change is the SUM OF TWO OPPOSING TERMS: the solve pushes water up, FSM moves it back
// down. Measured on tests/fsm_consistency, sum|dD| = 1.110 and sum|dP| = 1.114 while sum|dV| = 0.035
// -- two orders smaller BY CANCELLATION. A state test therefore reads "converged" whenever the two
// halves happen to cancel, which is #61's failure mode in a new place: a stopping test that cannot
// tell a settled step from a step trading water with itself.
//
// The STATE remains the right quantity for the OUTER question -- has the simulation reached steady
// state -- and run.equilibrium_stop still asks it there. Inner loop: the coupling's own variable.
// Outer loop: the answer.
// ALSO THE LARGEST CHANGE AT ANY ONE CELL, in meters of water (max_cell). The passes are stopped on
// that (COUPLING_CELL_TOL in take_step), because a sum over the grid can look settled while a few
// lake cells are still moving: on Esquibel a stop at 1e-4 of the grid total left two cells 1.3 to
// 1.7 cm from the reference where four full passes left none over 1 cm.
static double recharge_grid_residual(AppCtx& user_context,
                                     const std::vector<double>& prev, std::vector<double>& now,
                                     double& max_cell) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto mask = layout.read_own(user_context.mask);
  const auto rech = layout.read_own(user_context.rech_source);
  now.clear();
  now.reserve(static_cast<std::size_t>(layout.own()));
  double local = 0.0, local_max = 0.0;
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    // THE ITERATE: rech_source is the recharge grid the coupling updates in place. It holds a
    // water-equivalent DEPTH for the step, so the cell area converts it to volume and the
    // tolerance keeps the units the per-solve test already uses (#61).
    const double area = faces.area(c);
    const double v    = (mask[c] != 0) ? rech[c] * area : 0.0;
    now.push_back(v);
    if (static_cast<std::size_t>(n) < prev.size()) {
      local += std::fabs(v - prev[n]);
      if (area > 0.0) local_max = std::max(local_max, std::fabs(v - prev[n]) / area);
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(&local_max, &max_cell, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
  return global;
}

// CELLS LEFT BELOW THE HEAD OF EVERY NEIGHBOR, WITH NO SINK OF THEIR OWN (2026-12-23). Counted after each
// accepted step and reported in the ordinary output, so that a run cannot hold such cells in silence.
//
// Groundwater flow cannot put a cell's head under all four of its neighbors': water moves down the head
// gradient, so a cell can only be a low point if something takes water out of it. A cell at the surface sheds
// water, and one within reach of evaporation loses it; those are passed over (on Minneopa Creek at 30 m some
// 250 land cells are such low points at any time, rightly). A cell whose water table is below
// evaporation.extinction_depth has no sink (under model: fully_coupled since 2026-12-26 it evaporates there what its
// precipitation meets, min(L, P), so it has no net sink unless a runoff ratio takes part of that precipitation
// first: wtm::land_rate), and there the count is zero in every run that was checked except
// the ones known to be wrong: long FIXED steps from a saturated start, where a steep cell was left 32 m under
// its lowest neighbor after the first 1-yr step and took more than twelve years to refill
// (benchmark/minneopa/results.txt, 29: 54 such cells after two 1-yr steps, 2 at 0.5-yr steps, none at 0.25 yr
// or shorter, none in any adaptive run). It is the start-of-step half of TR-BDF2's trapezoidal first stage: the
// flux at a steep saturated cell, held for the stage, takes out more water than the cell can lose (results.txt,
// 30: with that stage taken at its end, no such cell). The scheme stays as it is; this says when it happened.
// Counted wherever evaporation in the run as resolved stops at that depth (FanDarcyGroundwater::depth_ramp_applied),
// which is not what evaporation.extinction.acts_on says alone: under model: fully_coupled and under method: iterated
// the depth always tapers (until 2026-12-24 stating the old tapers.depth_extinction: false there only silenced this
// count). Not counted under method: implicit_sink with acts_on: none, where evaporation reaches any depth, nor under
// method: netted, where evaporation is taken out of precipitation and does not draw on the table at all (the depth
// then means nothing).
// Returns the count; *worst gets the most any such cell stands under its lowest neighbor (m of head).
static long cells_below_all_neighbors(const Parameters& params, AppCtx& user_context, double* worst) {
  *worst = 0.0;
  if (!FanDarcyGroundwater::depth_ramp_applied(params)) return 0;
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  // the water table with its ghost cells: T_local is scratch between solves
  layout.update_ghosts(user_context.starting_wtd, user_context.T_local);
  const auto mask      = layout.read_own(user_context.mask);
  const auto start_wtd = layout.read_own(user_context.starting_wtd);
  const auto w = layout.read_local(user_context.T_local);
  const auto z = layout.read_local(user_context.topo_local);
  long   n_here = 0;
  double worst_here = 0.0;
  const auto head = [&](const wtm::LocalCell at) { return z[at] + w[at]; };
  for (int k = 0; k < layout.own(); k++) {
    const wtm::OwnCell c{k};
    if (mask[c] == 0 || !wtm::all_land_around(faces.of(c)) || !(start_wtd[c] < -params.extinction_depth)) continue;
    const double h   = head(layout.local_of(c));
    const double low = wtm::neighbor_heads(head, faces.of(c)).low;
    if (h < low) { n_here++; worst_here = std::max(worst_here, low - h); }
  }
  long n = 0;
  MPI_Allreduce(&n_here, &n, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(&worst_here, worst, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
  return n;
}

// output.trace: budget -- THE TERMS OF ONE REPORT'S BUDGET, each where it stands when the run log row is
// written (REPORTTRACE, printed just before PrintValues). The run log closes the budget on the stored volume of
// rank 0's arp.wtd over the land; BUDGETTRACE closes each step on the solve's own state (starting_wtd) over land: both
// over the cells the books count (wtm::in_the_books, across.hpp). This prints both, and in stored_log_ocean the water
// of rank 0's other cells (the sea, the cells outside the study area and the outlets), which the books leave out and
// which until 2026-12-26 the run log's stored volume included; and the water the coupling still owes the next step
// (coupling_handoff), and every accumulator the run log's residual is made of, summed over the ranks, so that a
// report whose budget does not close can be taken apart term by term. Answer-neutral.
static void report_trace(const Parameters& params, ArrayPack& arp, AppCtx& user_context,
                         int mpi_rank) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto mask      = layout.read_own(user_context.mask);
  const auto start_wtd = layout.read_own(user_context.starting_wtd);
  const auto porosity  = layout.read_own(user_context.porosity_vec);
  const auto handoff   = layout.read_own(user_context.coupling_handoff);
  double mine[14] = {0};
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (!wtm::in_the_books(mask[c])) continue;
    mine[0] += storedVolume(start_wtd[c], porosity[c]) * faces.area(c);
    mine[1] += handoff[c] * faces.area(c);
  }
  mine[2]  = arp.total_shed_to_ocean;
  mine[3]  = arp.total_loss_to_ocean_gw;
  mine[4]  = arp.total_runoff_to_surface;
  mine[5]  = arp.total_infiltration_excess_debited;
  mine[6]  = arp.total_recharge_direct;
  mine[7]  = arp.total_evap_removed;
  mine[8]  = arp.total_ocean_outflow_gw;
  mine[9]  = arp.total_surface_removed;
  mine[10] = arp.total_solver_recharge;
  mine[11] = arp.total_storage_change;
  mine[12] = arp.total_removed_after_step;
  mine[13] = arp.total_shed_over_boundary;
  double all[14] = {0};
  MPI_Allreduce(mine, all, 14, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  double land = 0.0, ocean = 0.0;
  if (mpi_rank == 0)
    for (size_t k = 0; k < arp.wtd.size(); k++)
      (wtm::in_the_books(arp.land_mask.data()[k]) ? land : ocean) += storedVolume(arp.wtd.data()[k], arp.porosity.data()[k]) * arp.area_of(k);
  PetscPrintf(PETSC_COMM_WORLD,
              "REPORTTRACE report=%d stored_log_land=%.12e stored_log_ocean=%.12e stored_solve_land=%.12e handoff=%.12e "
              "shed=%.12e loss_gw=%.12e loss_fsm=%.12e runoff=%.12e debit=%.12e rech_direct=%.12e evap=%.12e darcy=%.12e "
              "surf=%.12e solver_rech=%.12e stor_acc=%.12e removed=%.12e transit=%.12e shed_boundary=%.12e loss_boundary=%.12e\n",
              params.cycles_done, land, ocean, all[0], all[1], all[2], all[3], arp.total_loss_to_ocean, all[4], all[5],
              all[6], all[7], all[8], all[9], all[10], all[11], all[12], arp.water_in_transit, all[13],
              arp.total_loss_over_boundary);
}

static double budget_trace_before(AppCtx& user_context) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto mask      = layout.read_own(user_context.mask);
  const auto start_wtd = layout.read_own(user_context.starting_wtd);
  const auto porosity  = layout.read_own(user_context.porosity_vec);
  double v = 0.0;
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (wtm::in_the_books(mask[c])) v += storedVolume(start_wtd[c], porosity[c]) * faces.area(c);
  }
  double v_all = 0.0;   // over every rank's cells: see budget_trace_sample
  MPI_Allreduce(&v, &v_all, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  return v_all;
}

// routing: off: NOTHING ROUTES THE WATER THE SOLVE HANDS TO THE SURFACE, SO IT LEAVES THE MODEL (2026-12-25). The
// collectors put it in saturation_excess_dist_vec and book it in total_surface_removed, the solve's hand-over to the
// routing, which the model's books count as an internal transfer: FillSpillMerge keeps it or sends it to the ocean.
// With no routing nothing does either; the carrier is zeroed before the next pass and the water is gone. So it is
// booked here, once a step, as run off to the ocean (total_shed_to_ocean, where model: fully_coupled books what ground
// in no depression sheds), as the infiltration excess already is under routing: off (couple_surface_and_recharge,
// "it leaves"). Before, budget_residual grew by all of it: 2.746838157e+10 m3 a 4-yr report, 6.81e-01 of the
// recharge, on tests/lake_in_solve's shipped fixture at routing: off, equal to total_surface_removed's growth to
// every printed digit (job 11080455; benchmark/minneopa/results.txt, section 64). Every rank, its own cells.
static void shed_unrouted_surface_water(ArrayPack& arp, AppCtx& user_context) {
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto excess = layout.read_own(user_context.saturation_excess_dist_vec);
  for (int n = 0; n < layout.own(); n++) arp.total_shed_to_ocean += excess[wtm::OwnCell{n}] * faces.area(wtm::OwnCell{n});
}

// THE HAND-OFF A STEP HAS DELIVERED IS SPENT (2026-12-24). The continuous coupling and the fully coupled model write the
// next step's hand-off over the last one, and the water in transit with it, in every pass. Under impulse, and with
// the routing off, nothing writes either; but a run started from a snapshot of a run that does holds both. The
// build of its first step delivers the hand-off (build_step_recharge), so when that step is ACCEPTED both are
// spent. Before, the same water was delivered again at every step of the run. Not in the build: a rejected attempt
// is built again from the same hand-off. Every rank, its own cells; the water in transit is rank 0's.
static void spend_coupling_handoff(ArrayPack& arp, AppCtx& user_context) {
  const wtm::Layout& layout  = *user_context.layout;
  const auto         handoff = layout.write_own(user_context.coupling_handoff);
  for (int n = 0; n < layout.own(); n++) handoff[wtm::OwnCell{n}] = 0.0;
  arp.water_in_transit = 0.0;
}

// THE COUPLING OF THE FULLY COUPLED MODEL (model: fully_coupled). Called in place of couple_surface_and_recharge after every pass.
// Collective. Since 2026-12-25 the default (dev.fill_spill_merge: false), and since 2026-12-26 the only one: the serial
// FillSpillMerge the key brought back is gone, with the key (CHANGELOG, Removed).
//
// WHY IT CAN GO. In the fully coupled model FillSpillMerge is offered nothing: the solve books what any cell sheds as
// leaving (transient_groundwater.cpp, book_shed), and the runoff split reaches a depression's lake inside the solve
// or is booked as leaving (gather_infiltration_excess_to_zero). Every cell of every depression is a lake member that
// the extended FSM answers for, and every other cell has the ground as its ceiling (set_lake_ceiling). So all
// FillSpillMerge can move is water standing on the solve's table, inside lakes the solve has already leveled
// (output.trace: fsm said where it still moved some, before 2026-12-26; benchmark/minneopa/results.txt, section 86).
//
// WHERE EACH QUANTITY IS DECIDED, all from the pass just solved, none carried from an earlier pass or step:
//   the table of record   the solve's table (gathered here), with the skim this pass gave back laid on
//                         (FlowPlacement::returned, take_step; empty when none was): the only water the solve has not
//                         delivered. Not leveled: its lakes are the extended FSM's. Nothing is in transit.
//   the placement         none: nothing is routed, so P, owed and pending (the next step's guess) are zero, and the
//                         step start adds no guess to the grid (take_step).
//   the recharge grid     not changed: no placement to add, and no saturation excess to take off. This model writes
//                         none: the solve books its shed water itself, and a skim debit is taken only of a positive
//                         excess, so none is given back either (take_step). Were a positive one written, it would have
//                         left the table and be booked nowhere; the FillSpillMerge coupling would route it.
//   the hand-off          the skim given back, as in couple_surface_and_recharge; no placement is owed.
//   the lake ceiling      the solve's own standing water, max(0, wtd), and the ground off the depressions
//                         (set_lake_ceiling). Only cells off the depressions read the ceiling (the projection, the
//                         pin, the first-stage guess), and there it is the ground either way.
static void couple_from_the_solve(Parameters& params, ArrayPack& arp, AppCtx& user_context, int mpi_rank,
                                  bool distribute_recharge) {
  using ST = wtm::SolveTiming;
  ST::Phases part(user_context.solve_timing, ST::COUPLE_GATHER);
  FanDarcyGroundwater::gather_wtd_to_all(arp, user_context);   // arp.wtd: the solve's table, rank 0
  hand_over_infiltration_excess(params, arp, user_context, mpi_rank, distribute_recharge);   // books the split
  part.to(ST::COUPLE_RANK0);
  std::vector<double> stage_r0;
  if (mpi_rank == 0) {
    const size_t n   = arp.wtd.size();
    const auto*  por = arp.porosity.data();
    arp.wtd_mid = arp.wtd;   // the solve's table (the run log's GW-vs-surface columns)
    const auto* wm = arp.wtd_mid.data();
    g_flow.P.assign(n, 0.0);
    g_flow.owed.assign(n, 0.0);
    g_flow.pending.assign(n, 0.0);
    g_flow.pending_dt = user_context.step.dt;
    g_flow.report.resize(n);
    stage_r0.resize(n);
    const bool returned = g_flow.returned.size() == n;
    for (size_t k = 0; k < n; k++) {
      g_flow.report[k] = record_cell(wm[k], returned ? g_flow.returned[k] : 0.0, por[k], arp.land_mask.data()[k] != 0);
      stage_r0[k]      = std::max(0.0, static_cast<double>(wm[k]));
    }
    g_flow.stage = stage_r0;   // the ceiling at the end of this pass, for the next step's start (take_step)
    arp.water_in_transit = 0.0;
    // output.trace: budget -- the same OWEDTRACE line as the FillSpillMerge coupling, so the two can be read alike.
    if (user_context.budget_trace) {
      double rec = 0.0;
      for (size_t k = 0; k < n; k++)
        if (arp.land_mask.data()[k] != 0)
          rec += (storedVolume(g_flow.report[k], por[k]) - storedVolume(wm[k], por[k])) * arp.area_of(k);
      PetscPrintf(PETSC_COMM_WORLD,
                  "OWEDTRACE step=%lld placed=%.12e delivered=%.12e owed=%.12e record_minus_solve=%.12e "
                  "level_spill=%.12e moved=%.6e moved_max=%.6e owed_moved=%.6e owed_max=%.6e\n",
                  static_cast<long long>(params.solves_done) + 1, 0.0, 0.0, 0.0, rec, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    std::copy(g_flow.report.begin(), g_flow.report.end(), arp.wtd.data());   // the table of record
  }
  part.to(ST::COUPLE_CEILING);
  set_lake_ceiling(params, user_context, std::move(stage_r0));
  part.to(ST::COUPLE_SCATTER);
  const wtm::Layout& layout = *user_context.layout;
  const auto         mask   = layout.read_own(user_context.mask);
  const auto         excess = layout.read_own(user_context.saturation_excess_dist_vec);
  const auto         handoff = layout.write_own(user_context.coupling_handoff);
  const auto         delta   = layout.write_own(user_context.fsm_delta_vec);   // no placement this pass
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    delta[c]   = 0.0;
    handoff[c] = (mask[c] != 0 && excess[c] < 0.0) ? -excess[c] : 0.0;
  }
}

// surface_water.remove_after_step (#130/#131): THE DELETION AND ITS BOOKING, IN ONE PLACE (2026-12-25). Called once
// per ACCEPTED step, on every rank, after the coupling passes (take_step says why there).
//
// WHAT LEAVES THE MODEL is what is cut from the solve's table (starting_wtd), because that is the table the next
// step starts from: each owned cell standing above the ground is set to the surface, and its water,
// storedVolume(w) - storedVolume(0), is booked in total_removed_after_step, a loss of the model's books. The same
// function of the same table as every stored volume the books read, so the deletion moves the books by exactly what
// it moves the store.
//
// THE TABLE OF RECORD (arp.wtd, rank 0) is cut too, so that the snapshot of a run that deletes its standing water
// shows none. Under FillSpillMerge it is the solve's table with the water owed to the next step laid on it, and
// leveled (couple_surface_and_recharge). Where owed water stands on a lake, the record's cut takes it, but the
// model has not lost it: the next step's build delivers it from coupling_handoff. It is water the table of record
// does not show, which is what water_in_transit holds, so it goes there: the record's cut less the solve's. Rank 0's
// stored water (ModelStoredVolume) then falls by exactly what was booked. Without FillSpillMerge (routing: off) the
// record is not this step's table at all: it is gathered from the solve's table once per report, after the last
// step, so it is left to that gather and not cut here.
//
// THE FAULT THIS REPLACES (benchmark/minneopa/results.txt, section 64). The deletion was booked in
// total_surface_removed, which the model's books do not count as a loss (it is the solve's hand-over to the
// routing), and booked as depth x area of the record rather than as stored water. On tests/lake_in_solve's shipped
// fixture (continuous, 0.25-yr steps) budget_residual grew by 1.972647710e+10 m3 a 4-yr report, 4.89e-01 of the
// recharge: the water that left. Of the 1.982147284e+10 booked against it, 9.474832e+07 was depth x area against
// stored water (where water stands w deep, storedVolume(w) - storedVolume(0) is w less nearly
// 0.5 x storativity_surface x (1 - porosity), 0.00375 m here, the smoothing of the surface; 18 cells, every step)
// and 2.63e+05 the owed water above, still the model's. Job 11079950.
//
// output.trace: budget prints REMOVEDTRACE for the step: `removed` (booked), `record_cut` (the table of record's
// stored water cut, rank 0), `to_transit` (what of that the model keeps), `cells` (solve cells cut), and
// `model_before`, `model_after` (ModelStoredVolume around the deletion: model_before - model_after = removed).
static void remove_standing_water(const Parameters& params, ArrayPack& arp, AppCtx& user_context, int mpi_rank) {
  const double model_before = (user_context.budget_trace && mpi_rank == 0) ? ModelStoredVolume(params, arp) : 0.0;
  double mine[2] = {0.0, 0.0};   // this rank's water cut, its cells
  const wtm::Layout&    layout = *user_context.layout;
  const wtm::FaceTable& faces  = *user_context.faces;
  const auto start_wtd = layout.write_own(user_context.starting_wtd);
  const auto porosity  = layout.read_own(user_context.porosity_vec);
  for (int n = 0; n < layout.own(); n++) {
    const wtm::OwnCell c{n};
    if (start_wtd[c] > 0) {
      const double p = porosity[c];
      mine[0] += (storedVolume(start_wtd[c], p) - storedVolume(0.0, p)) * faces.area(c);
      mine[1] += 1.0;
      start_wtd[c] = 0;
    }
  }
  arp.total_removed_after_step += mine[0];
  double all[2] = {0.0, 0.0};
  MPI_Allreduce(mine, all, 2, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
  double record_cut = 0.0;
  if (params.fsm_on && mpi_rank == 0) {
    for (unsigned int i = 0; i < arp.topo.size(); i++)
      if (arp.wtd(i) > 0) {
        record_cut += (storedVolume(arp.wtd(i), arp.porosity(i)) - storedVolume(0.0, arp.porosity(i))) * arp.area_of(i);
        arp.wtd(i) = 0;
      }
    arp.water_in_transit += record_cut - all[0];
  }
  if (user_context.budget_trace)
    PetscPrintf(PETSC_COMM_WORLD,
                "REMOVEDTRACE step=%lld removed=%.12e record_cut=%.12e to_transit=%.12e cells=%.0f model_before=%.12e "
                "model_after=%.12e\n",
                static_cast<long long>(params.solves_done), all[0], record_cut, params.fsm_on ? record_cut - all[0] : 0.0,
                all[1], model_before, mpi_rank == 0 ? ModelStoredVolume(params, arp) : 0.0);
}

// THE BOOKS OF A CONTINUED RUN (2026-12-25). Called once, right after continue_from_restart has read the state.
// The water in transit is read from the snapshot (the very value the writing run held), and the budget baseline is
// taken now, with ModelStoredVolume, so that it is the stored volume the writing run ended with. Rank 0 holds both.
//
// output.trace: budget ADDS A CHECK OF THE FILE (RESTARTCHECK): the table of record is made again from the snapshot's
// solve table and owed water with the coupling's own functions, and must give band 1 and the water in transit bit for
// bit. Under model: fully_coupled that is record_cell alone (couple_from_the_solve does not level the table of record);
// under routing: continuous it is record_cell and level_table_of_record, at the cost of one FillSpillMerge call on rank
// 0. Defined only where the coupling makes a table of record: model: fully_coupled or routing: continuous, with the
// recharge distributed, and not under remove_after_step, which deletes standing water from the table AFTER the
// leveling (so band 1 is not the leveled table there); elsewhere the line says it was not made and why. A mismatch is
// reported, not refused: the run continues from what the file carries.
static void continue_books_from_restart(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                                        wtm::DepressionHierarchy& deps, const bool distribute_recharge) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  if (rank != 0) return;
  const bool check = user_context.budget_trace;
  // arp.water_in_transit was read with the rest of the state (the carried-state table's row).
  CaptureInitialStoredVolume(params, arp);
  std::fprintf(stdout,
               "budget baseline: %.17g m3 stored at the start of the run (the water table's %.17g m3 and %.17g m3 of "
               "water in transit, from the snapshot)\n",
               params.stored_volume_initial, ComputeStoredVolume(arp), arp.water_in_transit);
  std::fflush(stdout);
  if (!check) return;
  const auto r = wtm::RestartFile::read(params.start_table_path, true);
  const char* why = nullptr;
  if (!params.fsm_on || !distribute_recharge || !params.fsm_coupling_continuous)
    why = "the table of record is leveled only by the fully coupled model and under routing: continuous";
  else if (params.remove_after_step)
    why = "surface_water.remove_after_step deletes standing water from the table after it is leveled";
  const auto* st = r.field("solve_table");
  const auto* ow = r.field("owed");
  const auto* b1 = r.field(wtm::RestartFile::kTable);
  if (!why && !(st && ow && b1)) why = "the snapshot has no solve_table or owed band";
  if (why) {
    std::fprintf(stdout, "RESTARTCHECK not made: %s\n", why);
    std::fflush(stdout);
    return;
  }
  const size_t n   = arp.wtd.size();
  const auto*  por = arp.porosity.data();
  std::vector<double> record(n);
  for (size_t k = 0; k < n; k++) record[k] = record_cell((*st)[k], (*ow)[k], por[k], arp.land_mask.data()[k] != 0);
  const int    nd = arp.fsm_n_depressions, nf = arp.fsm_n_full_depressions;   // the census is a diagnostic: put back
  // The fully coupled model does not level the table of record (couple_from_the_solve), and has nothing in transit.
  const bool   level = !params.lake_path;
  const double spill = level ? level_table_of_record(params, deps, arp, record) : 0.0;
  arp.fsm_n_depressions = nd; arp.fsm_n_full_depressions = nf;
  long   differ = 0;
  double most   = 0.0;
  for (size_t k = 0; k < n; k++)
    if (record[k] != (*b1)[k]) { differ++; most = std::max(most, std::fabs(record[k] - (*b1)[k])); }
  const bool same = differ == 0 && spill == arp.water_in_transit;
  std::fprintf(stdout,
               "RESTARTCHECK %s: the snapshot's solve table and owed water, leveled, give its water table at %ld of %zu "
               "cells (largest difference %.3e m) and %.17g m3 in transit against the %.17g m3 it carries\n",
               same ? "agrees" : "MISMATCH", static_cast<long>(n) - differ, n, most, spill, arp.water_in_transit);
  std::fflush(stdout);
}

void update(
    Parameters& params,
    ArrayPack& arp,
    AppCtx& user_context,
    wtm::DepressionHierarchy& deps) {
  richdem::Timer timer_overall;
  timer_overall.start();
  const double fsm_seconds_at_start = g_fsm_seconds;   // the report's FSM time is what serial FillSpillMerge adds to it
  // output.trace.timing: one report, cut in three (SOLVETIME; src/solve_timing.hpp): what comes before its steps
  // (the snapshot written, fields scattered from rank 0), the steps, and what comes after them (the change
  // over the report, found on rank 0 and sent to the others). The first and the last hold rank 0's work
  // alone, in which the other ranks wait.
  wtm::SolveTiming::Scope  timed_report(user_context.solve_timing, wtm::SolveTiming::REPORT);
  wtm::SolveTiming::Phases timed_report_part(user_context.solve_timing, wtm::SolveTiming::REPORT_BEFORE);
  user_context.solve_timing.tally(wtm::SolveTiming::REPORTS);

  // wtd_old IS a diagnostic snapshot, read only by rank-0 PrintValues. wtd_mid is NOT, despite having
  // started as one: it is the PRE-FSM water table, and under fsm_coupling: continuous it is LOAD-BEARING
  // physics. couple_surface_and_recharge reads it twice -- as the pre-FSM operand of FSM's per-cell volume
  // delta, and as the in-flight ponding the active-set obstacle must yield to so the pin does not destroy
  // water the delta is already moving (19ee097). Maintaining both on rank 0 only is still correct, because
  // every one of those readers is rank-0 serial -- but do not repurpose, reorder or drop wtd_mid on the
  // strength of the word "diagnostic".
  PetscMPIInt mpi_rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &mpi_rank);

  // Distribute the recharge (over each rank's owned cells) instead of the serial
  // rank-0 loop whenever it is safe. The one cross-boundary output the serial recharge
  // produces for FillSpillMerge is arp.runoff = runoff_ratio * rech; when runoff_ratio_on
  // the distributed recharge computes that too and gathers it to rank-0 arp.runoff before
  // the next FSM (below). "Cell-crossing runoff" (infiltration_on) is entirely FSM-internal
  // (rank 0) and does not affect recharge correctness, but no fixture exercises
  // infiltration_on, so we keep that case on the serial path until it has a test. fsm-off
  // always distributes (no FSM consumer at all). See benchmark/DISTRIBUTED_ARP_DESIGN.md.
  const bool distribute_recharge = !params.fsm_on || !params.infiltration_on;

  if (params.run_type == "transient") {
    // UpdateTransientArrays (linear interpolation of the forcing fields from
    // start to end, plus fdepth and the depression hierarchy rebuild) is serial
    // full-grid work; run it on rank 0 (2d). deps and the label/flowdir arrays
    // feed only FillSpillMerge (rank 0). See benchmark/DISTRIBUTED_ARP_DESIGN.md.
    PetscMPIInt trans_rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &trans_rank);
    if (trans_rank == 0) {
      UpdateTransientArrays(params, arp);
      // with transient runs, we have to redo the depression hierarchy every time,
      // since the topography is changing. Only when surface water is routed -- see the
      // equilibrium site for why the guard matters beyond saving the work.
      if (params.fsm_on) build_depressions(params, arp, deps, user_context);
    }
    // Re-scatter topo/fdepth (and ksat, unchanged) from rank-0 arp to the solve's
    // DMDA vectors so the groundwater solve uses the CURRENT topography this cycle.
    // Those vectors are otherwise scattered only once at init, so without this the
    // solve would ignore the transient topography change entirely. scatter_static_fields
    // now sources from rank 0, so no broadcast of arp.topo/fdepth is needed. See
    // benchmark/DISTRIBUTED_ARP_DESIGN.md (Phase 2e/2f).
    scatter_static_fields(user_context, arp);

    // Runs that distribute the recharge read the forcing (precip, evap,
    // open_water_evap, runoff_ratio) from the DMDA vecs. UpdateTransientArrays just
    // re-interpolated those on rank 0, so re-scatter them each cycle. (The serial
    // rank-0 recharge reads arp directly, so needs no scatter.)
    if (distribute_recharge)
      scatter_forcing_fields(user_context, arp);
  }

  // TODO: How should equilibrium know when to exit?
  if ((params.cycles_done % params.save_nreport_interval) == 0) {
    // Save the output every "save_nreport_interval" reports, under a new filename
    // so we can compare how the water table has changed through time.
    // wtd is fully assembled on all ranks by FanDarcyGroundwater::update; rank 0 writes.
    PetscMPIInt rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    write_snapshot(params, arp, user_context);   // collective
    if (rank == 0) {
      // ...and the post-groundwater table beside it, if asked for. arp.wtd_mid still holds the LAST
      // STEP's pre-FSM table at this point -- it is overwritten a few lines below -- so the pair written
      // here is matched, not a step apart.
      if (params.write_post_groundwater) {
        wtm::write_field(arp, arp.wtd_mid, -9999.0, post_groundwater_filename(params));
      }
    }
  }

  if (mpi_rank == 0) {
    arp.wtd_old = arp.wtd;  // These are used to see how much change occurs
    arp.wtd_mid = arp.wtd;  // in FSM vs in the groundwater portion.
  }

  //////////////////////
  // Move groundwater //
  //////////////////////

  std::cerr << "Before GW time: " << get_current_time_and_date_as_str() << std::endl;


  // These iterations refer to how many times to repeat the time step within the groundwater
  // portion of code before running FSM. For example, 1 year GW then FSM could also be run as
  // 2x 6 months GW then FSM.
  // Load the per-cycle solve inputs from rank-0 arp into the distributed carriers:
  // the wtd carrier (starting_wtd, advanced in place by the report's steps) and the
  // recharge source (rech_source). Sourcing from rank 0 lets arp.wtd/rech be dropped
  // on non-root ranks. 2f-B / 2f-C.
  //
  // At cycle 0 only (the initial state): after that the carriers persist, whichever loop builds the
  // recharge. rech_source is written every step (build_step_recharge), and starting_wtd is resynced from
  // arp.wtd every step where FSM writes the table (post-FSM, below).
  // THE RECHARGE IS NO LONGER LOADED HERE except at cycle 0, and the reason is a CADENCE: this block
  // runs once per CYCLE while build_step_recharge rewrites arp.rech once per STEP. Loading here made
  // the grid the solve consumes one that a DIFFERENT step built. It was invisible because both
  // serial-path fixtures run the evaporation taper ON, where rech = precip and the build is
  // state-independent, so every step built the same array (measured: 10 builds on
  // tests/serial_recharge, one distinct sum of arp.rech). With the taper OFF the serial branch reads
  // `arp.wtd(i) > 0`, so arp.rech moves as the table moves and the stale load is simply wrong.
  // The serial path now scatters its own grid at the end of build_step_recharge, per step.
  // Cycle 0 still loads it, because that is the INITIAL state and no step has built anything yet.
  if (params.cycles_done == 0 && mpi_rank == 0 && params.fsm_on && distribute_recharge
      && params.fsm_coupling_continuous)
    level_supplied_table(params, arp, deps);
  if (params.cycles_done == 0) {
    user_context.layout->from_zero(arp.wtd.data(), user_context.starting_wtd);
    user_context.layout->from_zero(arp.rech.data(), user_context.rech_source);
    // LAKE STAGE, initial value. The obstacle used to be INFERRED as max(0, starting_wtd), so on the
    // FIRST step it read the SUPPLIED initial water table -- which already holds standing water wherever
    // run.initial_water_table supplies it. Seeding the carried array to zero instead silently drained
    // those lakes for one step: tests/golden's supplied_wt cases (fsm_evap0/1, fsm_runoff*, transient)
    // all moved, while below_ground -- the one case that starts at wtd = 0 -- did not. Seed it the same
    // way the inference did.
    std::vector<double> stage0;
    if (mpi_rank == 0) {
      stage0.resize(arp.wtd.size());
      const auto* w0 = arp.wtd.data();
      for (size_t k = 0; k < stage0.size(); k++) stage0[k] = std::max(0.0, static_cast<double>(w0[k]));
    }
    set_lake_ceiling(params, user_context, std::move(stage0));
  }
  if (params.cycles_done == 0 && continue_from_restart(params, arp, user_context))
    continue_books_from_restart(params, arp, user_context, deps, distribute_recharge);

  // FIRST CYCLE ONLY: hand the INITIAL runoff split to the carrier the handoff reads.
  //
  // irf.cpp's initialisation already performs the split (`rr = runoff_ratio*rech; arp.runoff += rr;
  // arp.rech -= rr`), but it deposits the share in arp.runoff -- the rank-0 FillSpillMerge carrier --
  // which couple_surface_and_recharge ZEROES before the handoff ever reads it. So the first interval's
  // runoff was subtracted from recharge and then wiped: delivered to nobody with FSM off, and
  // delivered but never BOOKED with FSM on. Measured on a strictly-positive-recharge fixture, col 20
  // came out at exactly (N-1)/N of its true value -- 3/4, 1/2, 0/1 at 4, 2 and 1 cycles.
  //
  // Moving it into infiltration_excess_dist_vec / infiltration_excess_nominal and clearing arp.runoff makes the handoff
  // the SINGLE path that both delivers and books the routed share, in every configuration. Splitting the difference
  // between two paths is what produced the off-by-one.
  //
  // ★ MEASURED INERT, 2026-10-02, and left in place deliberately. Since build_step_recharge moved to
  // run once per STEP (3374ad7) it performs its own split before the first handoff, so this block's
  // value is overwritten before anything reads it. Disabling the whole block changed NOTHING on
  // tests/runoff_split (r = 0.3 and 0.6), runoff_collector, taper_off, or any of golden's 35 arms --
  // including fsm_runoff and fsm_runoff_hi, the two fixtures that exist to exercise this channel.
  //
  // IT IS NOT DELETED, because "no suite moves" is weaker evidence than the measurement that put it
  // here: #14 measured col 20 at exactly (N-1)/N of its true value (3/4, 1/2, 0/1 at 4, 2 and 1
  // cycles) before it existed. Removing it needs that measurement reproduced on a fixture that can
  // still show the off-by-one, not an absence of movement in suites that may simply not probe it.
  //
  // IT ALSO SETTLES THE irf.cpp dt QUESTION. InitialiseBoth builds its split at params.deltat and
  // cannot do otherwise -- at init there is no actual dt, because user_context does not exist yet.
  // That would be an inconsistency now that every per-step build uses the step's own dt, except that
  // this value never reaches the answer. Under dt_continuation (first step at params.deltat/200) it
  // would be 200x too large and still would not matter.
  if (params.cycles_done == 0 && params.runoff_ratio_on) {
    user_context.layout->from_zero(arp.runoff.data(), user_context.infiltration_excess_dist_vec);
    if (mpi_rank == 0) {
      arp.infiltration_excess_nominal = arp.runoff;  // the serial (rank-0) recharge path reads this one
      arp.runoff.setAll(0);             // consumed above; must not also reach FSM directly
    }
  }

  // Reset the per-STEP saturation-excess accumulator (taper 1 / exfiltration): update() sums the removed depth for one
  // step, then couple_surface_and_recharge hands it to FSM. Zeroed before EACH step (FSM now runs every step),
  // so every step starts fresh; a harmless no-op when no sink/exfiltration is active (stays 0).
  const auto zero_sink = [&]() {
    const wtm::Layout& layout = *user_context.layout;
    const auto         excess = layout.write_own(user_context.saturation_excess_dist_vec);
    for (int n = 0; n < layout.own(); n++) excess[wtm::OwnCell{n}] = 0.0;
  };
  // Per-report wall time of the GW steps, summed from the timer around each below. (The report's FSM time is what
  // g_fsm_seconds gained since the start of update().)
  double gw_seconds = 0.0;

  // #112 -- ONE STEP: solve, couple, and ITERATE THE TWO against each other.
  //
  // The lagged scheme feeds step n+1 with step n's FillSpillMerge output (WTM.cpp:346, "set the
  // recharge for the NEXT step"), so a step never sees its own runoff. Iterating re-solves the step
  // against its own output: snapshot the state, solve, couple, roll back everything EXCEPT
  // FillSpillMerge's per-cell volume change, and solve again with that as the source.
  //
  //     Phi(w) = G(w_n, F(w))
  //
  // surface_water.coupling.iterations is the pass count; 1 is the lagged scheme and is
  // byte-identical to the pre-#112 model, because nothing is captured and the loop runs once.
  //
  // WHERE THE PER-STEP BOOKKEEPING SITS (Amendment 6, Andy's decision): params.solves_done and the
  // budget trace describe the ACCEPTED pass only, so every existing per-step diagnostic keeps
  // meaning what it means and no suite assertion changes silently. That is why the trace lives in
  // here rather than in the callers -- it has to fire on the last pass, not the first.
  //
  // A REJECTED SOLVE ON A LATER PASS restores the FULL snapshot including the source, so the caller
  // sees exactly the state it had before the step and its own two-accumulator rollback stays
  // correct. Returning -1 without that would leave a half-iterated step behind.
  //
  // Returns the solver's iteration count, or -1 if the step was REJECTED (the callers handle that;
  // the fixed loop cannot reject).
  const auto take_step = [&]() -> int {
    // THE CLOCK TIME OF EVERY STEP (output.trace.timing; Andy, 2026-12-22). `wall` is this step, all its
    // coupling passes together; `since_first_step` runs from the first attempt of the run's first step,
    // so the time of rejected attempts, which have no line of their own here, is in it.
    static const double first_step_t0 = MPI_Wtime();
    const double        step_t0       = MPI_Wtime();
    // output.trace.timing: every attempt of a step, cut into parts end to end (SOLVETIME; src/solve_timing.hpp).
    // `build` runs from here to the snapshot. All of the parts but pass_setup end in a collective call
    // (a scatter from rank 0, a gather to it, or a sum over the ranks), so each holds this rank's wait for the
    // slowest rank; where rank 0 works alone on a whole field, the slowest rank is rank 0.
    wtm::SolveTiming&        timing = user_context.solve_timing;
    wtm::SolveTiming::Scope  timed_step(timing, wtm::SolveTiming::STEP);
    wtm::SolveTiming::Phases timed_part(timing, wtm::SolveTiming::BUILD);
    timing.tally(wtm::SolveTiming::ATTEMPTS);
    int passes = (params.fsm_on && params.coupling_iterations > 1) ? params.coupling_iterations : 1;
    // ONLY ITERATE ONCE THERE IS A LAG TO RETIRE (#112, AMENDMENT 17). Does this step consume a
    // carrier at all, and did the step before it? Measured on newton_solver's ponded fixture (196 of
    // 256 cells start under 5 m of surface water):
    //
    //     step 0  consumes 0 (the carrier is zeroed at startup) and SWEEPS the initial surface water
    //             into lakes in one go -- 180 cells drained, delta -7.5547e+02, peak 5.0988 m/cell
    //     step 1  consumes that sweep as its source; its own delta is 1.8944e-01
    //     step 2  consumes 1.8944e-01 and produces 2.7876e-01 -- both sides ordinary at last
    //
    // The coupling map has multiplier ~-1, so it does not converge, it ALTERNATES, with amplitude set
    // by however much FillSpillMerge must move: 8.286e+02 at step 0 against 3.79e-01 / 2.24e-01 /
    // 9.18e-02 at steps 1/2/3. Iterating at step 0 therefore commits an arbitrary point on an
    // 828-wide oscillation, and Newton's line search cannot solve the next step's second pass from
    // it (Anderson has no line search, so it never notices). That initial sweep is not an error to be
    // resolved -- it is the model making a deliberately abrupt departure from an unphysical initial
    // condition, and it should stay abrupt. Measured boundary: iterating from step 2 runs 20 cycles
    // with 0 divergences; from step 1 the run goes degenerate; from step 0 it aborts.
    //
    // SINCE 2026-12-19 THE FIRST STEP ITERATES TOO. The measurements above are from the coupling as
    // it was then (a map with multiplier ~-1) and from a first step that also had to dispose of
    // the initial condition's surface water. Both are gone: each pass now asks for the whole step's
    // placement, which converges, and the supplied table is leveled before the first step
    // (level_supplied_table). What the single-pass start cost was measured on a settled Corsica
    // table: it moved by 0.15 m in ten years at 1-yr steps and by 8 m at 5-yr steps, where
    // iterating leaves it within 2.5e-03 m at 1-yr steps (benchmark/first_steps).
    // What remains of the rule: a step iterates unless the step before it left the routing
    // nothing to deliver, which is how a run with no surface water at all keeps to one pass.
    //
    // ROUTING: IN_SOLVE DECIDES INSIDE THE STEP (Andy, 2026-12-25). The rule above decided before the
    // step, on what the step before left owed, and at EXACT ZERO: on tests/lake_in_solve_transient 1
    // rank and 4 ranks took 16 and 18 passes because 16 cells held 1.42e-14 m owed on one and none on
    // the other (benchmark/minneopa/results.txt, 55). And owed water is not what a further pass would
    // change: where the pit first moves, the step before owed 1.42e-14 m, and the second pass then
    // moved the grid by 1.18e-02 m at one cell. So under the fully coupled model the passes are not cut here; pass 1
    // is measured like every later pass, against the grid the step was built with, and the stop below
    // accepts it at one pass when its exchange has settled (exchange_settled). A run with no surface
    // water makes no exchange, so its first pass changes nothing and is accepted. What the step before
    // owed only forecasts, through the last step's pass-1 change, whether pass 1 is solved in full.
    // The other routings keep the rule above exactly as it was.
    if (!params.lake_path && !params.coupling_prev_step_consumed_delta) passes = 1;
    // R_0 FOR THIS STEP, built ONCE and BEFORE the snapshot is captured. The order is load-bearing
    // twice over: the grid is the coupling's iterate, so rebuilding it inside the pass loop would
    // discard each pass's correction; and build_step_recharge BOOKS the external-recharge total, so
    // capturing the snapshot afterwards is what lets that booking survive the per-pass scal.restore().
    build_step_recharge(params, arp, user_context, mpi_rank, distribute_recharge);
    // THE STARTING GUESS FOR THIS STEP'S PLACEMENT (see FlowPlacement): the last accepted step's,
    // as a RATE, so rescaled to this attempt's length. A volume carried unscaled is wrong by the
    // step ratio whenever the step size changes, which the Newton ramp does on every step. The
    // grid already holds the owed water (coupling_handoff, added by the build, a volume and not
    // rescaled: it is real water). A rejected attempt comes back through here with a shorter step
    // and the same accepted guess.
    if (params.fsm_coupling_continuous && params.fsm_on && distribute_recharge) {
      double rate_scale_all = 0.0;   // rank 0 only; read below on rank 0 only
      if (mpi_rank == 0) {
        const size_t n = arp.wtd.size();
        if (g_flow.commit) {
          g_flow.guess = g_flow.pending; g_flow.guess_dt = g_flow.pending_dt; g_flow.commit = false;
          g_lake.frac = g_lake.pending;   // the accepted step's lake rates become this step's start
          g_flow.stage_acc_prev = g_flow.stage_acc;
          g_flow.stage_acc      = g_flow.stage;
        }
        g_flow.guess.resize(n, 0.0);
        // The fully coupled model routes nothing between solves, so there is no placement to guess: the solve places all
        // water (couple_from_the_solve). A guess read from a snapshot of a run that routed is not delivered either.
        if (params.lake_path) g_flow.guess.assign(n, 0.0);
        const double rate_scale = g_flow.guess_dt > 0.0 ? user_context.deltat / g_flow.guess_dt : 0.0;
        rate_scale_all = rate_scale;
        g_flow.P.resize(n);
        for (size_t k = 0; k < n; k++) g_flow.P[k] = g_flow.guess[k] * rate_scale;
        g_flow.offer.assign(n, 0.0);
        g_flow.have_prev = false;
        g_flow.trust.clear();
        g_flow.ocean0    = arp.total_loss_to_ocean;
        g_flow.boundary0 = arp.total_loss_over_boundary;
      }
      accumulate_into_owned(user_context, g_flow.P.data(), user_context.rech_source);
      // THE CEILING ANTICIPATES A RISING LAKE. The ceiling FillSpillMerge left is the lake level at
      // the END of the last step. The guess now delivers this step's placement on top of that, so
      // with the ceiling left there a rising lake shed its whole guess in the first pass, the shed
      // water came back in the offer, and the placement grew by one step's inflow every step: on
      // tests/lake_fill at one pass the solve skimmed 6.5 times the recharge. So the ceiling is
      // raised by the rise the lake made over the last accepted step, as a rate. A lake at its sill
      // did not rise, so its ceiling stays at the sill.
      // NOT BY THE PLACEMENT ITSELF: that was tried first and brought the step dependence back
      // (Corsica, 5-yr against 1-yr step: 1.06 m with it, 1.3e-03 m without). A leaky lake's
      // placement is mostly leak, many meters of water per step, and a ceiling raised by that much
      // no longer holds the lake at its sill.
      // ASSIGNED from rank 0's record, not added to the array, so a rejected attempt that comes
      // back through here does not raise it twice. Before the first accepted step there is no
      // record and the seeded ceiling stands. Rank 0 knows; the scatter is collective, so every
      // rank has to take the same branch.
      int have = (mpi_rank == 0 && !g_flow.stage_acc.empty()) ? 1 : 0;
      MPI_Bcast(&have, 1, MPI_INT, 0, PETSC_COMM_WORLD);
      if (have) {
        std::vector<double> ceiling;
        if (mpi_rank == 0) {
          ceiling = g_flow.stage_acc;
          if (g_flow.stage_acc_prev.size() == ceiling.size())
            for (size_t k = 0; k < ceiling.size(); k++)
              ceiling[k] += std::max(0.0, (g_flow.stage_acc[k] - g_flow.stage_acc_prev[k]) * rate_scale_all);
        }
        set_lake_ceiling(params, user_context, std::move(ceiling));
      }
      // ONLY ON A STEP THAT WILL ITERATE. With one pass the carried rate is a correction applied one
      // step late with nothing to check it, and it does not settle a marginal lake either way:
      // on tests/marginal_lake's bowl at one pass the per-step evaporation ranges over 65.2 to 80.4
      // cell-m/yr without it and 74.0 to 80.4 with it at a 1-yr step, and over 7 to 255 against
      // 11 to 238 at a 5-yr step. So a one-pass step keeps the plain either-or rule, which is also
      // what tests/et_eff's one-pass arm checks cell by cell.
      if (params.et_iterated && passes > 1) apply_carried_lake_rates(params, arp, user_context);
    }
    timed_part.to(wtm::SolveTiming::SNAPSHOT);   // the state kept for the passes, put back before each, and checked after each
    wtm::CouplingSnapshot    scal;
    wtm::CouplingVecSnapshot vecs;
    if (passes > 1) {
      scal = wtm::CouplingSnapshot::capture(params, arp, user_context);
      vecs.capture(user_context, &arp);   // &arp: also fingerprint the rank-0 arrays the coupling writes
    }
    timed_part.to(wtm::SolveTiming::PASS_SETUP);   // what a step or a pass does on its own cells before the solve
    // THE OUTER STOP. Compare successive passes in WATER VOLUME and stop at the bar the inner solve
    // already uses (solver.convergence.water_volume_tol): the outer iteration cannot resolve a
    // change smaller than the solve that produces each pass. No new tunable, and no tolerance of my
    // choosing. `iterations` is the CAP, reached when a step is still moving -- which is the filling
    // transient, where the coupling operator is not a contraction (AMENDMENT 10).
    //
    // SINCE 2026-12-18 THE PASSES AND THE SOLVE ARE RUN AS ONE ITERATION (benchmark/esquibel/passes;
    // AppCtx::pass_loose_factor for the solver's side). Three rules, each measured there:
    //   1. Every pass but the accepted one stops its solve PASS_LOOSE below where that solve began.
    //      3x is cheaper per pass but leaves a few cells over 1 cm; 100x buys nothing.
    //   2. A step is accepted only after a pass with a FULL solve. Without that the exact budget
    //      residual went from 1e-9 to 2e-06 of the recharge.
    //   3. The passes stop when the largest change of the recharge grid at any one cell is below
    //      surface_water.coupling.tolerance. `iterations` is the cap.
    // Which pass will be the accepted one is not known before it runs, so it is forecast: from the
    // rate at which this step's changes are shrinking, and at the second pass from what the last
    // accepted step's second pass found. A pass that turns out small enough after a loose solve is
    // followed by one full pass.
    // Measured on Esquibel (two years, 12-pass reference): the accuracy of four full passes or
    // better at 0.36 to 0.40 of the solver iterations.
    constexpr double PASS_LOOSE        = 10.0;   // rule 1
    const double COUPLING_CELL_TOL = params.coupling_tolerance;   // rule 3: surface_water.coupling.tolerance, m of water (default 1 cm)
    // THE ONE TEST of rule 3: has a pass's exchange settled? `change` is the largest change of the
    // recharge grid at one cell that a pass made (recharge_grid_residual's max_cell, m of water);
    // < 0 means not measured. The stop reads it, and so does every forecast of which pass will be
    // the accepted one, so the two cannot come to mean different things.
    const auto exchange_settled = [COUPLING_CELL_TOL](const double change) {
      return change >= 0.0 && change < COUPLING_CELL_TOL;
    };
    double change_prev = -1.0, change_prev2 = -1.0;
    bool   need_full = false, full_pass = true;
    user_context.pass_guess_valid = false;   // a new step attempt: no earlier pass to start from
    user_context.pass_fnorm0[0] = user_context.pass_fnorm0[1] = user_context.pass_fnorm0[2] = -1.0;
    user_context.pass_loose_factor = 0.0;
    user_context.pass_wants_full   = false;
    std::vector<double> wprev, wnow;
    // PASS 1 IS MEASURED under the fully coupled model (see above): the grid as the step was built (R_0, the owed
    // water handed over, the starting guess) is where its change is measured from, by the same
    // function and in the same units as every later pass's.
    const bool measure_first = params.lake_path && passes > 1;
    if (measure_first) {
      double unused = 0.0;
      (void)recharge_grid_residual(user_context, wprev, wnow, unused);
      wprev.swap(wnow);
    }
    BudgetTraceSample trace;
    wtm::LakeLinkTally link_step;   // the water across rank links, sampled like the trace (link_step_sample)
    int   passes_taken = 0;
    bool  converged    = false;
    int its = 0;
    // ET_eff PER PASS (#137): the CUMULATIVE change, since this step's build, in the ET_eff level and in
    // the infiltration excess it leaves -- volumes, this rank's partials. CUMULATIVE because the bookings
    // they correct are rolled back to their post-build values at the top of every later pass; an
    // increment applied after that restore would book only the last pass's change. Reset here, with the
    // build, so a step (or a rejected step's retry) never inherits another's.
    double et_cum_vol = 0.0, ie_cum_vol = 0.0;
    const bool et_per_pass = params.et_iterated && passes > 1;
    // WHERE THIS STEP'S RECHARGE GRID CARRIES COUPLING WATER (#139), in metres of water, this rank's owned
    // cells. The adaptive estimator must know those cells: water the coupling puts into the grid arrives
    // WHOLE whatever the dt, so the error there does not answer to dt and may not reject a step
    // (transient_groundwater.cpp, the COUPLING population). It reads fsm_delta_vec for that -- but
    // fsm_delta_vec is in the per-pass rollback, so at pass 2 the estimator saw the delta as it stood
    // BEFORE this step, not the one pass 1 had just folded into the grid. Where the two differ the cells
    // went unclassified and their dt-independent error rejected the step at every dt down to the floor:
    // measured on tests/xrank_adaptive, first step after a transient topography update, 32 cells and up
    // to 2.378 m delivered after pass 1, the estimator's coupling count 0, the integrator estimate
    // 1.0787e-01 against a tolerance of 0.1 while dt fell from 1.06e+07 s to 2.5e+03 s.
    // CUMULATIVE over the passes, because the grid is: by the last pass the per-pass delta has shrunk to
    // nothing while the grid still holds everything the earlier passes delivered.
    std::vector<double> coupling_touched;
    // What the passes of this step have skimmed from each owned cell so far, net of what was given
    // back (see THE SKIM CAN BE GIVEN BACK, below). Never negative. Under TR-BDF2 it also holds how
    // much of that stage 1 shed, so that the next pass's stages are each debited what they shed
    // (trbdf2::SkimDebit; AppCtx::tr_stage_shift carries the result to the residual). A new step,
    // or a rejected step's retry, starts with no debit.
    std::vector<trbdf2::SkimDebit> skim_step;
    if (user_context.tr_stage_shift) VecSet(user_context.tr_stage_shift, 0.0);
    // A new step (or a rejected step's retry) has routed no infiltration excess yet.
    std::fill(arp.infiltration_excess_routed.begin(), arp.infiltration_excess_routed.end(), 0.0);
    for (int pass = 1; pass <= passes; ++pass) {
      if (pass > 1) {
        timed_part.to(wtm::SolveTiming::SNAPSHOT);
        const wtm::Layout& layout = *user_context.layout;
        if (coupling_touched.empty()) coupling_touched.assign(static_cast<size_t>(layout.own()), 0.0);
        std::FILE* const estdump = FanDarcyGroundwater::estimate_dump();   // WTM_ESTDUMP: diagnostic only
        std::vector<double> dump_p, dump_s;
        // Read BEFORE the restore: both vectors hold what the previous pass's coupling just applied. The views are
        // given back before it, because the restore writes both.
        {
          const auto delta  = layout.read_own(user_context.fsm_delta_vec);
          const auto excess = layout.read_own(user_context.saturation_excess_dist_vec);
          for (int n = 0; n < layout.own(); n++) {
            const wtm::OwnCell c{n};
            coupling_touched[n] += std::fabs(delta[c]) + std::fabs(excess[c]);
            if (estdump) { dump_p.push_back(delta[c]); dump_s.push_back(excess[c]); }
          }
        }
        // FILLSPILLMERGE'S SPILL TO THE OCEAN STAYS BOOKED ACROSS THE ROLLBACK. The passes are
        // INCREMENTAL: the grid is not rolled back, so water an earlier pass skimmed and
        // FillSpillMerge sent to the ocean has left the grid for good, and a later pass routes only
        // what is still moving. Restoring this sum with the other accumulators kept the LAST pass's
        // spill alone -- next to nothing once the iteration has converged -- so the water left the
        // model and the column did not record it. Measured on tests/lake_fill at four passes: 14 %
        // of the recharge unaccounted with the sum restored, 1e-07 with it kept. Restoring was
        // right while every pass rebuilt the source and redid the whole routing; it stopped being
        // right when the grid became the iterate (3374ad7, 2026-10-01). A REJECTED step still loses
        // it: the reject path below does the full restore and does not come through here.
        // THE ROUTED-RUNOFF COLUMN LIKEWISE: a later pass hands FillSpillMerge only the infiltration
        // excess not yet routed this step (gather_infiltration_excess_to_zero), so the step's total is
        // the sum over its passes.
        const double ocean_spilled_this_step    = arp.total_loss_to_ocean;
        const double boundary_spilled_this_step = arp.total_loss_over_boundary;
        const double runoff_routed_this_step = arp.total_runoff_to_surface;
        scal.restore(params, arp, user_context);
        arp.total_loss_to_ocean      = ocean_spilled_this_step;
        arp.total_loss_over_boundary = boundary_spilled_this_step;
        arp.total_runoff_to_surface = runoff_routed_this_step;
        // The recharge grid is not in the rollback list, so the iterate survives without an exclusion.
        // See coupling_snapshot.hpp.
        //
        // THE LAKE CEILING IS KEPT, the one member of the list that is. lake_stage is the active set's
        // obstacle, and the previous pass's FillSpillMerge has just written this step's lake surface
        // into it. The grid now delivers that pass's placement onto the lake; restoring the ceiling to
        // the PREVIOUS step's level made the re-solve skim the same water off again, every pass, so on
        // a rising lake the solve never held its own lake water and the lag the passes exist to retire
        // stayed whole. Measured on tests/lake_fill at four passes: the accepted pass still skimmed
        // 76 % of the recharge with the ceiling restored, 12 % with it kept (two startup steps of
        // sixteen do not iterate). Restoring it was consistent while every pass redid the whole
        // routing; like the ocean sum above, it stopped being right at 3374ad7. It stays IN the list
        // for the reject path, which restores everything.
        vecs.restore_except(user_context, "lake_stage");
        // After the restore fsm_delta_vec holds the pre-step delta again (what the build's handoff
        // reflects); raise it to this step's own total where that is larger.
        {
          const auto mask    = layout.read_own(user_context.mask);
          const auto handoff = layout.read_own(user_context.coupling_handoff);
          const auto delta   = layout.write_own(user_context.fsm_delta_vec);
          for (int n = 0; n < layout.own(); n++) {
            const wtm::OwnCell c{n};
            // WTM_ESTDUMP: "C pass i j placement skim pre-step-delta touched owed" (before the raise below)
            if (estdump && mask[c] != 0) {
              const auto [x, y] = wtm::place_of(params, arp, layout.natural_of(c).v);
              std::fprintf(estdump, "C %d %d %d %.17g %.17g %.17g %.17g %.17g\n", pass,
                           x, y, dump_p[n],
                           dump_s[n], delta[c], coupling_touched[n], handoff[c]);
            }
            if (coupling_touched[n] > std::fabs(delta[c])) delta[c] = coupling_touched[n];
          }
        }
        vecs.restore_rank0(arp);   // arp.runoff: read before it is rewritten, so it IS step state
        // RE-BOOK what the build booked, at the level THIS pass will integrate. The restore put the three
        // accumulators back to the build's pass-1 values; the grid and the two level arrays were not rolled
        // back and already carry the update from the end of the previous pass. Column 19 is the gross input
        // sum (P*dt - IE) over land, so it moves by minus the infiltration-excess change; column 18 by the
        // ET change; column 27 by the infiltration-excess change. Zero unless et_iterated.
        if (et_per_pass) {
          arp.total_evap_removed                += et_cum_vol;
          arp.total_infiltration_excess_debited += ie_cum_vol;
          arp.total_recharge_direct             -= ie_cum_vol;
        }
        timed_part.to(wtm::SolveTiming::PASS_SETUP);
      }
      // Is this pass expected to be the accepted one? Then it gets a full solve (rule 2).
      full_pass = true;
      if (passes > 1) {
        const double rho = (change_prev2 > 0.0 && change_prev > 0.0) ? std::min(0.9, change_prev / change_prev2) : 0.4;
        full_pass = (pass == passes) || need_full
                    || (change_prev >= 0.0 && exchange_settled(change_prev * rho))
                    || (pass == 2 && exchange_settled(g_flow.second_pass_change))
                    || (pass == 1 && measure_first && exchange_settled(g_flow.first_pass_change));
      }
      if (!params.coupling_loose_passes) full_pass = true;
      user_context.pass_loose_factor = full_pass ? 0.0 : PASS_LOOSE;
      timed_part.to(wtm::SolveTiming::BUDGET);   // output.trace.budget's sums over the ranks, before and after the solve
      const double bt_v0 = user_context.budget_trace ? budget_trace_before(user_context) : 0.0;
      timed_part.to(wtm::SolveTiming::PASS_SETUP);
      zero_sink();
      richdem::Timer tgw;
      tgw.start();
      // `gw`: the interval the model reports as "GW time". Its parts are timed inside the call.
      timed_part.to(wtm::SolveTiming::GW);
      timing.tally(wtm::SolveTiming::PASSES);
      its = FanDarcyGroundwater::update(params, arp, user_context);
      timed_part.to(wtm::SolveTiming::SKIM);   // what a pass gives back of the skim: sums over the ranks and a gather to rank 0
      gw_seconds += tgw.lap();
      if (its < 0) {
        timing.tally(wtm::SolveTiming::REJECTED);
        timed_part.to(wtm::SolveTiming::SNAPSHOT);
        // REJECTED. Everything an earlier pass committed has to go back -- but NOT deltat. update()
        // SHRINKS deltat on a reject and the caller retries at that smaller step; restoring the
        // pre-step value would hand the retry the size that just failed, and it would fail again to
        // the retry cap. Measured before this line existed: "adaptive dt: step failed after max
        // retries" on the first fsm_cascade run with iterations: 2, at every dt the controller tried
        // because it never actually tried a different one.
        if (pass > 1) {
          const double shrunk = user_context.deltat;
          scal.restore(params, arp, user_context);
          vecs.restore(user_context);   // FULL restore here: a rejected step keeps no new source
          user_context.deltat = shrunk;
        }
        return its;
      }
      if (user_context.pass_wants_full) { need_full = true; user_context.pass_wants_full = false; }
      // THE SKIM CAN BE GIVEN BACK (2026-12-19). Each pass debits the grid by what the solve
      // skimmed, and until now that only ever went one way. But a cell skimmed too much in an
      // early pass ends the next pass BELOW its ceiling, and nothing
      // could return what was taken: the routing carries that water away downhill. Followed on
      // the transient Corsica run at a 9.5-yr step, two seepage cells side by side on a hillslope
      // (rows 154, cols 101 and 102): the lower one ended pass 2 at 0.057 m below the surface,
      // conducted less as it fell, so the upper one shed more at the surface, which starved the
      // lower one further: 0.116, 0.202, 0.327, 0.53, 1.0, 6.0 m below by pass 8, while the upper
      // one's skim grew 0.025, 0.033, 0.047, 0.068, 0.11, 0.24, 2.2 m.
      // A cell is either at its ceiling shedding water or below it shedding none. So a cell that
      // ends a pass below its ceiling with a debit still standing gets back as much of the debit
      // as fills it, as a NEGATIVE skim: the grid update and the hand-over to FillSpillMerge both
      // take the sign, so the routing is offered that much less. The debit over the step never
      // goes below zero.
      // PER STAGE SINCE THE SAME EVENING. That account was written for one debit per step. Under
      // TR-BDF2 the debit is kept as each stage shed it (trbdf2::SkimDebit), which removes the
      // cause above at its root: the pair's lower cell had been debited evenly while it shed at
      // two rates (benchmark/first_steps/results_skim_cause_stages.txt). And the rule becomes one
      // per stage: a STAGE that ends below the ceiling with a debit of its own gets it back. A
      // cell that sheds in stage 1 and has dried up by the end of the step is owed nothing; under
      // the per-step rule it was handed water, shed it again in stage 1, and the passes
      // alternated without end (tests/skim_stage's fixture, 4-yr steps, 1.577e-02 m each way).
      // ONLY A SHORTFALL ABOVE surface_water.coupling.tolerance IS GIVEN BACK. Most passes are solved
      // loosely, and a loose solve leaves cells that are really at their ceiling a hair below it:
      // on tests/et_eff the second pass of the first step would have given back at 80 cells on
      // 1 rank and at 2 cells on 4, 1.7e-05 m at most, and the two rank counts ended 5.2e-05 m
      // apart. The tolerance is the size below which the passes do not resolve the exchange.
      // IF THIS PASS TURNS OUT TO BE THE ACCEPTED ONE no solve follows it within the step, so
      // what it gives back is water owed to the cell: the coupling adds it to the hand-over to
      // the next step and to the table of record, beside FillSpillMerge's own owed water
      // (g_flow.returned; couple_surface_and_recharge).
      if (passes > 1 && params.fsm_on && params.fsm_coupling_continuous && distribute_recharge) {
        const wtm::Layout& layout = *user_context.layout;
        if (skim_step.empty()) skim_step.assign(static_cast<size_t>(layout.own()), trbdf2::SkimDebit{});
        // Stage 1's part of this pass's skim, where the solve keeps it (TR-BDF2 with the active set).
        const bool by_stage = user_context.use_tr_bdf2 && user_context.tr_exfil_stage1 != nullptr;
        if (by_stage && !user_context.tr_stage_shift) {
          VecDuplicate(user_context.x, &user_context.tr_stage_shift);
          VecSet(user_context.tr_stage_shift, 0.0);
        }
        double loc[2] = {0.0, 0.0}, back_max = 0.0;   // cells given water back; their sum (m)
        double short_max = 0.0;   // the furthest any stage with a debit standing ended below its ceiling (m of water)
        double debit_max = 0.0, shift_max = 0.0;   // the largest debit standing, and the largest stage shift (m)
        {
          const auto mask       = layout.read_own(user_context.mask);
          const auto porosity   = layout.read_own(user_context.porosity_vec);
          const auto lake_stage = layout.read_own(user_context.lake_stage);
          const auto start_wtd  = layout.read_own(user_context.starting_wtd);
          const auto excess     = layout.write_own(user_context.saturation_excess_dist_vec);
          const auto scratch    = layout.write_own(user_context.wtd_global);
          wtm::OwnView<const double> e_stage1, y_gamma, topo_h;   // empty unless by_stage
          wtm::OwnView<double>       shift;
          if (by_stage) {
            e_stage1 = layout.read_own(user_context.tr_exfil_stage1);
            y_gamma  = layout.read_own(user_context.tr_ygamma);   // a head: wtd = it - topography
            topo_h   = layout.read_own(user_context.topo_vec);
            shift    = layout.write_own(user_context.tr_stage_shift);
          }
          for (int n = 0; n < layout.own(); n++) {
            const wtm::OwnCell c{n};
            trbdf2::SkimDebit& debit = skim_step[n];
            scratch[c] = 0.0;
            if (mask[c] == 0) continue;
            const double skimmed = excess[c];
            if (skimmed <= 0.0 && debit.step > 0.0) {
              const double por     = porosity[c];
              const double ceiling = storedVolume(lake_stage[c], por);
              const double short_end = ceiling - storedVolume(start_wtd[c], por);
              const double short_mid = by_stage ? ceiling - storedVolume(y_gamma[c] - topo_h[c], por) : 0.0;
              short_max = std::max(short_max, debit.shortfall(short_mid, short_end));
              const double back = debit.give_back(short_mid, short_end, COUPLING_CELL_TOL);
              if (back > 0.0) {
                excess[c]  = -back;
                scratch[c] = back;
                loc[0] += 1.0; loc[1] += back; back_max = std::max(back_max, back);
              }
            } else if (skimmed > 0.0) {
              debit.take(skimmed, by_stage ? e_stage1[c] : 0.0);
            }
            if (by_stage) shift[c] = debit.shift();
            debit_max = std::max(debit_max, debit.step);
            if (by_stage) shift_max = std::max(shift_max, std::fabs(debit.shift()));
          }
        }
        double glob[2], gmax = 0.0, gshort = 0.0;
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
        MPI_Allreduce(&back_max, &gmax, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
        MPI_Allreduce(&short_max, &gshort, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
        double gdebit = 0.0, gshift = 0.0;
        MPI_Allreduce(&debit_max, &gdebit, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
        MPI_Allreduce(&shift_max, &gshift, 1, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
        if (glob[0] > 0.0) user_context.layout->to_zero(user_context.wtd_global, g_flow.returned);
        else g_flow.returned.clear();
        // output.trace: [budget] -- what this pass gave back, and `short`: how far below its
        // ceiling the worst stage with a debit standing ended, before anything was given back. A
        // stage cannot both have shed water and end short of the ceiling, so on the accepted pass
        // `short` must be under the coupling tolerance. tests/skim_return reads it. `debit` is the
        // largest debit standing at any cell after this pass and `shift` the largest amount moved
        // between the two stages' recharge on its account (tests/skim_stage reads both).
        if (user_context.budget_trace)
          PetscPrintf(PETSC_COMM_WORLD,
                      "SKIMBACK step=%lld pass=%d cells=%.0f most=%.6e sum=%.6e short=%.6e debit=%.6e shift=%.6e\n",
                      static_cast<long long>(params.solves_done) + 1, pass, glob[0], gmax, glob[1], gshort, gdebit, gshift);
      } else if (mpi_rank == 0) {
        g_flow.returned.clear();
      }
      // SAMPLE every pass; the last one survives. Which pass is last is not known here once the
      // outer stop can fire, so the bookkeeping moved below the loop -- see the emit after it.
      timed_part.to(wtm::SolveTiming::BUDGET);
      if (user_context.budget_trace) trace = budget_trace_sample(arp, user_context, bt_v0);
      if (params.lake_path) link_step = link_step_sample(user_context);
      // `couple`: whole fields gathered to rank 0, rank 0's work on them alone, and the scatters back.
      timed_part.to(wtm::SolveTiming::COUPLE);
      if (params.fsm_on && params.lake_path)
        couple_from_the_solve(params, arp, user_context, mpi_rank, distribute_recharge);
      else if (params.fsm_on)
        couple_surface_and_recharge(params, arp, user_context, deps, mpi_rank, distribute_recharge);
      else {
        shed_unrouted_surface_water(arp, user_context);
        hand_over_infiltration_excess(params, arp, user_context, mpi_rank, distribute_recharge);
      }
      timed_part.to(wtm::SolveTiming::LAKE_RATES);   // the lakes' evaporation for the next pass or step
      passes_taken = pass;
      // A step that takes ONE pass has no evaporation update, but its lakes are still solved, so
      // that the next step starts from their rates (LakeCarry). The grid is not touched here.
      if (passes == 1 && params.et_iterated && params.fsm_on && params.fsm_coupling_continuous
          && distribute_recharge)
        (void)solve_lake_rates(params, arp, user_context, user_context.step.dt, params.extinction_depth);
      if (passes > 1) {
        // ET_eff, THE FOURTH ITERATED TERM, updated where the skim and FSM legs were just updated (inside
        // the coupling call): at the end of the pass, from the table this pass solved, BEFORE the outer
        // stop reads the grid -- so the stop measures the whole change in the iterate, ET leg included,
        // and needs no code of its own to see it. See update_et_eff_for_next_pass.
        if (et_per_pass) {
          const EtPassChange ch = update_et_eff_for_next_pass(params, arp, user_context);
          et_cum_vol += ch.et_vol;
          ie_cum_vol += ch.ie_vol;
          // output.trace: [budget] -- THE DESIGN'S REQUIRED CHECK (ET_EFF_DESIGN.md sec 5): does ET_eff
          // actually change between passes? `level` is the ET the pass just solved integrated, so on the
          // last pass of a step it must equal that step's BUDGETTRACE d_evap. Answer-neutral.
          if (user_context.budget_trace) {
            double loc[4] = {ch.et_vol, ch.ie_vol, ch.level, ch.l1}, glob[4];
            double lmax[3] = {ch.max_abs, ch.ie_gap, ch.ie_held}, gmax[3];
            MPI_Allreduce(loc, glob, 4, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
            MPI_Allreduce(lmax, gmax, 3, MPI_DOUBLE, MPI_MAX, PETSC_COMM_WORLD);
            PetscPrintf(PETSC_COMM_WORLD,
                        "ETTRACE step=%lld pass=%d level=%.12e d_et_vol=%.9e d_ie_vol=%.9e d_et_l1=%.9e "
                        "d_et_max=%.9e ie_gap=%.9e ie_held=%.9e\n",
                        static_cast<long long>(params.solves_done) + 1, pass, glob[2], glob[0], glob[1],
                        glob[3], gmax[0], gmax[1], gmax[2]);
          }
        }
        timed_part.to(wtm::SolveTiming::GRID);   // how far the recharge grid moved in this pass, and the secant step
        double max_cell = 0.0;
        const double moved = recharge_grid_residual(user_context, wprev, wnow, max_cell);
        const double scale = std::accumulate(wnow.begin(), wnow.end(), 0.0);
        double gscale = 0.0;
        MPI_Allreduce(const_cast<double*>(&scale), &gscale, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
        wprev.swap(wnow);
        // THE STOP (rule 3 above), and only after a full solve (rule 2). The relative change of the
        // grid total, which was the stop until 2026-12-18 at solver.convergence.water_volume_tol,
        // is still printed: it never fired on Esquibel, not even at 8 passes.
        if (pass > 1 || measure_first) {
          const double rel = std::fabs(gscale) > 0.0 ? moved / std::fabs(gscale) : 0.0;
          if (user_context.budget_trace)
            PetscPrintf(PETSC_COMM_WORLD,
                        "COUPLINGPASS step=%lld pass=%d full_solve=%d max_cell_change=%.6e rel_change=%.6e\n",
                        static_cast<long long>(params.solves_done) + 1, pass, full_pass ? 1 : 0, max_cell, rel);
          // No cap is set unless the config sets one, so a step that goes on says so: at pass 25, 50, 100, ...
          // The line names the cap when there is one (it said "No cap is set" under a stated cap too).
          if (pass >= 25 && (pass == 25 || (pass % 50 == 0 && ((pass / 50) & ((pass / 50) - 1)) == 0)))
            PetscPrintf(PETSC_COMM_WORLD,
                        "NOTE: step %lld is at coupling pass %d and the exchange between the surface and the ground is "
                        "still changing by %.3e m of water at one cell (surface_water.coupling.tolerance = %g). %s\n",
                        static_cast<long long>(params.solves_done) + 1, pass, max_cell, params.coupling_tolerance,
                        params.coupling_iterations == Parameters::kNoPassCap
                            ? "No cap is set unless surface_water.coupling.iterations sets one."
                            : fmt::format("The cap is {} passes (surface_water.coupling.iterations).",
                                          static_cast<int>(params.coupling_iterations)).c_str());
          if (pass == 1) g_flow.first_pass_change = max_cell;
          if (pass == 2) g_flow.second_pass_change = max_cell;
          change_prev2 = change_prev;
          change_prev  = max_cell;
          if (exchange_settled(max_cell)) {
            if (full_pass) {
              converged = true;
              if (user_context.budget_trace)
                PetscPrintf(PETSC_COMM_WORLD, "COUPLING converged at pass %d (largest change at one cell %.3e m)\n",
                            pass, max_cell);
            } else {
              need_full = true;
            }
          }
        }
      }
      // THE ENUMERATION IS CHECKED BY THE RUN, not trusted (Amendment 5). Anything the step moved
      // that the rollback cannot put back is named.
      //
      // ONCE PER RUN PER MESSAGE, and that is a readability choice with a cost worth stating: a Vec
      // that starts moving only at, say, cycle 40 is still reported the first time it does, but a
      // SECOND distinct cause on the same Vec would be hidden behind the first. The alternative was
      // measured and rejected -- the four scratch Vecs a step creates (tr_head_old, tr_fwork,
      // tr_exfil_stage1, vol_prev_x) produce four lines per step, which buries the one message that
      // would matter. Plain strings, function-local: no PETSc object outlives MPI_FINALIZE here.
      if (converged) break;
      timed_part.to(wtm::SolveTiming::GRID);
      // Another pass follows: give it the secant step where a cell is creeping, and measure the
      // next pass's change from the grid as it now stands. Under model: fully_coupled the next pass
      // takes the placement as it is (see accelerate_placement).
      if (!params.lake_path && passes > 1 && pass < passes && params.fsm_on && params.fsm_coupling_continuous && distribute_recharge
          && accelerate_placement(arp, user_context, COUPLING_CELL_TOL, mpi_rank)) {
        double unused = 0.0;
        (void)recharge_grid_residual(user_context, wprev, wnow, unused);
        wprev.swap(wnow);
      }
      if (mpi_rank == 0) dump_placement(static_cast<long long>(params.solves_done) + 1, pass);
      timed_part.to(wtm::SolveTiming::SNAPSHOT);
      if (passes > 1) {
        static std::set<std::string> said;
        for (const auto& bad : vecs.unrestorable(user_context, &arp))
          if (said.insert(bad).second)
            PetscPrintf(PETSC_COMM_WORLD, "NOTE [surface_water.coupling.iterations]: %s\n", bad.c_str());
      }
    }
    timed_part.to(wtm::SolveTiming::STEP_END);   // the step's bookkeeping, and the check for cells left below their neighbors
    // THE PER-STEP BOOKKEEPING, ONCE, however many passes ran (AMENDMENT 6: the diagnostics
    // describe the STEP). Increment first, then emit, which is the order the single-call version
    // used -- the trace prints params.solves_done.
    params.solves_done++;
    if (params.trace_timing)
      PetscPrintf(PETSC_COMM_WORLD, "STEPTIME step=%lld dt=%.9e passes=%d wall=%.6f since_first_step=%.6f\n",
                  static_cast<long long>(params.solves_done), user_context.step.dt, passes_taken, MPI_Wtime() - step_t0,
                  MPI_Wtime() - first_step_t0);
    {
      double     under = 0.0;
      const long holes = cells_below_all_neighbors(params, user_context, &under);
      if (holes > 0) {
        params.hole_steps++;
        params.hole_cells_most = std::max(params.hole_cells_most, holes);
        params.hole_worst      = std::max(params.hole_worst, under);
        if (params.hole_steps <= 5 || params.hole_steps % 100 == 0)   // the first five, then every hundredth; the end of the run gives the total
          PetscPrintf(PETSC_COMM_WORLD,
                      "WARNING step %lld: %ld land cell(s) with a water table below the reach of evaporation (%.1f m) stand under "
                      "the head of every neighbor, by up to %.3f m. Groundwater flow cannot leave a cell there: the step (%.4g yr) "
                      "was too long for them. Shorter or adaptive steps do not do this.\n",
                      static_cast<long long>(params.solves_done), holes, params.extinction_depth, under,
                      user_context.step.dt / 31536000.0);
      }
    }
    g_flow.commit = true;   // accepted: this step's placement becomes the next step's starting guess
    if (user_context.budget_trace) budget_trace_emit(params, trace);
    if (params.lake_path) link_step_book(params, user_context, link_step);
    params.coupling_passes_total += passes_taken;
    // A STEP ACCEPTED AT THE CAP IS COUNTED (parameters.hpp). `converged` is set only by the stop;
    // a step that ran out of passes arrives here without it, with change_prev its last pass's
    // largest change at one cell.
    // Under the fully coupled model passes > 1 on every step and pass 1 can be the accepted one, so a step is
    // counted as iterated by the passes it took; elsewhere the two tests are the same.
    if (passes_taken > 1) params.coupling_iterated_steps++;
    // WHAT A STEP ACCEPTS WITHOUT ITERATING (model: fully_coupled): its pass-1 change, within the
    // tolerance. Counted with the largest such change, and said at the end of the run: the run
    // stating the exchange it left unresolved.
    if (measure_first && passes_taken == 1 && converged) {
      params.coupling_one_pass_steps++;
      params.coupling_one_pass_worst = std::max(params.coupling_one_pass_worst, change_prev);
    }
    if (measure_first && user_context.budget_trace)
      PetscPrintf(PETSC_COMM_WORLD, "COUPLINGACCEPT step=%lld passes=%d accepted_change=%.6e\n",
                  static_cast<long long>(params.solves_done), passes_taken, change_prev);
    if (passes > 1) {
      if (!converged) {
        params.coupling_cap_steps++;
        params.coupling_cap_worst = std::max(params.coupling_cap_worst, change_prev);
        if (user_context.budget_trace)
          PetscPrintf(PETSC_COMM_WORLD, "COUPLINGCAP step=%lld passes=%d last_change=%.6e\n",
                      static_cast<long long>(params.solves_done), passes_taken, change_prev);
      }
    }
    // Only reached on an ACCEPTED step: a reject returns above, leaving the chain where it was.
    // surface_water.remove_after_step (#130/#131): ONE removal, HERE -- after the coupling iteration
    // has converged, not inside it and not at the start of the next step. Three things follow from
    // the placement, each measured rather than assumed:
    //
    //   the SNAPSHOT becomes honest. The per-cycle snapshot is written downstream of this, so a run
    //   that says it deletes surface water no longer reports lakes. In the recharge assembly the
    //   distributed path wiped only starting_wtd and left arp.wtd -- the reported table -- untouched,
    //   so Corsica ended with 190 cells holding up to 35.2 m of water it claimed to have deleted;
    //
    //   the EVAPORATION selection is unaffected. The recharge assembly runs INSIDE the pass loop,
    //   after FillSpillMerge, so it still sees FSM's ponding and still applies P - owe to it.
    //   Measured: identical owe-branch cell counts with and without this removal (196/16/64/64/64);
    //
    //   MODE 3 becomes expressible. Removal as a collector value excluded active_set, leaving the
    //   solve unconstrained: 122 solves against 59 on 32 steps, never converging. Here the pin runs
    //   throughout the iteration and the removal happens once, afterwards.
    //
    // The water is dropped, not routed: a LOSS of the model, booked where it is cut, in
    // total_removed_after_step (remove_standing_water, above).
    //
    // The hand-off first: the deletion adds to the water in transit.
    if (!(params.fsm_coupling_continuous && params.fsm_on && distribute_recharge))
      spend_coupling_handoff(arp, user_context);
    if (FanDarcyGroundwater::remove_after_step_on()) remove_standing_water(params, arp, user_context, mpi_rank);
    // Did this step's routing leave anything for the next step to deliver?
    params.coupling_prev_step_consumed_delta = coupling_carrier_is_nonzero(user_context);
    return its;
  };

  timed_report_part.to(wtm::SolveTiming::STEPPING);
  if (user_context.use_dt_adaptive) {
    // Adaptive stepping covers the SAME cycle duration as the fixed loop would
    // (report_seconds), but with variable, error-controlled sub-steps chosen by
    // the controller in FanDarcyGroundwater::update (which mutates user_context.deltat to
    // the next proposed size). Clamp each step to the time remaining in the cycle so we
    // land exactly on the target. See benchmark/BDF2_ADAPTIVE_DESIGN.md.
    const double cycle_duration = params.report_seconds;
    double       t              = 0.0;
    int          nsteps         = 0;
    int          rejects        = 0;
    int          retries        = 0;
    // solver.time_step.dt_max holds the size this run STARTS with too: solver.time_step.dt, or the size a restart
    // carried. The controller caps every size it proposes itself. The cost record is of the longer length: drop it.
    if (user_context.dtc_dt_max > 0.0 && user_context.deltat > user_context.dtc_dt_max) {
      user_context.deltat         = user_context.dtc_dt_max;
      user_context.dtc_trial_left = 0;
      user_context.dtc_len_n = 0; user_context.dtc_len_its = 0;
    }
    while (t < cycle_duration * (1.0 - 1e-9)) {
      const double remaining = cycle_duration - t;
      // The size the controller asked for, before the end of the report cuts it. Kept so that the
      // cut does not become the controller's memory -- see CARRY below.
      const double dt_proposed       = user_context.deltat;
      const bool   cut_to_report_end = dt_proposed > remaining;
      if (cut_to_report_end) user_context.deltat = remaining;
      user_context.dtc_step_cut = cut_to_report_end;   // the trial's in-solve stop passes over a cut step
      // UNCONDITIONAL ROUNDOFF GUARD, deliberately independent of solver.time_step.dt_min. If dt has
      // shrunk so far that adding it to the clock does not change the clock, the loop cannot advance and
      // will spin forever making no progress. That is a correctness failure, not a tuning question, so it
      // is not attached to a config key and cannot be switched off -- and it is the only thing standing
      // between an unbounded shrink and an infinite loop when dt_min is 0. Hairer's own codes make the
      // same check non-optional (dop853.f:588 and radau5.f:862 both abort on 0.1*|h| <= |x|*uround, with
      // the documented return IDID=-3, "step size becomes too small"), as does ParFlow, which raises
      // PARFLOW_ERROR("Time increment is too small; solver has failed") when t + dt == t within its
      // TIME_EPSILON. CVODE is the outlier: it only WARNS here (MSGCV_HNIL), up to mxhnil times.
      if (t + user_context.deltat == t)
        throw std::runtime_error(fmt::format(
            "adaptive dt: dt = {:g} s is too small to advance the clock at t = {:g} s -- t + dt == t in "
            "double precision, so the run cannot make progress and would loop forever. The step size has "
            "collapsed. Set solver.time_step.dt_min to stop the controller before it reaches this point, "
            "and loosen solver.time_step.error_tol if the tolerance is unreachable at any step size.",
            user_context.deltat, t));
      const double dt_taken   = user_context.deltat;
      // EVERY ACCUMULATOR, rolled back on a rejected step (non-converged OR too-inaccurate): a rejected
      // attempt must leave no booking behind, and the build inside take_step books three of them before
      // the solve can reject. See CouplingSnapshot::restore_accumulators for why this is not a hand list.
      const auto   pre_step   = wtm::CouplingSnapshot::capture(params, arp, user_context);
      user_context.dtc_its_step = 0;   // this attempt's solver work
      const int    its        = take_step();
      if (its < 0) {  // REJECT: update() shrank deltat and did NOT commit; retry the same step
        pre_step.restore_accumulators(arp);
        if (user_context.dtc_trial_left > 0) {
          // A rejected TRIAL step: the longer length failed outright, or spent twice what the same
          // model time costs at the old length (see the stop in VolumeStepConverged). Go back to
          // the length that worked, not to a quarter of the one that did not, and wait.
          user_context.dtc_trial_left = 0;
          user_context.deltat         = user_context.dtc_trial_from_dt;
          user_context.dtc_backoff    = user_context.dtc_backoff > 0 ? 2 * user_context.dtc_backoff : 2;
          user_context.dtc_hold       = user_context.dtc_backoff;
          user_context.dtc_len_n = 0; user_context.dtc_len_its = 0;
        }
        rejects++;
        params.rejects_done++;
        if (++retries > user_context.dtc_max_retries)
          throw std::runtime_error(
              "adaptive dt: step failed after max retries; solver.time_step.error_tol is too tight "
              "or the local stability ceiling is below the smallest tried dt. Raise error_tol, lower "
              "solver.time_step.dt_min, or change the configuration -- do NOT raise max_retries, "
              "which only delays this message. (Where the lines above say STEP REJECTED, the cause is a cell "
              "whose water table went below all its neighbors in one step, and error_tol has no part in it.)");
        continue;  // do NOT advance t
      }
      retries = 0;
      t += dt_taken;
      nsteps++;
      // GROWTH BY COST (AppCtx::dtc_its_step has the reasoning and the terms). The controller has
      // proposed the next step from the error. Where it proposes to GROW, the longer length is
      // put on TRIAL for two steps and kept only if their mean cost per unit of model time is no
      // higher than the mean at the length it grew from. Otherwise the run goes back and waits
      // before the next trial, twice as long after each failure in a row. A step cut to the end
      // of a report says where the report ended, not what a step costs: it is not counted, and a
      // trial under way waits for the next full step.
      if (cut_to_report_end && params.trace_dt)   // a cut step under a trial: the stop must have passed over it
        PetscPrintf(PETSC_COMM_WORLD, "DTCUT dt=%.9e its_step=%d trial_left=%d\n", dt_taken, user_context.dtc_its_step,
                    user_context.dtc_trial_left);
      if (!cut_to_report_end) {
        auto&        u    = user_context;
        const double SAME = 1.0 + 1e-9;
        const bool shrinks = u.deltat * SAME < dt_taken;   // the error asks for less: it takes charge
        if (shrinks) {
          u.dtc_trial_left = 0; u.dtc_backoff = u.dtc_hold = 0; u.dtc_len_n = 0; u.dtc_len_its = 0;
        } else {
          u.dtc_len_n++;                    // one more full step at this length
          u.dtc_len_its += u.dtc_its_step;
          bool failed = false;
          if (u.dtc_trial_left > 0) {
            // mean rate here <= mean rate there, cross-multiplied so that it is exact:
            //   (len_its / (len_n dt)) <= from_rate
            const bool over = static_cast<double>(u.dtc_len_its) > u.dtc_trial_from_rate * u.dtc_len_n * dt_taken;
            if (--u.dtc_trial_left == 0) {
              if (over) failed = true;
              else u.dtc_backoff = 0;       // it paid: no waiting before the next trial
            } else if (static_cast<double>(u.dtc_len_its) > u.dtc_trial_from_rate * 2.0 * dt_taken) {
              failed = true;                // the first step alone has spent both steps' worth
            }
            if (failed) {
              u.dtc_trial_left = 0;
              u.deltat      = u.dtc_trial_from_dt;                       // back to the cheaper length
              u.dtc_backoff = u.dtc_backoff > 0 ? 2 * u.dtc_backoff : 2;
              u.dtc_hold    = u.dtc_backoff;
              u.dtc_len_n = 0; u.dtc_len_its = 0;
            } else {
              u.deltat = dt_taken;          // no growth while on trial, or just off it
            }
          } else if (u.deltat > dt_taken * SAME) {   // growth proposed
            if (u.dtc_hold > 0 || u.dtc_len_n < 2) {
              if (u.dtc_hold > 0) u.dtc_hold--;
              u.deltat = dt_taken;          // waiting, or not yet two steps to average at this length
            } else {
              u.dtc_trial_left      = 2;
              u.dtc_trial_from_dt   = dt_taken;
              u.dtc_trial_from_rate = static_cast<double>(u.dtc_len_its) / (u.dtc_len_n * dt_taken);
              u.dtc_len_n = 0; u.dtc_len_its = 0;   // the new length starts its own record
            }
          }
          if (params.trace_dt)
            PetscPrintf(PETSC_COMM_WORLD, "DTCOST dt=%.9e its_step=%d next=%.9e trial_left=%d failed=%d hold=%d\n",
                        dt_taken, u.dtc_its_step, u.deltat, u.dtc_trial_left, failed ? 1 : 0, u.dtc_hold);
        }
      }
      // CARRY the controller's own step size across the end of a report. The step just taken was
      // cut to the time remaining, and update() has proposed the next size from that SHORT step
      // (at most grow x the remainder). The remainder says where the report ended, not what the
      // solution can bear, so the next report used to restart small and spend steps growing back.
      // It also amplified rounding: a relative difference of 1e-10 in the steps before the cut is a
      // far larger relative difference in a small remainder, every later step inherited it, and runs
      // on different rank counts drifted apart report by report (7e-10 -> 7.4e-04 over four).
      // The size asked for before the cut is restored unless the controller asked to SHRINK after
      // the cut step, which is evidence about the solution and is kept.
      // (Since growth by cost: also when the cut step's own proposal is LARGER than the size asked
      // for before it. Growth is decided by trials on full steps, never from a cut one.)
      if (cut_to_report_end && user_context.deltat >= dt_taken) {
        if (params.trace_dt)
          PetscPrintf(PETSC_COMM_WORLD, "DTCARRY cut_dt=%.9e controller_next=%.9e carried=%.9e\n", dt_taken,
                      user_context.deltat, dt_proposed);
        user_context.deltat = dt_proposed;
      }
    }
    PetscPrintf(PETSC_COMM_WORLD, "adaptive dt: %d steps (%d rejected) to cover %g s (fixed would be %d)\n",
                nsteps, rejects, cycle_duration, params.report_steps);
    // A floor-clamped step ran at UNKNOWN accuracy: the controller asked for something smaller and was
    // refused. That has to be visible in the ordinary run output, not only under a trace flag -- ParFlow
    // is the precedent, logging a per-step reason code for whatever constraint set dt. Silence here would
    // let a run report a tolerance it did not actually meet.
    if (user_context.dt_floor_clamped > 0)
      PetscPrintf(PETSC_COMM_WORLD,
                  "adaptive dt: %ld step(s) CLAMPED at solver.time_step.dt_min = %g s -- the controller "
                  "asked for a smaller step and was refused, so those steps ran at accuracy LOOSER than "
                  "solver.time_step.error_tol. Lower dt_min if that matters.\n",
                  user_context.dt_floor_clamped, user_context.dtc_dt_min);
  } else if (user_context.use_newton_continuation) {
    // Newton pseudo-transient continuation (equilibrium): march report_steps ACCEPTED steps with a
    // Newton-iteration-controlled dt. Start deltat small so the storage term S/deltat keeps the
    // Jacobian diagonally dominant (a large step from a far guess overshoots into a SINGULAR Jacobian,
    // which fails even a direct solve); GROW dt after an easy step (converged in <= dtc_easy_iters),
    // HOLD it when a step was hard (near the safe ceiling), and REJECT+shrink+retry when a step does
    // not converge (update() returns -1 without committing, so the state is preserved). Reject/retry is
    // what lets it survive the dt overshoot AND the per-cycle FSM perturbation that defeats the Picard
    // adaptive path. deltat persists across cycles, ramping toward a near-steady large dt as the state
    // warms; the recharge is rescaled to rate*deltat in update() so the steady state is correct at any
    // dt. A rejected step's budget accumulators -- all of them, including what the recharge build booked
    // -- are rolled back so a retry does not double-count. See benchmark/EQUILIBRIUM_ROBUSTNESS.md.
    int accepted = 0, retries = 0;
    while (accepted < params.report_steps) {
      // Every accumulator, rolled back on a rejected step -- as the adaptive loop above does, and why.
      const auto   pre_step   = wtm::CouplingSnapshot::capture(params, arp, user_context);
      const double dt_try     = user_context.deltat;
      const int    its        = take_step();
      if (its < 0) {  // rejected (non-converged): restore accumulators, shrink dt, retry same step
        pre_step.restore_accumulators(arp);
        user_context.deltat        = dt_try * user_context.dtc_shrink;
        params.rejects_done++;
        if (++retries > user_context.dtc_max_retries)
          throw std::runtime_error("dt-continuation: step failed to converge after max retries; deltat too "
                                   "small or the guess is too far (lower -wtm_dtc_grow / raise -wtm_dtc_dt0).");
        continue;  // do NOT advance `accepted`
      }
      accepted++;
      retries = 0;
      // Grow Δt after an EASY step (converged in <= dtc_easy_iters), HOLD when hard (near the free-
      // boundary ceiling). NOTE: a residual/state-change SER controller (grow ∝ Δw_prev/Δw) was tried
      // and is WORSE here -- during the long drainage transient Δw is large and only slowly shrinking,
      // so SER holds Δt small and never advances; growing on solve-EASE advances far better. last_dh_max
      // is still tracked (below) as an equilibrium detector, not a step controller.
      // Growth runs AFTER the step's coupling now (take_step couples internally). Answer-neutral:
      // it moves user_context.deltat, and the coupling reads neither user_context.deltat nor
      // user_context.step -- checked, not assumed -- using the NOMINAL params.deltat instead.
      if (its <= user_context.dtc_easy_iters) user_context.deltat *= user_context.dtc_grow;  // else HOLD
      if (user_context.deltat > user_context.dtc_dt_max) user_context.deltat = user_context.dtc_dt_max;
    }
    PetscPrintf(PETSC_COMM_WORLD,
                "dt-continuation: deltat now %g s after this cycle; last max|Δw| = %g m (-> 0 at equilibrium).\n",
                user_context.deltat, user_context.last_dh_max);
  } else {
    int iter_count = 0;
    while (iter_count++ < params.report_steps) {
      take_step();   // fixed dt never rejects, so the return value carries nothing the loop needs
    }
  }
  timed_report_part.to(wtm::SolveTiming::REPORT_AFTER);
  // fsm_off: assemble the water table ONCE per report (FillSpillMerge is skipped inside the
  // helper). fsm_on already coupled (gather -> hand-off -> FSM -> scatter -> recharge) after every step above.
  if (!params.fsm_on)
    couple_surface_and_recharge(params, arp, user_context, deps, mpi_rank, distribute_recharge);
  // Rank 0's line: serial FillSpillMerge runs there alone, and GW time is rank 0's own solve time. model: fully_coupled
  // runs no FillSpillMerge, so its line has the GW time alone, and no fullness census.
  if (mpi_rank == 0 && params.lake_path)
    std::cerr << "t GW time (report) = " << gw_seconds << " s" << std::endl;
  else if (mpi_rank == 0)
    std::cerr << "t GW time (report) = " << gw_seconds << " s;  FSM time (report) = " << g_fsm_seconds - fsm_seconds_at_start
              << " s" << std::endl;
  if (params.fsm_on && !params.lake_path && mpi_rank == 0)
    std::cerr << "t FSM fullness (last step) = " << arp.fsm_n_full_depressions << " / "
              << arp.fsm_n_depressions << " depressions full" << std::endl;

  // Per-CYCLE convergence metric: max change in the (post-FSM) water table since the previous cycle. This
  // WHY THIS IS THE RIGHT QUANTITY, and it is a physical argument rather than a convenience (Andy,
  // 2026-09-16): THE ONLY VALID STATES ARE THE ONES IMMEDIATELY AFTER FillSpillMerge RUNS. Within-cycle
  // motion is computational, not physical -- it is the solver mid-thought, before the surface water has
  // been put where it belongs. A stopping test must therefore judge post-FSM states and ignore what
  // happens between them, which is exactly what a per-cycle metric does. This is the same rule that
  // makes the post-FSM table the only one ever WRITTEN; here it is applied to what gets JUDGED.
  //
  // So the per-sub-step max|Δw| is NOT a rival convergence metric that this one beats. It is a FLICKER
  // DIAGNOSTIC, correctly computed where flicker lives (inside update(), pre-FSM), and it would be the
  // wrong thing to stop on no matter how it behaved. Task #103 was opened on the belief that a run
  // stopping with within-cycle motion still present was converging prematurely; it was not.
  //
  // is the HONEST steady-state signal -- unlike the per-sub-step max|Δw|, it excludes the cosmetic within-
  // cycle oscillation at lake/shore free boundaries (which returns to the same value each cycle and so
  // over-reports non-convergence).
  //
  // IT IS COMPUTED FROM POST-FSM STATE ON EVERY PATH, AND THERE IS NO LONGER A BRANCH THAT COULD DO
  // OTHERWISE. That is the whole design of this block, so it is stated first.
  //
  // WHAT WAS HERE BEFORE, and why a comment is not enough. This block used to hold TWO computations: a
  // loop over `starting_wtd` against `prev_cycle_wtd`, and -- under `if (!distribute_recharge)` -- a
  // recomputation from post-FSM `arp.wtd`/`arp.wtd_old` that overwrote it. #106 added the second one
  // for the SERIAL path and left a note asserting the first was already post-FSM on the distributed
  // path. THAT NOTE WAS FALSE. Measured 2026-09-17 by writing output.extra_rasters.post_groundwater
  // and comparing the logged metric against both raster series, on a distributed-path run
  // (fsm_on, infiltration off, routing: continuous -- THE PRODUCTION DEFAULT):
  //     cycle 0   logged 7.738868e-02   pre-FSM pair 7.738868e-02   post-FSM pair 5.216603e+00
  //     cycle 1   logged 5.113149e+00   pre-FSM pair 5.113149e+00   post-FSM pair 1.751315e+00
  // Digit-for-digit with the PRE-FSM pair, differing from the physical state by 67x at cycle 0. The
  // production path had been stopping runs on states that do not physically exist.
  //
  // So the branch is gone rather than corrected. `starting_wtd` and `prev_cycle_wtd` are not read here
  // at all now -- `prev_cycle_wtd` was removed outright, since this was its only consumer and its own
  // declaration described it as "post-FSM at the previous cycle", which it was not. A path that cannot
  // be selected cannot be selected wrongly; a comment saying which path is safe has now been wrong
  // twice.
  //
  // NO NEW STATE IS NEEDED. arp.wtd holds THIS cycle's post-FSM table (the coupler has already run for
  // the cycle's last step); arp.wtd_old holds the PREVIOUS cycle's, snapshotted from arp.wtd at the end
  // of update(). Both are maintained on RANK 0 -- see `if (mpi_rank == 0) arp.wtd_old = arp.wtd` below
  // -- which is why this computes on rank 0 and BROADCASTS rather than reducing: the other ranks hold
  // nothing to contribute and must not add stale partials. It is the same pair irf.cpp already
  // differences for the run-log change columns.
  //
  // Deliberately NOT done by scattering arp.wtd into starting_wtd: that carrier feeds the next solve,
  // and writing it earlier than today would also newly apply the cross-rank-drift reset documented at
  // the scatter site. Recomputing a diagnostic cannot perturb the solve; moving the carrier can.
  //
  // Pinned by tests/postfsm_metric, which asserts the logged metric matches the POST-FSM raster pair on
  // BOTH the distributed and the serial path -- the check #106 never ran on the path it did not touch.
  {
    {
      double vmax = 0.0, vsq = 0.0, hmax = 0.0, hsq = 0.0;
      long   ncell = 0, nabove = 0;
      if (mpi_rank == 0) {
        for (unsigned int k = 0; k < arp.wtd.size(); k++) {
          if (!wtm::in_the_books(arp.land_mask(k))) continue;   // ocean cells are pinned; they say nothing
          const double now  = arp.wtd(k);
          const double then = arp.wtd_old(k);
          const double d    = std::abs(now - then);
          const double dv   = d * updateEffectiveStorativity(then, now, arp.porosity(k));
          hmax = std::max(hmax, d);   hsq += d * d;
          vmax = std::max(vmax, dv);  vsq += dv * dv;
          ncell++;
          if (user_context.eq_tol > 0.0 && dv > user_context.eq_tol) nabove++;
        }
      }
      // arp.wtd_old is maintained on RANK 0 only, so BROADCAST rather than reduce -- the other ranks
      // contributed nothing and must not add their stale partials.
      double packed[4] = {hmax, hsq, vmax, vsq};
      long   counts[2] = {ncell, nabove};
      MPI_Bcast(packed, 4, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
      MPI_Bcast(counts, 2, MPI_LONG, 0, PETSC_COMM_WORLD);
      user_context.last_cycle_dw        = packed[0];
      user_context.last_cycle_rms       = (counts[0] > 0) ? std::sqrt(packed[1] / (double)counts[0]) : 0.0;
      user_context.last_cycle_dw_water  = packed[2];
      user_context.last_cycle_rms_water = (counts[0] > 0) ? std::sqrt(packed[3] / (double)counts[0]) : 0.0;
      user_context.last_cycle_fracabove = (counts[0] > 0) ? (double)counts[1] / (double)counts[0] : 0.0;
    }

    // ...and hand them to PrintValues, which only receives params. Set HERE, six lines before the call,
    // so the log row carries THIS cycle's change rather than the previous one.
    params.last_cycle_dw_volume  = user_context.last_cycle_dw_water;
    params.last_cycle_rms_volume = user_context.last_cycle_rms_water;
  }

  // Print values about the change in water table depth to the text file.
  if (user_context.budget_trace) report_trace(params, arp, user_context, mpi_rank);
  PrintValues(params, arp);

  if (mpi_rank == 0) {
    arp.wtd_old = arp.wtd;
  }
  params.cycles_done += 1;
  std::cerr << "t Done time = " << get_current_time_and_date_as_str() << std::endl;
  std::cerr << "t WTM update time = " << timer_overall.lap() << std::endl;
}

// THE BVP (model: bvp; benchmark/BVP_DESIGN.md; config_bvp.yaml). A boundary-value
// problem of its own: the lake levels are given (bvp.lakes), the groundwater is solved once against them with no
// storage (FanDarcyGroundwater::bvp_solve), and the water table between the lakes is the answer. Andy, 2026-12-26:
// "if I know where all the lakes are, infer what [the] groundwater table is doing between them." It writes:
//   <outfile_prefix>000000000_0yr.tif    the water table: the ordinary output raster with nothing carried
//                                        (write_snapshot before any step), which any run can start from with
//                                        run.initial_water_table: <that file>
//   <outfile_prefix>bvp_seepage.tif   what each cell held at its ground sheds, m/yr (0 elsewhere on land)
//   <outfile_prefix>bvp_lake_exchange.tif  each held cell's net groundwater outflow, m3/yr (> 0: the lake gives
//                                        water to the ground; no data where the cell is not held)
//   <outfile_prefix>bvp_lakes.csv     each lake (held cells joined through their 8 neighbors): its cells, area,
//                                        levels and net exchange with the groundwater
//
// THE LEVEL OF EACH HELD CELL, on rank 0 (NaN where a cell is not held):
//   raster   the raster's level, where it is at or above the cell's ground
//   ground   none held
//   spill    a land cell under its leaf depression's spill level, out_elev of label[c] in the fully coupled model's
//            hierarchy (g_drainage, the one the extended FSM is read from), is held at that level
//   full     every depression full: a land cell is held at the spill level of the largest depression it lies in
//            that is not the ocean's (label[c]'s chain of parents up to the depression that spills to the ocean or
//            an outlet), the level its lake stands at when every lake of the landscape is full
// AT OR ABOVE: a lake may stand ON a ground at its own level, at no depth (the extended FSM's "stays on that ground",
// a flat at the lake's level), and that cell is the lake's as much as a flooded one. Holding only the cells strictly
// below the level left those out: on Minneopa, given the levels of a settled run's lakes (the cells with water above
// their ground), a cell whose ground is its neighbor lake's level stood at its ground in the settled run and 0.33 m
// below it in the BVP answer (Agate jobs 11253908, 11254693; benchmark/BVP_DESIGN.md, sec. 3).
static void bvp_run(Parameters& params, ArrayPack& arp, AppCtx& user_context,
                       wtm::DepressionHierarchy& deps) {
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  std::vector<double> level;
  if (rank == 0) {
    const size_t n = arp.topo.size();
    level.assign(n, std::numeric_limits<double>::quiet_NaN());
    const auto hold = [&](const size_t k, const double lvl) {
      if (arp.land_mask.data()[k] != 0 && std::isfinite(lvl) && lvl >= static_cast<double>(arp.topo.data()[k])) level[k] = lvl;
    };
    if (params.bvp_lakes == "spill" || params.bvp_lakes == "full") {
      build_depressions(params, arp, deps, user_context);   // the fully coupled model's: g_drainage and the lakes
      const auto& h = g_drainage.hierarchy;
      for (size_t k = 0; k < n; k++) {
        auto lab = h.label[k];
        if (lab == richdem::dephier::OCEAN || lab >= h.deps.size()) continue;
        if (params.bvp_lakes == "full")
          while (!h.deps[lab].ocean_parent && h.deps[lab].parent != richdem::dephier::NO_PARENT &&
                 h.deps[lab].parent != richdem::dephier::OCEAN && h.deps[lab].parent < h.deps.size())
            lab = h.deps[lab].parent;
        hold(k, static_cast<double>(h.deps[lab].out_elev));
      }
    } else if (params.bvp_lakes == "raster") {
      const auto lv = wtm::read_field<double>(arp, params.bvp_lakes_raster, "the lake levels of bvp.lakes");
      for (size_t k = 0; k < n; k++) hold(k, lv.data()[k]);
    }
  }
  Vec level_vec, seepage_vec, exchange_vec;
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(user_context.x, &level_vec));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(user_context.x, &seepage_vec));
  PetscCallAbort(PETSC_COMM_WORLD, VecDuplicate(user_context.x, &exchange_vec));
  user_context.layout->from_zero(level.data(), level_vec);
  user_context.layout->from_zero(arp.wtd.data(), user_context.starting_wtd);   // the start: saturated or supplied
  FanDarcyGroundwater::bvp_solve(params, user_context, level_vec, seepage_vec, exchange_vec);
  std::vector<double> seepage, exchange;
  user_context.layout->to_zero(seepage_vec, seepage);
  user_context.layout->to_zero(exchange_vec, exchange);
  VecDestroy(&level_vec);
  VecDestroy(&seepage_vec);
  VecDestroy(&exchange_vec);
  FanDarcyGroundwater::gather_wtd_to_all(arp, user_context);
  write_snapshot(params, arp, user_context);   // no step taken: the table alone
  if (rank == 0) {
    const size_t n    = arp.topo.size();
    const auto*  land = arp.land_mask.data();
    DoubleField  field = arp.wtd;
    for (size_t k = 0; k < n; k++) field.data()[k] = land[k] != 0 ? seepage[k] : -9999.0;
    // (WTM_BVP_CELL_EQUATION, an instrument: the field is then F at the starting table, not the seepage, and named so)
    wtm::write_field(arp, field, -9999.0, params.outfile_prefix +
                     (FanDarcyGroundwater::bvp_cell_equation_only() ? "bvp_cell_equation.tif" : "bvp_seepage.tif"));
    for (size_t k = 0; k < n; k++) field.data()[k] = (land[k] != 0 && std::isfinite(exchange[k])) ? exchange[k] : -9999.0;
    wtm::write_field(arp, field, -9999.0, params.outfile_prefix + "bvp_lake_exchange.tif");
    // THE LAKES: the held cells joined through their 8 neighbors on the raster.
    const long cols = arp.frame.columns, rows = arp.frame.rows;
    std::vector<long> at(static_cast<size_t>(cols * rows), -1);
    const auto spot = [&](const size_t k) -> long {
      if (arp.cells) { const auto p = arp.cells->place(static_cast<std::int64_t>(k)); return static_cast<long>(p.y) * cols + p.x; }
      return static_cast<long>(k);
    };
    for (size_t k = 0; k < n; k++) if (land[k] != 0 && std::isfinite(exchange[k])) at[static_cast<size_t>(spot(k))] = static_cast<long>(k);
    std::vector<long> lake_of(n, -1);
    std::ofstream csv(params.outfile_prefix + "bvp_lakes.csv");
    csv << "lake,cells,area_m2,level_min_m,level_max_m,net_exchange_m3_per_yr,first_row,first_column\n";
    csv << std::setprecision(10);
    long lakes = 0;
    double total = 0.0;
    for (size_t k0 = 0; k0 < n; k0++) {
      if (land[k0] == 0 || !std::isfinite(exchange[k0]) || lake_of[k0] >= 0) continue;
      std::vector<size_t> stack{k0};
      lake_of[k0] = lakes;
      long cells = 0;
      double area = 0.0, net = 0.0, lo = std::numeric_limits<double>::infinity(), hi = -lo;
      while (!stack.empty()) {
        const size_t k = stack.back();
        stack.pop_back();
        cells++; area += arp.area_of(k); net += exchange[k];
        const double lv = arp.topo.data()[k] + arp.wtd.data()[k];
        lo = std::min(lo, lv); hi = std::max(hi, lv);
        const long s = spot(k), r = s / cols, c = s % cols;
        for (long dr = -1; dr <= 1; dr++)
          for (long dc = -1; dc <= 1; dc++) {
            const long rr = r + dr, cc = c + dc;
            if ((dr == 0 && dc == 0) || rr < 0 || rr >= rows || cc < 0 || cc >= cols) continue;
            const long o = at[static_cast<size_t>(rr * cols + cc)];
            if (o < 0 || lake_of[static_cast<size_t>(o)] >= 0) continue;
            lake_of[static_cast<size_t>(o)] = lakes;
            stack.push_back(static_cast<size_t>(o));
          }
      }
      const long s0 = spot(k0);
      csv << lakes << "," << cells << "," << area << "," << lo << "," << hi << "," << net << "," << s0 / cols << "," << s0 % cols << "\n";
      total += net;
      lakes++;
    }
    PetscPrintf(PETSC_COMM_SELF,
                "bvp: %ld lakes held; their net exchange with the groundwater %.9e m3/yr (> 0: the lakes give water to the "
                "ground); %sbvp_lakes.csv, bvp_lake_exchange.tif and %s written beside the table\n",
                lakes, total, params.outfile_prefix.c_str(),
                FanDarcyGroundwater::bvp_cell_equation_only() ? "bvp_cell_equation.tif" : "bvp_seepage.tif");
  }
  PetscPrintf(PETSC_COMM_WORLD, "bvp: the answer is %s; a run starts from it with run.initial_water_table: <that path>\n",
              snapshot_filename(params).c_str());
  check_unconsumed_wtm_options();
}

void run(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  if (params.bvp_run) {
    wtm::DepressionHierarchy deps;
    bvp_run(params, arp, user_context, deps);
    return;
  }
  // Set the initial depression hierarchy.
  // For equilibrium runs, this is the only time this needs to be done.
  // deps feeds only FillSpillMerge (rank 0 only), so build it on rank 0 only;
  // on other ranks it stays default-constructed and unused.
  wtm::DepressionHierarchy deps;
  PetscMPIInt deps_rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &deps_rank);
  // output.trace.timing: `run` is from here to the SOLVETIME lines; `hierarchy` the depression hierarchy and
  // the lake set, which rank 0 builds alone (the other ranks pass straight on and wait in the first report).
  const double run_t0 = user_context.solve_timing.clock();
  // dev.lake_clocks_from: which lake units the extended FSM runs with per-lake clocks (wtm::ExtendedFsmClocks)
  wtm::extended_fsm_clocks().from = params.lake_clocks_from;
  // ONLY when FillSpillMerge will use it. deps feeds nothing else -- label/final_label/flowdirs are
  // read by FSM alone -- so building it with surface water off was wasted work on every cycle of a
  // transient run, and worse: the hierarchy THROWS ("water has nowhere to go") on an all-land
  // domain, so WTM could not run a closed basin at all even with the surface-water model switched off.
  // That is a legitimate configuration (and the only way to test the lateral flux operator's
  // conservation in isolation -- see tests/local_ledger arm B).
  // The fully coupled model's hierarchy throws there too, but not where the study area has a catchment boundary: water has
  // its way out over that.
  if (deps_rank == 0 && params.fsm_on) build_depressions(params, arp, deps, user_context);
  // The solve's lake part is collective (it gathers to rank 0), so every rank must know it is on.
  if (params.lake_path && params.fsm_on && deps_rank != 0) user_context.lakes = &g_lakeset;
  user_context.solve_timing.add(wtm::SolveTiming::HIERARCHY, run_t0);

  while (params.cycles_done < params.total_reports) {
    const bool first_cycle = (params.cycles_done == 0);
    update(params, arp, user_context, deps);
    // A -wtm_ flag that NOTHING read is an ERROR, checked once, here. It cannot be checked at init:
    // update() re-reads the surface and solver options every cycle, so this is the first moment at which
    // everything that will ever be queried has been. See check_unconsumed_wtm_options.
    if (first_cycle) check_unconsumed_wtm_options();
    // output.verbosity: quiet suppresses the per-cycle progress line (the equilibrium-reached line and
    // warnings/errors still print); normal/verbose show it.
    if (params.verbosity != "quiet")
      PetscPrintf(PETSC_COMM_WORLD,
                  "cycle %d: per-cycle |Δwtd| max=%g rms=%g frac>tol=%.4f m  |S·Δwtd| max=%.4g rms=%.4g mm-water  "
                  "[within-cycle max|Δw| = %g m, %d cells>1mm]\n",
                  params.cycles_done, user_context.last_cycle_dw, user_context.last_cycle_rms,
                  user_context.last_cycle_fracabove,
                  1000.0 * user_context.last_cycle_dw_water, 1000.0 * user_context.last_cycle_rms_water,
                  user_context.last_dh_max, user_context.last_dh_nflicker);
    // Convergence-based early stop (opt-in via -wtm_eq_tol): stop once the PER-CYCLE water-table change
    // stays below eq_tol for two consecutive cycles -- the equilibrium auto-stop, on EVERY spin-up pathway.
    // Uses the per-cycle metric (not the per-sub-step max|Δw|), so the cosmetic within-cycle lake/shore
    // flicker cannot hold the run hostage. Each cycle of the fixed-dt march AND the adaptive-dt controller
    // spans a FIXED physical time (report_seconds), so a small per-report change genuinely means "steady",
    // not "tiny step" -- both are trustworthy directly. The Newton dt-CONTINUATION path is the sole
    // exception: one "cycle" there is a single variable-dt step, so a small change is only meaningful once
    // dt has ramped near its ceiling.
    const bool settle_trustworthy =
        user_context.use_newton_continuation
            ? (user_context.deltat >= 0.5 * user_context.dtc_dt_max)
            : true;
    if (user_context.eq_tol > 0.0 && settle_trustworthy) {
      // -wtm_eq_metric selects how the per-cycle change is judged against eq_tol: max (worst cell, strict),
      // rms (bulk), or frac (converged when < eq_frac of cells still exceed eq_tol -- robust to a slow
      // handful of deep cells; see the oscillation diagnosis in benchmark/adaptive_dt).
      bool        converged;
      const char* mname;
      // All metrics judge the per-cycle change in PURE-WATER DEPTH (|S*Δwtd|, m of water): deep low-storativity
      // cells (huge head swing, ~zero water moved) cannot pin the stop, so it is FV-consistent across cc and tr.
      // eq_tol is a WATER depth (default 0.001 = 1 mm). Raw head (last_cycle_dw/_rms) is still printed below.
      if (user_context.eq_metric == 1) {
        converged = user_context.last_cycle_rms_water < user_context.eq_tol;   mname = "rms";
      } else if (user_context.eq_metric == 2) {
        converged = user_context.last_cycle_fracabove < user_context.eq_frac;  mname = "frac";
      } else {
        converged = user_context.last_cycle_dw_water < user_context.eq_tol;    mname = "max";
      }
      if (converged) {
        if (++user_context.settled_count >= 2) {
          PetscPrintf(PETSC_COMM_WORLD,
                      "equilibrium reached (%s metric): max=%g rms=%g frac>tol=%.4f water(max/rms)=%.4g/%.4g mm "
                      "(eq_tol=%g, eq_frac=%g) for 2 cycles; stopping at cycle %d of %d.\n",
                      mname, user_context.last_cycle_dw, user_context.last_cycle_rms, user_context.last_cycle_fracabove,
                      1000.0 * user_context.last_cycle_dw_water, 1000.0 * user_context.last_cycle_rms_water,
                      user_context.eq_tol, user_context.eq_frac, params.cycles_done, params.total_reports);
          break;
        }
      } else {
        user_context.settled_count = 0;
      }
    }
  }
  // output.trace.timing: WHERE EACH RANK'S CLOCK TIME WENT (Andy, 2026-12-22, asking what in the depression
  // hierarchy holds back a run on many ranks). One line a rank. The times are that rank's own, summed over its
  // evaluations of the residual: `cells` the pass over its cells, `lake_in` and `lake_out` the lake fields
  // brought to the extended FSM and the answers taken back, `efsm` (`walk` until 2026-12-26) the extended FSM on the lake units it holds, and
  // `exchange` the exchanges with other ranks inside it, in which a rank also WAITS for the ranks upstream of it;
  // then `lake_resid`, the lake cells' residuals written, `damping_wait`, the time inside the sum over all
  // ranks that dev.scaled_residual makes at the first evaluation of a solve (a rank with a short call of the
  // extended FSM waits there for the rank with the longest), and `rest`, the end of the evaluation without that wait. EVERY PART
  // IS READ BY ITS OWN CLOCK and they add up to `residual`; until 2026-12-24 `cells` was `residual` less the
  // four lake parts and so held the last three as well (benchmark/minneopa/results.txt, section 47).
  // Last, OUTSIDE the residual (2026-12-26): `lake_finish`, the seconds of the finishes after the solves that make what
  // the lake cells evaporated and shed (transient_groundwater.cpp, finish_lake_fields), and `lake_finishes`, how many;
  // `s0_gathers`, how often the lake cells' starting water was gathered (once a solve: src/solve_mark.hpp).
  // The counts beside them are exact and say whether a slow rank had more to do: the lake units it holds, their
  // cells, and the events its calls of the extended FSM met; and the cells it holds with the land cells among them, which
  // are the cells its pass computes (parallel.rank_cut, parallel.layout).
  if (params.trace_timing) {
    PetscMPIInt nrank = 1, me = 0;
    MPI_Comm_size(PETSC_COMM_WORLD, &nrank);
    MPI_Comm_rank(PETSC_COMM_WORLD, &me);
    // This rank's rectangle: its cells and, of them, the land cells (what its pass over its cells works on).
    const double grid_here = static_cast<double>(user_context.layout->own());
    const double land_here = static_cast<double>(user_context.pass_cells.computed().size());
    const int NR = 18;
    double mine[NR] = {user_context.rank_time_residual, user_context.rank_time_lake_in, user_context.rank_time_efsm,
                       user_context.rank_time_exchange, user_context.rank_time_lake_out,
                       static_cast<double>(user_context.rank_evaluations),
                       user_context.extended_fsm_parts ? static_cast<double>(user_context.extended_fsm_parts->units_mine) : 0.0,
                       user_context.extended_fsm_parts ? static_cast<double>(user_context.extended_fsm_parts->needed.size()) : 0.0,
                       static_cast<double>(user_context.lake_events),
                       user_context.rank_time_cells, user_context.rank_time_lake_resid, user_context.rank_time_damping_wait,
                       user_context.rank_time_tail - user_context.rank_time_damping_wait, grid_here, land_here,
                       user_context.rank_time_lake_finish, static_cast<double>(user_context.lake_finishes),
                       static_cast<double>(user_context.lake_s0_kept.gathers())};
    std::vector<double> all(static_cast<std::size_t>(nrank) * NR, 0.0);
    MPI_Gather(mine, NR, MPI_DOUBLE, all.data(), NR, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
    if (me == 0)
      for (int r = 0; r < nrank; r++) {
        const double* a = &all[static_cast<std::size_t>(r) * NR];
        PetscPrintf(PETSC_COMM_WORLD,
                    "RANKTIME rank=%d of=%d evaluations=%.0f residual=%.3f cells=%.3f lake_in=%.3f efsm=%.3f exchange=%.3f "
                    "lake_out=%.3f lake_resid=%.3f damping_wait=%.3f rest=%.3f lake_units=%.0f lake_cells=%.0f lake_events=%.0f "
                    "grid_cells=%.0f land_cells=%.0f lake_finish=%.3f lake_finishes=%.0f s0_gathers=%.0f\n",
                    r, nrank, a[5], a[0], a[9], a[1], a[2], a[3], a[4], a[10], a[11], a[12], a[6], a[7], a[8], a[13], a[14], a[15], a[16], a[17]);
      }
    // SOLVETIME: WHERE EACH RANK'S CLOCK TIME WENT OUTSIDE THE RESIDUAL (2026-12-23; src/solve_timing.hpp has
    // the parts and how they nest). One line a rank, every part in seconds over the whole run, then the
    // counts. Three parts are differences, made here: `run_rest` (run less hierarchy and the reports),
    // `between_steps` (the stepping loop less the steps: a rejected attempt's bookings put back) and
    // `solver` (the solves less the evaluations and the convergence test in them: the solver's own
    // vectors, inner products and small least-squares problem). `ghost` is eval less resid: the exchange
    // of the iterate's ghost cells before an evaluation. Read with RANKTIME: `resid` + `resid_extra` is its
    // `residual`. A part that ends in a collective call holds this rank's wait for the slowest rank.
    {
      using ST = wtm::SolveTiming;
      ST& st = user_context.solve_timing;
      st.add(ST::RUN, run_t0);
      const int width = ST::NPART + ST::NCOUNT;
      std::vector<double> one(width), every(static_cast<std::size_t>(nrank) * width, 0.0);
      for (int p = 0; p < ST::NPART; p++) one[p] = st.part[p];
      for (int c = 0; c < ST::NCOUNT; c++) one[ST::NPART + c] = st.count[c];
      MPI_Gather(one.data(), width, MPI_DOUBLE, every.data(), width, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
      if (me == 0)
        for (int r = 0; r < nrank; r++) {
          const double* a = &every[static_cast<std::size_t>(r) * width];
          std::string line = "SOLVETIME rank=" + std::to_string(r) + " of=" + std::to_string(nrank);
          char        buf[64];
          const auto put = [&](const char* name, const double seconds) {
            std::snprintf(buf, sizeof buf, " %s=%.3f", name, seconds);
            line += buf;
          };
          for (int p = 0; p < ST::NPART; p++) {
            put(ST::name(p), a[p]);
            if (p == ST::REPORT) put("run_rest", a[ST::RUN] - a[ST::HIERARCHY] - a[ST::REPORT]);
            if (p == ST::STEPPING) put("between_steps", a[ST::STEPPING] - a[ST::STEP]);
            if (p == ST::SNES) put("solver", a[ST::SNES] - a[ST::EVAL_IN_SNES] - a[ST::EVAL_WAIT] - a[ST::CONV]);
            if (p == ST::RESID_IN_SNES) put("ghost", a[ST::EVAL_IN_SNES] - a[ST::RESID_IN_SNES]);
          }
          for (int c = 0; c < ST::NCOUNT; c++) {
            std::snprintf(buf, sizeof buf, " %s=%.0f", ST::count_name(c), a[ST::NPART + c]);
            line += buf;
          }
          PetscPrintf(PETSC_COMM_WORLD, "%s\n", line.c_str());
        }
    }
    // EFSMTIME (WALKTIME until 2026-12-26): the same extended FSM, by part (wtm::ExtendedFsmTiming; `exchange` here also holds the packing of what is
    // sent), and what keeping the dry cells' shedding cost (wtm::LakeShedding): the cells gone over in making its
    // sums once a call, the times a cell's shedding changed after that, the cells that arrived at their surface, and
    // the times a lake's dry rate was read from the sums again. LAKEREACH: the cells of the rank's lake network, and how many of them a lake ever acted on.
    // EFSMUNIT (UNITWORK until 2026-12-26): every lake unit of every rank, with the seconds, turns and events of all its calls, and the times
    // a cell's shedding changed in them; `clocks`: 1 if the unit runs with per-lake clocks (dev.lake_clocks_from), 0 by turns.
    if (user_context.extended_fsm_timing && user_context.extended_fsm_parts) {
      const wtm::ExtendedFsmTiming& wt = *user_context.extended_fsm_timing;
      const int                     np = wtm::ExtendedFsmTiming::NPART;
      std::vector<double>        parts_all(static_cast<std::size_t>(nrank) * np, 0.0);
      MPI_Gather(wt.part.data(), np, MPI_DOUBLE, parts_all.data(), np, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
      // the dry cells' shedding: cells gone over in making the sums, cells' changes after, arrivals, lakes' rates read again;
      // and the rules' sweeps: rounds, rounds in which something changed, and the unit's lakes and its active lakes summed over the rounds;
      // then the rounds in which the unit's spills were made again (wtm::LakeRulesDue: in the others they still stood);
      // and the quiet moments (only a rate changed, no rule was looked at), and those of them taken the short way;
      // then the windows (runs of plain moments a full lake took at once: wtm::LakeSeries) and the changes of a rate sent in
      // that they took, on one feed (the lake stands on the feed's entries) and on several (their sum written down once),
      // how often a lake did not stand on its feed's entries (the feed sends nothing somewhere in the stretch), and the
      // stretches the windows on one feed took (the feed's pieces gone over); and the unit runs with per-lake clocks and by
      // turns (dev.lake_clocks_from), and in the units with clocks the moments a unit was settled at, the lakes brought to
      // a moment, the lakes whose sending was worked out again, the rules looked at, the spills made again in full, and
      // the lakes that became or stopped being full, taken locally (wtm::ExtendedFsmTiming); and the shared flat clock
      // (wtm::LakeSheetClock): the times it started, the sharings out it made, and the times it could not start
      const double        counts_mine[27] = {static_cast<double>(wt.shed_made_cells), static_cast<double>(wt.shed_writes),
                                            static_cast<double>(wt.shed_arrivals), static_cast<double>(wt.rate_reads),
                                            static_cast<double>(wt.rule_rounds), static_cast<double>(wt.rule_rounds_changed),
                                            static_cast<double>(wt.rule_unit_lakes), static_cast<double>(wt.rule_active_lakes),
                                            static_cast<double>(wt.rule_spills_made), static_cast<double>(wt.quiet_moments),
                                            static_cast<double>(wt.quiet_plain), static_cast<double>(wt.quiet_windows),
                                            static_cast<double>(wt.quiet_viewed), static_cast<double>(wt.quiet_merged),
                                            static_cast<double>(wt.quiet_refused), static_cast<double>(wt.quiet_stretches),
                                            static_cast<double>(wt.clock_units), static_cast<double>(wt.turn_units),
                                            static_cast<double>(wt.clock_moments), static_cast<double>(wt.clock_brings),
                                            static_cast<double>(wt.clock_sent), static_cast<double>(wt.clock_rules),
                                            static_cast<double>(wt.clock_rebuilds), static_cast<double>(wt.clock_toggles),
                                            static_cast<double>(wt.sheet_starts), static_cast<double>(wt.sheet_steps),
                                            static_cast<double>(wt.sheet_declined)};
      std::vector<double> counts_all(static_cast<std::size_t>(nrank) * 27, 0.0);
      MPI_Gather(counts_mine, 27, MPI_DOUBLE, counts_all.data(), 27, MPI_DOUBLE, 0, PETSC_COMM_WORLD);
      if (me == 0)
        for (int r = 0; r < nrank; r++) {
          std::string line = "EFSMTIME rank=" + std::to_string(r);
          char        buf[64];
          for (int p = 0; p < np; p++) {
            snprintf(buf, sizeof buf, " %s=%.3f", wtm::ExtendedFsmTiming::name(p), parts_all[static_cast<std::size_t>(r) * np + p]);
            line += buf;
          }
          const double* b = &counts_all[static_cast<std::size_t>(r) * 27];
          PetscPrintf(PETSC_COMM_WORLD, "%s shed_made_cells=%ld shed_writes=%ld shed_arrivals=%ld rate_reads=%ld rule_rounds=%ld rule_rounds_changed=%ld "
                      "rule_unit_lakes=%ld rule_active_lakes=%ld rule_spills_made=%ld quiet_moments=%ld quiet_plain=%ld quiet_windows=%ld quiet_viewed=%ld quiet_merged=%ld quiet_refused=%ld quiet_stretches=%ld "
                      "clock_units=%ld turn_units=%ld clock_moments=%ld clock_brings=%ld clock_sent=%ld clock_rules=%ld clock_rebuilds=%ld clock_toggles=%ld "
                      "sheet_starts=%ld sheet_steps=%ld sheet_declined=%ld\n", line.c_str(), static_cast<long>(b[0]),
                      static_cast<long>(b[1]), static_cast<long>(b[2]), static_cast<long>(b[3]), static_cast<long>(b[4]), static_cast<long>(b[5]),
                      static_cast<long>(b[6]), static_cast<long>(b[7]), static_cast<long>(b[8]), static_cast<long>(b[9]), static_cast<long>(b[10]),
                      static_cast<long>(b[11]), static_cast<long>(b[12]), static_cast<long>(b[13]), static_cast<long>(b[14]), static_cast<long>(b[15]),
                      static_cast<long>(b[16]), static_cast<long>(b[17]), static_cast<long>(b[18]), static_cast<long>(b[19]), static_cast<long>(b[20]),
                      static_cast<long>(b[21]), static_cast<long>(b[22]), static_cast<long>(b[23]), static_cast<long>(b[24]), static_cast<long>(b[25]),
                      static_cast<long>(b[26]));
        }
      // LAKEREACH: of the cells of this rank's lake network, how many a lake acted on in any call of the extended FSM in the run
      // (wtm::ExtendedFsmTiming::reached). The others only ever followed their own paths.
      long              reach_mine[5] = {static_cast<long>(user_context.extended_fsm_parts->needed.size()), 0, wt.calls, wt.margin_cells, wt.wet_cells};
      for (const char c : wt.reached) reach_mine[1] += c ? 1 : 0;
      std::vector<long> reach_all(static_cast<std::size_t>(nrank) * 5, 0);
      MPI_Gather(reach_mine, 5, MPI_LONG, reach_all.data(), 5, MPI_LONG, 0, PETSC_COMM_WORLD);
      if (me == 0)
        for (int r = 0; r < nrank; r++)
        {
          // calls (calls=; walks= until 2026-12-26), and summed over them: the cells a lake acted on while the extended FSM ran on the units
          // (the margin: ground the level crossed, stood on or gave to), and the cells under water at the end of the call.
          const long* a = &reach_all[static_cast<std::size_t>(r) * 5];
          PetscPrintf(PETSC_COMM_WORLD, "LAKEREACH rank=%d lake_cells=%ld reached=%ld calls=%ld margin_cells=%ld wet_cells=%ld\n", r, a[0], a[1], a[2],
                      a[3], a[4]);
        }
      const wtm::ExtendedFsm& ln = user_context.extended_fsm_parts->local;
      std::vector<double>     rows;
      for (std::size_t u = 0; u < ln.units.size() && u < wt.unit_seconds.size(); u++) {
        double leaves = 0.0, cells = 0.0;
        for (const int k : ln.units[u])
          if (ln.nodes[k].lchild < 0 && ln.nodes[k].rchild < 0) { leaves += 1.0; cells += static_cast<double>(ln.nodes[k].cells.size()); }
        rows.insert(rows.end(), {static_cast<double>(u), static_cast<double>(ln.unit_level[u]), static_cast<double>(ln.units[u].size()),
                                 leaves, cells, static_cast<double>(wt.unit_turns[u]), static_cast<double>(wt.unit_events[u]),
                                 wt.unit_seconds[u], static_cast<double>(wt.unit_shed_writes[u]),
                                 wtm::extended_fsm_clocks().for_unit(ln.units[u].size()) ? 1.0 : 0.0});
      }
      int              mine_n = static_cast<int>(rows.size());
      std::vector<int> counts(nrank, 0), starts(nrank, 0);
      MPI_Gather(&mine_n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, PETSC_COMM_WORLD);
      for (int r = 1; r < nrank; r++) starts[r] = starts[r - 1] + counts[r - 1];
      std::vector<double> rows_all(me == 0 ? static_cast<std::size_t>(starts[nrank - 1] + counts[nrank - 1]) : 0);
      MPI_Gatherv(rows.data(), mine_n, MPI_DOUBLE, rows_all.data(), counts.data(), starts.data(), MPI_DOUBLE, 0, PETSC_COMM_WORLD);
      if (me == 0)
        for (int r = 0; r < nrank; r++)
          for (int q = 0; q < counts[r]; q += 10) {
            const double* a = &rows_all[static_cast<std::size_t>(starts[r] + q)];
            PetscPrintf(PETSC_COMM_WORLD, "EFSMUNIT rank=%d unit=%.0f level=%.0f lakes=%.0f leaves=%.0f cells=%.0f turns=%.0f events=%.0f seconds=%.6f shed_writes=%.0f clocks=%.0f\n",
                        r, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9]);
          }
    }
  }
  // model: fully_coupled: what the calls of the extended FSM met, summed over every solver trial of the run (rank 0),
  // and above all whether any call ended on its guard and not at the end of its stage. That must never
  // happen in silence: such a call's answer is not the lakes' answer.
  // Every rank runs the extended FSM on its own units, so the counts are summed over the ranks (the calls are
  // counted once: each rank makes one at every evaluation).
  if (params.lake_path) {
    long mine[5] = {user_context.lake_events, user_context.lake_spills, user_context.lake_merges, user_context.lake_splits,
                    user_context.lake_ran_out}, all[5];
    MPI_Allreduce(mine, all, 5, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
    user_context.lake_events = all[0]; user_context.lake_spills = all[1]; user_context.lake_merges = all[2];
    user_context.lake_splits = all[3]; user_context.lake_ran_out = all[4];
    long sheet_mine[2] = {user_context.lake_sheet_steps, user_context.lake_sheet_declined}, sheet_all[2];
    MPI_Allreduce(sheet_mine, sheet_all, 2, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
    user_context.lake_sheet_steps = sheet_all[0]; user_context.lake_sheet_declined = sheet_all[1];
    double dropped_all = 0.0;
    MPI_Allreduce(&user_context.lake_dropped, &dropped_all, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    user_context.lake_dropped = dropped_all;
    long   refused_records = 0;   // records of water across rank links the pipe between ranks refused (wtm::ExtendedFsmPartsPipe)
    double refused_water = 0.0;
    MPI_Allreduce(&user_context.link_refused_records, &refused_records, 1, MPI_LONG, MPI_SUM, PETSC_COMM_WORLD);
    MPI_Allreduce(&user_context.link_refused_water, &refused_water, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    user_context.link_refused_records = refused_records; user_context.link_refused_water = refused_water;
  }
  if (params.lake_path && user_context.lake_calls > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "lakes in the solve: %ld extended FSM calls; events %ld, lakes filling to a sill %ld, merges %ld, splits %ld; "
                "calls that ran out of their event guard: %ld%s\n",
                user_context.lake_calls, user_context.lake_events, user_context.lake_spills, user_context.lake_merges,
                user_context.lake_splits, user_context.lake_ran_out,
                user_context.lake_ran_out > 0 ? "  <-- A DEFECT: those calls did not reach the end of their stage" : "");
  // THE SHARED FLAT CLOCK (wtm::LakeSheetClock), said in every run: whether it ran at all, which a change to it must know
  // to find the runs it can move (2026-12-26).
  if (params.lake_path && user_context.lake_calls > 0)
    PetscPrintf(PETSC_COMM_WORLD, "lakes in the solve: the shared flat clock started or shared out %ld time(s), and declined %ld time(s), "
                "over every evaluation\n", user_context.lake_sheet_steps, user_context.lake_sheet_declined);
  // The standing lakes are settled once for a starting water table and kept (wtm::LakeStandingMemo): how often
  // they were made and how often a call took them up without rebuilding (rank 0's count; every rank keeps its own).
  if (params.lake_path && user_context.lake_calls > 0)
    PetscPrintf(PETSC_COMM_WORLD, "lakes in the solve: the standing lakes were settled %ld time(s) and taken up as kept by %ld call(s)\n",
                user_context.lake_standing_made, user_context.lake_standing_taken);
  // The water the lake units handed each other across rank links over the run's accepted steps, counted where it was
  // sent and where it was received (src/lake_link_tally.hpp; per step under output.trace.budget, LINKTRACE). The two
  // are the same water counted twice, so they agree to rounding; a step where they do not is said, and counted.
  if (params.lake_path && user_context.lake_calls > 0) {
    const double sent = user_context.link_run_sent, received = user_context.link_run_received;
    PetscPrintf(PETSC_COMM_WORLD,
                "lakes in the solve: water handed across rank links over %lld accepted step(s): %.12e m3 sent, %.12e m3 received, "
                "difference %.3e m3\n",
                static_cast<long long>(params.solves_done), sent, received, sent - received);
    if (user_context.link_steps_apart > 0)
      PetscPrintf(PETSC_COMM_WORLD,
                  "lakes in the solve: in %ld of %lld step(s) the water received across rank links differed from the water sent "
                  "by more than rounding, by up to %.3e of what was sent  <-- the budget does not close across the links\n",
                  user_context.link_steps_apart, static_cast<long long>(params.solves_done), user_context.link_worst_apart);
    // A record the pipe between ranks had no link for, or that came after the extended FSM ran on the unit it was for,
    // was REFUSED and never reached its lake (wtm::ExtendedFsmPartsPipe). Every link is known on both ranks and the
    // extended FSM runs on a unit only once all of its links have come, so this must not happen.
    // (Summed over the ranks above, with the calls' counts.)
    if (user_context.link_refused_records > 0)
      PetscPrintf(PETSC_COMM_WORLD,
                  "lakes in the solve: %ld record(s) of water sent across rank links, %.6e m3 over all the run's evaluations, "
                  "had no link, or came after the unit they were for was run, and were DROPPED  <-- A DEFECT: the budget is open by that much\n",
                  user_context.link_refused_records, user_context.link_refused_water);
  }
  // HOW THE SURFACE WATER LEFT THE MODEL, by the two ways it can (as in the run log's columns 10 and 31): what each
  // rank's cells shed in the solves, and what rank 0 moved between them.
  if (params.lake_path) {
    const double mine[2] = {arp.total_shed_to_ocean, arp.total_shed_over_boundary};
    double       all[2];
    MPI_Allreduce(mine, all, 2, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    PetscPrintf(PETSC_COMM_WORLD, "surface water that left the model: %.12e m3 to the sea and %.12e m3 over a catchment boundary\n",
                arp.total_loss_to_ocean + all[0], arp.total_loss_over_boundary + all[1]);
  }
  // What the run's solves cost, in the unit that cost is counted in: evaluations of the residual.
  if (user_context.evals_made > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "residual evaluations: %ld made; %ld more spared after a solve, the solver's last one having been at the accepted iterate\n",
                user_context.evals_made, user_context.evals_spared);
  if (user_context.residual_water_tol > 0.0)
    PetscPrintf(PETSC_COMM_WORLD, "solver.convergence.residual_water_share: %g of %g m of water (the accuracy the run asks for) = %g m; "
                "it ended %ld solve(s)\n", params.residual_water_share, params.residual_water_ref,
                (double)user_context.residual_water_tol, user_context.residual_water_stops);
  // dev.scaled_residual: the damping the solves were given (transient_groundwater.cpp), so that a
  // run says what its solver did. The mean tie of a cell to its neighbors, rho, over the run's solves.
  if (params.evaporation_path && params.scaled_residual && user_context.residual_rho_max >= user_context.residual_rho_min)
    PetscPrintf(PETSC_COMM_WORLD,
                "dev.scaled_residual: damping 1 / (1 + rho) from %.3f to %.3f over the solves (rho, the mean tie "
                "of a cell to its neighbors, from %.3f to %.3f)\n",
                1.0 / (1.0 + user_context.residual_rho_max), 1.0 / (1.0 + user_context.residual_rho_min),
                user_context.residual_rho_min, user_context.residual_rho_max);
  // ...and any water a call of the extended FSM found above a lake's top at the end of a stage, which the end state
  // does not hold. Said only when it happened; it must not.
  if (params.lake_path && user_context.lake_dropped > 0.0)
    PetscPrintf(PETSC_COMM_WORLD,
                "lakes in the solve: %.6e m3 of water stood above a lake's top at the end of a stage and was DROPPED  "
                "<-- A DEFECT: the budget is open by that much\n", user_context.lake_dropped);
  // STEPS ACCEPTED AT THE PASS CAP, said in the ordinary run output and not only under a trace
  // flag, for the reason the floor-clamped steps are: such a step did not meet the tolerance the
  // run was given, and silence would let the run report one it did not meet.
  if (params.hole_steps > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "cells below every neighbor: after %lld of %lld step(s), land cells with a water table below the reach of "
                "evaporation stood under the head of every neighbor (at most %ld cells, by up to %.3f m). Groundwater flow "
                "cannot leave a cell there; the steps were too long for those cells, and their water tables are wrong "
                "until they refill.\n",
                static_cast<long long>(params.hole_steps), static_cast<long long>(params.solves_done), params.hole_cells_most,
                params.hole_worst);
  if (user_context.crossing_rejects > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "steps rejected for cells crossing their neighbors: %ld (at most %ld cells in one, by up to %.3g m); each was "
                "retried shorter.\n",
                user_context.crossing_rejects, user_context.crossing_cells_most, user_context.crossing_worst);
  // model: fully_coupled: the steps accepted at one pass, and the largest exchange one of them left.
  if (params.lake_path && params.fsm_on && params.coupling_iterations > 1)
    PetscPrintf(PETSC_COMM_WORLD,
                "coupling, first pass: %lld step(s) accepted at one pass and %lld iterated; the largest exchange "
                "accepted without iterating was %.3e m of water at one cell (surface_water.coupling.tolerance = %g).\n",
                static_cast<long long>(params.coupling_one_pass_steps),
                static_cast<long long>(params.coupling_iterated_steps), params.coupling_one_pass_worst,
                params.coupling_tolerance);
  if (params.coupling_cap_steps > 0)
    PetscPrintf(PETSC_COMM_WORLD,
                "coupling passes: %lld of %lld iterated step(s) reached the cap of %d passes "
                "(surface_water.coupling.iterations) with the exchange between the surface and the ground "
                "still changing by more than surface_water.coupling.tolerance = %g m, and were accepted "
                "as they stood. Largest last change at one cell: %.3e m of water.\n",
                static_cast<long long>(params.coupling_cap_steps), static_cast<long long>(params.coupling_iterated_steps),
                static_cast<int>(params.coupling_iterations), params.coupling_tolerance, params.coupling_cap_worst);
  // EVERY RUN SAYS HOW MANY SOLVES ENDED WITHOUT CONVERGING, the count 0 included (AppCtx::solve_stops_cap): a
  // solve that ran to the iteration cap cost 182 of 307 s of an Esquibel run and printed nothing, so the count
  // is not left to a trace flag or to whether there is anything to report.
  {
    PetscInt maxit = 0, maxf = 0;
    SNESGetTolerances(user_context.snes, nullptr, nullptr, nullptr, &maxit, &maxf);
    const long stops = user_context.solve_stops_cap + user_context.solve_stops_trial + user_context.solve_stops_other;
    PetscPrintf(PETSC_COMM_WORLD,
                "solves not converged: %ld (%ld at the iteration cap of %d, solver.max_iterations; %ld stopped by the "
                "growth-by-cost trial; %ld for another reason)%s",
                stops, user_context.solve_stops_cap, static_cast<int>(maxit), user_context.solve_stops_trial,
                user_context.solve_stops_other, stops > 0 ? "" : ".\n");
    if (stops > 0)
      PetscPrintf(PETSC_COMM_WORLD, "; each rejected its step, which was retried shorter. Largest residual at a stop: %.3e.\n",
                  user_context.solve_stops_worst);
  }
  // The final answer, with everything the run carries from step to step, so that another run can
  // continue from here. Written here and not in finalise(), which runs after the distributed
  // arrays have been handed back.
  write_snapshot(params, arp, user_context);
}

void finalise(Parameters& params, ArrayPack& arp, AppCtx& user_context) {
  std::ofstream textfile(params.textfilename, std::ios_base::app);

  textfile << "p done with processing" << std::endl;
  // The final answer itself is written at the end of run() (write_snapshot).
  PetscMPIInt rank;
  MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
  if (rank == 0) {
    // The final answer's post-groundwater counterpart. Same pairing as the per-cycle site above.
    if (params.write_post_groundwater) {
      wtm::write_field(arp, arp.wtd_mid, -9999.0, post_groundwater_filename(params));
    }
  }

  textfile.close();

  user_context.faces.reset();
  user_context.cell_supply.reset();
  user_context.layout.reset();
  VecDestroy(&user_context.wtd_global);
  VecDestroy(&user_context.rech_source);
  VecDestroy(&user_context.infiltration_excess_dist_vec);
  VecDestroy(&user_context.et_eff_vec);
  VecDestroy(&user_context.saturation_excess_dist_vec);
  VecDestroy(&user_context.exfiltration_vec);

  SNESDestroy(&user_context.snes);
  DMDestroy(&user_context.da);
  VecDestroy(&user_context.x);
  VecDestroy(&user_context.b);
  VecDestroy(&user_context.fdepth_vec);
  VecDestroy(&user_context.ksat_vec);
  VecDestroy(&user_context.mask);
  VecDestroy(&user_context.topo_vec);
  VecDestroy(&user_context.rech_vec);
  VecDestroy(&user_context.porosity_vec);
  VecDestroy(&user_context.starting_wtd);
  VecDestroy(&user_context.lake_stage);
  VecDestroy(&user_context.fsm_delta_vec);
  VecDestroy(&user_context.coupling_handoff);
  VecDestroy(&user_context.precip_vec);
  VecDestroy(&user_context.evap_vec);
  VecDestroy(&user_context.open_water_evap_vec);
  VecDestroy(&user_context.runoff_ratio_vec);
  VecDestroy(&user_context.topo_local);
  VecDestroy(&user_context.fdepth_local);
  VecDestroy(&user_context.ksat_local);
  VecDestroy(&user_context.T_local);
  VecDestroy(&user_context.cover_local);
  VecDestroy(&user_context.starting_wtd_local);
  VecDestroy(&user_context.tr_ygamma);  // TR-BDF2 (no-op if unallocated)
  VecDestroy(&user_context.tr_expl);
  VecDestroy(&user_context.tr_exfil_stage1);  // TR-BDF2 x active-set (lazily allocated)
  VecDestroy(&user_context.tr_stage_shift);
  VecDestroy(&user_context.evap_path_vec);
  VecDestroy(&user_context.unmet_path_vec);
  if (user_context.extended_fsm_parts) user_context.extended_fsm_parts->clear();   // its scatter, before PETSc is finalized
  for (Vec* v : {&user_context.lake_q_vec, &user_context.lake_s0_vec, &user_context.lake_target_vec,
                 &user_context.lake_evap_vec, &user_context.lake_shed_vec, &user_context.lake_member_vec, &user_context.over_boundary_vec,
                 &user_context.lake_own_end_vec, &user_context.lake_own_evap_vec, &user_context.lake_own_at_vec,
                 &user_context.lake_unmet_vec, &user_context.lake_own_unmet_vec})
    VecDestroy(v);
  VecDestroy(&user_context.tr_evap_stage1);
  VecDestroy(&user_context.tr_unmet_stage1);
  VecDestroy(&user_context.tr_lake_q_stage1);
  VecDestroy(&user_context.tr_fwork);
  VecDestroy(&user_context.pass_guess_stage1);
  VecDestroy(&user_context.pass_guess_final);
  VecDestroy(&user_context.tr_head_old);  // TR-BDF2 step-flux quadrature (lazily allocated)

  // Picard path (nullptr / no-op unless solver.method: picard).
  MatDestroy(&user_context.picard_A);
  VecDestroy(&user_context.picard_r);
  user_context.destroy_solver_work();
  VecDestroy(&user_context.starting_wtd_prev);  // BDF2 history (nullptr / no-op otherwise)
}

// Feed a YAML value to a PETSc option ONLY if the user did not already pass that flag on the CLI, so an
// explicit -flag always wins over the config file (precedence: CLI > YAML config > default). PETSc copies the
// value into its options DB immediately, so passing a temporary's c_str() is safe.
static void set_opt_if_unset(const char* flag, const char* val) {
  PetscBool has = PETSC_FALSE;
  PetscOptionsHasName(nullptr, nullptr, flag, &has);
  if (!has) PetscOptionsSetValue(nullptr, flag, val);
}

// Phase 2b bridge: translate the CLI-flag-backed config sections (run.equilibrium_stop, boundaries,
// transmissivity background, solver, dev) into PETSc options, and parallel.threads_per_rank into a direct
// omp_set_num_threads call -- so the existing -wtm_*/-snes_* parsing (CreateSNES / transient_groundwater)
// picks them up unchanged. MUST run AFTER PetscInitialize (the options DB must exist) and before the SNES is
// built. Lives here (not parameters.cpp) so the PETSc-free dephier.x stays PETSc-free. TODO (Phase 2b cont.):
// evaporation (now read into Parameters), surface_water.collection.sink; output.verbosity/if_exists are NEW
// behavior (no existing flag).
// REJECT a -wtm_ flag that nothing consumed. PETSc's options database accepts ANY string, so a
// misspelled flag, a flag retired by a migration, and a flag whose parse site sits on a code path this
// run did not take are all indistinguishable from not passing it: the run proceeds and reports success.
//
// That is the flag half of the same defect the YAML schema check fixes, and it has the same cost --
// it makes NEGATIVE results untrustworthy. A sweep over a flag nothing reads returns "no effect" for a
// reason unrelated to the model. This repo has one on record: -wtm_dtc_easy_iters was parsed only
// inside `if (use_newton_continuation)`, so a sweep at 0 / 8 / 100000 on the adaptive path returned
// byte-identical step counts and was written down as "the growth gate is inert on this fixture". With
// the flag live the same sweep spans 57 steps to 229506 (fixed in 395915e).
//
// It is ALSO the safety net that makes retiring flags safe. Deleting a flag whose call sites have not
// all moved to the config would otherwise leave those runs silently taking a default -- with
// -wtm_eq_tol at 61 call sites, one miss means a test quietly running with eq_tol 0.001 instead of 0
// and very possibly still reporting PASS.
//
// WHY NOT AT INIT: update() re-reads the surface/solver options on every cycle, so at init a great many
// legitimately-passed flags have not been queried yet. The check runs after the FIRST cycle instead --
// late enough that everything which will be read has been, early enough to abort the run.
//
// Only -wtm_ options are judged. PETSc's own (-snes_, -ksp_, -pc_, -mat_) are legitimately unused
// depending on the solver path, and they are not ours to police.
static void check_unconsumed_wtm_options() {
  PetscInt n = 0;
  char **names = nullptr, **values = nullptr;
  PetscOptionsLeftGet(nullptr, &n, &names, &values);
  std::vector<std::string> stale;
  for (PetscInt i = 0; i < n; i++) {
    if (!names[i]) continue;
    const std::string nm(names[i]);  // PETSc reports names WITHOUT the leading dash
    if (nm.rfind("wtm_", 0) == 0)
      stale.push_back("  -" + nm + (values && values[i] ? std::string(" ") + values[i] : std::string()));
  }
  PetscOptionsLeftRestore(nullptr, &n, &names, &values);
  if (stale.empty()) return;
  std::string msg = "the run was given " + std::to_string(stale.size())
                    + (stale.size() == 1 ? " -wtm_ flag that nothing read:\n" : " -wtm_ flags that nothing read:\n");
  for (const auto& s : stale) msg += s + "\n";
  msg += "\nTHE -wtm_ NAMESPACE IS RETIRED. Every setting is a config key; nothing in the model reads a\n"
         "-wtm_ option any more, so ANY -wtm_ on the command line lands here. See config_fully_coupled.yaml and\n"
         "config_sequentially_coupled.yaml for the key that replaces it, and benchmark/CONFIG_FLAG_COVERAGE.md for the mapping. This aborts\n"
         "rather than warns so that a swept parameter can never be silently doing nothing.\n"
         "(PETSc's own options -- -snes_*, -ksp_*, -pc_* -- are unaffected and still work.)";
  throw std::runtime_error(msg);
}

void apply_config_petsc_options(const std::string& config_file) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(config_file);
  } catch (...) {
    return;
  }
  if (!root.IsMap()) return;

  // run.equilibrium_stop -> -wtm_eq_tol / -wtm_eq_metric  (.frac is config-owned; see Parameters)



  // evaporation (extinction_depth; under the sequentially coupled model method, extinction, surface_transition) is read into
  // Parameters directly (parameters.cpp); the -wtm_evap_taper / -wtm_extinction toggles are gone.

  // solver
  // solver.method is fully config-owned (Parameters::solver_method); no flag bridge remains. The
  // validation still lives in Parameters, so an unknown value aborts naming the legal ones.
  if (auto n = root["solver"]["tolerance"]) set_opt_if_unset("-snes_stol", n.as<std::string>().c_str());
  // solver.convergence.metric: volume (DEFAULT) | head. Answer-changing, so it belongs in the config: a run
  // that used `head` could not otherwise be reproduced from its archived resolved config. Water volume became
  // the default in #61 -- the head step tolerance is a LENGTH and the budget it must agree with is a VOLUME,
  // so 88% of solves were exiting on a test the budget could not honour. `head` is the off-switch.
  // (metric and water_volume_tol parsed into Parameters directly; see parameters.cpp.)
  // `auto` is refused, not silently accepted -- see the note in parameters.cpp. Omitting the key is how
  // you ask for the default; the word is a second way to say the same thing and it leaked into
  // full_config.yaml, where it recorded the question rather than the answer.
  const auto refuse_auto = [](const YAML::Node& n, const char* key) {
    if (n.as<std::string>() == "auto")
      throw std::runtime_error(
          std::string("config: ") + key + ": auto is no longer accepted. OMIT the key to take the "
          "default; the resolved value is recorded in full_config.yaml.");
  };
  if (auto n = root["solver"]["max_iterations"]) {
    refuse_auto(n, "solver.max_iterations");
    set_opt_if_unset("-snes_max_it", n.as<std::string>().c_str());
  }
  // solver.time_integration is fully config-owned (Parameters::time_integration); no bridge remains.

  // solver.time_step -> the step-size controller's dials. ONE controller: it sizes the step for
  // solver.adaptive_dt AND for Newton's solver.newton.dt_continuation ramp, which is why these are not nested
  // under either. grow_if_niter_leq is the old -wtm_dtc_easy_iters: a SOLVABILITY gate on growth (grow
  // only when the solve took at most this many nonlinear iterations), distinct from the accuracy gate,
  // and inclusive -- a solve of exactly this many iterations still grows.
  // SINCE 2026-12-19 IT APPLIES TO THE RAMP ONLY. Under mode: adaptive, growth is decided by a trial
  // of the longer step's cost (GROWTH BY COST, in the adaptive loop), and this key is not read there.
  // (solver.time_step.* -- including norm, the one enum that replaced the -wtm_dt_norm_rms /
  // -wtm_dt_norm_max boolean pair -- parsed into Parameters directly; see parameters.cpp.)

  // output.trace -> extra machine-readable per-step lines. A LIST, so further traces can join without a
  // new key each. `timing` emits STEPTIME for every accepted step and RANKTIME and SOLVETIME for every rank at the end of the
  // run. `dt` emits DTTRACE (dt, est, tol, factor, niter, accepted), rejected steps included --
  // they are where a mis-scaled estimate does its damage, so omitting them would hide the failure the
  // trace exists to expose. Changes only what is PRINTED, never the answer.
  // (all four channels parsed into Parameters directly; see parameters.cpp.)

  // solver.newton.dt0 -> the pseudo-transient ramp's starting dt. Continuation-only: it is read inside
  // if (use_newton_continuation) and nowhere else, which is why it nests under newton rather than joining
  // time_step's shared dials.
  // (solver.newton.dt0 parsed into Parameters directly; see parameters.cpp.)

  // solver.smoothing -> the coefficient-kink rounding widths. Operator-level, so they apply to whichever
  // solver runs; that is why they sit at solver: top level rather than under a method.
  // (parsed into Parameters directly; see parameters.cpp. No options-database round-trip.)

  // dev
  // surface_water.routing: whether FillSpillMerge routes above-ground water and, when it does, how its
  // result reaches the groundwater. Answer-changing,
  // so it belongs in the config -- a run using `continuous` could not otherwise be reproduced from its
  // archived resolved config.
  // BOTH values are bridged, not just `continuous`. The C++ default is the source coupling (spelled
  // `continuous` in the config), so setting the flag only
  // for `continuous` would leave `fsm_coupling: impulse` silently doing nothing -- a config key that reads
  // as a choice and is not one, which is the exact defect this migration exists to remove.
  // (parsed into Parameters directly; see parameters.cpp.)
  // evaporation.method and evaporation.extinction.acts_on set the two switches the solve reads deep inside the
  // residual (transient_groundwater.cpp, read_evap_taper_options), from Parameters. They were once bridged through
  // -wtm_ options, where bridging only one value of a key would have left the other silently doing nothing.
  // (parsed into Parameters directly; see parameters.cpp. No options-database round-trip.)
  // dev.under_relaxation: damps the COMMITTED step, w <- a*w_solve + (1-a)*w_prev, over the whole grid.
  // dev, not solver, because it voids a TRANSIENT trajectory: you step a damped surrogate rather than the
  // problem stated. The equilibrium fixed point is unchanged (damping vanishes there).
  // (parsed into Parameters directly; see parameters.cpp.)

  // surface_water.collection.sink (legacy band-sink parameters; effective only with collection.method: legacy)
  if (auto s = root["surface_water"]["collection"]["sink"]) {
  }

  // output.verbosity: verbose -> per-solve PETSc monitors. (quiet-level suppression of WTM's own per-cycle
  // lines is TODO -- it needs gating in run(), not a PETSc flag; normal = the current default.)
  if (auto n = root["output"]["verbosity"]) {
    if (n.as<std::string>() == "verbose") {
      set_opt_if_unset("-snes_monitor", "");
      set_opt_if_unset("-snes_converged_reason", "");
    }
  }

  // parallel.threads_per_rank -> omp_set_num_threads (item 6; a direct call, not a PETSc option)
#ifdef _OPENMP
  if (auto n = root["parallel"]["threads_per_rank"]) {
    const int t = n.as<int>();
    if (t > 0) omp_set_num_threads(t);
  }
#endif
}

// output.directory management: give each run its own subdirectory so outputs never clobber. When
// output.directory is empty the LEGACY behavior is kept (outfile_prefix / run_log are literal paths).
// Otherwise resolve a run directory per output.if_exists and rewrite params.outfile_prefix / textfilename to
// live inside it. Rank-0 only (output is gathered to and written by rank 0); must run before any output.
static std::string resolve_output_directory(Parameters& params) {
  namespace fs = std::filesystem;
  if (params.output_directory.empty()) return "";  // legacy: use outfile_prefix / run_log as-is

  fs::path parent = params.output_directory;
  fs::path run_dir;
  if (params.if_exists == "overwrite") {
    run_dir = parent;
    fs::create_directories(run_dir);
  } else if (params.if_exists == "error") {
    if (fs::exists(parent) && !fs::is_empty(parent))
      throw std::runtime_error("output.directory '" + parent.string() + "' exists and is not empty (if_exists: error)");
    run_dir = parent;
    fs::create_directories(run_dir);
  } else {  // "increment" (default): parent/run<NNN>_<timestamp>/
    fs::create_directories(parent);
    int next = 0;
    for (const auto& e : fs::directory_iterator(parent)) {
      const std::string name = e.path().filename().string();
      if (name.rfind("run", 0) == 0 && name.size() > 3 && std::isdigit(static_cast<unsigned char>(name[3]))) {
        const int n = std::atoi(name.c_str() + 3);
        if (n >= next) next = n + 1;
      }
    }
    std::time_t t = std::time(nullptr);
    char ts[32];
    std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H%M%S", std::localtime(&t));
    char nnn[8];
    std::snprintf(nnn, sizeof(nnn), "%03d", next);
    run_dir = parent / ("run" + std::string(nnn) + "_" + ts);
    fs::create_directories(run_dir);
    // 'latest' symlink -> the newest run dir (relative target, best-effort)
    std::error_code ec;
    fs::remove(parent / "latest", ec);
    fs::create_directory_symlink(run_dir.filename(), parent / "latest", ec);
  }

  params.outfile_prefix = (run_dir / params.outfile_prefix).string();
  params.textfilename   = (run_dir / params.textfilename).string();
  PetscPrintf(PETSC_COMM_WORLD, "output: run directory = %s\n", run_dir.string().c_str());
  return run_dir.string();
}

// Write provenance.yaml into the run directory (rank 0): when + where it ran, the build's git commit/state,
// PETSc version, and the exact command line. Best-effort; a failure to write is not fatal.
static void write_provenance(const std::string& run_dir, int argc, char** argv) {
  std::ofstream p((std::filesystem::path(run_dir) / "provenance.yaml").string());
  if (!p) return;
  std::time_t t = std::time(nullptr);
  char ts[32];
  std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  char host[256] = {0};
  gethostname(host, sizeof(host) - 1);
  PetscMPIInt nranks = 1;
  MPI_Comm_size(PETSC_COMM_WORLD, &nranks);
  std::string cmd;
  for (int i = 0; i < argc; i++) {
    cmd += argv[i];
    if (i + 1 < argc) cmd += ' ';
  }
  p << "run:\n";
  p << "  started: " << ts << "\n";
  p << "  hostname: " << host << "\n";
  p << "  mpi_ranks: " << nranks << "\n";
  p << "build:\n";
  p << "  git_commit: " << wtm_git_commit() << "\n";
  p << "  git_state: " << wtm_git_state() << "\n";
  p << "  petsc_version: " << PETSC_VERSION_MAJOR << "." << PETSC_VERSION_MINOR << "." << PETSC_VERSION_SUBMINOR
    << "\n";
  p << "command: " << cmd << "\n";
  p << "config_file: " << (argc > 1 ? argv[1] : "") << "\n";
  // TODO: also dump the fully-resolved config as run.
}

// Write full_config.yaml into the run directory (rank 0): EVERY schema key with the value this run
// actually used, in a form the parser accepts, so the file re-runs as-is. It, not the config the user
// wrote, is the record of what a run did -- under a defaults-heavy schema a short config no longer
// describes its own run, and a default changing between versions would silently change what an old
// config means. parameters.cpp:463 records what happens when a resolved-config dump drifts behind the
// schema: "runs quietly logged nothing; that gap turned a silently overridden setting into a wrong
// conclusion." tests/config_schema asserts every schema key appears here.
//
// Sits beside provenance.yaml rather than inside it: a nested block cannot be fed back to the parser.
// Best-effort; a failure to write is not fatal.
static std::string cfg_num(double v) {
  // Integral values print as integers: full_config.yaml has to be re-runnable, and 3.1536e+07 inside a
  // time string ("6.3072e+08s") is not something parse_time_seconds is owed. Non-integral values keep
  // enough digits to round-trip a double.
  if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e15)
    return std::to_string(static_cast<long long>(v));
  std::ostringstream o;
  o << std::setprecision(17) << v;
  return o.str();
}

static void write_full_config(const std::string& run_dir, const Parameters& params, const AppCtx& uc) {
  std::ofstream f((std::filesystem::path(run_dir) / "full_config.yaml").string());
  if (!f) return;
  f.setf(std::ios::boolalpha);

  // solver.tolerance / max_iterations reach PETSc directly, so the resolved values are read back out of
  // the options database rather than from Parameters.
  char       buf[64];
  PetscBool  found = PETSC_FALSE;
  std::string stol = "1e-6", maxit;   // filled below from what PETSc settled on; never the word `auto`
  PetscOptionsGetString(nullptr, nullptr, "-snes_stol", buf, sizeof(buf), &found);
  if (found) stol = buf;
  found = PETSC_FALSE;
  PetscOptionsGetString(nullptr, nullptr, "-snes_max_it", buf, sizeof(buf), &found);
  if (found) {
    maxit = buf;
  } else if (uc.snes) {
    // NOT "auto". This file's own header promises "every setting this run resolved to" and
    // "re-runnable as-is", and the word `auto` keeps neither promise: it records the QUESTION rather
    // than the answer, so a run cannot be reproduced from it if the auto policy or PETSc's default
    // ever moves. `auto` is also unusable as a value a test can DECLARE to match, which is what
    // blocks a declared-config == resolved-config identity check. Read the number PETSc settled on.
    PetscInt mi = 0;
    if (SNESGetTolerances(uc.snes, nullptr, nullptr, nullptr, &mi, nullptr) == 0)
      maxit = std::to_string(static_cast<long long>(mi));
  }
  // This file promises "every setting this run resolved to", and an empty value is not a setting. It
  // used to fall back to the word `auto`, which kept the promise only in appearance -- it recorded the
  // QUESTION. If neither route above produced a number, say so instead of writing an unusable file.
  if (maxit.empty())
    throw std::runtime_error("full_config.yaml: solver.max_iterations could not be resolved (no "
                             "-snes_max_it and no live SNES to ask). The file would not be re-runnable, "
                             "so it is not written.");

  f << "# full_config.yaml -- every setting this run resolved to, written by the run itself.\n"
    << "# Re-runnable as-is. output.outfile_prefix and output.run_log are absolute here because\n"
    << "# output.directory rewrote them into this run's subdirectory.\n\n";

  // WHICH KEYS ARE WRITTEN: the ones this run's model takes (key_in_model, parameters.cpp), so the file is one
  // the same model accepts.
  const auto own = [&](const char* key) { return key_in_model(key, params.model); };
  f << "model: " << params.model << "\n\n";

  f << "run:\n";
  if (own("run.type")) f << "  type: " << params.run_type << "\n";   // not a key of model: bvp
  f << "  initial_water_table: "
    << (params.initial_wt_path.empty() ? (params.supplied_wt ? "supplied" : "saturated") : params.initial_wt_path)
    << "\n";
  // model: bvp reads none of equilibrium_stop, time, surface_water.coupling, solver (but smoothing), dev and the
  // per-step output (trace, extra_rasters), and refuses them (parameters.cpp, bvp_schema and bvp_refusals); it has its
  // own section, written here.
  const bool bvp = params.bvp_run;
  if (bvp) {
    f << "\nbvp:\n";
    f << "  lakes: " << (params.bvp_lakes == "raster" ? "raster:" + params.bvp_lakes_raster : params.bvp_lakes) << "\n";
    f << "  solver: " << params.bvp_solver << "\n";
    f << "  tolerance_share: " << params.bvp_tolerance_share << "\n";
    f << "  max_iterations: " << params.bvp_max_iterations << "\n";
  }
  if (!bvp) {
  f << "  equilibrium_stop:\n";
  // THE RESOLVED tolerance, not Parameters' unset sentinel. params.eq_tol is 0.0 when the key was
  // absent, and CreateSNES then resolves it to 0.001 on an equilibrium run (uc.eq_tol). This file was
  // emitting the sentinel, so a run that used 0.001 was recorded as having used 0 -- a WRONG value in
  // the provenance record, which is worse than a missing one.
  //
  // It is not cosmetic, because `tol: 0` is not the same input as an absent tol: setting it makes
  // eq_tol_set true, and the adaptive step tolerance's default reads that -- `equilibrium && eq_tol > 0`
  // picks min(eq_tol, 0.5), while eq_tol == 0 falls to the never-stop branch and takes 0.5. MEASURED:
  // feeding this file back changed error_tol from 0.001 to 0.5 on tests/xrank_growth, which changed the
  // run. So the wrong value here did not merely misreport; it round-tripped into a different run.
  f << "    tol: " << uc.eq_tol << "\n";
  f << "    metric: " << params.eq_metric << "\n";
  f << "    frac: " << params.eq_frac << "\n";

  f << "\ntime:\n";
  f << "  total: \"" << cfg_num(params.total_time) << "s\"\n";
  if (params.report_interval_is_time) f << "  report_interval: \"" << cfg_num(params.report_interval_time) << "s\"\n";
  else                                f << "  report_interval: " << params.report_steps << "\n";
  f << "  save_every_n_reports: " << params.save_nreport_interval << "\n";
  }   // !bvp

  // DERIVED, not chosen. Everything above this point is a SETTING -- something a person wrote, or a
  // documented default. Everything here was READ FROM THE INPUT RASTER's geotransform. Keeping the two
  // apart is what lets a test config be required to state every setting (tests/config_identity.py)
  // without being asked to state facts that come from the data.
  //
  // It also fixes an omission: ns_deg_per_cell and ew_deg_per_cell are what the run ACTUALLY uses for
  // cell size and area, and they were recorded NOWHERE. What this file used to report instead was
  // `grid.cells_per_degree` -- a DEPRECATED INPUT key whose value is overwritten from the geotransform
  // (grid_geometry.cpp, "nominal, for the run log/printout"). So the provenance record named a derived
  // fact after the input it ignores, and omitted the numbers that matter. Both are fixed here.
  f << "\nderived:                     # read from the input raster, NOT settings -- see parameters.cpp\n";
  f << "  ns_deg_per_cell: " << params.ns_deg_per_cell << "\n";
  f << "  ew_deg_per_cell: " << params.ew_deg_per_cell << "\n";
  f << "  southern_edge: " << params.southern_edge << "\n";
  f << "  cells_per_degree: " << params.cells_per_degree << "   # nominal = 1/ns_deg_per_cell\n";
  f << "  ncells_x: " << params.ncells_x << "\n";
  f << "  ncells_y: " << params.ncells_y << "\n";

  f << "\nio:\n";
  f << "  source: '" << params.surfdatadir << "'\n";
  f << "  region: '" << params.region << "'\n";
  f << "  time_start: '" << params.time_start << "'\n";
  f << "  time_end: '" << params.time_end << "'\n";

  f << "\noutput:\n";
  f << "  directory: '" << params.output_directory << "'\n";
  f << "  outfile_prefix: '" << params.outfile_prefix << "'\n";
  f << "  run_log: '" << params.textfilename << "'\n";
  f << "  if_exists: " << params.if_exists << "\n";
  f << "  verbosity: " << params.verbosity << "\n";
  if (own("output.trace")) {  // ALL FOUR channels output.trace accepts -- dt, water_step, budget, fsm. It listed only the first
    // two, so a run using the budget or FSM trace recorded that it had used NEITHER: measured on
    // tests/budget_step_ledger, whose log carries 8 BUDGETTRACE lines while this file wrote `trace: []`.
    // A provenance record that under-reports the channels a run had open is worse than no record, since
    // it reads as authoritative. The list must be derived from the same state the channels are, which
    // is why every entry below reads its own uc flag rather than re-deriving from the config.
    // Now a MAP, and EVERY channel is written whether on or off. The list form could only record what
    // was open, so a reader could not tell "fsm was off" from "this file predates the fsm channel".
    f << "  trace:\n";
    f << "    dt: "         << (uc.dt_trace       ? "true" : "false") << "\n";
    f << "    water_step: " << (uc.vol_step_trace ? "true" : "false") << "\n";
    f << "    budget: "     << (uc.budget_trace   ? "true" : "false") << "\n";
    f << "    fsm: "        << (uc.fsm_trace      ? "true" : "false") << "\n";
    f << "    timing: "     << (params.trace_timing ? "true" : "false") << "\n";
  }
  if (own("output.extra_rasters")) {
  f << "  extra_rasters:\n";
  f << "    post_groundwater: " << (params.write_post_groundwater ? "true" : "false") << "\n";
  }

  f << "\nboundaries:\n";
  f << "  land: " << Parameters::land_edge_name(params.land_edge) << "\n";

  f << "\ntransmissivity:\n";
  f << "  fdepth:\n";
  f << "    a: " << params.fdepth_a << "\n";
  f << "    b: " << params.fdepth_b << "\n";
  f << "    fmin: " << params.fdepth_fmin << "\n";
  f << "  additive_background_transmissivity: " << params.t_bedrock << "\n";

  f << "\nevaporation:\n";
  f << "  extinction_depth: " << params.extinction_depth << "\n";
  // THE SEQUENTIALLY COUPLED MODEL'S EVAPORATION (2026-12-27), READ BACK from Parameters through the two functions that invert
  // its parse (parameters.cpp), so the names live in one place. Written are the keys the run's method READS, and only
  // those, because the parse refuses the others under that method and this file must load as it is:
  //   method      every run of the sequentially coupled model: a reader must be able to see which ET mechanism ran
  //   extinction  under iterated and implicit_sink: its shape, and what it acts on, whose default depends on the method,
  //               so the value it resolved to is recorded rather than left to be worked out
  //   surface_transition  under implicit_sink only, the one method that blends at the surface
  // Under netted nothing tapers and nothing blends, and only the method is written.
  if (own("evaporation.method")) {
    const std::string method = params.evaporation_method();
    f << "  method: " << method << "\n";
    if (method != "netted") {
      f << "  extinction:\n";
      f << "    shape: " << (params.depth_ramp_line ? "line" : "curve") << "\n";
      f << "    acts_on: " << params.extinction_acts_on() << "\n";
    }
    if (method == "implicit_sink") {
      f << "  surface_transition:\n";
      f << "    wtd_center: " << params.evap_taper_wtdc << "\n";
      f << "    logistic_width: " << params.evap_taper_s << "\n";
    }
  }

  f << "\nsurface_water:\n";
  // routing: ONE key, and it reports what actually ran. This line is resolved rather than echoed because
  // the coupling was settled inside the SOLVE, so its flag still held its compile-time default
  // here -- the SAME trap the smoothing widths below document. MEASURED before the fix: a config asking
  // for `continuous`, which ran as continuous, emitted `impulse`.
  // Kept in step with transient_groundwater.cpp: if a gate is added there, add it here.
  //
  // WITH FSM OFF THE ANSWER IS `off`, NOT `impulse`. That is the whole reason the two keys merged: no
  // coupling runs, so naming one is a false specific. It also mattered for the declared-config rule --
  // 72 of the harvested test configs are FSM-off, and every one of them would have had to write down a
  // mechanism it never used.
  //
  // Under model: fully_coupled the line is written for a run without lakes and only for it: `off` is the one value that
  // model takes, and an absent key is a run with lakes.
  if (params.model == "sequentially_coupled" || !params.fsm_on)
    f << "  routing: " << resolved_config::resolved_or_die("surface_water.routing") << "\n";
  if (params.runoff_ratio_on && params.runoff_ratio_uniform < 0.0) f << "  runoff_ratio: raster\n";
  else if (params.runoff_ratio_uniform >= 0.0) f << "  runoff_ratio: " << params.runoff_ratio_uniform << "\n";
  else f << "  runoff_ratio: 0\n";
  if (params.runoff_ratio_on) f << "  runoff_ratio_of: " << wtm::runoff_of_name(params.runoff_of) << "\n";
  if (own("surface_water.infiltration_during_flow")) f << "  infiltration_during_flow: " << (params.infiltration_on != 0) << "\n";
  // remove_after_step: whether anything left above the surface is deleted at the END of the step.
  // Printed for EVERY run of the sequentially coupled model, like the iteration count below, because it is what separates the three
  // surface-water modes: routing off + this on is Fan-Reinfelder/Miguez-Macho, routing on + this off
  // is full FSM with lakes, and routing on + this on is iterate-then-remove. A reader cannot tell
  // which of the three a finished run was without this line. Echoed from the parsed value rather than
  // resolved_or_die(): the key's only policy is the plain default, false (parameters.cpp), so there is no second
  // implementation to drift from.
  if (own("surface_water.remove_after_step")) f << "  remove_after_step: " << (params.remove_after_step ? "true" : "false") << "\n";
  // THE RESOLVED COLLECTOR, not the requested one. Defaults are solver-dependent: with the key
  // absent, Picard's default is `explicit` (the active_set pin is absent from the Picard operator and
  // RHS), and the run announces it. This line used to print params.runoff_collector -- the REQUEST --
  // so a Picard run that actually enforced `explicit` recorded `active_set`, and full_config.yaml
  // described a run that did not happen. It also let a declared-config check (#83) pass on a false
  // statement. Same resolution as the solve applies; keep in step with transient_groundwater.cpp.
  // PRINT THE RECORD, never re-derive: resolved_or_die() throws if no code path recorded this, so the
  // writer cannot become a second implementation of the resolution policy -- which is how it came to
  // record `active_set` for Picard runs that enforced `explicit`.
  if (own("surface_water.collection.method"))
    f << "  collection:\n    method: " << resolved_config::resolved_or_die("surface_water.collection.method") << "\n";
  // The coupling iteration count, printed for EVERY run rather than only when > 1. A reader of
  // full_config.yaml has to be able to tell a lagged run from an iterated one, and an absent line
  // would mean "I do not know" as readily as "1". Recorded at the decision site, like the rest.
  if (!bvp) {
  f << "  coupling:\n";
  f << "    iterations: " << resolved_config::resolved_or_die("surface_water.coupling.iterations") << "\n";
  // Each model has one of the two (resolve_defaults.cpp, THE COUPLING TOLERANCE). The meters a share resolved to
  // are printed by the run.
  if (own("surface_water.coupling.tolerance_share"))
    f << "    tolerance_share: " << params.coupling_tolerance_share << "\n";
  else
    f << "    tolerance: " << params.coupling_tolerance << "\n";
  }   // !bvp

  f << "\nsolver:\n";
  if (!bvp) {
  if (own("solver.method")) f << "  method: " << (params.solver_method.empty() ? "anderson" : params.solver_method) << "\n";
  f << "  tolerance: " << stol << "\n";
  f << "  convergence:\n";
  f << "    metric: " << (uc.snes_volume_conv_govern ? "volume" : "head") << "\n";
  f << "    water_volume_tol: " << uc.snes_volume_conv_tol << "\n";
  f << "    residual_gate: " << uc.snes_residual_gate << "\n";
  f << "    residual_water_share: " << params.residual_water_share << "\n";
  f << "  max_iterations: " << maxit << "\n";
  if (own("solver.time_integration")) f << "  time_integration: " << (params.time_integration.empty() ? "backward-euler" : params.time_integration) << "\n";
  f << "  t_bar: " << params.t_bar << "\n";
  f << "  time_step:\n";
  // mode is the RESOLVED value -- fixed | adaptive | ramp -- never a sentinel and never absent, so this
  // file states who sized the step even when the input config left it to be resolved.
  f << "    mode: " << params.time_step_mode << "\n";
  f << "    dt: " << cfg_num(params.deltat) << "\n";
  f << "    error_tol: \"" << cfg_num(uc.dt_tol) << "\"\n";
  f << "    crossing_rule: " << (params.crossing_rule ? "true" : "false") << "\n";
  // EMITTED ONLY WHEN IN FORCE. There is no dt cap unless the adaptive controller or Newton's ramp
  // installs one, and "auto" is not a value: it records the QUESTION, cannot be re-run to the same
  // answer if the policy moves, and cannot be DECLARED by a test, which is what the declared==resolved
  // rule needs. Absence stays unambiguous because the mechanisms that own this key --
  // solver.time_step.mode -- is emitted above, explicitly and concretely.
  if (uc.dtc_dt_max > 0.0) f << "    dt_max: \"" << cfg_num(uc.dtc_dt_max) << "s\"\n";
  // ...and the FLOOR beside the ceiling. Omitted when this was added, which tests/config_schema
  // caught: it fails when a schema key is never written to full_config.yaml, because a provenance
  // record that silently drops a key a run resolved is worse than no record.
  // GUARDED ON "THE USER STATED IT", not on the value being positive. The old `> 0.0` test dropped
  // dt_min: "0s" -- documented as a first-class choice, meaning "no floor, abort rather than clamp" --
  // so a run that DELIBERATELY disabled the floor produced provenance indistinguishable from a run that
  // never resolved one. A provenance record that cannot tell a choice from an absence is the defect
  // this file exists to prevent.
  //
  // AND on a controller RUNNING, so a `fixed` run that happens to carry the key does not claim to have
  // resolved a floor of 0 -- under fixed, no controller reads it and there is no floor to report.
  //
  // KNOWN TENSION, recorded rather than resolved: this still emits on the Newton-RAMP path, where
  // CreateSNES.cpp:305 assigns the value but nothing reads it (every read is inside
  // `if (use_dt_adaptive && have_est)`, transient_groundwater.cpp:2173). By the rule stated a few lines
  // below -- each key emitted under the condition of the code that READS it -- ramp should not emit it.
  // It is not changed here because two suites (boundary_consistency, solver_consistency) share ONE
  // config across adaptive and ramp arms and rely on the key being recorded on both to satisfy
  // declared == resolved. Fixing it properly means per-arm deletion on the ramp side, which is a
  // separate change from closing the "0s" hole.
  if (params.dtc_dt_min_set && (uc.use_dt_adaptive || uc.use_newton_continuation))
    f << "    dt_min: \"" << cfg_num(uc.dtc_dt_min) << "s\"\n";
  // THE STEP-CONTROLLER DIALS, and like dt_max they are emitted ONLY WHEN A CONTROLLER IS RUNNING.
  //
  // This file promises, in its own header, to be "re-runnable as-is". It was not: on a FIXED-STEP run
  // it wrote all five of these, they bridge to -wtm_dtc_grow / -wtm_dtc_shrink / -wtm_dtc_easy_iters /
  // -wtm_dtc_max_retries / -wtm_dt_norm_rms, and nothing parses those unless the adaptive loop or
  // Newton's ramp is active -- so feeding the file back to the model aborted on its own output:
  //     what(): the run was given 5 -wtm_ flags that nothing read
  // The unconsumed-flag guard was right and this emitter was wrong. A dial on a controller that is not
  // running is not a setting of the run; recording it invents one.
  const bool step_controller = uc.use_dt_adaptive || uc.use_newton_continuation;
  if (step_controller) {
    f << "    grow: " << uc.dtc_grow << "\n";
    f << "    shrink: " << uc.dtc_shrink << "\n";
    if (own("solver.time_step.grow_if_niter_leq")) f << "    grow_if_niter_leq: " << uc.dtc_easy_iters << "\n";
    f << "    max_retries: " << uc.dtc_max_retries << "\n";
    // norm is narrower still: -wtm_dt_norm_rms/-wtm_dt_norm_max are parsed in the ADAPTIVE branch only
    // (CreateSNES.cpp), not in Newton's continuation ramp, so emitting it for a continuation run trips
    // the same unconsumed-flag guard. Each key is emitted under the condition of the code that READS it.
    if (uc.use_dt_adaptive) f << "    norm: " << (uc.dt_norm_rms ? "rms" : "max") << "\n";
  }
  }   // !bvp
  // The three smoothing widths are parsed inside the SOLVE (transient_groundwater.cpp), not in
  // initialise(), so at this point the globals still hold their compile-time defaults. Read the options
  // database instead -- the bridge has already put the config's values there -- seeding each fallback
  // from the accessor so the COMPILED default is what an unset option falls back to.
  // Found by round-tripping this file: a run with storativity_surface 0.37 emitted 0.01, and re-running
  // the emitted config gave a different trajectory (8 3 2 2 3 vs 7 5 5 3 3).
  f << "  smoothing:\n";
  f << "    ksat_surface: " << cfg_num(params.ksat_surface_smoothing) << "\n";
  f << "    ksat_soilbottom: " << cfg_num(params.ksat_soilbottom_smoothing) << "\n";
  f << "    storativity_surface: " << cfg_num(params.storativity_surface_smoothing) << "\n";
  // solver.newton carries only dt0 now: whether the ramp RUNS is solver.time_step.mode: ramp, one key
  // for the one question of who sizes the step.
  if (!bvp && uc.dtc_dt0 > 0.0) f << "  newton:\n";
  // Same rule as dt_max: the ramp's starting step exists only while the ramp does, and
  // solver.time_step.mode: ramp says whether it does. Its default when in force is deltat/200.
  // WITH AN EXPLICIT `s`. dt0 is parsed by parse_time_seconds, which reads a BARE number as YEARS,
  // while this value is in SECONDS -- so emitting it bare made full_config.yaml unre-runnable: feeding
  // it back multiplied dt0 by 31536000 and the continuation then failed to converge. Measured: unset
  // recorded 12096, and re-declaring that same 12096 recorded 381459456000 = 12096 * 31536000.
  // (solver.time_step.dt is a raw-seconds key and needs no suffix; dt_max already carries one.)
  if (!bvp && uc.dtc_dt0 > 0.0) f << "    dt0: \"" << cfg_num(uc.dtc_dt0) << "s\"\n";

  if (!bvp) {
  f << "\ndev:\n";
  f << "  loose_passes: " << (params.coupling_loose_passes ? "true" : "false") << "\n";
  if (own("dev.storage_form")) f << "  storage_form: " << (params.volume_storage ? "volume" : "secant") << "\n";
  if (own("dev.lake_owners")) f << "  lake_owners: " << (params.lake_owners_by_catchment ? "catchment" : "cells") << "\n";   // a trial
  if (own("dev.lake_clocks_from")) f << "  lake_clocks_from: " << params.lake_clocks_from << "\n";
  if (own("dev.scaled_residual")) f << "  scaled_residual: " << (params.scaled_residual ? "true" : "false") << "\n";
  // params, not g_relax: that global is assigned inside update(), which has not run when this is
  // written, so it would report the compile-time default whatever the user asked for. Reading the
  // options database was the old workaround; parsing straight into Parameters removes the trap
  // instead of dodging it, and the same now holds for the smoothing widths above.
  f << "  under_relaxation: " << params.under_relaxation << "\n";
  }   // !bvp

  f << "\nparallel:\n";
  f << "  threads_per_rank: " << params.threads_per_rank << "\n";
  f << "  rank_cut: " << params.rank_cut << "\n";
  f << "  " << Parameters::kLayoutKey << ": " << params.layout_kind << "\n";
  // Stated where there is one: a run on rectangles refuses it, and a run on one rank needs none.
  if (!params.owner_map.empty()) f << "  " << Parameters::kOwnerMapKey << ": '" << params.owner_map << "'\n";
}

// The BODY of main. Wrapped by main() below in the one try/catch that turns a deliberate refusal into
// a message and an exit status, instead of an uncaught exception, an MPI backtrace and a core dump.
static int wtm_main(int argc, char** argv) {
  // -wtm_version: print WHICH BUILD this is and exit, before touching MPI, PETSc or a config file.
  //
  // The test suite's binary-identity guards (tests/lib.sh) need to know a binary's commit and
  // clean/dirty state WITHOUT doing a run, so they can refuse an A/B comparison whose two binaries
  // turn out to be the same one, or one built from a dirty tree. That refusal is not hypothetical:
  // a 1.43 m golden discrepancy was once attributed to a convergence change when the comparison had
  // actually run against a binary carrying an unrelated controller defect (see the CORRECTION in
  // bce7cc8). Machine-readable `key value` lines, one per line, for the shell to parse.
  //
  // This is a DIAGNOSTIC, not a model setting, which is why it does not cut against the
  // flags-into-config arc (#30/#32): that arc is about knobs which change answers, and this changes
  // none. It also stops `wtm.x` with no arguments dereferencing argv[1] below.
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "-wtm_version") {
      std::cout << "wtm_git_commit " << wtm_git_commit() << "\n"
                << "wtm_git_state " << wtm_git_state() << std::endl;
      return 0;
    }
  }
  // REFUSE AN ARGUMENT NOTHING READ. The symmetric twin of check_unconsumed_wtm_options(): the model
  // already aborts on a -wtm_ FLAG nothing consumed, and had no equivalent for a positional ARGUMENT.
  // It accepted any number of them silently -- `wtm.x a.yaml b.yaml` ran a.yaml and ignored b.yaml,
  // exit 0.
  //
  // The old `argc != 2` check (commented out here for years) could not be restored as written, because
  // PETSc options legitimately push argc past 2. So count only what is neither an option nor an
  // option's VALUE: a token not starting with '-' whose predecessor also does not start with '-'.
  // That admits `-snes_stol 1e-8` and rejects a stray.
  //
  // WHY IT EARNS ITS PLACE. A scripted edit of mine left `... -wtm_dtc_shrink 1.0 \ > "$log"` in a
  // test -- an escaped space, handed to this binary as an argument. bash parsed it, the model took it,
  // the suite passed, and it was found only by chance. With this guard it would have aborted on the
  // first run, naming the argument. The same applies to a user's typo'd second config file.
  if (argc > 1) {
    std::vector<std::string> stray;
    for (int i = 2; i < argc; ++i) {
      const std::string a(argv[i]);
      if (!a.empty() && a[0] == '-') continue;                       // an option
      const std::string prev(argv[i - 1]);
      if (!prev.empty() && prev[0] == '-') continue;                 // that option's value
      stray.push_back(a);
    }
    if (!stray.empty()) {
      std::cerr << "ERROR: " << stray.size()
                << (stray.size() == 1 ? " argument was" : " arguments were")
                << " given that nothing reads:\n";
      for (const auto& a : stray) std::cerr << "  '" << a << "'\n";
      std::cerr << "\nSyntax: " << argv[0] << " <configuration file> [-petsc/-wtm options]\n"
                << "Exactly ONE configuration file is read (the first argument). An extra positional\n"
                << "argument had no effect on this run, so it is refused rather than ignored -- it is\n"
                << "usually a second config that is silently not being used, or a quoting mistake in a\n"
                << "script (an escaped space reaches this binary as an argument)." << std::endl;
      return -1;
    }
  } else {
    std::cerr << "Syntax: " << argv[0] << " <configuration file> [-petsc/-wtm options]" << std::endl;
    return -1;
  }

  // argv[1], not argv: the latter printed the char** POINTER, so every run logged an address in place
  // of the file it was about to read.
  std::cerr << "Reading configuration file '" << argv[1] << "'..." << std::endl;
  Parameters params(argv[1]);

  ArrayPack arp;

  AppCtx user_context;

  PetscCall(PetscInitialize(&argc, &argv, (char*)0, help));

  // Phase 2b: fold the CLI-flag-backed config sections (solver / dev / boundaries / equilibrium_stop /
  // transmissivity background / parallel.threads_per_rank) into the PETSc options DB, so the existing
  // -wtm_*/-snes_* parsing reads them. Must run after PetscInitialize; explicit CLI flags still override.
  apply_config_petsc_options(argv[1]);

  // output.directory: resolve the per-run output subdirectory (rank 0 only; rewrites params.outfile_prefix /
  // textfilename to live inside it). Must precede any output writing.
  std::string run_dir;  // kept: full_config.yaml is written into it AFTER initialise() resolves the solver
  {
    PetscMPIInt out_rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &out_rank);
    if (out_rank == 0) {
      run_dir = resolve_output_directory(params);
      if (!run_dir.empty()) write_provenance(run_dir, argc, argv);
    }
  }

  initialise(params, arp, user_context);

  // Echo the RESOLVED configuration (rank 0 only) so the run log records what the run actually used --
  // defaults applied, geometry derived from the geotransform, output paths rewritten by output.directory.
  // Placed after initialise() because report_steps / total_reports / the grid geometry are set there.
  {
    PetscMPIInt cfg_rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &cfg_rank);
    if (cfg_rank == 0 && params.verbosity != "quiet") params.print();
    // ...and write it as YAML beside the outputs. Written HERE, not with provenance.yaml, because the
    // solver's own resolution (time_step, newton.dt0) happens inside initialise().
    if (cfg_rank == 0 && !run_dir.empty()) write_full_config(run_dir, params, user_context);
  }

  // Structural acceptance check (2f-C, the memory win): the full-grid ArrayPack
  // is allocated only on rank 0; non-root ranks hold it empty. Assert it so a
  // regression that reintroduces full-grid allocation on non-root is caught.
  {
    PetscMPIInt r;
    MPI_Comm_rank(PETSC_COMM_WORLD, &r);
    const size_t cells    = arp.cells ? static_cast<size_t>(arp.cells->cells()) : static_cast<size_t>(params.ncells_x) * params.ncells_y;
    const size_t expected = (r == 0) ? cells : 0;
    if (arp.topo.size() != expected) {
      throw std::runtime_error(
          "2f-C acceptance check failed: ArrayPack is not rank-0-only (topo size " + std::to_string(arp.topo.size()) +
          " on rank " + std::to_string(r) + ", expected " + std::to_string(expected) + ")");
    }
  }

  // Populate the static global vecs (mask/porosity from rank-0, cellsize from the 1-D array)
  // first, then scatter topo/fdepth/ksat to their local ghost vectors and make the face table.
  fill_vectors_at_start(params, user_context, arp);
  scatter_static_fields(user_context, arp);

  run(params, arp, user_context);

  finalise(params, arp, user_context);

  PetscCall(PetscFinalize());

  return 0;
}

// EVERY CONFIG REFUSAL IS A DIAGNOSIS, AND MUST READ AS ONE.
//
// The model refuses illegal combinations deliberately and says exactly why -- but the throw was
// uncaught, so a user who mis-configured a run saw `terminate called after throwing an instance of
// std::runtime_error`, fifteen frames of MPI backtrace, and "Aborted (core dumped)" AFTER the
// explanation. That reads as a MODEL BUG rather than as "you asked for a combination we refuse", and in
// a batch log it is indistinguishable from a real crash -- the thing most likely to send someone
// hunting a defect that does not exist.
//
// Reproduce the case that prompted this: surface_water.routing: continuous with
// surface_water.collection.method: explicit.
//
// The message is printed ONCE (rank 0) because every rank reaches the same deterministic config check
// and would otherwise print N copies of it. Exit status is 1: nonzero, so scripts and the test harness
// still see a failure, but not a signal.
int main(int argc, char** argv) {
  try {
    return wtm_main(argc, argv);
  } catch (const std::exception& e) {
    int mpi_up = 0, rank = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) std::cerr << "\nERROR: " << e.what() << std::endl;
    return 1;
  }
}

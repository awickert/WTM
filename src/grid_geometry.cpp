// Grid geometry shared by wtm.x and dephier.x -- see grid_geometry.hpp for why this is its own
// translation unit. Moved verbatim from irf.cpp; no logic changed.

#include "grid_geometry.hpp"

#include <richdem/common/array2d.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace rd = richdem;

/// Here, we use the number of cells per degree (a user-defined value),
/// the southern-most latitude of the domain (also user-defined),
/// and the radius of the Earth to calculate the latitude of each row of cells,
/// the size of a cell in the N-S and E-W directions, and the area of each cell.
// Set the grid geometry (ns_deg_per_cell, ew_deg_per_cell, southern_edge) from the input topography's GDAL
// geotransform (#124) -- the authoritative source. The DEPRECATED grid: config block is used only as a
// fallback for inputs that carry no geotransform. Runs on rank 0, where arp.frame carries the geotransform;
// the three scalars are then broadcast (see WTM.cpp). The GDAL geotransform is [x0, dx, 0, y0, 0, dy] with
// (x0, y0) the top-left (north-west) corner and dy < 0 for a north-up raster. Pixels need not be square
// (dx != |dy|, e.g. a clipped tile).
void derive_grid_geometry(Parameters& params, const ArrayPack& arp) {
  // A FILE WITH NO GEOREFERENCE has no geotransform in its frame (RichDEM 3, read_frame). RichDEM 2 gave such a file
  // the stand-in {1000, 1, 0, 1000, 0, -1}, and WROTE that stand-in into any raster it saved from one, so files
  // exist that carry it as if it were theirs. Both are refused as they were before: the stand-in would otherwise be
  // read as a grid of 1-degree cells with its northern edge at latitude 1000.
  const bool no_georef = !arp.frame.geotransform ||
                         (*arp.frame.geotransform == std::array<double, 6>{1000., 1., 0., 1000., 0., -1.});

  if (no_georef) {
    // HARD ERROR. There used to be a fallback here: an ungeoreferenced raster could supply its geometry
    // through the deprecated `grid:` config block (cells_per_degree + southern_edge). That block is gone
    // (#124) -- geometry has ONE source, the geotransform. Measured before removing it: of 685 test runs,
    // 0 used this fallback and 629 were warned their grid: block was being ignored, so it was carrying
    // no load while giving every one of those runs a warning nobody read.
    throw std::runtime_error(
        "Input topography has no GDAL geotransform, so its grid geometry cannot be determined. "
        "WTM reads cell size and origin from the raster itself; provide a georeferenced input "
        "(e.g. gdal_translate -a_ullr / -a_srs, or write the transform from your fixture generator). "
        "The `grid:` config block that used to supply this is removed -- geometry has one source.");
  }

  // Phase 1 supports geographic (lat-lon) grids only: a projected CRS puts dx/dy in metres and makes the
  // cos(lat) treatment wrong -> Phase 2 (#124, projected + ellipsoidal area).
  if (arp.frame.projection.find("PROJCRS") != std::string::npos ||
      arp.frame.projection.find("PROJCS") != std::string::npos) {
    throw std::runtime_error(
        "Projected CRS detected in the input topography; only geographic (lat-lon) grids are supported "
        "for now (#124 Phase 2).");
  }
  const std::array<double, 6>& gt = *arp.frame.geotransform;  // [x0, dx, 0, y0, 0, dy]
  if (gt[5] >= 0.) {
    throw std::runtime_error("Expected a north-up input raster (geotransform dy < 0), but got dy >= 0.");
  }

  params.ew_deg_per_cell  = gt[1];                              // E-W degrees per cell (dx, longitude)
  params.ns_deg_per_cell  = -gt[5];                             // N-S degrees per cell (|dy|, latitude)
  params.southern_edge    = gt[3] + params.ncells_y * gt[5];    // north edge + H*dy(<0) = southern edge
  params.cells_per_degree = 1.0 / params.ns_deg_per_cell;       // nominal, for the run log/printout
}

void cell_size_area(Parameters& params, ArrayPack& arp) {
  // compute changing cell size and distances between
  // cells as these change with latitude:

  constexpr double earth_radius = 6371000.;    // metres
  constexpr double deg_to_rad   = M_PI / 180;  // convert degrees to radians

  // Radius * Pi = Distance from N to S pole
  // Distance / 180 = Meters / degree latitude
  const auto meters_per_degree = earth_radius * deg_to_rad;

  // N-S Meters per cell; distance between lines of latitude is a constant (ns_deg_per_cell from the
  // geotransform, #124). For a square override this equals meters_per_degree / cells_per_degree.
  params.cellsize_n_s_metres = meters_per_degree * params.ns_deg_per_cell;

  // initialise some arrays

  // size of a cell in the east-west direction at the centre of the cell (metres)
  arp.cellsize_e_w_metres.resize(params.ncells_y);
  // cell area (metres squared)
  arp.cell_area.resize(params.ncells_y);
  // Conservative finite-volume flux conductance geometry (see benchmark/GRID_CONVENTION.md).
  // For a face flux G = T * L_wall / d_centre, the per-row geometric factor L_wall/d_centre is:
  //   geom_ew = cellsize_n_s / cellsize_e_w[j]        (E-W face: N-S wall, E-W centre distance)
  //   geom_jp1 = cellsize_e_w[face toward j+1] / cellsize_n_s   (E-W wall shared with row j+1)
  //   geom_jm1 = cellsize_e_w[face toward j-1] / cellsize_n_s   (E-W wall shared with row j-1)
  // The N/S factors use the FACE (cell-edge) E-W length so a shared face gives equal-and-opposite
  // volume fluxes -> exact conservation. The cell's area is cell_area, below, for the solve as for the books.
  arp.geom_ew.resize(params.ncells_y);
  arp.geom_jp1.resize(params.ncells_y);
  arp.geom_jm1.resize(params.ncells_y);

  // LATITUDE OF ROW j. GDAL reads a north-up raster top down (derive_grid_geometry refuses dy >= 0), so
  // array row 0 is the raster's NORTH row and row j+1 is row j's SOUTH neighbor. Line k is the line of
  // latitude k cells DOWN from the north edge (k = 0 the north edge, k = ncells_y the south edge), and
  // row j is the band between lines j and j+1. Written as southern_edge + (ncells_y - k) cells so it
  // reads the one scalar derive_grid_geometry sets.
  //   Until 2026-12-10 this was southern_edge + k cells, i.e. counted UP from the south: every row got the
  //   geometry of its mirror row, the model was the exact discretization of the domain reflected about
  //   its middle latitude (benchmark/GRID_ROW_ORIENTATION.md). That held from 2af9ecc (2021-02-19, GeoTIFF
  //   input through GDAL) on.
  const auto line_latitude_radians = [&](const int k) {
    return (params.southern_edge + (params.ncells_y - k) * params.ns_deg_per_cell) * deg_to_rad;
  };

  for (int j = 0; j < params.ncells_y; j++) {
    // latitude, in radians, of the face row j shares with row j-1 (its northern edge):
    const double latitude_radians_jm1 = line_latitude_radians(j);
    // latitude, in radians, of the face row j shares with row j+1 (its southern edge). The same line,
    // computed by the same expression, is row j+1's face toward j: the two are bit-identical.
    const double latitude_radians_jp1 = line_latitude_radians(j + 1);

    // distance between lines of longitude varies with latitude. The E-W base is the true longitude cell
    // width ew_deg_per_cell (from the geotransform, #124), which need not equal the N-S spacing; cos(lat)
    // does the metric conversion. For a square override this reduces to cellsize_n_s * cos(lat).

    // E-W length of the face toward j-1 (the cell's northern edge):
    const double cellsize_e_w_metres_jm1 = meters_per_degree * params.ew_deg_per_cell * std::cos(latitude_radians_jm1);
    // E-W length of the face toward j+1 (the cell's southern edge):
    const double cellsize_e_w_metres_jp1 = meters_per_degree * params.ew_deg_per_cell * std::cos(latitude_radians_jp1);

    arp.cellsize_e_w_metres[j] = (cellsize_e_w_metres_jm1 + cellsize_e_w_metres_jp1) / 2.;

    // cell area computed as a trapezoid, using unchanging north-south distance,
    // and east-west average distance.
    arp.cell_area[j] = params.cellsize_n_s_metres * arp.cellsize_e_w_metres[j];

    if (arp.cell_area[j] < 0) {
      throw std::runtime_error("Cell with a negative area was found!");
    }

    // Conservative FV flux geometry (L_wall / d_centre per face; see GRID_CONVENTION.md). The N/S
    // factors use the cell-EDGE (face) E-W lengths so adjacent cells share the face value exactly.
    // They are defined, and named, by INDEX direction, because that is how every stencil pairs them:
    // geom_jp1[j] with neighbor j+1 and geom_jm1[j] with neighbor j-1 (src/transient_groundwater.cpp).
    // On a north-up raster j+1 is the SOUTH neighbor, so geom_jp1 holds the southern face. (They were
    // geom_n / geom_s until 2026-12-10, names that were true only of the mirrored geometry.)
    arp.geom_ew[j] = params.cellsize_n_s_metres / arp.cellsize_e_w_metres[j];
    arp.geom_jp1[j] = cellsize_e_w_metres_jp1 / params.cellsize_n_s_metres;
    arp.geom_jm1[j] = cellsize_e_w_metres_jm1 / params.cellsize_n_s_metres;
  }
}

#pragma once
// THE SNAPSHOT CARRIES THE STATE: beside the water table, every saved file holds everything a run
// carries from one step to the next, so that a run started from it CONTINUES, in its water and in its
// books (2026-12-19; the books since 2026-12-25, snapshot version 2).
//
// WHAT IT CARRIES. The water table of record (band 1), and with it what a step hands to the next:
//   the solve's own table, the water owed to the next step (FillSpillMerge's placement change and the
//   skim given back, which no solve has delivered yet), the water in transit (the part of the owed water
//   that the leveling of the table of record sent over a sill: the run log counts it as stored, and the
//   continued run's budget starts with it), the placement and its rate for the next step, the lake
//   ceilings, each lake cell's evaporation fraction, the table one step back, and the step controller's
//   memory. The catalog, item by item, is the carried-state table (carried_table, src/WTM.cpp; the form in
//   src/carried_state.hpp), which write_snapshot and continue_from_restart iterate.
// The saved water table alone is not the model's state. A run started from the table alone has none of
// the rest. Its first steps fall back to filling every lake in one instant, which at a long step drains
// the leaky ones: on Corsica, a run at 5-yr steps started from its own saved table jumped by up to 9 m in
// its first ten years and took about 80 years to come back (benchmark/corsica_transient). A transient run
// through a series of time slices is a chain of such starts.
//
// ONE FILE, the ordinary snapshot <prefix><n>_<T>yr.tif (Andy, 2026-12-19: one file, at every
// saved report). A GeoTIFF, Float64, one band per field, the scalars as metadata in the domain
// WTM_RESTART. BAND 1 IS THE WATER TABLE, as it always was, so anything that reads a water table
// from a snapshot is unaffected. The other bands are named by their band description. A field
// that the run did not have is simply absent, and the snapshot written before the first step
// holds the table alone (no WTM_RESTART metadata: it is read as a plain table).
//
// THE VERSION, `version` in WTM_RESTART. A snapshot of another version than kVersion is REFUSED when the
// starting table is loaded (irf.cpp), naming what it lacks; there is no path that reads an older one.
//   1  2026-12-19  the state, without the water in transit
//   2  2026-12-25  + water_in_transit; + stored_volume_of_that_run (for the reader: tests/*restart*)
//   3  2026-12-25  + first_pass_change (model: fully_coupled measures a step's first coupling pass; the last one
//                  forecasts whether the next step's first pass is solved in full)
//                  + not_held: the items of the carried-state table (src/carried_state.hpp) the writing run did not
//                  hold, "none" when it held all. A snapshot of the current version that lacks an item of that table,
//                  or holds one it has no row for, is refused by the item's name: there is no default for a carried
//                  value.
//
// WHAT IS NOT IN IT: the clock, the report count and the budget totals. A run started from such a file
// is a new run with its own forcing, its own clock and its own budget totals; it continues the STATE,
// and its budget's starting stored volume is the stored volume the writing run ended with
// (ModelStoredVolume, src/irf.cpp: the table's water and the water in transit).
//
// THE CATALOG IS CHECKED BY tests/restart_continues and tests/lake_in_solve_restart: a run split in two
// at a report must end where the unbroken run ends (CONTINUES), and its books must continue the
// unbroken run's (BASELINE, BOOKS). Anything a step reads from the step before that is missing here
// shows there.
#include "raster_frame.hpp"

#include <gdal_priv.h>

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wtm {

struct RestartFile {
  static constexpr const char* kDomain  = "WTM_RESTART";
  static constexpr const char* kVersion = "3";   // see THE VERSION above
  static constexpr const char* kTable   = "water_table";   // band 1, always

  int nx = 0, ny = 0;
  std::vector<std::pair<std::string, std::vector<double>>> fields;   // in band order; row-major
  std::map<std::string, std::string>                       scalars;

  void add(const std::string& name, std::vector<double> v) {
    if (v.size() != static_cast<size_t>(nx) * ny)
      throw std::runtime_error("restart: field '" + name + "' does not have the grid's size");
    fields.emplace_back(name, std::move(v));
  }
  const std::vector<double>* field(const std::string& name) const {
    for (const auto& f : fields)
      if (f.first == name) return &f.second;
    return nullptr;
  }

  // Doubles are written with 17 significant digits, which reads back to the same double.
  void set(const std::string& name, const double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    scalars[name] = buf;
  }
  void set(const std::string& name, const long v) { scalars[name] = std::to_string(v); }
  void set(const std::string& name, const std::string& v) { scalars[name] = v; }
  bool has(const std::string& name) const { return scalars.count(name) != 0; }
  double num(const std::string& name) const { return std::stod(scalars.at(name)); }
  long   integer(const std::string& name) const { return std::stol(scalars.at(name)); }
  std::string text(const std::string& name) const {
    const auto it = scalars.find(name);
    return it == scalars.end() ? std::string() : it->second;
  }

  // with_state = false writes the table alone, with no WTM_RESTART metadata: not a file to continue from.
  // `frame`: the georeference the file gets, the topography's (raster_frame.hpp).
  void write(const std::string& path, const RasterFrame& frame, const bool with_state) const {
    if (fields.empty() || fields.front().first != kTable)
      throw std::runtime_error("restart: band 1 must be the water table");
    GDALAllRegister();
    GDALDriver* drv = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!drv) throw std::runtime_error("restart: GDAL has no GTiff driver");
    const char* opts[] = {"COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER", "TILED=YES", nullptr};
    GDALDataset* ds = drv->Create(path.c_str(), nx, ny, static_cast<int>(fields.size()), GDT_Float64,
                                  const_cast<char**>(opts));
    if (!ds) throw std::runtime_error("restart: could not create " + path);
    if (frame.geotransform) {
      auto six = *frame.geotransform;   // GDAL takes a pointer to numbers it may write
      ds->SetGeoTransform(six.data());
    }
    if (!frame.projection.empty()) ds->SetProjection(frame.projection.c_str());
    if (with_state) {
      ds->SetMetadataItem("version", kVersion, kDomain);
      for (const auto& s : scalars) ds->SetMetadataItem(s.first.c_str(), s.second.c_str(), kDomain);
    }
    for (size_t b = 0; b < fields.size(); b++) {
      GDALRasterBand* band = ds->GetRasterBand(static_cast<int>(b) + 1);
      band->SetDescription(fields[b].first.c_str());
      if (b == 0) band->SetNoDataValue(-9999);   // as the snapshot has always declared
      if (band->RasterIO(GF_Write, 0, 0, nx, ny, const_cast<double*>(fields[b].second.data()), nx, ny,
                         GDT_Float64, 0, 0) != CE_None) {
        GDALClose(ds);
        throw std::runtime_error("restart: could not write band '" + fields[b].first + "' of " + path);
      }
    }
    GDALClose(ds);
  }

  // The snapshot version this file says it is, or "" when it is not one of ours: any other raster, a table
  // written with no state, or a path GDAL cannot open (the ordinary loader then reports that in its own words).
  static std::string version_of(const std::string& path) {
    GDALAllRegister();
    CPLPushErrorHandler(CPLQuietErrorHandler);
    GDALDataset* ds = static_cast<GDALDataset*>(GDALOpen(path.c_str(), GA_ReadOnly));
    CPLPopErrorHandler();
    if (!ds) return "";
    const char* v = ds->GetMetadataItem("version", kDomain);
    const std::string out = v ? v : "";
    GDALClose(ds);
    return out;
  }

  // Is this file one of ours?
  static bool is_restart(const std::string& path) { return !version_of(path).empty(); }

  // The whole file, or (bands = false) its scalars alone.
  static RestartFile read(const std::string& path, const bool bands = true) {
    GDALAllRegister();
    GDALDataset* ds = static_cast<GDALDataset*>(GDALOpen(path.c_str(), GA_ReadOnly));
    if (!ds) throw std::runtime_error("restart: could not open " + path);
    RestartFile r;
    r.nx = ds->GetRasterXSize();
    r.ny = ds->GetRasterYSize();
    const char* version = ds->GetMetadataItem("version", kDomain);
    if (!version || std::string(version) != kVersion) {
      GDALClose(ds);
      throw std::runtime_error("restart: " + path + " does not carry WTM state of version " + kVersion);
    }
    if (char** md = ds->GetMetadata(kDomain))
      for (int i = 0; md[i]; i++) {
        const std::string kv(md[i]);
        const auto eq = kv.find('=');
        if (eq != std::string::npos) r.scalars[kv.substr(0, eq)] = kv.substr(eq + 1);
      }
    for (int b = 1; bands && b <= ds->GetRasterCount(); b++) {
      GDALRasterBand* band = ds->GetRasterBand(b);
      std::vector<double> v(static_cast<size_t>(r.nx) * r.ny);
      if (band->RasterIO(GF_Read, 0, 0, r.nx, r.ny, v.data(), r.nx, r.ny, GDT_Float64, 0, 0) != CE_None) {
        GDALClose(ds);
        throw std::runtime_error("restart: could not read band " + std::to_string(b) + " of " + path);
      }
      r.fields.emplace_back(band->GetDescription(), std::move(v));
    }
    GDALClose(ds);
    return r;
  }
};

}   // namespace wtm

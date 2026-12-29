#include "parameters.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

// Parse a simulated-time value with an explicit unit ("500yr" / "1000s"); a bare number defaults to YEARS
// with a loud warning so the assumption is never silent. Returns seconds. (Exposed for the Phase-2b config
// bridge in WTM.cpp.)
double parse_time_seconds(const std::string& v, const char* key) {
  if (v.size() > 2 && v.substr(v.size() - 2) == "yr")
    return std::stod(v.substr(0, v.size() - 2)) * 31536000.0;
  if (v.size() > 1 && v.back() == 's' && std::isdigit(static_cast<unsigned char>(v[v.size() - 2])))
    return std::stod(v.substr(0, v.size() - 1));
  std::cerr << "WARNING [" << key << "]: no unit for '" << v << "' -- ASSUMING YEARS (" << v
            << "yr). Set '" << v << "yr' or '<seconds>s' to silence.\n";
  return std::stod(v) * 31536000.0;
}

namespace {

// THE CONFIG DICTIONARY: every key the model understands, indexed by its parent path ("" = top level).
// A key absent from here is REJECTED -- see validate_config_keys below for why that is worth an abort.
//
// Keeping this in step with the readers is the maintenance cost, and it is deliberately paid in ONE
// place. Two readers consume this file: Parameters (member-backed keys, this file) and
// apply_config_config_petsc_options (the YAML->PetscOptions bridge in WTM.cpp, which owns solver / dev /
// parallel / boundaries / evaporation / run.equilibrium_stop / surface_water.collection.sink /
// output.verbosity). Both are covered here, so a key that only the bridge reads still validates.
// tests/config_schema asserts that this table and the reference files (config_fully_coupled.yaml,
// config_sequentially_coupled.yaml, config_bvp.yaml) agree in both directions, which is what catches a key added to one
// and not the other.
// THREE MODELS READ IT (2026-12-29). Which keys belong to ONE of the two time-stepping models is model_keys(), below
// it. The BVP's keys are stated on their own, in bvp_schema(), and what it refuses by name in bvp_refusals().
const std::map<std::string, std::set<std::string>>& config_schema() {
  static const std::map<std::string, std::set<std::string>> schema = {
      {"", {"model", "run", "time", "transmissivity", "surface_water", "evaporation", "boundaries", "solver",
            "dev", "parallel", "io", "output", "derived", "bvp"}},
      {"run", {"type", "initial_water_table", "equilibrium_stop"}},
      // model: bvp only (benchmark/BVP_DESIGN.md); refused under the two time-stepping models (model_keys).
      {"bvp", {"lakes", "solver", "tolerance_share", "max_iterations"}},
      {"run.equilibrium_stop", {"tol", "metric", "frac"}},
      {"time", {"total", "report_interval", "save_every_n_reports"}},
      // OUTPUT-ONLY. `derived` records what the run READ FROM THE DATA rather than what anyone chose:
      // grid geometry comes from the input raster's GDAL geotransform, not from the config. It is
      // written into full_config.yaml so a run's provenance is complete, and ACCEPTED-AND-IGNORED here
      // so that file stays loadable -- full_config.yaml promises to be re-runnable as-is, and a config
      // the model refuses to read would break that promise on its own output.
      //
      // The distinction is load-bearing for the explicit-config rule (tests/config_identity.py): a test
      // config must state every SETTING the run resolved to, but it cannot state a DERIVED fact, since
      // that comes from the raster. Without somewhere to put them, derived values would make the rule
      // unsatisfiable; with this section, the comparator simply excludes it.
      {"derived", {"ns_deg_per_cell", "ew_deg_per_cell", "southern_edge", "cells_per_degree",
                   "ncells_x", "ncells_y"}},
      {"transmissivity", {"fdepth", "additive_background_transmissivity"}},
      {"transmissivity.fdepth", {"a", "b", "fmin"}},
      // surface_water.routing REPLACED surface_water.mode + surface_water.fsm_coupling (2026-09-10).
      // They were two keys answering ONE question -- what happens to above-ground water -- and the split
      // made a contradiction representable: `mode: ponded` with `fsm_coupling: continuous` asked for a
      // coupling that cannot happen, and the model resolved it silently. Worse, full_config.yaml then
      // RECORDED `impulse` for a run in which no coupling ran at all, so an FSM-off config had to declare
      // a mechanism it never used. One key, three values, and the contradiction is unrepresentable rather
      // than merely refused -- the same move as extended_soil joining collection.method (#26).
      {"surface_water",
       {"routing", "runoff_ratio", "runoff_ratio_of", "infiltration_during_flow", "collection", "coupling", "remove_after_step"}},
      {"surface_water.collection", {"method"}},
      {"surface_water.coupling", {"iterations", "tolerance", "tolerance_share"}},
      // evaporation: extinction_depth is both models'; the other three are the sequentially coupled model's (model_keys).
      // REPLACED 2026-12-27: et_iterated, depth_ramp, taper, tapers.*, et_sigmoid.* (refused by name below).
      {"evaporation", {"extinction_depth", "method", "extinction", "surface_transition"}},
      {"evaporation.extinction", {"shape", "acts_on"}},
      {"evaporation.surface_transition", {"wtd_center", "logistic_width"}},
      {"boundaries", {"land"}},
      {"solver", {"method", "tolerance", "max_iterations", "time_integration",
                  "t_bar",
                  "time_step", "smoothing", "newton", "convergence"}},
      // solver.convergence: what the PER-SOLVE step test judges. `metric: volume` swaps the head
      // relative-step test for |S*Δwtd|, so all three "close enough" gates (this, run.equilibrium_stop
      // and solver.time_step.error_tol) finally speak the same units. water_volume_tol is read ONLY when
      // metric: volume, and sits beside it for that reason.
      {"solver.convergence", {"metric", "water_volume_tol", "residual_gate", "residual_water_share"}},
      // solver.time_step: ONE step-size controller, deliberately not nested under adaptive_dt --
      // Newton's dt_continuation ramp reads the same dials, so an `adaptive_`-prefixed home would
      // misdescribe them.
      {"solver.time_step", {"dt", "mode", "grow", "shrink", "grow_if_niter_leq", "max_retries", "norm",
                               "dt_max", "dt_min", "error_tol", "crossing_rule"}},
      // solver.smoothing: widths that ROUND a kink in the coefficients. The two ksat_* default to 0
      // (sharp) and exist so a Jacobian finite-difference check has a smooth tangent; they are off in a
      // normal run. storativity_surface is different in kind -- 0.01 m, always on, sub-grid roughness --
      // and sits here only because the three share a mechanism.
      {"solver.smoothing", {"ksat_surface", "ksat_soilbottom", "storativity_surface"}},
      // solver.newton: read only on the Newton path.
      {"solver.newton", {"dt0"}},
      // dev.active_set was REMOVED 2026-09-01: it was a SECOND YAML route to the same enforcement as
      // surface_water.collection.method: active_set, and it silently OVERRODE an explicit method (measured:
      // 54/256 cells, max 0.127 m, with no log line). One setting, one key. Removing it from this schema is
      // what makes an old config say so instead of drifting.
      {"dev", {"storage_form", "under_relaxation", "scaled_residual", "lake_owners", "lake_clocks_from", "loose_passes"}},
      {"parallel", {"threads_per_rank", "rank_cut", Parameters::kLayoutKey, Parameters::kOwnerMapKey}},
      {"io", {"source", "region", "time_start", "time_end"}},
      {"output", {"outfile_prefix", "run_log", "directory", "if_exists", "verbosity", "trace",
                  "extra_rasters"}},
      // Both are MAPS of name -> bool rather than lists of names, so the vocabulary ships in the
      // config file instead of having to be known. Every channel/raster is listed here, which is
      // what makes a typo an abort rather than a silently-ignored line.
      {"output.trace", {"dt", "water_step", "budget", "fsm", "timing"}},
      {"output.extra_rasters", {"post_groundwater"}},
  };
  return schema;
}

// THE BVP'S KEYS (model: bvp; Andy, 2026-12-29: the BVP is its own model in the configuration). Every key the BVP
// reads, by its parent path, in the form of config_schema() above, and stated ON ITS OWN: it is not the fully coupled
// model's table with keys taken out, because the BVP is not a time run with parts switched off. It has no step, no
// clock, no coupling passes and no transient solver, so it reads none of their keys; what it shares with the fully
// coupled model is the cell equation, and with it the inputs, the transmissivity, the evaporation's one depth, the
// smoothing widths and the layout. config_bvp.yaml shows exactly these keys, and tests/config_schema holds the two to
// each other and holds every key here to the dictionary above.
//   run       initial_water_table only: where the solve starts (the same key, read by the same lines, as in a time
//             run). There is NO run.type: the model line says what the run is.
//   output    no trace and no extra_rasters: both are written per step, and the BVP takes none.
const std::map<std::string, std::set<std::string>>& bvp_schema() {
  static const std::map<std::string, std::set<std::string>> bvp_keys = {
      {"", {"model", "run", "bvp", "io", "output", "derived", "boundaries", "transmissivity", "evaporation",
            "surface_water", "solver", "parallel"}},
      {"run", {"initial_water_table"}},
      {"bvp", {"lakes", "solver", "tolerance_share", "max_iterations"}},
      {"io", {"source", "region", "time_start", "time_end"}},
      {"output", {"outfile_prefix", "run_log", "directory", "if_exists", "verbosity"}},
      {"derived", {"ns_deg_per_cell", "ew_deg_per_cell", "southern_edge", "cells_per_degree",
                   "ncells_x", "ncells_y"}},
      {"boundaries", {"land"}},
      {"transmissivity", {"fdepth", "additive_background_transmissivity"}},
      {"transmissivity.fdepth", {"a", "b", "fmin"}},
      {"evaporation", {"extinction_depth"}},
      // routing: only `off` (no lakes in the model), and then only bvp.lakes: ground (read_bvp_section).
      {"surface_water", {"routing", "runoff_ratio", "runoff_ratio_of"}},
      {"solver", {"smoothing"}},
      {"solver.smoothing", {"ksat_surface", "ksat_soilbottom", "storativity_surface"}},
      {"parallel", {"threads_per_rank", "rank_cut", Parameters::kLayoutKey, Parameters::kOwnerMapKey}},
  };
  return bvp_keys;
}

// WHAT THE BVP REFUSES BY NAME, with the reason: keys of the time-stepping models that a person writing a BVP file
// is likely to carry over, each of which would read as a setting and be none. `section.*` is every key of the section
// that bvp_schema() does not hold. A key of the dictionary that is in neither table is refused too, with the plain
// reason (why_not_in_model).
const std::map<std::string, std::string>& bvp_refusals() {
  static const std::map<std::string, std::string> refusals = {
      {"run.type", "the BVP is a model of its own and has no run type: `model: bvp` says what the run is, and it reads "
                   "the inputs of an equilibrium run. Remove the key."},
      {"run.equilibrium_stop", "bvp.tolerance_share ends the solve. Remove the section."},
      {"time", "the BVP has no clock: it solves once. Remove the section."},
      {"surface_water.coupling", "the lakes are held, and nothing is passed between solves. Remove the section."},
      {"dev", "every key of it is about the time-stepping solve. Remove the section."},
      {"solver.*", "bvp.solver, bvp.tolerance_share and bvp.max_iterations are the BVP solve's; of solver only smoothing "
                   "applies. Remove the key."},
      {"output.trace", "its channels are written per step, and the BVP takes none; it prints BVPITER every iteration "
                       "instead. Remove the section."},
      {"output.extra_rasters", "post_groundwater is written after the routing that follows a step's solve, and the BVP has "
                               "neither. Remove the section."},
  };
  return refusals;
}

// Why `model` does not take the key `full` (key_in_model said no), for the abort's message.
std::string why_not_in_model(const std::string& full, const std::string& model) {
  if (model != "bvp") {
    // Under a time-stepping model, a key it does not take is a key of one other model: its own entry in
    // model_keys(), or the entry of the section it lies in (key_in_model).
    std::string k = full;
    while (!model_keys().count(k)) k = k.substr(0, k.rfind('.'));
    const ModelKey& owner = model_keys().at(k);
    return "  '" + k + "' belongs to model: " + owner.model + ", and this file says model: " + model + ".\n      " + owner.instead;
  }
  const auto& refusals = bvp_refusals();
  auto r = refusals.find(full);
  if (r == refusals.end() && full.find('.') != std::string::npos) r = refusals.find(full.substr(0, full.rfind('.')) + ".*");
  if (r != refusals.end()) return "  '" + full + "' is not read by model: bvp: " + r->second;
  if (const auto mk = model_keys().find(full); mk != model_keys().end())
    return "  '" + full + "' belongs to model: " + mk->second.model + ", and this file says model: bvp.\n      Remove it: the BVP does not read it.";
  return "  '" + full + "' is a key of the two time-stepping models, and this file says model: bvp.\n      Remove it: the BVP does not read it.";
}

// Levenshtein, for "did you mean". Small strings; the naive two-row version is plenty.
int edit_distance(const std::string& a, const std::string& b) {
  std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
  for (size_t j = 0; j <= b.size(); j++) prev[j] = static_cast<int>(j);
  for (size_t i = 1; i <= a.size(); i++) {
    cur[0] = static_cast<int>(i);
    for (size_t j = 1; j <= b.size(); j++)
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
    prev = cur;
  }
  return prev[b.size()];
}

// Walk the tree and collect EVERY key this model does not take, with its full dotted path: a key no model
// knows, and a key that another model takes and this one does not (key_in_model).
void collect_unknown_keys(const YAML::Node& node, const std::string& path, const std::string& model,
                          std::vector<std::string>& errs) {
  const auto& schema = config_schema();
  const auto it = schema.find(path);
  if (it == schema.end()) {
    // A mapping we have no dictionary for. This is a bug in the table above, not in the user's file, and
    // saying so is better than silently accepting anything nested under it.
    errs.push_back("  " + path + ": (internal) no schema entry for this section; the dictionary in "
                                 "src/parameters.cpp is incomplete");
    return;
  }
  for (const auto& kv : node) {
    const std::string key  = kv.first.as<std::string>();
    const std::string full = path.empty() ? key : path + "." + key;
    if (!it->second.count(key)) {
      // Suggest the nearest sibling if it is close enough to be a plausible typo.
      std::string best;
      int best_d = 1000;
      for (const auto& cand : it->second) {
        if (!key_in_model(path.empty() ? cand : path + "." + cand, model)) continue;
        const int d = edit_distance(key, cand);
        if (d < best_d) { best_d = d; best = cand; }
      }
      std::string msg = "  unknown key '" + full + "'";
      if (best_d <= 3 && best_d < static_cast<int>(key.size()))
        msg += "  -- did you mean '" + (path.empty() ? best : path + "." + best) + "'?";
      msg += "\n      known keys in " + (path.empty() ? std::string("<top level>") : "'" + path + "'") + ": ";
      bool first = true;
      for (const auto& cand : it->second) {
        if (!key_in_model(path.empty() ? cand : path + "." + cand, model)) continue;
        msg += (first ? "" : ", ") + cand;
        first = false;
      }
      errs.push_back(msg);
      continue;  // do not descend into an unknown section; its children would all be noise
    }
    if (!key_in_model(full, model)) {
      errs.push_back(why_not_in_model(full, model));
      continue;
    }
    if (kv.second.IsMap()) collect_unknown_keys(kv.second, full, model, errs);
  }
}

// REJECT unrecognised keys instead of ignoring them. yaml-cpp reads by lookup, so anything not looked up
// is simply never seen: a typo, a key retired by a schema migration, or a setting a user believes is in
// force all behave identically to not writing them at all, and the run proceeds and reports success.
//
// That is worse than a lost setting, because it makes NEGATIVE results untrustworthy. A parameter sweep
// over a key nothing reads returns "no effect" for a reason that has nothing to do with the model, and it
// is indistinguishable from a real finding. Two of those happened here: `total_cycles` (retired when the
// schema went nested) sat in ten benchmark scripts doing nothing, and a controller sweep reported
// byte-identical results because the flag it varied was parsed on a different code path.
//
// Failing loudly costs a user one clear error message; accepting silently costs whoever has to work out
// later why a documented experiment cannot be reproduced.
void validate_config_keys(const YAML::Node& root, const std::string& model, const std::string& config_file) {
  std::vector<std::string> errs;
  collect_unknown_keys(root, "", model, errs);
  if (errs.empty()) return;
  std::string msg = "config file '" + config_file + "' has " + std::to_string(errs.size())
                    + (errs.size() == 1 ? " key" : " keys") + " that model: " + model + " does not take:\n";
  for (const auto& e : errs) msg += e + "\n";
  msg += "\nEvery key is checked against the schema in src/parameters.cpp; config_" + model + ".yaml\n"
         "is the full documented set for this model. If a key was recently renamed, the old spelling is gone rather than ignored --\n"
         "this abort exists so that a setting you wrote can never be silently doing nothing.";
  throw std::runtime_error(msg);
}

}  // namespace

// WHICH KEYS BELONG TO ONE MODEL, of the two that step in time and of the BVP's own section. A key that is not here
// is taken by both time-stepping models; what the BVP takes is bvp_schema(), stated on its own. key_in_model() is
// the one place that answers for all three: the validator above refuses by it, and the writer of full_config.yaml
// (WTM.cpp) leaves out by it, so what a run records is always a file the same model accepts. `instead` is what a
// person who wrote the key under another model needs to know. A section named here is owned whole: its keys need no
// entries of their own.
const std::map<std::string, ModelKey>& model_keys() {
  static const std::map<std::string, ModelKey> keys = {
      {"surface_water.coupling.tolerance_share",
       {"fully_coupled", "Under model: sequentially_coupled state surface_water.coupling.tolerance, in meters of water."}},
      {"dev.scaled_residual",
       {"fully_coupled", "Remove it: with the FillSpillMerge passes the scaled solve was measured to stall."}},
      {"dev.lake_owners", {"fully_coupled", "Remove it: the sequentially coupled model has no lakes inside the solve to share out."}},
      {"dev.lake_clocks_from", {"fully_coupled", "Remove it: the sequentially coupled model has no extended FSM inside the solve."}},
      {"surface_water.remove_after_step",
       {"sequentially_coupled", "Remove it: the fully coupled model follows standing water as lakes and never deletes it."}},
      {"surface_water.infiltration_during_flow", {"sequentially_coupled", "Remove it: it is not built for the fully coupled model."}},
      {"surface_water.collection.method", {"sequentially_coupled", "Remove it: the fully coupled model always uses active_set."}},
      {"surface_water.coupling.tolerance",
       {"sequentially_coupled", "Under model: fully_coupled state surface_water.coupling.tolerance_share, a share of the accuracy the "
                               "run asks for, or omit it for the default share."}},
      {"evaporation.method",
       {"sequentially_coupled", "Remove it: the fully coupled model takes evaporation inside the solve, along each cell's path."}},
      {"evaporation.extinction.shape", {"sequentially_coupled", "Remove it: the fully coupled model always uses the straight line."}},
      {"evaporation.extinction.acts_on",
       {"sequentially_coupled", "Remove it: in the fully coupled model the part of evaporation that precipitation does not meet always "
                               "falls to zero at evaporation.extinction_depth (the July rule)."}},
      {"evaporation.surface_transition.wtd_center",
       {"sequentially_coupled", "Remove it: the fully coupled model switches from land to open-water evaporation at the surface."}},
      {"evaporation.surface_transition.logistic_width",
       {"sequentially_coupled", "Remove it: the fully coupled model switches from land to open-water evaporation at the surface."}},
      {"solver.method", {"sequentially_coupled", "Remove it: the fully coupled model always uses anderson."}},
      {"solver.time_integration", {"sequentially_coupled", "Remove it: the fully coupled model always uses tr-bdf2."}},
      {"solver.time_step.grow_if_niter_leq",
       {"sequentially_coupled", "Remove it: only the Newton ramp reads it, and the fully coupled model decides growth by a trial of the longer step."}},
      {"solver.newton.dt0", {"sequentially_coupled", "Remove it: the fully coupled model does not use the Newton solver."}},
      {"dev.storage_form", {"sequentially_coupled", "Remove it: the fully coupled model always uses the volume form."}},
      {"bvp",
       {"bvp", "The bvp section holds the BVP's own settings, and a time-stepping run reads none of them. Remove the "
               "section, or state model: bvp (config_bvp.yaml)."}},
  };
  return keys;
}

bool key_in_model(const std::string& key, const std::string& model) {
  if (model == "bvp") {   // the BVP's keys are stated on their own
    const auto dot = key.rfind('.');
    const auto it  = bvp_schema().find(dot == std::string::npos ? std::string() : key.substr(0, dot));
    return it != bvp_schema().end() && it->second.count(dot == std::string::npos ? key : key.substr(dot + 1)) > 0;
  }
  // A time-stepping model takes a key unless the key, or a section it lies in, belongs to another model.
  for (std::string k = key;; k = k.substr(0, k.rfind('.'))) {
    const auto it = model_keys().find(k);
    if (it != model_keys().end() && model != it->second.model) return false;
    if (k.find('.') == std::string::npos) return true;
  }
}

const std::string& require_enum(const std::string& value, const char* key,
                                std::initializer_list<const char*> allowed) {
  for (const char* a : allowed)
    if (value == a) return value;
  std::string list;
  for (const char* a : allowed) { if (!list.empty()) list += " | "; list += a; }
  throw std::runtime_error("config: " + std::string(key) + " must be " + list + ", got '" + value + "'");
}

// REFUSE A DUPLICATE KEY. yaml-cpp keeps ONE of them and discards the other WITHOUT A WORD, so a
// setting can be written down and silently dropped -- the exact defect class the config work exists to
// remove, arriving through the parser instead of through a second route.
//
// It is not hypothetical. Twice on 2026-09-10: tests/route_equality emitted `time_step:` twice under
// `solver:` and its `mode: fixed` vanished (the run reported `absent -> ramp` while the file said
// otherwise), and tests/flicker_evap got a second `runoff_collector` line whose last-wins assignment
// overrode the first. Both were invisible until the resulting BEHAVIOUR looked wrong.
//
// SCOPE, stated because it is not total: this scans BLOCK style -- `  key:` at a fixed indent under a
// section -- which is what every generated and hand-written config here uses. A duplicate inside a
// one-line flow map (`{a: 1, a: 2}`) is not caught. Better to catch the realistic case loudly than to
// catch nothing while appearing thorough.
static void refuse_duplicate_keys(const std::string& config_file) {
  std::ifstream in(config_file);
  if (!in) return;  // the loader below reports an unreadable file with a better message
  std::string line, section;
  std::map<std::string, std::vector<int>> seen;   // "section.key" -> line numbers
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    const size_t indent = line.find_first_not_of(' ');
    if (indent == std::string::npos || indent > colon) continue;
    const std::string key = line.substr(indent, colon - indent);
    if (key.empty() || key.find_first_of(" \t{}[]\"'") != std::string::npos) continue;
    if (indent == 0) {   // a new top-level section, or `model`
      section = key;
      seen[key].push_back(lineno);
      continue;
    }
    if (indent != 2) continue;                        // only the section's own keys; nested maps are theirs
    seen[section + "." + key].push_back(lineno);
  }
  std::string msg;
  for (const auto& kv : seen)
    if (kv.second.size() > 1) {
      msg += "  " + kv.first + "  (lines";
      for (int l : kv.second) msg += " " + std::to_string(l);
      msg += ")\n";
    }
  if (!msg.empty())
    throw std::runtime_error("config file '" + config_file + "' sets the same key more than once:\n" + msg +
                             "\nYAML keeps only one of them, silently, so one of your settings would be "
                             "discarded without a word. Delete the duplicate and state the value once.");
}

// model: bvp (benchmark/BVP_DESIGN.md, sec. 7): the BVP's own section. Which keys the BVP takes, and which it refuses
// by name, were settled before this by validate_config_keys (bvp_schema, bvp_refusals), and its section in a file of
// a time-stepping model was refused there too. Called before anything else is read, so the time keys the BVP has
// no use for are given here the values that let the rest of the parse go through: one report of one nominal year,
// which nothing in the BVP reads.
static void read_bvp_section(Parameters& p, const YAML::Node& root) {
  if (p.model != "bvp") return;
  // A child of a node that may not be there: yaml-cpp throws ("invalid node") on a lookup in a node that is not.
  // Absent is an UNDEFINED node, which tests false; YAML::Node() is a null node, which tests true.
  const auto child = [](const YAML::Node& n, const char* k) {
    return (n && n.IsMap()) ? n[k] : YAML::Node(YAML::NodeType::Undefined);
  };
  p.bvp_run = true;
  if (const auto s = root["bvp"]) {
    if (auto n = s["lakes"]) {
      const std::string v = n.as<std::string>();
      if (v.rfind("raster:", 0) == 0) {
        p.bvp_lakes        = "raster";
        p.bvp_lakes_raster = v.substr(7);
        if (p.bvp_lakes_raster.empty())
          throw std::runtime_error("config: bvp.lakes: raster:<path> needs the path of a raster of lake levels after the colon.");
      } else {
        p.bvp_lakes = require_enum(v, "bvp.lakes", {"ground", "spill", "full", "raster:<path>"});
        if (p.bvp_lakes == "raster:<path>")
          throw std::runtime_error("config: bvp.lakes: raster:<path> takes the path itself after the colon.");
      }
    }
    if (auto n = s["solver"]) p.bvp_solver = require_enum(n.as<std::string>(), "bvp.solver", {"anderson", "picard", "newton"});
    if (auto n = s["tolerance_share"]) {
      p.bvp_tolerance_share = std::stod(n.as<std::string>());
      if (!(p.bvp_tolerance_share > 0.0))
        throw std::runtime_error("config: bvp.tolerance_share must be a positive share of the mean recharge.");
    }
    if (auto n = s["max_iterations"]) {
      p.bvp_max_iterations = n.as<int32_t>();
      if (p.bvp_max_iterations < 1) throw std::runtime_error("config: bvp.max_iterations must be at least 1.");
    }
  }
  if (child(root["surface_water"], "routing") && p.bvp_lakes != "ground")
    throw std::runtime_error("config: bvp.lakes: " + p.bvp_lakes + " holds lakes, and surface_water.routing: off runs the model "
                             "without lakes, so the BVP answer would start a run that has none. Use bvp.lakes: ground there.");
  // What the run is, inside the code (WTM.cpp reads the inputs of an equilibrium run for it). Not a key: under
  // model: bvp run.type is refused (bvp_refusals).
  p.run_type = "bvp";
  // The clock the rest of the parse expects, which nothing in the BVP reads (see above).
  p.deltat                = 31536000.0;
  p.total_time            = p.deltat;
  p.report_steps          = 1;
  p.save_nreport_interval = 1;
}

// THE SEQUENTIALLY COUPLED MODEL'S EVAPORATION (2026-12-27): three questions, three keys (parameters.hpp has what each does).
//   evaporation.method              where phreatic ET is taken      iterated (default) | implicit_sink | netted
//   evaporation.extinction.shape    the taper's shape with depth    line | curve; default per method
//   evaporation.extinction.acts_on  what the taper acts on          all | deficit | none; default per method
//   evaporation.surface_transition  the blend at the surface        wtd_center, logistic_width (implicit_sink only)
// Under model: fully_coupled and model: bvp none of them is in the file (key_in_model refuses them), so this sets the
// defaults, which resolve_defaults.cpp then replaces with the fully coupled model's own switches, as before.
//
// THE NAMES are written in this function and in the two that invert it below, and nowhere else in the code.
//
// WHAT EACH METHOD ACCEPTS, and why the rest is refused rather than ignored (a key that reads as a setting and is
// none is the #27/#35 defect class):
//   iterated  extinction.shape (line | curve); extinction.acts_on all (its default) | deficit (the July rule, on the
//             line only). acts_on: none is REFUSED: ET_eff always tapers to extinction_depth; no untapered ET_eff
//             was built (tapers.depth_extinction: false under et_iterated was accepted and did nothing).
//             surface_transition.* is REFUSED: the blend is implicit_sink's and nothing else reads it.
//   implicit_sink  extinction.shape: curve, its default; a STATED line is refused, because its implicit sink is
//             built on the curve's smooth slope. extinction.acts_on deficit (its default, as
//             depth_extinction's was) | none (no taper: in arid cells the table falls without bound, and a warning
//             says so). acts_on: all is REFUSED: implicit_sink never tapered all of ET. surface_transition.* as stated.
//   netted    nothing tapers and nothing blends: ET is netted out of precipitation where the recharge is built, so
//             any extinction or surface_transition key is REFUSED.
// The pairing that was refused before, et_iterated with surface_transition (the same water twice), cannot be written
// now: one key holds both.
static void read_separate_evaporation(Parameters& p, const YAML::Node& evaporation) {
  // A child of a node that may not be there: yaml-cpp throws ("invalid node") on a lookup in a node that is not
  // (the same guard as read_bvp_section's). Absent is an UNDEFINED node, which tests false.
  const auto child = [](const YAML::Node& n, const char* k) {
    return (n && n.IsMap()) ? n[k] : YAML::Node(YAML::NodeType::Undefined);
  };
  const YAML::Node m = child(evaporation, "method");
  const std::string method =
      m ? require_enum(m.as<std::string>(), "evaporation.method", {"iterated", "implicit_sink", "netted"}) : std::string("iterated");
  p.et_iterated              = (method == "iterated");
  p.taper_surface_transition = (method == "implicit_sink");

  const YAML::Node ext = child(evaporation, "extinction");
  const YAML::Node st  = child(evaporation, "surface_transition");
  if (method == "netted" && (ext || st))
    throw std::runtime_error(
        "config: evaporation.method: netted takes no evaporation.extinction or evaporation.surface_transition: ET is "
        "netted out of precipitation where the recharge is built, so nothing tapers with depth and nothing blends at "
        "the surface. Remove the section, or state method: iterated (or implicit_sink) for evaporation that tapers with depth.");
  if (method == "iterated" && st)
    throw std::runtime_error(
        "config: evaporation.surface_transition belongs to method: implicit_sink, whose implicit sink blends land to "
        "open-water evaporation across the surface. Under method: iterated nothing reads it (ET_eff switches to the "
        "open-water rate where water stands): remove the section.");

  // THE DEFAULTS OF extinction DEPEND ON THE METHOD, and they are one decision, written here together; full_config.yaml
  // records what each resolved to.
  //   shape    the shape the method requires (Andy, 2026-12-27: "have it default to the required shape"): `curve` under
  //            implicit_sink, whose implicit sink is built on the curve's smooth slope; `line` otherwise (the default
  //            since 2026-12-21). Until 2026-12-27 the default was `line` everywhere, so implicit_sink had to state
  //            the curve and a file that did not was refused.
  //   acts_on  the default the old key had: `all` under iterated (evaporation.taper: all), `deficit` under
  //            implicit_sink (tapers.depth_extinction: true).
  const bool sink = (method == "implicit_sink");
  std::string shape   = sink ? "curve" : "line";
  std::string acts_on = sink ? "deficit" : "all";
  if (auto n = child(ext, "shape"))
    shape = require_enum(n.as<std::string>(), "evaporation.extinction.shape", {"line", "curve"});
  if (auto n = child(ext, "acts_on"))
    acts_on = require_enum(n.as<std::string>(), "evaporation.extinction.acts_on", {"all", "deficit", "none"});
  p.depth_ramp_line = (shape == "line");

  if (method == "iterated") {
    if (acts_on == "none")
      throw std::runtime_error(
          "config: evaporation.extinction.acts_on: none is not built for method: iterated: ET_eff = ET * A(water table "
          "depth) always tapers to zero at evaporation.extinction_depth. State acts_on: all (the default) or deficit.");
    p.taper_deficit = (acts_on == "deficit");
    if (p.taper_deficit && !p.depth_ramp_line)
      throw std::runtime_error(
          "config: evaporation.extinction.acts_on: deficit under method: iterated is the fully coupled model's rule, on "
          "the straight line: state extinction.shape: line, or acts_on: all.");
  } else if (method == "implicit_sink") {
    if (acts_on == "all")
      throw std::runtime_error(
          "config: evaporation.extinction.acts_on: all is not built for method: implicit_sink, whose taper acts only on the "
          "part of evaporation that precipitation does not meet. State acts_on: deficit (the default) or none.");
    p.taper_depth_extinction = (acts_on == "deficit");
    if (p.depth_ramp_line)
      throw std::runtime_error(
          "config: evaporation.method: implicit_sink is not built for evaporation.extinction.shape: line: its implicit "
          "sink uses the curve's smooth slope. State extinction.shape: curve, or leave it out (the curve is "
          "implicit_sink's default), or use method: iterated with the line.");
    if (auto n = child(st, "wtd_center"))     p.evap_taper_wtdc = n.as<double>();
    if (auto n = child(st, "logistic_width")) p.evap_taper_s    = n.as<double>();
  }
}

std::string Parameters::evaporation_method() const {
  return et_iterated ? "iterated" : taper_surface_transition ? "implicit_sink" : "netted";
}

std::string Parameters::extinction_acts_on() const {
  if (et_iterated) return taper_deficit ? "deficit" : "all";
  if (taper_surface_transition) return taper_depth_extinction ? "deficit" : "none";
  return "none";   // netted: nothing tapers
}

// Real initializer
Parameters::Parameters(const std::string& config_file) {
  refuse_duplicate_keys(config_file);
  YAML::Node root;
  try {
    root = YAML::LoadFile(config_file);
  } catch (const std::exception& e) {
    throw std::runtime_error("Failed to read config file '" + config_file + "': " + e.what());
  }
  if (!root.IsMap()) {
    throw std::runtime_error("config file '" + config_file + "' is not a YAML mapping. The config format is "
                             "nested YAML: a `model:` line and sections (run / time / io / output / "
                             "transmissivity / surface_water / solver / ...) -- see config_fully_coupled.yaml, "
                             "config_sequentially_coupled.yaml and config_bvp.yaml. (A legacy 'key value' .cfg "
                             "will trip this.)");
  }
  // WHICH MODEL, required in every file (Andy, 2026-12-24: "to keep it specific"). It decides which keys the
  // rest of the file may hold, so it is read before any of them.
  if (!root["model"])
    throw std::runtime_error(
        "config file '" + config_file + "' does not say which model to run. Add ONE of these lines at the top:\n"
        "    model: fully_coupled           the lakes and the groundwater in one simultaneous solve\n"
        "    model: sequentially_coupled    groundwater, then surface water by FillSpillMerge, in turn (WTM v2.0.1 and its relatives)\n"
        "    model: bvp                     the resting water table between known lake levels, solved once (no time stepping)\n"
        "A file written before this line existed (2026-12-24) translates so:\n"
        "    surface_water.routing: in_solve, or no routing stated  ->  model: fully_coupled, and remove routing\n"
        "    surface_water.routing: continuous | impulse | off      ->  model: sequentially_coupled, and keep routing\n"
        "Each model takes its own settings: config_fully_coupled.yaml, config_sequentially_coupled.yaml and config_bvp.yaml "
        "list them.");
  // The two values were RENAMED by how each model solves (Andy, 2026-12-27). Refused by name: "unknown value"
  // would not say which new value is the same run.
  {
    const std::string m = root["model"].as<std::string>();
    if (m == "integrated" || m == "separate")
      throw std::runtime_error(
          "config: model: " + m + " was RENAMED (2026-12-27), by how each model solves. Translate:\n"
          "    model: integrated  ->  model: fully_coupled         (lakes and groundwater in one simultaneous solve)\n"
          "    model: separate    ->  model: sequentially_coupled  (groundwater, then surface water by FillSpillMerge, in turn)\n"
          "Nothing else in the file changes, and the run is the same.");
  }
  model = require_enum(root["model"].as<std::string>(), "model", {"fully_coupled", "sequentially_coupled", "bvp"});
  // run.type: bvp BECAME model: bvp (Andy, 2026-12-29: the BVP is its own model in the configuration). Refused by
  // name under every model: "unknown value" would not say where the BVP went, and under model: bvp itself the key
  // is not one (bvp_refusals).
  if (auto n = root["run"]["type"]; n && n.as<std::string>() == "bvp")
    throw std::runtime_error(
        "config: run.type: bvp became `model: bvp` (2026-12-29): the BVP is a model of its own, beside fully_coupled and "
        "sequentially_coupled, and is no longer a run type of the fully coupled model. Write `model: bvp` as the first "
        "line of the file and remove run.type. The bvp section and run.initial_water_table stay as they are, and the "
        "answer is the same. config_bvp.yaml lists the BVP's settings.");
  // dev.evaporation_path and dev.lake_path became the fully coupled model (2026-12-21, 2026-12-24). Refused
  // by name: "unknown key" would not say where the method went.
  if (root["dev"]["evaporation_path"] || root["dev"]["lake_path"])
    throw std::runtime_error(
        "config: dev.evaporation_path and dev.lake_path were replaced by the `model:` line. Remove both keys and "
        "state `model: fully_coupled` where they were true, or `model: sequentially_coupled` with surface_water.routing: "
        "continuous where they were false.");
  // solver.anderson.restart was REMOVED (Andy, 2026-12-26), and the solver.anderson section with it, since
  // the restart was all it held. Refused by name whatever its values: `enabled: false` is what an old
  // config states, and "unknown key" would not say that plain Anderson is the same run. The measurements are
  // in the CHANGELOG, and the repair that was tried is the branch anderson-restart-repair.
  if (root["solver"]["anderson"])
    throw std::runtime_error(
        "config: solver.anderson.restart was REMOVED (2026-12-26), and the solver.anderson section with it. "
        "The restart loop accepted steps whose solves had not converged, and could report an equilibrium the "
        "run had not reached; repaired so that it does not, it cost more residual evaluations than plain "
        "Anderson and failed solves that plain Anderson converges. Delete the whole solver.anderson block. "
        "Where it said enabled: false, the run is unchanged; where it said true, the run is now plain "
        "Anderson, which clears its history every 20 iterations.");
  // dev.fill_spill_merge was REMOVED (Andy, 2026-12-26: the halfway FillSpillMerge "has no place here"). Refused by
  // name whatever its value: `false` is what a config of the last two days states, and "unknown key" would not say
  // that the run is unchanged.
  if (root["dev"]["fill_spill_merge"])
    throw std::runtime_error(
        "config: dev.fill_spill_merge was REMOVED (2026-12-26). The fully coupled model no longer runs a serial "
        "FillSpillMerge between its solves: the extended FSM in the solve moves all of its surface water. Delete "
        "the key. Where it said false (the default), the run is unchanged; where it said true, the run is now the "
        "default one, which reached the same Minneopa equilibrium within 2.8e-04 m (CHANGELOG, Removed).");
  // The two keys surface_water.routing replaced are refused BY NAME, before the generic unknown-key
  // check below -- a merge that also remaps the VALUES is not something "did you mean routing?" can
  // explain. Without this an old config gets a suggestion that would produce a different run.
  if (root["surface_water"]["mode"] || root["surface_water"]["fsm_coupling"]) {
    throw std::runtime_error(
        "config: surface_water.mode and surface_water.fsm_coupling were REPLACED by the single key "
        "surface_water.routing (2026-09-10), because they answered one question between them: what "
        "happens to above-ground water. Translate:\n"
        "    mode: routed  + fsm_coupling: continuous  (or absent)  ->  routing: continuous\n"
        "    mode: routed  + fsm_coupling: impulse                  ->  routing: impulse\n"
        "    mode: ponded  (or removed)                             ->  routing: off\n"
        "routing belongs to `model: sequentially_coupled` and has no default there. "
        "`ponded` and `removed` both become `off`: they were already indistinguishable from any config, "
        "because whether surface water was ponded or removed was decided by the evaporation taper, not by "
        "this key.");
  }
  // loose_passes moved to dev (2026-12-24). By name, because "unknown key" would not say where it went.
  if (root["surface_water"]["coupling"]["loose_passes"])
    throw std::runtime_error(
        "config: surface_water.coupling.loose_passes moved to dev.loose_passes (2026-12-24). Same values, same "
        "meaning, in both models.");
  // THE SEQUENTIALLY COUPLED MODEL'S EVAPORATION WAS REGROUPED (2026-12-27): five keys that mixed the land-to-open-water blend
  // at the surface with the taper to extinction_depth became evaporation.method, .extinction and .surface_transition.
  // Refused BY NAME, whatever their values, because the translation remaps values across keys (two booleans become
  // one method, and depth_extinction's meaning depends on the method), which "did you mean" cannot explain.
  //
  // #130 LIVES HERE NOW. A file that states `tapers.surface_transition: false` had to state
  // surface_water.remove_after_step as well, because that taper-off once deleted all standing water as a side effect
  // and such a file may have been written to mean it (the #109 rule). `method` has never meant the deletion, so the
  // rule is not carried to it; what carries it is this message, which every such file now reaches.
  {
    const YAML::Node ev = root["evaporation"];
    if (ev["et_iterated"] || ev["depth_ramp"] || ev["taper"] || ev["tapers"] || ev["et_sigmoid"])
      throw std::runtime_error(
          "config: the sequentially coupled model's evaporation keys were REGROUPED (2026-12-27). Translate:\n"
          "    et_iterated: true  (or absent), tapers.surface_transition: false (or absent)  ->  method: iterated (the default)\n"
          "    et_iterated: false, tapers.surface_transition: true                         ->  method: implicit_sink\n"
          "    et_iterated: false, tapers.surface_transition: false (or absent)            ->  method: netted\n"
          "    depth_ramp: line | curve                                    ->  extinction.shape: line | curve\n"
          "    taper: all | deficit  (under et_iterated)                   ->  extinction.acts_on: all | deficit\n"
          "    tapers.depth_extinction: true | false  (under surface_transition)  ->  extinction.acts_on: deficit | none\n"
          "    et_sigmoid.wtd_center, et_sigmoid.logistic_width            ->  surface_transition.wtd_center, .logistic_width\n"
          "Under method: iterated, tapers.depth_extinction and et_sigmoid.* did nothing: remove them. Under method: netted,\n"
          "depth_ramp, tapers.depth_extinction and et_sigmoid.* did nothing: remove them; netted takes no extinction or\n"
          "surface_transition section. A file that stated tapers.surface_transition: false had to state\n"
          "surface_water.remove_after_step with it (#130), because that taper-off once deleted standing water: keep that\n"
          "line as it is. No method deletes standing water; only remove_after_step: true does.\n"
          "Under model: fully_coupled remove all of these keys: they are the sequentially coupled model's. config_sequentially_coupled.yaml shows\n"
          "the new keys.");
  }
  // Before reading anything else: reject keys this model does not take, so a typo, a retired key or a setting of
  // the other model can never sit in a config quietly doing nothing. See validate_config_keys.
  validate_config_keys(root, model, config_file);
  read_bvp_section(*this, root);   // model: bvp: its section

  // Each key is read only if present; an absent key keeps the member's default, and check() below enforces
  // the ones that must be set (matching the previous parser's behavior). Chained operator[] on an absent
  // parent yields an undefined node (no mutation), so root["a"]["b"] is safe even when "a" is missing.

  // NOTE (Phase 2 hard cutover to the docs/history/config_flags_prototype.yaml schema). This handles the MEMBER-backed
  // keys (parsed straight into Parameters). The CLI-flag-backed sections -- solver, parallel, dev, boundaries,
  // transmissivity.additive_background_transmissivity, evaporation (et_sigmoid/extinction_depth),
  // surface_water.collection.sink, run.equilibrium_stop, output.verbosity/if_exists/directory -- are not read
  // here yet; they remain -wtm_* / PETSc CLI flags until the YAML->PetscOptions bridge lands (Phase 2b).

  if (auto n = root["run"]["equilibrium_stop"]["tol"])    { eq_tol = n.as<double>(); eq_tol_set = true; }
  // max | rms | frac, plus three RETIRED spellings that the consumer maps with a NOTE (all metrics judge
  // water now). Without this, an unrecognised metric fell through to "frac" and the run reported success.
  if (auto n = root["run"]["equilibrium_stop"]["metric"])
    eq_metric = require_enum(n.as<std::string>(), "run.equilibrium_stop.metric",
                             {"max", "rms", "frac", "water", "water-max", "water-rms"});
  // dev.storage_form: DEFAULT volume. Because the default is volume, `volume_storage == false` can only
  // mean the user explicitly asked for secant -- which is what lets the active-set check below abort on an
  // EXPLICIT request without needing a companion _set boolean.
  // `auto` IS NOT A VALUE (2026-09-07). Omitting a key already means "take the default"; a WORD that
  // means the same thing is a second way to say one thing, and it is the one that leaked into the
  // resolved config -- where it recorded the QUESTION instead of the answer, so a run could not be
  // reproduced from its own record if the policy moved, and no test could DECLARE it to satisfy the
  // declared==resolved rule. Refused by name here, with the migration in the message, rather than
  // failing later as an unparseable number.
  const auto refuse_auto = [](const YAML::Node& n, const std::string& key) {
    if (n.as<std::string>() == "auto")
      throw std::runtime_error(
          "config: " + key + ": `auto` is not a value. OMIT the key to take the default -- that is what "
          "absence means -- and the CONCRETE value it resolved to is recorded in full_config.yaml. (A "
          "test config should instead state the value it wants; see tests/config_identity.py.)");
  };

  if (auto n = root["dev"]["storage_form"])
    volume_storage = (require_enum(n.as<std::string>(), "dev.storage_form", {"volume", "secant"}) == "volume");
  if (auto n = root["solver"]["method"])
    solver_method = require_enum(n.as<std::string>(), "solver.method", {"anderson", "picard", "newton"});
  if (auto n = root["solver"]["time_integration"]) {
    refuse_auto(n, "solver.time_integration");
    time_integration = require_enum(n.as<std::string>(), "solver.time_integration",
                                    {"backward-euler", "bdf2", "tr-bdf2"});
  }
  if (auto n = root["solver"]["time_step"]["mode"]) {
    refuse_auto(n, "solver.time_step.mode");
    if (model == "fully_coupled" && n.as<std::string>() == "ramp")
      throw std::runtime_error(
          "config: solver.time_step.mode: ramp belongs to model: sequentially_coupled, and this file says model: fully_coupled. It is the "
          "Newton solver's, which the fully coupled model does not use. State fixed or adaptive, or omit it (adaptive).");
    time_step_mode     = require_enum(n.as<std::string>(), "solver.time_step.mode", {"fixed", "adaptive", "ramp"});
    time_step_mode_set = true;
  }
  // solver.method: newton implies dt-continuation unless the user explicitly declined it. Read the method
  // here rather than depending on the flag bridge, so the implication holds however the method arrives.
  // solver.time_integration: auto -- RESOLVED here, like dt_continuation, because the answer depends on
  // another key. An unset key means `auto`. It resolves PER METHOD rather than to a constant, because
  // tr-bdf2 runs only on the matrix-free Anderson path: a constant tr-bdf2 default would make a config
  // that says only `solver.method: picard` abort on a key the user never wrote, and an abort must never
  // fire on a defaulted value.
  //
  // THE TABLE.
  //   anderson -> tr-bdf2         the production path. 2nd-order, L-stable with strong damping. At
  //                               EQUILIBRIUM it cannot change the answer at all (the transient term
  //                               vanishes: three integrators agree to 1.8e-15 m on flicker_evap), so
  //                               this is a cost/robustness choice there, and an ACCURACY choice for
  //                               transient runs, where it is the 2nd-order option.
  //   picard   -> backward-euler  today's behaviour. bdf2 (BDF2-on-V) is Picard's designed 2nd-order
  //                               mode and is the alternative, but Picard is a verification oracle, not
  //                               a production path, so minimum surprise wins.
  //   newton   -> backward-euler  today's behaviour; tr-bdf2 is unavailable off the Anderson path.
  if (time_integration.empty()) {   // ABSENT means auto-resolve; the word itself is refused above
    const std::string m   = solver_method.empty() ? "anderson" : solver_method;
    time_integration      = (m == "anderson") ? "tr-bdf2" : "backward-euler";
    time_integration_absent = true;
  }
  if (auto n = root["solver"]["t_bar"])       t_bar       = n.as<bool>();
  if (auto sm = root["solver"]["smoothing"]) {
    if (auto n = sm["ksat_surface"])        ksat_surface_smoothing        = n.as<double>();
    if (auto n = sm["ksat_soilbottom"])     ksat_soilbottom_smoothing     = n.as<double>();
    if (auto n = sm["storativity_surface"]) storativity_surface_smoothing = n.as<double>();
  }
  if (auto n = root["dev"]["under_relaxation"]) under_relaxation = n.as<double>();
  if (auto n = root["dev"]["scaled_residual"]) { scaled_residual = n.as<bool>(); }
  if (auto n = root["dev"]["lake_owners"])
    lake_owners_by_catchment = (require_enum(n.as<std::string>(), "dev.lake_owners", {"cells", "catchment"}) == "catchment");
  // dev.lake_clocks_from: see parameters.hpp. A whole number of nodes, at least 1.
  if (auto n = root["dev"]["lake_clocks_from"]) {
    lake_clocks_from = n.as<long>();
    if (lake_clocks_from < 1)
      throw std::runtime_error("config: dev.lake_clocks_from must be at least 1 (a number of nodes of the depression hierarchy; a number above every "
                               "unit's size runs every unit by turns)");
  }
  // output.trace is a MAP of channel -> bool, not a list of names (Andy, 2026-09-16: "I would rather
  // have this than have the user need to know what to type"). A list requires the reader to already know
  // the vocabulary; a map ships the vocabulary in the file, with every channel visible at its default.
  // Same reasoning as output.extra_rasters below, and the two are deliberately the same shape.
  if (auto tr = root["output"]["trace"]) {
    if (!tr.IsMap())
      throw std::runtime_error(
          "config: output.trace must be a map of channel -> true|false, e.g.\n"
          "  trace:\n    dt: true\n    fsm: false\n"
          "The list form ([dt]) was retired 2026-09-16: it required knowing the channel names to discover "
          "them. The channels are dt, water_step, budget, fsm, timing.");
    for (const auto& kv : tr) {
      const std::string k = require_enum(kv.first.as<std::string>(), "output.trace",
                                         {"dt", "water_step", "budget", "fsm", "timing"});
      const bool on = kv.second.as<bool>();
      if (k == "dt")         trace_dt         = on;
      if (k == "water_step") trace_water_step = on;
      if (k == "budget")     trace_budget     = on;
      if (k == "fsm")        trace_fsm        = on;
      if (k == "timing")     trace_timing     = on;
    }
  }
  // output.extra_rasters -- same MAP shape as output.trace, and for the same reason: the raster names
  // ship in the config rather than having to be known. Adding one here is a new entry in the map and a
  // new line in the schema dictionary, not a new key.
  if (auto er = root["output"]["extra_rasters"]) {
    if (!er.IsMap())
      throw std::runtime_error(
          "config: output.extra_rasters must be a map of raster -> true|false, e.g.\n"
          "  extra_rasters:\n    post_groundwater: true");
    for (const auto& kv : er) {
      const std::string k = require_enum(kv.first.as<std::string>(), "output.extra_rasters",
                                         {"post_groundwater"});
      if (k == "post_groundwater") write_post_groundwater = kv.second.as<bool>();
    }
  }

  // surface_water.routing: continuous | impulse | off under the sequentially coupled model -- ONE key for whether
  // FillSpillMerge routes above-ground water AND, when it does, how its result reaches the groundwater. `off`
  // is a real state (nothing is routed), not an absence, which is what lets an FSM-off run RECORD what it did
  // instead of naming a coupling that never happened. REQUIRED (Andy, 2026-12-24): the three are different
  // runs, so the file says which.
  //
  // The BVP's cell equation is the fully coupled model's (fully_coupled_equations), and so is its one value here.
  //
  // The fully coupled model has no way of routing to choose: the lakes are followed inside the groundwater solve and
  // FillSpillMerge moves no lake water between solves. The machinery around the solve (the depression
  // hierarchy, the coupling passes, the carried placement) is `continuous`'s, so the two flags are set as for
  // it; `model` is what makes the difference (resolve_defaults.cpp). The one value it takes is `off`: GROUNDWATER
  // ONLY (2026-12-25), no lakes and no FillSpillMerge, with the same solver and the same evaporation. What reaches
  // the surface then leaves the model, booked as run off to the ocean (shed_unrouted_surface_water, WTM.cpp).
  if (fully_coupled_equations()) {
    bool lakes = true;
    if (auto n = root["surface_water"]["routing"]) {
      const std::string r = n.as<std::string>();
      if (r != "off" && model == "bvp")
        throw std::runtime_error(
            "config: surface_water.routing under model: bvp may only be off (no lakes in the model, and then only "
            "bvp.lakes: ground), got '" + r + "'. Remove the key: bvp.lakes says which lakes are held.");
      if (r != "off")
        throw std::runtime_error(
            "config: surface_water.routing under model: fully_coupled may only be off (groundwater only: no lakes), got '" + r +
            "'. Remove the key to follow the lakes inside the groundwater solve. continuous and impulse belong to "
            "model: sequentially_coupled.");
      lakes = false;
    }
    fsm_on                  = lakes ? 1 : 0;
    fsm_coupling_continuous = lakes;
  } else {
    const auto n = root["surface_water"]["routing"];
    const char* const choices =
        "    continuous   FillSpillMerge between groundwater solves, its result fed back as a source, passes repeated\n"
        "    impulse      FillSpillMerge once a step, overwriting the water table (as in v2.0.1)\n"
        "    off          no FillSpillMerge: groundwater only";
    if (!n)
      throw std::runtime_error(
          std::string("config: model: sequentially_coupled needs surface_water.routing, which has no default. State one of:\n") + choices);
    const std::string r = n.as<std::string>();
    if (r == "in_solve")
      throw std::runtime_error(
          std::string("config: surface_water.routing: in_solve became `model: fully_coupled` (2026-12-24). State that at the top of "
          "the file and remove routing, or keep model: sequentially_coupled and state one of:\n") + choices);
    require_enum(r, "surface_water.routing", {"continuous", "impulse", "off"});
    fsm_on                  = (r == "off") ? 0 : 1;
    fsm_coupling_continuous = (r == "continuous");
  }
  if (auto n = root["solver"]["convergence"]["metric"])
    convergence_metric_head =
        (require_enum(n.as<std::string>(), "solver.convergence.metric", {"head", "volume"}) == "head");
  if (auto n = root["solver"]["convergence"]["water_volume_tol"]) water_volume_tol = std::stod(n.as<std::string>());
  if (auto n = root["solver"]["convergence"]["residual_water_share"]) {
    residual_water_share = std::stod(n.as<std::string>());
    if (!(residual_water_share >= 0.0))
      throw std::runtime_error("config: solver.convergence.residual_water_share must be 0 (off) or a positive share");
  }
  if (auto n = root["solver"]["convergence"]["residual_gate"]) residual_gate = std::stod(n.as<std::string>());
  if (auto sc = root["solver"]["time_step"]) {
    if (auto n = sc["norm"])              dt_norm_rms     =
        (require_enum(n.as<std::string>(), "solver.time_step.norm", {"rms", "max"}) == "rms");
    if (auto n = sc["grow"])              dtc_grow        = n.as<double>();
    if (auto n = sc["shrink"])            dtc_shrink      = n.as<double>();
    if (auto n = sc["grow_if_niter_leq"]) dtc_easy_iters  = n.as<int>();
    if (auto n = sc["max_retries"])       dtc_max_retries = n.as<int>();
  }
  if (auto n = root["solver"]["newton"]["dt0"]) {
    refuse_auto(n, "solver.newton.dt0");
    dtc_dt0     = parse_time_seconds(n.as<std::string>(), "solver.newton.dt0");
    dtc_dt0_set = true;
  }
  if (auto n = root["solver"]["time_step"]["crossing_rule"]) crossing_rule = n.as<bool>();   // see parameters.hpp
  if (auto n = root["solver"]["time_step"]["error_tol"]) {
    refuse_auto(n, "solver.time_step.error_tol");
    dt_tol = std::stod(n.as<std::string>());
    dt_tol_set = true;
  }
  if (auto n = root["solver"]["time_step"]["dt_max"]) {
    refuse_auto(n, "solver.time_step.dt_max");
    dtc_dt_max = parse_time_seconds(n.as<std::string>(), "solver.time_step.dt_max");
    dtc_dt_max_set = true;
  }
  if (auto n = root["solver"]["time_step"]["dt_min"]) {
    refuse_auto(n, "solver.time_step.dt_min");
    dtc_dt_min = parse_time_seconds(n.as<std::string>(), "solver.time_step.dt_min");
    dtc_dt_min_set = true;
    if (dtc_dt_min < 0.0)
      throw std::runtime_error("config: solver.time_step.dt_min must be >= 0 (0 disables the floor).");
  }
  if (auto n = root["surface_water"]["remove_after_step"]) remove_after_step = n.as<bool>();
  if (auto n = root["run"]["equilibrium_stop"]["frac"])  eq_frac          = n.as<double>();

  // -------- transmissivity (config-owned; formerly -wtm_ transport only) --------
  if (auto n = root["transmissivity"]["additive_background_transmissivity"]) t_bedrock = n.as<double>();

  // -------- evaporation --------
  if (auto n = root["evaporation"]["extinction_depth"]) extinction_depth = n.as<double>();
  read_separate_evaporation(*this, root["evaporation"]);

  // -------- run --------
  if (auto n = root["run"]["type"]) run_type = n.as<std::string>();
  // initial_water_table: "saturated" -> start at the surface (wtd = 0); any other value names a supplied
  // starting water table to load. TODO: a literal <path> should load that file, and omitting the key should
  // auto-detect a starting_wt layer in io.source; for now a non-"saturated" value selects the supplied-WT layer.
  if (auto n = root["run"]["initial_water_table"]) {
    const std::string v = n.as<std::string>();
    if (v == "saturated") {
      supplied_wt = 0;  // start at the surface (wtd = 0)
    } else if (v == "supplied") {
      supplied_wt = 1;  // the standard layer from io.source: starting_wt (equilibrium), <time_start>_wtd (transient)
    } else {
      supplied_wt     = 1;
      initial_wt_path = v;  // <path>: load the starting water table from this file directly
    }
  }

  // -------- time --------
  // solver.time_step.deltat -- the step itself, moved out of time: because it is a SOLVER property
  // (Andy, 2026-09-03) and belongs with the dials that adjust it. time: keeps the run's clock -- how long,
  // how often to report -- which is quantised BY the step but does not choose it.
  if (auto n = root["solver"]["time_step"]["dt"]) deltat = n.as<double>();
  if (auto n = root["time"]["total"])  total_time = parse_time_seconds(n.as<std::string>(), "time.total");
  if (auto n = root["time"]["report_interval"]) {
    // A bare integer = timesteps, or a simulated time ("50yr"/"1000s"). Resolved to report_steps /
    // report_seconds below, once deltat is known.
    const std::string v = n.as<std::string>();
    if (v.size() > 2 && v.substr(v.size() - 2) == "yr") {
      report_interval_is_time = true;
      report_interval_time    = std::stod(v.substr(0, v.size() - 2)) * 31536000.0;
    } else if (v.size() > 1 && v.back() == 's'
               && std::isdigit(static_cast<unsigned char>(v[v.size() - 2]))) {
      report_interval_is_time = true;
      report_interval_time    = std::stod(v.substr(0, v.size() - 1));
    } else {
      report_steps = std::stoi(v);
    }
  }
  if (auto n = root["time"]["save_every_n_reports"]) save_nreport_interval = n.as<int32_t>();

  // -------- grid: DEPRECATED (override only; geometry derives from the GDAL geotransform, #124) --------

  // -------- transmissivity (was physics.fdepth) --------
  if (auto n = root["transmissivity"]["fdepth"]["a"])    fdepth_a    = n.as<double>();
  if (auto n = root["transmissivity"]["fdepth"]["b"])    fdepth_b    = n.as<double>();
  if (auto n = root["transmissivity"]["fdepth"]["fmin"]) fdepth_fmin = n.as<double>();

  // -------- surface_water --------
  // mode was folded into surface_water.routing above; see the schema note and the migration refusal.
  // The ponded-vs-removed TODO that lived here is CLOSED rather than carried: the two were already
  // indistinguishable from any config, so `off` loses nothing.
  // runoff_ratio: a number in [0,1] = a uniform ratio everywhere; the string "raster" = require the
  // runoff_ratio raster from io.source; omitted = off. (TODO: omit -> auto-detect the raster if present.)
  if (auto n = root["surface_water"]["runoff_ratio"]) {
    const std::string v = n.as<std::string>();
    if (v == "raster") {
      runoff_ratio_on = 1;  // require the raster (runoff_ratio_uniform stays < 0)
    } else {
      double r;
      try {
        r = n.as<double>();
      } catch (...) {
        throw std::runtime_error(
            "config: surface_water.runoff_ratio must be a number in [0,1], 'raster', or omitted (got '" + v + "')");
      }
      if (r < 0.0 || r > 1.0)
        throw std::runtime_error("config: surface_water.runoff_ratio must be in [0,1], got " + v);
      runoff_ratio_on      = (r > 0.0) ? 1 : 0;
      runoff_ratio_uniform = r;
    }
  }
  // surface_water.runoff_ratio_of (src/runoff_split.hpp): REQUIRED whenever a runoff ratio acts (a number above 0 or
  // `raster`), and REFUSED where none does (omitted, or 0), as a key that would read as a setting and be none
  // (Andy, 2026-12-26: "Making it required is safer. Yes."). A ratio of 0 counts as none: it splits nothing
  // (confirmed by Andy, 2026-12-26).
  {
    const auto n = root["surface_water"]["runoff_ratio_of"];
    if (runoff_ratio_on && !n)
      throw std::runtime_error(
          "config: surface_water.runoff_ratio is set, so surface_water.runoff_ratio_of is required: `precipitation` "
          "(the ratio takes r P first, and evaporation is met from the (1 - r) P that reaches the ground) or `surplus` "
          "(v2.0.1's rule: the ratio takes r max(0, P - ET), and evaporation is met from all of P).");
    if (!runoff_ratio_on && n)
      throw std::runtime_error(
          "config: surface_water.runoff_ratio_of is set, but no runoff ratio acts (surface_water.runoff_ratio is omitted "
          "or 0), so there is nothing for it to split: remove runoff_ratio_of, or state a runoff_ratio above 0 or "
          "`raster`.");
    if (n) runoff_of = wtm::runoff_of_from_name(n.as<std::string>());
  }
  if (auto n = root["surface_water"]["infiltration_during_flow"]) infiltration_on = n.as<bool>() ? 1 : 0;
  if (auto n = root["surface_water"]["collection"]["method"]) {
    runoff_collector     = n.as<std::string>();
    runoff_collector_set = true;
  }
  // surface_water.coupling.iterations (#112): the number of solve+FillSpillMerge passes a step
  // takes. The lagged scheme feeds step n+1 with step n's FSM output; iterating re-solves the step
  // against its OWN output, so the step uses its own runoff. 1 is the lagged scheme.
  // 0 is REFUSED rather than read as "off": a step that never solves is not a mode, it is a typo,
  // and silently treating it as 1 is the class of defect #27/#35 -- a key that reads as honoured
  // and is not.
  // `unlimited` is the default written out: no cap, the passes end at the tolerance.
  if (auto n = root["surface_water"]["coupling"]["iterations"]) {
    const int v = (n.as<std::string>() == "unlimited") ? kNoPassCap : n.as<int>();
    if (v < 1)
      throw std::runtime_error(
          "config: surface_water.coupling.iterations must be >= 1, got " + std::to_string(v) +
          ". 1 is the lagged coupling (a step uses the PREVIOUS step's FillSpillMerge output); "
          "higher values re-solve the step against its own output, at most that many times; "
          "`unlimited`, the default, sets no cap. There is no 0: a step that never solves is not a mode.");
    coupling_iterations     = v;
    coupling_iterations_set = true;
  }
  // surface_water.coupling.tolerance: see parameters.hpp. In meters of water; must be positive.
  if (auto n = root["surface_water"]["coupling"]["tolerance"]) {
    const double v = std::stod(n.as<std::string>());
    if (!(v > 0.0))
      throw std::runtime_error(
          "config: surface_water.coupling.tolerance must be > 0, got " + n.as<std::string>() +
          ". It is the largest change, at any cell, in the water exchanged between the surface and the "
          "ground (routing, skim and evaporation) that the coupling passes of a step may still be making "
          "when they stop, in meters of water. To take a fixed number of passes, set it very small and "
          "use surface_water.coupling.iterations as the count.");
    coupling_tolerance     = v;
  }
  // surface_water.coupling.tolerance_share: see parameters.hpp. A share, > 0. The tolerance is then this share of
  // the accuracy the run asks for (requested_accuracy, CreateSNES.cpp), in m of water at one cell over a step.
  // The fully coupled model's; `tolerance`, in meters, is the sequentially coupled model's (model_keys).
  if (auto n = root["surface_water"]["coupling"]["tolerance_share"]) {
    const double v = std::stod(n.as<std::string>());
    if (!(v > 0.0))
      throw std::runtime_error("config: surface_water.coupling.tolerance_share must be > 0, got " + n.as<std::string>() +
                               ". Omit it for the default share.");
    coupling_tolerance_share = v;
  }
  // dev.loose_passes: see parameters.hpp.
  if (auto n = root["dev"]["loose_passes"]) coupling_loose_passes = n.as<bool>();

  // WHO SIZES THE STEP -- one question, one key (solver.time_step.mode).
  //
  // This used to be TWO booleans, solver.adaptive_dt and solver.newton.dt_continuation, and they could
  // both be true. They are two controllers for ONE question, and WTM.cpp resolved the clash as
  // `if (use_dt_adaptive) ... else if (use_newton_continuation)` -- so adaptive silently WON and the ramp
  // never ran, after InitialiseSNES had already printed its banner. Measured on tests/dt_sensitivity
  // inputs with solver.method: newton: "adaptive dt: 30 steps" instead of "dt-continuation: deltat now
  // 5.24e+08 s". That earned an abort, which an enum makes UNNECESSARY: the contradiction can no longer
  // be written down. The abort is gone with it.
  //
  // The two were also named on different principles -- one for what it RESPONDS to (error), one for its
  // METHOD (continuation) -- which is why neither name suggested they competed.
  //
  //   adaptive  error-controlled, clamped to the report span
  //   ramp      pseudo-transient continuation: solve-ease growth, unclamped
  //   fixed     dt exactly as given
  //   ABSENT    resolved below; full_config.yaml records the concrete mode, never a sentinel
  //
  // WHY NOT MAKE adaptive A SUPERSET OF ramp (asked 2026-09-03): an error-driven controller cannot ramp
  // to steady state. During a long drainage transient the error IS large, and error control reads that
  // as "shrink" -- WTM.cpp records the experiment: a residual/state-change SER controller "is WORSE
  // here ... growing on solve-EASE advances far better". The thing continuation must do is what error
  // control forbids. They stay distinct modes.
  // ...and against the COLLECTOR. `implicit` siphons above-surface water at rate max(0,wtd)/dt, so its
  // per-step error GROWS as the controller shrinks dt: the founding assumption of error-controlled
  // stepping -- refine dt, reduce error -- is false for it, and the reject/retry loop cannot converge.
  // It does not misbehave subtly, it DIES: "adaptive dt: step failed after max retries;
  // solver.time_step.error_tol too
  // tight or the local stability ceiling is below the smallest tried dt." (tests/active_set, imp_plain.)
  // Andy, 2026-09-03: implicit + adaptive_dt is not allowed; active_set + adaptive_dt is the pairing that
  // works and is the production default.
  // runoff_ratio_of: surplus WITH method: implicit_sink is refused: implicit_sink takes evaporation as a sink inside the solve,
  // so what precipitation leaves after it is not known where the recharge is split. Under implicit_sink the split is r P
  // (precipitation), as it always was, and its evapRemoval meets evaporation from all of P (its own July rule,
  // unchanged: the legacy method is not given the fully coupled model's met share).
  if (runoff_ratio_on && runoff_of == wtm::RunoffOf::surplus && taper_surface_transition)
    throw std::runtime_error(
        "config: surface_water.runoff_ratio_of: surplus is not built for evaporation.method: implicit_sink, which takes "
        "evaporation inside the solve, after the recharge is split. State runoff_ratio_of: precipitation (the split "
        "implicit_sink has always used), or use method: iterated.");
  // The method-by-method refusals of evaporation.extinction and .surface_transition are read_separate_evaporation's,
  // above. ET_eff and the in-solve sink at once (the same water evaporated twice, #137) was refused here while they
  // were two booleans; one key, evaporation.method, now holds both, so the pair cannot be written.

  // method: iterated ON THE SERIAL PATH: no longer refused (#137). It was, by name, while ET_eff existed only in
  // distributed_recharge -- a flag accepted and then ignored is the #35 defect class. Both recharge builds
  // now call one per-cell function (build_cell, WTM.cpp), so the serial rank-0 loop applies ET_eff, books
  // it, and publishes its level to the exact budget exactly as the distributed loop does. The serial path
  // is reached only under `impulse` routing, which refuses more than one coupling pass, so ET_eff there is
  // evaluated once per step. tests/et_eff asserts it.

  // A STATED TAPER-OFF MUST DECLARE ITS DISPOSAL (#130) was refused here until 2026-12-27:
  // `evaporation.tapers.surface_transition: false` once deleted all standing water as a side effect, so a file that
  // wrote it had to state surface_water.remove_after_step too (the #109 rule: when one key stops implying another,
  // make the second explicit). That key is now refused by name, and the rule is in its message (above). No value of
  // evaporation.method was ever written to mean the deletion, so the rule is not carried to it: an absent
  // remove_after_step is false, and standing water is kept (Andy, 2026-12-10).

  // implicit_sink + remove_after_step IS REFUSED (Andy, 2026-09-29): NOT IMPLEMENTED and its value is
  // UNASSESSED. It is a coherent-looking fourth combination -- lakes form, evaporate at the blended
  // E_eff during the step, then are cleared -- and it is not vacuous: measured on
  // tests/fsm_consistency it moves 127 cells and takes the map from 16 ponded cells at +3.39 m to
  // zero. But nothing tests it, nobody has judged whether it MEANS anything, and the supported set
  // is the three modes below. Refused by name rather than left quietly available, so that a user who
  // wants it has to come and argue for it.
  if (taper_surface_transition && remove_after_step)
    throw std::runtime_error(
        "config: surface_water.remove_after_step: true is not implemented with "
        "evaporation.method: implicit_sink, and its value is unassessed. The supported "
        "surface-water modes are: (1) routing: off + remove_after_step: true, the groundwater-alone "
        "disposal; (2) routing: continuous + remove_after_step: false, full FillSpillMerge with "
        "persistent lakes; (3) routing: continuous + remove_after_step: true, iterate then remove. "
        "Modes 1 and 3 require method: iterated or netted.");

  const bool implicit_collector = (runoff_collector == "implicit");
  if (time_step_mode_set && time_step_mode == "adaptive" && implicit_collector)
    throw std::runtime_error(
        "config: solver.time_step.mode: adaptive cannot be used with surface_water.collection.method: implicit. "
        "The implicit siphon removes above-surface water at rate max(0,wtd)/dt, so its per-step error "
        "GROWS as the controller shrinks dt -- no step can ever be accepted, and the run dies with "
        "'step failed after max retries'. Use collection.method: active_set (the default, and the "
        "enforcement adaptive stepping is built for), or solver.time_step.mode: fixed.");

  // ...and `explicit` against the same axis, as a WARNING rather than a refusal. The free surface under
  // `explicit` is a post-solve clamp, so above-surface water is removed AFTER the step rather than
  // constrained inside it, and the clamped set is free to change between steps. Andy, 2026-09-11: that
  // will generally permit free-surface oscillations, it is expected, and it is bad behaviour -- but
  // `explicit` is not the production collector, so this is stated, not fixed.
  //
  // MEASURED (benchmark/lc103_knob_sweep, tests/storage_equivalence fixture at 64 cells/degree, 460
  // simulated years, 56 of 88 land cells sitting at wtd == 0):
  //     explicit + adaptive   6.4379e-03 m still moving at the end, 32 of 88 cells, 74509 solves
  //     explicit + fixed      7.1054e-14 m                          0 of 88 cells,  6000 solves
  //     active_set + adaptive 4.3109e-07 m                          0 of 88 cells,    118 solves
  // PERMITS vs DOES, and the difference matters (Andy, 2026-09-11). A post-solve clamp ALWAYS PERMITS
  // oscillation: nothing in the formulation prevents the clamped set from changing between steps, so
  // the possibility is a property of the method and no run can retire it. What the numbers above show
  // is only that it does not always HAPPEN -- at fixed dt, on this fixture, the dynamics do not drive
  // it there. Those are different questions, and a passing run answers the weaker one. The warning is
  // therefore phrased as "may", and says nothing about when it will not.
  //
  // NOT a refusal: this pairing runs, converges its solves, and closes its budget -- and suites in the
  // tree use it deliberately. Refusing would break them to prevent a behaviour the user may want.
  if (time_step_mode_set && time_step_mode == "adaptive" && runoff_collector == "explicit")
    std::cerr << "WARNING [surface_water.collection.method=explicit + solver.time_step.mode=adaptive]: the "
                 "explicit collector clamps the free surface AFTER each step, so the clamped set can change "
                 "from step to step and the surface may LIMIT-CYCLE rather than settle. Measured on "
                 "tests/storage_equivalence at 64 cells/degree over 460 yr: 6.4e-03 m of motion still "
                 "present at the end across 32 of 88 cells, at 74509 nonlinear solves -- against 7.1e-14 m, "
                 "0 cells and 6000 solves for the SAME collector at solver.time_step.mode: fixed, and "
                 "4.3e-07 m, 0 cells and 118 solves for collection.method: active_set. If the run is meant "
                 "to reach equilibrium, prefer active_set (the production collector); if you want explicit, "
                 "prefer a fixed step. See benchmark/lc103_knob_sweep.\n";
  // `ramp` is the NEWTON path's pseudo-transient continuation, and CreateSNES gates it on use_newton
  // (`dtc_on && use_newton`). Asked for anywhere else it would simply not run, and the run would step
  // at a fixed dt while its config said `ramp` -- a key that reads as a choice and is not one, which is
  // the defect class of #27/#28/#49. Say so instead.
  if (time_step_mode_set && time_step_mode == "ramp" && solver_method != "newton")
    throw std::runtime_error(
        "config: solver.time_step.mode: ramp is the Newton path's continuation ramp and only runs with "
        "solver.method: newton (this run asks for " + (solver_method.empty() ? std::string("anderson") : solver_method) +
        "). Use solver.time_step.mode: adaptive or fixed, or set solver.method: newton.");
  // ASKING FOR THE CONTROLLER MEANS OWNING ITS FLOOR. An explicit solver.time_step.mode: adaptive must
  // state solver.time_step.dt_min. There is no guessed default, and that is a decision with a survey
  // behind it rather than a convention I assumed:
  //
  //   SUNDIALS, PETSc     ship NO floor (hmin = 0) -- the controller is free to shrink without bound
  //   MODFLOW 6, ParFlow  REQUIRE the user to state one, as part of opting into adaptive stepping
  //                       (MODFLOW 6's ATS is a package you ADD, and dtmin is required inside it;
  //                       ParFlow's TimeStep.Type = Growth likewise carries its own bounds)
  //
  // WTM followed the second, on Andy's call (2026-09-19). The floor is a POLICY about how much accuracy
  // a run may silently lose -- a clamped step runs LOOSER than solver.time_step.error_tol asked for --
  // and a guessed default makes that choice on the user's behalf and then hides it. It also had a
  // measurable cost: 28 suite configs had to restate a number nobody had chosen, which is what the
  // declared-config rule was reporting when it failed them (#109).
  //
  // THE GATE IS THE EXPLICIT KEY, not the resolved mode, and the distinction is load-bearing: `adaptive`
  // is what an ordinary run RESOLVES TO a few lines below, so requiring it there would refuse the
  // simplest config in the tree. That also matches the precedent exactly -- in MODFLOW and ParFlow the
  // requirement attaches to opting IN, not to the scheme being in force -- and it matches the three
  // sibling checks above, which all gate on time_step_mode_set for the same reason.
  //
  // A RESOLVED adaptive run therefore has NO floor, i.e. the SUNDIALS/PETSc behaviour. Nothing is
  // unprotected by that: WTM.cpp's unconditional roundoff guard (t + dt == t) is independent of this key
  // and cannot be switched off, and dtc_max_retries still bounds the reject loop. The floor buys a clean
  // clamp-and-warn where the alternative is a legible abort -- it is not what stands between the run and
  // an infinite loop.
  if (time_step_mode_set && time_step_mode == "adaptive" && !dtc_dt_min_set)
    throw std::runtime_error(
        "config: solver.time_step.mode: adaptive requires solver.time_step.dt_min -- the smallest step "
        "the controller may take. There is no default, deliberately: the floor decides how much accuracy "
        "a run may silently lose (a clamped step runs LOOSER than solver.time_step.error_tol requested), "
        "so it is yours to state rather than ours to guess. MODFLOW 6 and ParFlow require it the same "
        "way, as part of opting into adaptive stepping -- which is what they are cited for here, NOT the "
        "value below. A usual choice is 1e-5 of your step: WTM's own scale-free convention, so the floor "
        "keeps the same margin below the step at any step size. This is NOT MODFLOW 6's 1e-5, which is an "
        "ABSOLUTE length in model time units. For this run's solver.time_step.dt that would be \"" + fmt::format("{:g}s", deltat * 1.0e-5) + "\". Set dt_min: \"0s\" to "
        "disable the floor entirely (the SUNDIALS/PETSc behaviour): the controller may then shrink without "
        "bound, and a collapsing step aborts with a legible message rather than being clamped.");

  // RESOLVE AN ABSENT KEY. It yields twice over: to Newton's ramp, which owns the step size on that
  // path, and to fixed stepping under the implicit collector, which an error controller cannot drive
  // at all (see the refusal just above).
  if (!time_step_mode_set) {
    const bool newton = (solver_method == "newton");
    time_step_mode = newton ? "ramp" : implicit_collector ? "fixed" : "adaptive";
  }
  // The two internal booleans the solver paths read. They are DERIVED here and nowhere else, so the
  // pair can never disagree with the mode or with each other.
  adaptive_dt     = (time_step_mode == "adaptive");
  dt_continuation = (time_step_mode == "ramp");

  // -------- io (source was surfdatadir; outfile/log moved to output) --------
  if (auto n = root["io"]["source"])     surfdatadir = n.as<std::string>();
  if (auto n = root["io"]["region"])     region      = n.as<std::string>();
  if (auto n = root["io"]["time_start"]) time_start  = n.as<std::string>();
  if (auto n = root["io"]["time_end"])   time_end    = n.as<std::string>();

  // -------- parallel --------
  // Read here as well as in apply_config_petsc_options (which calls omp_set_num_threads and is #ifdef
  // _OPENMP): the RESOLVED value has to be reportable in full_config.yaml on every build.
  if (auto n = root["parallel"]["threads_per_rank"]) threads_per_rank = n.as<int>();
  if (auto n = root["parallel"]["rank_cut"])
    rank_cut = require_enum(n.as<std::string>(), "parallel.rank_cut", {"equal", "land", "work"});
  {
    const std::string layout_key = std::string("parallel.") + kLayoutKey, map_key = std::string("parallel.") + kOwnerMapKey;
    if (auto n = root["parallel"][kLayoutKey])
      layout_kind = require_enum(n.as<std::string>(), layout_key.c_str(), {kRectangles, kRegions});
    if (auto n = root["parallel"][kOwnerMapKey]) owner_map = n.as<std::string>();
    const std::string asked = layout_key + ": " + kRegions;   // more than one rank needs a map: WTM.cpp, make_layout
    if (!regions() && root["parallel"][kOwnerMapKey])
      throw std::runtime_error("config: " + map_key + " is read under " + asked + " only, and this run has " + layout_key + ": " +
                               kRectangles + ". Remove " + map_key + ", or state " + asked);
  }

  // -------- boundaries --------
  // After parallel: which kinds there are for land at the raster's edge depends on what the run's cells are.
  if (cells_in_a_list()) land_edge = wtm::Across::CATCHMENT_BOUNDARY;
  if (auto n = root["boundaries"]["land"]) {
    const std::vector<wtm::Across> kinds = {wtm::Across::EDGE_TOPOSLOPE, wtm::Across::COAST, wtm::Across::CATCHMENT_BOUNDARY};
    const std::string asked = require_enum(n.as<std::string>(), "boundaries.land",
                                           {land_edge_name(kinds[0]), land_edge_name(kinds[1]), land_edge_name(kinds[2])});
    for (const wtm::Across kind : kinds)
      if (asked == land_edge_name(kind)) land_edge = kind;
    if (cells_in_a_list() && land_edge != wtm::Across::CATCHMENT_BOUNDARY)
      throw std::runtime_error("config: boundaries.land: " + asked + " says what lies beyond the raster's edge, and under model: " + model + " with parallel." +
                               kLayoutKey + ": " + kRegions + " the run has no raster, only the study area's cells: every edge of it is a coast, "
                               "where the mask has ocean, or a catchment boundary. State boundaries.land: " +
                               land_edge_name(wtm::Across::CATCHMENT_BOUNDARY) + ", or leave the key out");
  }

  // -------- output (was io.outfile_prefix / io.textfilename) --------
  if (auto n = root["output"]["outfile_prefix"]) outfile_prefix = n.as<std::string>();
  if (auto n = root["output"]["run_log"])        textfilename   = n.as<std::string>();
  if (auto n = root["output"]["verbosity"]) {
    verbosity = n.as<std::string>();
    if (verbosity != "quiet" && verbosity != "normal" && verbosity != "verbose")
      throw std::runtime_error("config: output.verbosity must be quiet | normal | verbose, got '" + verbosity + "'");
  }
  if (auto n = root["output"]["directory"]) output_directory = n.as<std::string>();
  if (auto n = root["output"]["if_exists"]) {
    if_exists = n.as<std::string>();
    if (if_exists != "increment" && if_exists != "overwrite" && if_exists != "error")
      throw std::runtime_error("config: output.if_exists must be increment | overwrite | error, got '" + if_exists + "'");
  }

  // Resolve the report cadence now that deltat is parsed. FSM runs EVERY timestep; report_interval is ONLY the
  // equilibrium-check + log/output cadence. Explicit report_interval (steps or time), else default 100 steps
  // (with a loud warning).
  if (report_interval_is_time) {
    report_seconds = report_interval_time;
    // FIXED STEPS CANNOT LAND on the end of a report they do not divide. The step count below was rounded and the
    // run called done after total_time / report_interval reports, short of total_time or past it. Adaptive
    // stepping cuts its last step to the end; the Newton ramp counts steps and does not follow a clock.
    if (time_step_mode == "fixed") {
      const double steps = report_seconds / deltat, whole = std::round(steps);
      if (whole < 1.0 || std::abs(steps - whole) > 1e-6 * whole)
        throw std::runtime_error(fmt::format(
            "config: time.report_interval ({} s) is not an integer multiple of solver.time_step.dt ({} s): {} steps. "
            "Under fixed steps a report would not end where the config says. Adjust either, give report_interval as a "
            "number of steps, or use solver.time_step.mode: adaptive, which lands on the end of every report.",
            report_seconds, deltat, steps));
    }
    report_steps   = std::max<int32_t>(1, static_cast<int32_t>(std::llround(report_seconds / deltat)));
  } else if (report_steps > 0) {
    report_seconds = report_steps * deltat;
  } else {
    report_steps   = 100;
    report_seconds = report_steps * deltat;
    std::cerr << "WARNING [report_interval]: NOT SET -- defaulting to 100 steps between equilibrium checks / "
                 "reports. Set it explicitly, as steps (e.g. 'report_interval 100') or a time (e.g. "
                 "'report_interval 50yr').\n";
  }
  // Resolve the total run length. total_time is the canonical user input; the loop advances one report at a
  // time, so total_time must be an exact integer number of reports (report_seconds each). Error otherwise --
  // this is the "integer multiple of the time step" guard, tightened to the report span the loop actually
  // takes (report_seconds = report_steps*deltat, so an integer number of reports is also an integer number of
  // timesteps).
  if (!(total_time > 0.0)) {
    throw std::runtime_error("total_time must be set to a positive simulated time, e.g. 'total_time 500yr'.");
  }
  {
    const double reports_exact = total_time / report_seconds;
    const double reports_round = std::round(reports_exact);
    if (std::abs(reports_exact - reports_round) > 1e-6 * std::max(1.0, reports_round)) {
      throw std::runtime_error(fmt::format(
          "total_time ({} s) is not an integer multiple of the report interval ({} s = {} timesteps of {} s): "
          "{} reports. Adjust total_time, report_interval, or deltat so they divide evenly.",
          total_time, report_seconds, report_steps, deltat, reports_exact));
    }
    total_reports = static_cast<int32_t>(reports_round);
  }
  // Resolve the raster-save cadence (every K reports); default 1 (with a loud warning).
  if (save_nreport_interval <= 0) {
    save_nreport_interval = 1;
    std::cerr << "WARNING [save_nreport_interval]: NOT SET -- defaulting to 1 (save a raster every report). "
                 "Set it explicitly.\n";
  }

  check();
}

void Parameters::check() const {
  const auto check_positive = [](const std::string name, const auto val) {
    if (std::isnan(val) || val < 0) {
      throw std::runtime_error("Please enter a positive value for " + name);
    }
  };

  const auto check_string_init = [&](const std::string name, const std::string& val) {
    if (val == UNINIT_STR) {
      throw std::runtime_error("Please provide a value for " + name);
    }
  };

  const auto check_binary = [](const auto val, const std::string& msg) {
    if (val != 0 && val != 1) {
      throw std::runtime_error(msg);
    }
  };

  check_positive("save_nreport_interval", save_nreport_interval);
  check_positive("deltat", deltat);
  // Grid geometry is NOT validated here any more: cells_per_degree and southern_edge are no longer
  // inputs. They are DERIVED from the input raster's geotransform (grid_geometry.cpp), which validates
  // what it reads -- north-up, geographic CRS, a geotransform present at all -- at the point of reading.
  // Validating a derived value here would be checking our own arithmetic against the user's mistake.
  check_positive("fdepth_a", fdepth_a);
  check_positive("fdepth_b", fdepth_b);
  check_positive("fdepth_fmin", fdepth_fmin);
  check_binary(
      fsm_on, "set fsm_on to 1 to allow Fill-Spill-Merge to move surface water, or 0 to disable Fill-Spill-Merge.");
  check_binary(
      infiltration_on,
      "set infiltration_on to 1 to allow water to infiltrate as it flows downslope, or 0 to neglect infiltration and "
      "assume impermeable substrates while flowing downslope.");
  check_binary(
      runoff_ratio_on,
      "set runoff_ratio_on to 1 to supply a runoff ratio array, or 0 to assume all P-ET infiltrates in the cell "
      "where it falls.");
  check_binary(
      supplied_wt,
      "set supplied_wt to 1 to supply a starting water table, or 0 to set starting water table == 0.");
  check_positive("report_steps", report_steps);
  check_string_init("outfile_prefix", outfile_prefix);
  check_string_init("region", region);
  check_string_init("run_type", run_type);
  check_string_init("surfdatadir", surfdatadir);
  check_string_init("textfilename", textfilename);
  check_string_init("time_start", time_start);
  check_string_init("time_end", time_end);
  check_positive("total_time", total_time);
  check_positive("total_reports", total_reports);
  // `extended_soil` is a member of this enumeration rather than a separate flag ON PURPOSE. It is a
  // choice about what happens to water at and above the land surface, which is exactly what this
  // selector decides, and it is a sibling of `off`: both let water pile up instead of enforcing
  // wtd<=0, and they differ in the physics ABOVE the surface (`off` keeps the standard jump to
  // storativity 1 and the T clamp; `extended_soil` continues the aquifer, storativity stays at
  // porosity and T never clamps). Held as one enum value, "extended soil AND a collector" is
  // unrepresentable rather than merely detected -- previously they were independent switches, both
  // clamped, and the collector silently won, so -wtm_extended_soil printed its mode banner while
  // doing nothing. See the resolution block in transient_groundwater.cpp.
  // `discard` WAS briefly a member here (#130) and was REMOVED again: the disposal of above-surface
  // water is now surface_water.remove_after_step, a boolean. As an enum value it was mutually
  // exclusive with active_set, which made mode 3 -- iterate with the active-set pin, THEN remove --
  // inexpressible; measured, the enum form cost 122 solves against 59 on 32 steps and never
  // converged. A boolean composes with the collector; an enum value competes with it.
  if (!(runoff_collector == "" || runoff_collector == "implicit" || runoff_collector == "explicit"
        || runoff_collector == "active_set" || runoff_collector == "off"
        || runoff_collector == "extended_soil")) {
    throw std::runtime_error(
        "runoff_collector must be one of: active_set, implicit, explicit, off, extended_soil. Got: '"
        + runoff_collector + "'");
  }
}

std::string Parameters::get_path(const std::string& time, const std::string& layer_name) const {
  constexpr auto SURF_DATA_PATH_FORMAT = "{}/{}_{}_{}.tif";
  return fmt::format(SURF_DATA_PATH_FORMAT, surfdatadir, region, time, layer_name);
}

std::string Parameters::get_path(const std::string& layer_name) const {
  constexpr auto SURF_DATA_PATH_FORMAT = "{}/{}_{}.tif";
  return fmt::format(SURF_DATA_PATH_FORMAT, surfdatadir, region, layer_name);
}

// RESOLVED-CONFIG ECHO. Every `c <key> = <value>` line reports the value the run is ACTUALLY using --
// after config parsing, after defaults are applied, and after the geometry is derived from the input
// geotransform -- so a log can answer "what did this run do?" without re-deriving it from the source.
// Call once on rank 0, after initialise() (report_steps / total_reports / the grid geometry are set
// there, and output.directory has by then rewritten outfile_prefix and textfilename).
//
// KEEP THIS IN SYNC with the fields of Parameters. It went dead once -- nothing called it -- and drifted
// behind the config walk's new keys while runs quietly logged nothing; that gap turned a silently
// overridden setting into a wrong conclusion. A new config key belongs here in the same commit.
void Parameters::print() const {
  std::cout << "c --- resolved configuration ---" << std::endl;
  std::cout << "c model                  = " << model << std::endl;
  std::cout << "c run_type               = " << run_type << std::endl;
  std::cout << "c region                 = " << region << std::endl;
  std::cout << "c surfdatadir            = " << surfdatadir << std::endl;
  std::cout << "c time_start             = " << time_start << std::endl;
  std::cout << "c time_end               = " << time_end << std::endl;
  std::cout << "c initial_water_table    = "
            << (initial_wt_path.empty() ? (supplied_wt ? "supplied (from file)" : "saturated (wtd = 0)")
                                        : initial_wt_path)
            << std::endl;
  // Time stepping.
  std::cout << "c deltat                 = " << deltat << std::endl;
  std::cout << "c report_steps           = " << report_steps << std::endl;
  std::cout << "c report_seconds         = " << report_seconds << std::endl;
  std::cout << "c total_time (s)         = " << total_time << std::endl;
  std::cout << "c total_reports          = " << total_reports << std::endl;
  std::cout << "c save_nreport_interval  = " << save_nreport_interval << std::endl;
  if (bvp_run) {   // model: bvp (benchmark/BVP_DESIGN.md); the time lines above are not read by it
    std::cout << "c bvp.lakes          = " << bvp_lakes << (bvp_lakes == "raster" ? ":" + bvp_lakes_raster : std::string()) << std::endl;
    std::cout << "c bvp.solver         = " << bvp_solver << std::endl;
    std::cout << "c bvp.tolerance_share = " << bvp_tolerance_share << std::endl;
    std::cout << "c bvp.max_iterations = " << bvp_max_iterations << std::endl;
  }
  // Grid geometry, ALL DERIVED from the topography's geotransform (#124) -- none of it is a config key.
  // ns/ew_deg_per_cell are what the run actually uses; cells_per_degree is the nominal 1/ns_deg_per_cell,
  // kept because the run log and older scripts refer to it.
  std::cout << "c ncells_x, ncells_y     = " << ncells_x << ", " << ncells_y << std::endl;
  std::cout << "c ns_deg_per_cell        = " << ns_deg_per_cell << std::endl;
  std::cout << "c ew_deg_per_cell        = " << ew_deg_per_cell << std::endl;
  std::cout << "c cells_per_degree       = " << cells_per_degree << " (nominal = 1/ns_deg_per_cell)" << std::endl;
  std::cout << "c southern_edge          = " << southern_edge << std::endl;
  std::cout << "c cellsize_n_s_metres    = " << cellsize_n_s_metres << std::endl;
  // Transmissivity.
  std::cout << "c fdepth_a               = " << fdepth_a << std::endl;
  std::cout << "c fdepth_b               = " << fdepth_b << std::endl;
  std::cout << "c fdepth_fmin            = " << fdepth_fmin << std::endl;
  // Surface water. runoff_collector is the SELECTOR: it supersedes the
  // legacy -wtm_ surface flags, so this line -- not the command line -- says which exfiltration
  // enforcement ran. See transient_groundwater.cpp (the selector block) and SURFACE_WATER_ROUTING.md.
  std::cout << "c fsm_on                 = " << fsm_on << std::endl;
  std::cout << "c runoff_collector       = " << (runoff_collector.empty() ? "implicit (default)" : runoff_collector)
            << std::endl;
  std::cout << "c runoff_ratio_on        = " << runoff_ratio_on << std::endl;
  if (runoff_ratio_uniform >= 0.0)
    std::cout << "c runoff_ratio_uniform   = " << runoff_ratio_uniform << std::endl;
  std::cout << "c infiltration_on        = " << infiltration_on << std::endl;
  // Output.
  std::cout << "c output_directory       = " << (output_directory.empty() ? "(legacy: literal paths)" : output_directory)
            << std::endl;
  std::cout << "c if_exists              = " << if_exists << std::endl;
  std::cout << "c outfile_prefix         = " << outfile_prefix << std::endl;
  std::cout << "c textfilename           = " << textfilename << std::endl;
  std::cout << "c verbosity              = " << verbosity << std::endl;
  std::cout << "c --- end configuration ---" << std::endl;
}

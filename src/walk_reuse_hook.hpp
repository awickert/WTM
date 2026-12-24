#ifndef WTM_WALK_REUSE_HOOK_HPP
#define WTM_WALK_REUSE_HOOK_HPP

// AN INSTRUMENT, NOT A BEHAVIOR (2026-12-25, branch walk-reuse-study; benchmark/minneopa/walk_reuse_design.md).
// What the lake walk (src/lake_network.hpp) tells src/walk_reuse_probe.hpp about each UNIT it walks, so that one
// walk can be held against the walk before it: the unit's EVENT SEQUENCE (every change of a lake's regime, every
// node becoming a lake or ending as one, every ground going under or coming out, and every dry cell reaching its
// surface, each with its moment) and WHAT IT IS SENT by the units upstream (every change of every rate and every
// lump, as the walk hands them to it). It is written only while a unit is walked, and only when the probe has set
// the pointer (environment WTM_WALK_REUSE); otherwise the walk tests one null pointer at each of those places and
// writes nothing. It reads the walk's state and changes none of it.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace wtm {

struct WalkReuseUnitRecord {
  // A token is (kind << 56) | (node or cell, 24 bits) << 24 | (aux, 24 bits). Kinds: 1 regime (aux: the new
  // regime), 2 active (aux: 1 becomes a lake, 0 ends as one), 3 a ground goes under (aux: the ground), 4 a ground
  // comes out (aux: the ground), 5 a dry cell reaches its surface (no aux).
  std::vector<std::uint64_t> lake_tok, all_tok;   // lake_tok: kinds 1 to 4; all_tok: kinds 1 to 5, in the order made
  std::vector<double>        lake_t, all_t;       // the walk's clock at each
  std::vector<double>        sent;                // what it is sent: (t, amount) of each rate change, then of each lump
  std::size_t                sent_rates = 0, sent_lumps = 0;
  void clear() {
    lake_tok.clear(); all_tok.clear(); lake_t.clear(); all_t.clear(); sent.clear();
    sent_rates = sent_lumps = 0;
  }
};

struct WalkReuseHook {
  long                             unit = -1;   // the unit now walked; -1: none (nothing is written)
  std::vector<WalkReuseUnitRecord> units;       // by unit of the walk
  void begin_walk(const std::size_t n) {
    if (units.size() != n) units.resize(n);
    for (WalkReuseUnitRecord& u : units) u.clear();
    unit = -1;
  }
  void begin_unit(const long u) { unit = u; }
  void end_units() { unit = -1; }
  static std::uint64_t token(const std::uint64_t kind, const std::uint64_t a, const std::uint64_t b) {
    return (kind << 56) | ((a & 0xffffffULL) << 24) | (b & 0xffffffULL);
  }
  void lake(const int kind, const long a, const long b, const double t) {
    if (unit < 0) return;
    WalkReuseUnitRecord& u = units[static_cast<std::size_t>(unit)];
    const std::uint64_t  k = token(static_cast<std::uint64_t>(kind), static_cast<std::uint64_t>(a), static_cast<std::uint64_t>(b));
    u.lake_tok.push_back(k); u.lake_t.push_back(t);
    u.all_tok.push_back(k);  u.all_t.push_back(t);
  }
  void arrival(const std::size_t c, const double t) {
    if (unit < 0) return;
    WalkReuseUnitRecord& u = units[static_cast<std::size_t>(unit)];
    u.all_tok.push_back(token(5, c, 0)); u.all_t.push_back(t);
  }
  void sent_rate(const double t, const double amount) {
    if (unit < 0) return;
    WalkReuseUnitRecord& u = units[static_cast<std::size_t>(unit)];
    u.sent.push_back(t); u.sent.push_back(amount); u.sent_rates++;
  }
  void sent_lump(const double t, const double amount) {
    if (unit < 0) return;
    WalkReuseUnitRecord& u = units[static_cast<std::size_t>(unit)];
    u.sent.push_back(t); u.sent.push_back(amount); u.sent_lumps++;
  }
};

// WHERE IN THE RUN AN EVALUATION IS, for the probe's lines: the step attempt (src/WTM.cpp, take_step: one more at
// every attempt of a step), its coupling pass, and the solve (src/transient_groundwater.cpp, update: one more at
// every SNESSolve). Written whether or not the probe is on; read by nothing else.
struct WalkReuseContext {
  long attempt = 0, solve = 0;
  int  pass = 0;
};
inline WalkReuseContext& walk_reuse_context() {
  static WalkReuseContext c;
  return c;
}

// The hook the walk writes to: null unless src/walk_reuse_probe.hpp has set it.
inline WalkReuseHook*& walk_reuse_hook() {
  static WalkReuseHook* h = nullptr;
  return h;
}

}  // namespace wtm

#endif

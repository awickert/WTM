#!/usr/bin/env python3
"""old_walk_beside.py <src/transient_groundwater.cpp> <an older src/lake_network.hpp> <a directory for its copy>

A CHECK, NOT A CHANGE OF THE MODEL (results.txt, sections 33c and 34b). Edits transient_groundwater.cpp in
place (keep a copy) so that after every call of the extended FSM the extended FSM AS THE OLDER HEADER HAS IT,
compiled beside the present one as namespace wtm_old, is run on the very same inputs, and the two results are
compared cell by cell. With WTM_DUAL=<dir> set, one line a call goes to <dir>/dual.txt: the counts of events,
merges, splits, spills and stays of both, and the largest difference at any cell in stored_end, evaporated and
shed. The model goes on with the PRESENT extended FSM's result. ONE RANK ONLY (the older extended FSM is given no
exchange between ranks)."""
import sys, os
OUT = os.path.abspath(sys.argv[3])
old = open(sys.argv[2]).read()
old = old.replace("WTM_LAKE_NETWORK_HPP", "WTM_LAKE_NETWORK_OLD_HPP")
assert old.count("namespace wtm {") == 1
old = old.replace("namespace wtm {", "namespace wtm_old {\nusing namespace wtm;")
old = old.replace('#include "evaporation_path.hpp"', '')   # the including file has it already
open(OUT + "/lake_network_old.hpp", "w").write(old)

p = sys.argv[1]
s = open(p).read()
anchor = """      user_context->lake_standing_taken = standing.taken; user_context->lake_standing_made = standing.made;
"""
new = anchor + """      if (const char* dual_dir = getenv("WTM_DUAL")) {
        static wtm_old::LakeNetwork     oldnet;
        static long                     built_for = -1;
        static wtm_old::LakeStandingMemo old_standing;
        static FILE*                    f = nullptr;
        static long                     walk_no = 0;
        walk_no++;
        if (!f) { char nm[512]; snprintf(nm, sizeof nm, "%s/dual.txt", dual_dir); f = fopen(nm, "w"); }
        if (built_for != parts.local.built) {
          const wtm::LakeNetwork& n = parts.local;
          oldnet = wtm_old::LakeNetwork{};
          oldnet.nodes.resize(n.nodes.size());
          for (std::size_t k = 0; k < n.nodes.size(); k++) {
            const wtm::LakeNode& a = n.nodes[k]; wtm_old::LakeNode& b = oldnet.nodes[k];
            b.parent = a.parent; b.lchild = a.lchild; b.rchild = a.rchild; b.neighbor = a.neighbor; b.spill_leaf = a.spill_leaf;
            b.spill_far = a.spill_far; b.level = a.level; b.contained = a.contained; b.sill = a.sill;
            if (a.lchild < 0 && a.rchild < 0) b.cells = a.cells;
            if (a.spill_far >= 0) { fprintf(stderr, "WTM_DUAL: one rank only\\n"); abort(); }
          }
          oldnet.z = n.z; oldnet.area = n.area; oldnet.porosity = n.porosity; oldnet.open = n.open; oldnet.land = n.land;
          oldnet.levels_given = n.levels_given;
          oldnet.finish(n.tie);
          built_for = n.built;
          bool same_units = oldnet.units == n.units;
          fprintf(f, "# network: nodes %zu cells %zu units %zu; the old network's units are the new one's: %s\\n", n.nodes.size(), n.z.size(), n.units.size(), same_units ? "yes" : "NO");
        }
        const wtm_old::LakeOwnPaths old_own{&own_end, &own_evap, &own_at};
        const wtm_old::LakeNetworkResult ro = wtm_old::lake_network_path(
            oldnet, s0, q0, tau, wtm::LineRamp{path_dext}, &old_own,
            (user_context->lake_direct_on ? &direct_stage : nullptr), false, nullptr, 0, &old_standing, nullptr);
        double d_end = 0, d_evap = 0, d_shed = 0, big_end = 0, big_evap = 0, big_shed = 0; long nan_one = 0, n_end = 0, n_evap = 0;
        for (std::size_t i = 0; i < r.stored_end.size(); i++) {
          const bool na = std::isnan(r.stored_end[i]), nb = std::isnan(ro.stored_end[i]);
          if (na != nb) nan_one++;
          if (!na && !nb) { const double d = std::fabs(r.stored_end[i] - ro.stored_end[i]); if (d > 0) n_end++; d_end = std::max(d_end, d); big_end = std::max(big_end, std::fabs(ro.stored_end[i])); }
          { const double d = std::fabs(r.evaporated[i] - ro.evaporated[i]); if (d > 0) n_evap++; d_evap = std::max(d_evap, d); big_evap = std::max(big_evap, std::fabs(ro.evaporated[i])); }
          d_shed = std::max(d_shed, std::fabs(r.shed[i] - ro.shed[i])); big_shed = std::max(big_shed, std::fabs(ro.shed[i]));
        }
        fprintf(f, "%ld tau %.9g events %ld %ld merges %ld %ld splits %ld %ld spills %ld %ld stays %ld %ld | stored_end d %.3e (cells %ld, largest value %.3e) evaporated d %.3e (cells %ld, largest %.3e) shed d %.3e (largest %.3e) nan_in_one %ld\\n",
                walk_no, tau, ro.events, r.events, ro.merges, r.merges, ro.splits, r.splits, ro.spills, r.spills, ro.stays, r.stays,
                d_end, n_end, big_end, d_evap, n_evap, big_evap, d_shed, big_shed, nan_one);
        fflush(f);
      }
"""
assert s.count(anchor) == 1
s = s.replace(anchor, new)
inc = '#include "lake_parts.hpp"'
assert s.count(inc) == 1, s.count(inc)
s = s.replace(inc, inc + '\n#include "' + OUT + '/lake_network_old.hpp"')
open(p, "w").write(s)

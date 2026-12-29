#!/usr/bin/env python3
"""margin_frozen_check.py [--write]

THE FROZEN EXTENDED FSM IS STILL THAT OF 122d9855 (src/extended_fsm_all_cells.hpp; branch margin-walk, 2026-12-25).
Makes that file again from `git show 122d9855:src/lake_network.hpp`: four blocks verbatim (LakeStandingMemo,
LakeShedding, LakeWalkSpace, lake_network_path, the last renamed lake_network_path_all_cells), with the present rules put
in as text (RULE, RULE_BOOKS) and the names of 2026-12-26 (NAMES), under a fixed head and tail, and says whether the file in the tree is that, byte for byte. With --write it writes the file (done
once, when the check was built). Run from the repository's top."""
import re, subprocess, sys

BASE = "122d9855"
src = subprocess.run(["git", "show", BASE + ":src/lake_network.hpp"], capture_output=True, text=True, check=True).stdout.split("\n")
L = lambda a, b: src[a - 1:b]                                      # lines a to b of that file, 1-based, inclusive
memo, shed, space, walk = L(652, 683), L(685, 802), L(852, 889), L(947, 2665)
assert memo[0].startswith("// THE STANDING LAKES, KEPT FROM ONE WALK TO THE NEXT") and memo[-1] == "};"
assert shed[0].startswith("// WHAT A LAKE'S DRY CELLS SHED TO IT") and shed[-1] == "};"
assert space[0].startswith("// THE WALK'S ARRAYS, KEPT FROM ONE WALK TO THE NEXT") and space[-1] == "};"
assert walk[0] == "template <class Ramp>" and walk[1].startswith("inline LakeNetworkResult lake_network_path(") and walk[-1] == "}"
walk[1] = walk[1].replace("lake_network_path(", "lake_network_path_all_cells(")
# THE CHANGE OF RULE OF 2026-12-25 (sill-continuous, b6eea15c;, benchmark/minneopa/results.txt section 83): what a losing cell of
# the ground at a lake's level lacks is made up whether or not it stands at its surface (partition). The frozen
# extended FSM must keep the present one's rules, or the identity check holds the present one against another model;
# so the change is made here, as text, and the rest stays verbatim.
RULE = [
    ("""  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   at its surface, losing                          the lake makes up what it lacks, and it stays;
  //   below its surface                               it takes its share of what the lake has left.
""", """  //   losing (inflow < land rate)                     the lake makes up what it lacks, at its surface
  //                                                   or below it; at its surface it then stays there;
  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   below its surface                               it takes its share of what the lake has left after that.
"""),
    ("""        if (S[c] < surf[c]) room_area += net.area[c];
        else if (inflow[c] >= net.land[c]) R += net.area[c] * (inflow[c] - net.land[c]);
        else lack += net.area[c] * (net.land[c] - inflow[c]);
""", """        lack += net.area[c] * lake_cell_lacks(net, c, inflow[c]);
        if (S[c] < surf[c]) room_area += net.area[c];
        else if (inflow[c] >= net.land[c]) R += net.area[c] * (inflow[c] - net.land[c]);
"""),
    ("""          if (S[c] < surf[c]) { if (covers) give[c] = (R - lack) / room_area; }
          else if (inflow[c] < net.land[c]) {
            if (covers) pin[c] = 1;
            give[c] = (net.land[c] - inflow[c]) * (covers ? 1.0 : R / lack);
          }
""", """          give[c] = lake_cell_lacks(net, c, inflow[c]) * (covers ? 1.0 : R / lack);
          if (S[c] < surf[c]) { if (covers) give[c] += (R - lack) / room_area; }
          else if (covers && inflow[c] < net.land[c]) pin[c] = 1;
"""),
]
text = "\n".join(walk)
for a, b in RULE:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
# AND TWO CHANGES OF RULE THAT CAME BEFORE IT AND WERE NOT CARRIED (found 2026-12-26, branch beside-241). The frozen
# copy was born at 7457dbcf (2026-12-24 10:49) from 122d9855's text; that evening two fixes of the water's books went
# into the present one (src/lake_network.hpp then) and not into this copy:
#   a67ca570  a cell held at its lake's level is brought to now by settle, which moves its clock and nothing else
#             (relevel, through settle, integrated the cell's own path again from the start of the rest: the
#             ground's inflow counted twice; results.txt section 75);
#   53e23a75  relevel changes what a lake is doing only where it goes over a ground (a lake handed too little to
#             rise was set MOVING with its ground still held, and the ground's inflow and evaporation went to no books).
# Without them the frozen extended FSM made 4.889 m^3 of water at one call of the Minneopa DEM watershed at one rank
# (EFSMLEDGER's sum, beside-241 diagnostic job 11255152, call 242: miss -4.889381e+00 against -1.680758e-05 for the
# present one) and the identity check called that call a difference of the present one.
RULE_BOOKS = [
    # a67ca570, settle
    ("""    const double dur = t - base_t[c];
    if (dur > 0.0 && pin[c]) {
""", """    const double dur = t - base_t[c];
    if (held[c]) {
      S[c] = surf[c];
    } else if (dur > 0.0 && pin[c]) {
"""),
    ("""    base_t[c] = t; shed_set(c, 0.0, never);
  };
""", """    held[c] = 0; base_t[c] = t; shed_set(c, 0.0, never);
  };
"""),
    # a67ca570, partition
    ("""      reach(c);                                               // every cell of the ground the lake gives to, here and below
      if (held[c]) { held[c] = 0; base_t[c] = t; S[c] = surf[c]; }
      else settle(k, c);
""", """      settle(k, c);                                           // (and reaches it: every cell of the ground the lake gives to, here and below)
"""),
    # 53e23a75, relevel
    ("""        went_under(k, r.mg);
        r.mg++;
      } else {
""", """        went_under(k, r.mg);
        r.mg++; set_regime(k, MOVING);
      } else {
"""),
    ("""        return;
      }
    }
    if (r.regime != FULL) set_regime(k, MOVING);
  };
""", """        return;
      }
    }
  };
"""),
]
for a, b in RULE_BOOKS:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
# THE CHANGE OF RULE OF 2026-12-26 (branch even-sheet; Andy: "The lake needs a continuous even surface"): a lump that
# cannot fill the ground at a lake's level goes to its cells with room as one even sheet (LakeEvenSheet::lump, the
# same depth on every cell with room, the cells with less room filling first), as a rate always did, where it was
# divided by need (every cell equally fractionally full). Both places a lump is given: relevel, and a lake that
# reaches the top of its ground with too little to fill it. It changes the answer wherever a lump is given to a
# ground it cannot fill, so the frozen copy takes it, as text, through the present function, and the rest stays
# verbatim.
RULE_SHEET = [
    ("""  // A lake takes more water than the level it had: go up through the grounds it now covers,
""", """  // A LUMP THAT CANNOT FILL THE GROUND AT THE LAKE'S LEVEL goes to its cells with room as one even sheet
  // (LakeEvenSheet::lump; the rule of 2026-12-26, put in by margin_frozen_check.py, RULE_SHEET).
  LakeEvenSheet sheet;
  const auto give_lump = [&](const int k, const double V) {
    sheet.clear();
    group(k, run[k].mg, [&](const std::size_t c) { sheet.add(c, net.area[c], S[c], surf[c]); });
    return V - sheet.lump(V, [&](const std::size_t c, const bool full, const double d) { reach(c); S[c] = full ? surf[c] : S[c] + d; });
  };
  // A lake takes more water than the level it had: go up through the grounds it now covers,
"""),
    ("""        r.W -= spare;
        group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] += (spare * (surf[c] - S[c]) * net.area[c] / need) / net.area[c]; });
""", """        r.W -= give_lump(k, spare);
"""),
    ("""            // the pores take what is above their ground; from here the lake gives, cell by cell
            group(k, r.mg, [&](const std::size_t c) { reach(c); S[c] += (over * (surf[c] - S[c]) * net.area[c] / need) / net.area[c]; });
            r.W = at_top; set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;
""", """            // the pores take what is above their ground, as one even sheet; from here the lake gives, cell by cell
            r.W = at_top + (over - give_lump(k, over)); set_regime(k, GIVING); r.giving = 0.0; r.R_at = NaN;
"""),
]
for a, b in RULE_SHEET:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
# AND THE EVAPORATION RULE OF 2026-12-26 (branch deficit-ramp): below ground the depth ramp gates only the part of the
# land rate that the cell's precipitation does not meet (wtm::land_rate, src/evaporation_path.hpp; Andy's July rule,
# 896ab5cb, issue #4). The path takes the precipitation as an argument, so the frozen one's single call of it passes it.
RULE_EVAP = [
    ("""    return evaporation_path(from, q, dur, net.open[c], net.land[c], net.porosity[c], false, ramp);
""", """    return evaporation_path(from, q, dur, net.open[c], net.land[c], net.precip[c], net.porosity[c], false, ramp);
"""),
]
for a, b in RULE_EVAP:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
# AND THE SHEET OVER THE WHOLE GROUND OF 2026-12-28 (branch flat-at-level; benchmark/bowl_spilling_diagnose): a cell below
# its surface is given the even sheet and nothing else (no longer what it lacks at its own head, the rule of 2026-12-25
# above, which left a ground's rest a family), and a losing cell at its surface is given the sheet up to what it lacks
# there, held at its surface when the sheet covers it (wtm::lake_sheet_rate, a water-filling, in place of pro rata).
RULE_FLAT = [
    ("""  //   losing (inflow < land rate)                     the lake makes up what it lacks, at its surface
  //                                                   or below it; at its surface it then stays there;
  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   below its surface                               it takes its share of what the lake has left after that.
  // If the lake cannot make up all that the losing cells lack, it gives them what it has in
  // proportion and they sink, each by its own path; a gaining cell never sinks for another. If the
""", """  //   at its surface, gaining (inflow >= land rate)   it stays there and sheds its surplus to the lake;
  //   below its surface                               it is given the even sheet s, and nothing else;
  //   at its surface, losing (inflow < land rate)     it is given s up to what it lacks there, and held at its
  //                                                   surface when s covers that (lake_sheet_rate; the rule of
  //                                                   2026-12-28, put in by margin_frozen_check.py, RULE_FLAT).
  // A cell the sheet does not cover sinks by its own path; a gaining cell never sinks for another. If the
"""),
    ("""      double R = lake_without_ground(k), lack = 0.0, room_area = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        lack += net.area[c] * lake_cell_lacks(net, c, inflow[c]);
        if (S[c] < surf[c]) room_area += net.area[c];
        else if (inflow[c] >= net.land[c]) R += net.area[c] * (inflow[c] - net.land[c]);
      });
""", """      double R = lake_without_ground(k), lack = 0.0, room_area = 0.0;
      std::vector<LakeSheetClaim> claims;
      group(k, r.mg, [&](const std::size_t c) {
        if (S[c] < surf[c]) room_area += net.area[c];
        else if (inflow[c] >= net.land[c]) R += net.area[c] * (inflow[c] - net.land[c]);
        else {
          const double lk = lake_cell_lacks(net, c, inflow[c]);
          lack += net.area[c] * lk;
          claims.push_back({net.area[c], lk});
        }
      });
"""),
    ("""      r.giving = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        reach(c);
        give[c] = 0.0; pin[c] = 0;
        if (gives) {
          give[c] = lake_cell_lacks(net, c, inflow[c]) * (covers ? 1.0 : R / lack);
          if (S[c] < surf[c]) { if (covers) give[c] += (R - lack) / room_area; }
          else if (covers && inflow[c] < net.land[c]) pin[c] = 1;
        }
""", """      const double s = gives ? lake_sheet_rate(R, room_area, claims) : 0.0;
      r.giving = 0.0;
      group(k, r.mg, [&](const std::size_t c) {
        reach(c);
        give[c] = 0.0; pin[c] = 0;
        if (gives) {
          if (S[c] < surf[c]) give[c] = s;
          else if (inflow[c] < net.land[c]) {
            const double lk = lake_cell_lacks(net, c, inflow[c]);
            if (lk <= s) { give[c] = lk; pin[c] = 1; } else give[c] = s;
          }
        }
"""),
]
for a, b in RULE_FLAT:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
# AND NO TOLERANCE WHERE A GROUND IS COMPARED WITH A SILL (2026-12-29, branch dh-direct). The network's tolerance
# (LakeNetwork::tie, 1e-9 m) is gone: the depression hierarchy, which WTM now uses directly (common/dephier), compares
# elevations as numbers, and the extended FSM compares them the same way (wtm::FillingRule for grounds; a ground is at
# a sill if its elevation is the sill's). The frozen copy read the tolerance in four comparisons with a sill or a split
# level; they are made exact here, as text, as the present one's are.
RULE_EXACT = [
    ("""  const double      tie   = net.tie;
""", ""),
    ("""    return net.z[c] >= net.nodes[k].sill - tie ? net.land[c] : net.open[c];
""", """    return net.z[c] >= net.nodes[k].sill ? net.land[c] : net.open[c];
"""),
    ("""        uw[g + 1] = uw[g] + in_g[g] - (nd.ground_z[g] >= nd.sill - tie ? nd.ground_land[g] : nd.ground_open[g]);
""", """        uw[g + 1] = uw[g] + in_g[g] - (nd.ground_z[g] >= nd.sill ? nd.ground_land[g] : nd.ground_open[g]);
"""),
    ("""      lake_evaporated[k] += time_under * (nd.ground_z[g] >= nd.sill - tie ? nd.ground_land[g] : nd.ground_open[g]);
""", """      lake_evaporated[k] += time_under * (nd.ground_z[g] >= nd.sill ? nd.ground_land[g] : nd.ground_open[g]);
"""),
    ("""      if (balance < 0.0 && zg(k, r.mg) <= r.floor + tie) {
""", """      if (balance < 0.0 && zg(k, r.mg) <= r.floor) {
"""),
]
for a, b in RULE_EXACT:
    assert text.count(a) == 1, a
    text = text.replace(a, b)
walk = text.split("\n")
# THE NAMES OF 2026-12-26 (Andy: the lake walk is the extended FSM). The types and functions the frozen one shares
# with the present code were renamed after 122d9855; the frozen text takes the present names, as text, word for
# word, and nothing else changes.
NAMES = [(r"\bLakeNetworkResult\b", "ExtendedFsmResult"), (r"\bLakeNetwork\b", "ExtendedFsm"),
         (r"\blake_network_path_all_cells\b", "extended_fsm_stage_all_cells"), (r"\blake_network_path\b", "extended_fsm_stage"),
         (r"\blake_network_walk\b", "extended_fsm_events"), (r"\blake_network_margin\b", "extended_fsm_margin"),
         (r"\bLakePartsPipe\b", "ExtendedFsmPartsPipe"), (r"\bLakeParts\b", "ExtendedFsmParts"),
         (r"\blake_parts\b", "extended_fsm_parts"),
         # and the names of the extended FSM's events (2026-12-26, branch efsm-events: "walk" is FillSpillMerge's alone)
         (r"\bLakeWalkTiming\b", "ExtendedFsmTiming"), (r"\bLakeWalkSpace\b", "ExtendedFsmSpace"),
         (r"\bLakeWalkCheck\b", "ExtendedFsmCheck"),
         (r"\btiming->walks\b", "timing->calls"), (r"\btiming->margin_walk\b", "timing->margin_call")]
def renamed(lines):
    t = "\n".join(lines)
    for a, b in NAMES:
        t = re.sub(a, b, t)
    return t.split("\n")
memo, shed, space, walk = renamed(memo), renamed(shed), renamed(space), renamed(walk)
head = """#ifndef WTM_EXTENDED_FSM_ALL_CELLS_HPP
#define WTM_EXTENDED_FSM_ALL_CELLS_HPP

// THE EXTENDED FSM AS IT WAS BEFORE ITS MARGIN VERSION, FROZEN, FOR ONE USE ONLY: TO HOLD THE PRESENT ONE AGAINST
// (2026-12-25, branch margin-walk; benchmark/minneopa/margin_walk_design.md). Until the margin version a call of the
// extended FSM made every cell of its network at its start and went over every cell again at its end, whether or
// not a lake came near the cell. The margin version makes a cell only when a lake acts on it. This file is the
// extended FSM before that change, and it is called by the identity check alone (extended_fsm_beside,
// src/extended_fsm.hpp): it is the reference that the margin version must give to the last bit, at every call, in
// the unit cases and, with WTM_EFSM_BESIDE set, in the model.
//
// IT IS NOT EDITED BY HAND. Everything between the namespace lines is src/lake_network.hpp at commit 122d9855,
// verbatim but for seven changes of rule that the extended FSM made since: what a losing cell of the ground at a
// lake's level lacks, made up below its surface too (partition, 2026-12-25; replaced 2026-12-28 by one even sheet over
// the whole ground, a cell at its surface given it up to what it lacks there), two fixes of the water's books of
// 2026-12-24 (a67ca570: a held cell is brought to now by settle, its clock only; 53e23a75: relevel changes what a
// lake is doing only where it goes over a ground), a lump that cannot fill a ground given as one even sheet
// (2026-12-26, LakeEvenSheet), the evaporation rule of 2026-12-26 (the depth ramp gates only the deficit: the
// path is passed each cell's precipitation), and no tolerance where a ground is compared with a sill (2026-12-29:
// elevations are compared as numbers, as the depression hierarchy compares them), in four blocks: LakeStandingMemo (its
// lines 652 to 683), LakeShedding (685 to 802), LakeWalkSpace (852 to 889) and lake_network_path (947 to
// 2665), the last renamed lake_network_path_all_cells. The three
// types are copied too, because the margin version changes them and the frozen one must not change with them;
// every other type it uses (LakeNetwork, the series, LakeRulesDue, the result, the timing and the check) is the
// present one, which the margin version does not change in anything the frozen one reads. The names of
// 2026-12-26 are then put in, as text (LakeNetwork is ExtendedFsm, lake_network_path is extended_fsm_stage,
// and so on: margin_frozen_check.py, NAMES). Its comments are those of 122d9855, so they call the extended FSM
// "the walk". To see that it is still that:
//     python3 benchmark/minneopa/margin_frozen_check.py
// which makes this file again from `git show 122d9855:src/lake_network.hpp` and those changes, and compares.
//
// Included by src/extended_fsm.hpp after the types it shares, and nowhere else.

namespace wtm {
namespace all_cells {
"""
tail = """
}  // namespace all_cells
}  // namespace wtm

#endif
"""
out = head + "\n" + "\n".join(memo) + "\n\n" + "\n".join(shed) + "\n\n" + "\n".join(space) + "\n\n" + "\n".join(walk) + "\n" + tail
path = "src/extended_fsm_all_cells.hpp"
if "--write" in sys.argv:
    open(path, "w").write(out)
    print("written:", path)
else:
    same = open(path).read() == out
    print(path, "is the walk of", BASE, "with the rule changes of 2026-12-24 (a67ca570, 53e23a75), 2026-12-25 (b6eea15c), 2026-12-26 (the even sheet, the deficit ramp), 2026-12-28 (the sheet over the whole ground) and 2026-12-29 (no tolerance at a sill):", "yes" if same else "NO")
    sys.exit(0 if same else 1)

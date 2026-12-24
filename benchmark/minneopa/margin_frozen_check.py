#!/usr/bin/env python3
"""margin_frozen_check.py [--write]

THE FROZEN WALK IS STILL THE WALK OF 122d9855 (src/lake_network_all_cells.hpp; branch margin-walk, 2026-12-25).
Makes that file again from `git show 122d9855:src/lake_network.hpp`: four blocks verbatim (LakeStandingMemo,
LakeShedding, LakeWalkSpace, lake_network_path, the last renamed lake_network_path_all_cells) under a fixed head
and tail, and says whether the file in the tree is that, byte for byte. With --write it writes the file (done
once, when the check was built). Run from the repository's top."""
import subprocess, sys

BASE = "122d9855"
src = subprocess.run(["git", "show", BASE + ":src/lake_network.hpp"], capture_output=True, text=True, check=True).stdout.split("\n")
L = lambda a, b: src[a - 1:b]                                      # lines a to b of that file, 1-based, inclusive
memo, shed, space, walk = L(652, 683), L(685, 802), L(852, 889), L(947, 2665)
assert memo[0].startswith("// THE STANDING LAKES, KEPT FROM ONE WALK TO THE NEXT") and memo[-1] == "};"
assert shed[0].startswith("// WHAT A LAKE'S DRY CELLS SHED TO IT") and shed[-1] == "};"
assert space[0].startswith("// THE WALK'S ARRAYS, KEPT FROM ONE WALK TO THE NEXT") and space[-1] == "};"
assert walk[0] == "template <class Ramp>" and walk[1].startswith("inline LakeNetworkResult lake_network_path(") and walk[-1] == "}"
walk[1] = walk[1].replace("lake_network_path(", "lake_network_path_all_cells(")
head = """#ifndef WTM_LAKE_NETWORK_ALL_CELLS_HPP
#define WTM_LAKE_NETWORK_ALL_CELLS_HPP

// THE LAKE WALK AS IT WAS BEFORE THE MARGIN WALK, FROZEN, FOR ONE USE ONLY: TO HOLD THE PRESENT WALK AGAINST
// (2026-12-25, branch margin-walk; benchmark/minneopa/margin_walk_design.md). Until the margin walk a walk made
// every cell of its network at its start and went over every cell again at its end, whether or not a lake came
// near the cell. The margin walk makes a cell only when a lake acts on it. This file is the walk before that
// change, and it is called by the identity check alone (lake_walk_beside, src/lake_network.hpp): it is the
// reference that the margin walk must give to the last bit, at every walk, in the unit cases and, with
// WTM_WALK_BESIDE set, in the model.
//
// IT IS NOT EDITED. Everything between the namespace lines is src/lake_network.hpp at commit 122d9855,
// verbatim, in four blocks: LakeStandingMemo (its lines 652 to 683), LakeShedding (685 to 802), LakeWalkSpace
// (852 to 889) and lake_network_path (947 to 2665), the last renamed lake_network_path_all_cells. The three
// types are copied too, because the margin walk changes them and the frozen walk must not change with them;
// every other type it uses (LakeNetwork, the series, LakeRulesDue, the result, the timing and the check) is the
// present one, which the margin walk does not change in anything the frozen walk reads. To see that it is
// still verbatim:
//     python3 benchmark/minneopa/margin_frozen_check.py
// which makes this file again from `git show 122d9855:src/lake_network.hpp` and compares.
//
// Included by src/lake_network.hpp after the types it shares, and nowhere else.

namespace wtm {
namespace all_cells {
"""
tail = """
}  // namespace all_cells
}  // namespace wtm

#endif
"""
out = head + "\n" + "\n".join(memo) + "\n\n" + "\n".join(shed) + "\n\n" + "\n".join(space) + "\n\n" + "\n".join(walk) + "\n" + tail
path = "src/lake_network_all_cells.hpp"
if "--write" in sys.argv:
    open(path, "w").write(out)
    print("written:", path)
else:
    same = open(path).read() == out
    print(path, "is the walk of", BASE, "verbatim:", "yes" if same else "NO")
    sys.exit(0 if same else 1)

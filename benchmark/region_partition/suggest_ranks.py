#!/usr/bin/env python3
"""HOW MANY RANKS FOR A DOMAIN, BEFORE RUNNING IT, from its land cells and its depression hierarchy alone (2026-12-25;
Andy: "how many cells and/or DH levels are needed before an extra rank no longer helps?" and "Create a ratio or
somesuch to be able to use the domain's cells and DH to tell us how many ranks would be best").

THE RATIO. Per evaluation of the residual, from what hierarchy_export.x writes (land cells, lake cells, units, their
lakes, the overflow links):
  W  the whole residual work of one rank: land cells x c_land + lake cells x (c_in + c_setup + c_out) + the units' work
  P  the part a rank does before its extended FSM can start, all ranks together: land cells x c_land + lake cells x (c_in +
     c_setup); with K ranks the head of the chain has P / K of it
  C  the longest overflow chain's work: the sum of its units' work (the chain is the path of most unit work through
     the units' overflow links, its units run one after another whatever the rank count)
  a unit's work: c_lake x lakes + c_lake2 x lakes^2 + c_flux x up_water (lakes: the unit's nodes; up_water: P - ET,
     m/yr, summed over the land cells of the unit and of every unit upstream of it in the overflow forest, which is
     up_land, those cells, times P - ET averaged over them)
  T(K) ~ max(W / K, P / K + C), so:
  K_bind   = (W - P) / C   the rank count at which the chain starts to set the time (below it, ranks pay off fully)
  K_useful = 4 P / C       the rank count past which doubling gains under 10 % (P / (2K) < 0.1 (P / K + C))
The constants (c_*) are fitted on four runs (two landscapes, three climates) and are A PROPOSAL; they are printed with their source (below, THE
GUESS).

For each rank count K the landscape is cut as partition.py cuts it (regions(), slack 0.05, split 0.5) and an
evaluation is modeled with evaluation_pipe (the extended FSM as a pipe, --priority). Printed per K: the predicted time
(seconds per evaluation, the latest rank done), the speedup over one rank, the parallel efficiency, the land cells per
rank, and the floor t0 + chain (the head rank's own part before its extended FSM plus the longest chain of unit work). Then:
  THE KNEE (A PROPOSAL): the smallest K at which doubling the ranks gains less than 10 % of the predicted time.
  THE CHAIN: the longest path of unit work through the overflow (bottom_level), its units, its lakes (nodes), the
             deepest merge tree among its units (depth in the depression hierarchy, leaf to unit top), and the rank
             crossings along it at the knee.
  THE RULE: T(K) ~ max(W / K, P / K + C), W the whole residual work of one rank, P the part of it a rank does
             before its extended FSM (cells, lake fields in, and the extended FSM's own setup), C the chain.
             Doubling past K gains P / (2 K), so it gains less than 10 % once K > 4 P / C: K_useful ~ 4 P / C.

THE CURVE. The same terms, rank count by rank count, from partition.py's own cut (regions()) and its model of an
evaluation with the extended FSM as a pipe (evaluation_pipe), so the rule can be read against the model. A unit's work is the
guess below; with --unitwork of a one-rank run of THIS landscape (EFSMUNIT, RANKTIME lines; UNITWORK in runs before 2026-12-26) its measured seconds are
used instead.

THE GUESS, WITHOUT A RUN (2026-12-26; fit_unit_cost.py, Agate jobs 11228353 and 11246649). The constants are fitted
on the units of four one-rank runs of build 962871db to equilibrium, pooled: the DEM watershed (2834 units) with the
inputs' climate (job 11217093, P - ET 0.2503 m/yr), with P - ET halved and doubled (jobs 11245494 and 11245495: the
precipitation raster rewritten as ET + f (P - ET), f 0.5 and 2, the evaporation raster and the model's evaporation
untouched), and the HUC-10 (job 11227061, 2393 units, P - ET 0.2503); the cell constants are the four runs' mean.
A unit's seconds follow its lakes alone poorly across landscapes (c_lake fitted on the HUC-10 3.29e-6 s, on the DEM
watershed 5.57e-6): the DEM watershed holds one unit of 483 lakes (3.573 ms of its 8.047 ms chain), and a unit's work
grows faster than its lakes (the lakes^2 term) and with the water that passes through it. That water is up_water;
until 2026-12-26 it was up_land, the land alone, which held only at the one climate it was fitted on. Each prediction
below over the tool on the measured EFSMUNIT, for the run left out of the fit (chain C; curve at 8, 16, 32 ranks):
                                          up_water (shipped)            up_land (before)
  P - ET doubled, from the other three    0.871  0.859 0.880 0.881      0.657  0.762 0.749 0.725
  P - ET halved, from the other three     1.009  0.996 0.984 1.002      1.206  1.068 1.086 1.130
  DEM inputs' climate, from the others    1.138  1.109 1.101 1.129      1.200  1.133 1.134 1.170
  HUC-10, from the three DEM runs         0.963  1.051 1.039 1.000      1.020  1.064 1.060 1.031
  and the guess shipped before (up_land, fitted on the two runs at the inputs' climate) on P - ET doubled: 0.656,
  0.750, 0.740, 0.718. Neither form follows the water fully: with P - ET halved the DEM watershed's chain is unchanged
  (8.020 ms against 8.047), with it doubled it is 1.51 times (12.158 ms), and the per-lake terms rise with it as well.
  Between landscapes at one climate (job 11228353, up_land, which is up_water rescaled there): fitted on the HUC-10
  and applied to the DEM watershed 0.882, 0.979, 0.951, 0.922; the reverse 0.899, 0.968, 0.960, 0.930. The first
  guess (lakes alone, one run, job 11190978) on the DEM watershed: 0.346, 0.575, 0.507, 0.443.
Against the runs on 8 and 16 ranks of the DEM watershed (job 11217093, the slowest rank's residual) the pooled guess
gives 1.075 and 0.949 (the tool on the measured EFSMUNIT: 0.994 and 0.888). Two landscapes, three climates, one
build, one node type: the fit is A PROPOSAL, and a one-rank run's EFSMUNIT (--unitwork) remains the better source.
P - ET comes from --climate PRECIP_TIF EVAP_TIF (the inputs' rasters, precipitation less evaporation); without it the
guess uses PET_DEFAULT, the fitted runs' inputs' value, and says so.
A SHORT RUN instead (unitwork_difference.py, job 11227604): its first step, from a saturated start, carries a chain
5.7 (HUC-10) to 8.7 (DEM) times the full run's, and no factor transfers between the two. Taking the first step out (a
longer run's UNITWORK less a 1-step run's; the runs take the same steps), the chain of steps 2 to 4 over that of the
full run less its first step (the target for a long run, where the first step's share vanishes) is 1.21 on the HUC-10
and 2.08 on the DEM watershed (its 483-lake unit still busy: 8.708 ms an evaluation, against 1.610 after step 22);
steps 5 to 22 over the full run's steps 22 on: 1.02 and 0.92 (the DEM watershed's full run on another node).

Usage:
  python3 suggest_ranks.py --network DIR --mask TIF [--unitwork OUT | --climate PRECIP_TIF EVAP_TIF]
                           [--ranks 1 2 4 ...] [--priority lakes]
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partition as P  # noqa: E402

KNEE_GAIN = 0.10   # PROPOSAL: doubling the ranks must gain at least this share of the time

# THE CONSTANTS, seconds per evaluation of the residual (THE GUESS in the header; fit_unit_cost.py --fitset
# all4=dem+dem050+dem200+huc10new, Agate job 11246649). The cell constants are the mean of the four one-rank runs'
# RANKTIME parts, by land or lake cell:
#   DEM watershed, job 11217093 list_n1_r1: land 1.0990e-07, lake_in 1.3688e-08, efsm setup 9.4139e-08, out 1.6720e-08
#   the same, P - ET halved, job 11245494:  land 1.1411e-07, lake_in 1.7427e-08, efsm setup 1.0224e-07, out 1.8233e-08
#   the same, P - ET doubled, job 11245495: land 1.1337e-07, lake_in 1.9391e-08, efsm setup 1.1498e-07, out 1.9479e-08
#   HUC-10, job 11227061 short_157680000000s: land 1.1235e-07, lake_in 1.4432e-08, efsm setup 9.3057e-08, out 1.7728e-08
# (job 11190978's, build 1ae335bd, were 8.7151e-08, 1.0540e-08, 4.9890e-08, 1.3254e-08). A PROPOSAL: two landscapes,
# three climates, one build (962871db), one node type.
SOURCE = ("Agate jobs 11217093, 11245494, 11245495 and 11227061 (Minneopa DEM watershed at three P - ET and HUC-10, "
          "30 m, one rank each, build 962871db), pooled by fit_unit_cost.py, job 11246649")
C_LAND = 1.1243e-07     # the pass over a land cell (RANKTIME cells)
C_IN = 1.6234e-08       # bringing a lake cell's fields to the extended FSM (lake_in)
C_SETUP = 1.0110e-07    # the extended FSM outside the units' own seconds, by lake cell
C_OUT = 1.8040e-08      # the answers back and the lake cells' residuals (lake_out, lake_resid)
OUT_SHARE = 0.371       # of C_OUT, lake_out (the rest lake_resid)
C_LAKE = 1.917540e-06   # a unit's own seconds: C_LAKE x lakes
C_LAKE2 = 1.454305e-08  #   + C_LAKE2 x lakes^2
C_FLUX = 1.952147e-10   #   + C_FLUX x up_water (P - ET, m/yr, summed over the land cells of the unit and upstream)
PET_DEFAULT = 0.2503    # m/yr, P - ET where --climate is not given: the fitted runs' inputs' (P 0.891, ET 0.6407402)


def guess_unit_seconds(L, pet=None):
    """A unit's seconds per evaluation from the hierarchy alone (THE GUESS), by unit of partition.build's L; `pet` is
    P - ET by cell (m/yr), PET_DEFAULT everywhere when None."""
    from fit_unit_cost import up_land
    lakes = np.array([u["nodes"] for u in L["units"]], dtype=float)
    water = up_land(L, np.full(L["land"].shape, PET_DEFAULT) if pet is None else pet)
    return C_LAKE * lakes + C_LAKE2 * lakes ** 2 + C_FLUX * water


def constants_unitwork(network, mask, path, climate=None):
    """A one-rank EFSMUNIT file for `network` from the constants alone (evaluations = 1, so times are per evaluation):
    a unit's seconds guess_unit_seconds (with `climate`, (PRECIP_TIF, EVAP_TIF), its P - ET); the RANKTIME parts from
    the land and lake cells."""
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=network, mask=mask, unitwork=None, name="guess"))
    from fit_unit_cost import read_pet
    pet = read_pet(L, *climate) if climate else None
    units = L["units"]
    land = int(L["land"].sum())
    lake_cells = sum(u["cells"] for u in units)
    sec = guess_unit_seconds(L, pet)
    with open(path, "w") as f:
        for u, s in zip(units, sec):
            f.write(f"EFSMUNIT rank=0 unit={u['onerank']} level=0 lakes={u['nodes']} leaves={u['leaves']} cells={u['cells']} "
                    f"turns=0 events=0 seconds={s:.12f} shed_writes=0\n")
        f.write(f"RANKTIME rank=0 of=1 evaluations=1 residual=0 cells={C_LAND * land:.12f} "
                f"lake_in={C_IN * lake_cells:.12f} efsm={sec.sum() + C_SETUP * lake_cells:.12f} exchange=0 "
                f"lake_out={C_OUT * lake_cells * OUT_SHARE:.12f} lake_resid={C_OUT * lake_cells * (1 - OUT_SHARE):.12f} "
                f"damping_wait=0 rest=0 lake_units={len(units)} lake_cells={lake_cells} grid_cells={L['nx'] * L['ny']} "
                f"land_cells={land}\n")


def rule(W, Pre, C):
    """THE RULE in one place: T(K) ~ max(W / K, P / K + C). Returns (K_bind, K_useful, T): the rank count at which the
    chain starts to set the time, the one past which doubling gains under KNEE_GAIN, and the time as a function of K."""
    k_bind = (W - Pre) / C
    k_useful = (1 - 2 * KNEE_GAIN) * Pre / (2 * KNEE_GAIN * C)   # P / (2K) = KNEE_GAIN (P / K + C); 4 P / C at 10 %
    return k_bind, k_useful, (lambda K: max(W / K, Pre / K + C))


def chain_path(L, weight):
    """The units of the longest chain by `weight`, upstream first."""
    nl = L["nunits"]
    bl = P.bottom_level(L, weight)
    lf, lt = L["link_from"], L["link_to"]
    outs = [[] for _ in range(nl)]
    for f, t in set(zip(lf.tolist(), lt.tolist())):
        if f < nl and t < nl and f != t:
            outs[f].append(t)
    u = int(np.argmax(bl))
    path = [u]
    while outs[u]:
        u = max(outs[u], key=lambda v: bl[v])
        path.append(u)
    return path


def merge_depth(L, u):
    """The deepest leaf under unit u's top node, in parent steps (depth in the depression hierarchy)."""
    nodes = L["nodes"]
    unit, parent = nodes["unit"], nodes["parent"]
    best = 0
    for k in np.flatnonzero(unit == u):
        d, j = 0, k
        while parent[j] >= 0 and unit[parent[j]] == u:
            j = parent[j]; d += 1
        best = max(best, d)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--unitwork", help="a one-rank run of THIS landscape with output.trace.timing (else the constants)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    ap.add_argument("--priority", choices=P.PRIORITIES, default="lakes")
    ap.add_argument("--name", default="landscape")
    ap.add_argument("--climate", nargs=2, metavar=("PRECIP_TIF", "EVAP_TIF"),
                    help="the inputs' precipitation and evaporation rasters, for the guess's P - ET (else PET_DEFAULT)")
    args = ap.parse_args(argv)
    uw = args.unitwork
    if not uw:
        import tempfile
        uw = os.path.join(tempfile.mkdtemp(), "unitwork.txt")
        constants_unitwork(args.network, args.mask, uw, args.climate)
        print(f"work: from the hierarchy and the constants of {SOURCE} (PROPOSAL), seconds per evaluation: land cell "
              f"{C_LAND:.4e}, lake cell {C_IN:.4e} in + {C_SETUP:.4e} efsm setup + {C_OUT:.4e} out, a unit "
              f"{C_LAKE:.4e} x lakes + {C_LAKE2:.4e} x lakes^2 + {C_FLUX:.4e} x (P - ET, m/yr) summed over the land "
              f"cells of the unit and upstream; P - ET "
              + (f"from {args.climate[0]} less {args.climate[1]}" if args.climate else
                 f"not given (--climate): {PET_DEFAULT} m/yr everywhere, the fitted runs' value"))
    else:
        print(f"work: the one-rank run {uw} (EFSMUNIT seconds by unit)")
    with contextlib.redirect_stdout(io.StringIO()):
        L = P.build(argparse.Namespace(network=args.network, mask=args.mask, unitwork=uw, name=args.name))
    o = L["onerank"]
    E = o["evaluations"]
    sec = L["chain_w"]
    land = int(L["land"].sum())
    Pre = o["cells"] + o["lake_in"] + (o["efsm"] - sec.sum())
    path = chain_path(L, sec)
    C = float(sec[path].sum())
    W = o["cells"] + o["lake_in"] + o["efsm"] + o["lake_out"] + o["lake_resid"]
    print(f"{args.name}: land cells {land}, lake cells {int(L['lake_cell'].sum())}, units {L['nunits']}; per evaluation "
          f"({E:.0f} evaluations): whole residual work W {1e3 * W / E:.3f} ms, before the units P {1e3 * Pre / E:.3f} ms, "
          f"chain C {1e3 * C / E:.3f} ms")
    lakes = np.array([r["nodes"] for r in L["units"]])
    print(f"CHAIN units {len(path)}, lakes {int(lakes[path].sum())}, deepest merge tree among them "
          f"{max(merge_depth(L, u) for u in path)} parent steps, its largest unit {float(sec[path].max()) / E * 1e3:.3f} ms")
    k_bind, k_useful, rule_t = rule(W, Pre, C)
    print(f"RATIO W / C = {W / C:.1f}; P / C = {Pre / C:.1f}")
    print(f"RULE the chain starts to set the time at K_bind = (W - P) / C = {k_bind:.1f} ranks "
          f"({land / k_bind:.0f} land cells per rank); doubling gains under 10 % past K_useful = 4 P / C = "
          f"{k_useful:.1f} ranks ({land / k_useful:.0f} land cells per rank)")
    print("CURVE     K  predicted_ms  speedup  efficiency  land/rank  floor_ms  rule_ms  crossings_on_chain")
    T = {}
    for K in args.ranks:
        if K == 1:
            co = np.where(L["land"], 0, -1)
            uo = np.zeros(L["nall"], dtype=np.int64)
        else:
            uo, co, *_ = P.regions(L, K, 0.05, 0.5)
        lo = P.lake_owner_by_cells(L, K, co)
        ev = P.evaluation_pipe(L, K, lo, co, args.priority)
        T[K] = float(ev["done"].max())
        floor = max(ev["t0"][lo[u]] + b for u, b in enumerate(P.bottom_level(L, sec)))
        cross = sum(lo[a] != lo[b] for a, b in zip(path[:-1], path[1:]))
        rule_k = rule_t(K)
        print(f"CURVE {K:5d} {1e3 * T[K] / E:12.3f} {T[min(T)] / T[K]:8.2f} {T[min(T)] / T[K] / K:11.3f} {land / K:10.0f} "
              f"{1e3 * floor / E:9.3f} {1e3 * rule_k / E:8.3f} {cross:6d}")
    ks = sorted(T)
    knee = next((k for k in ks if 2 * k in T and (T[k] - T[2 * k]) / T[k] < KNEE_GAIN), None)
    print(f"KNEE (doubling gains < {100 * KNEE_GAIN:.0f} %, a proposal): "
          + (f"{knee} ranks, {land / knee:.0f} land cells per rank" if knee else "not reached in the counts given"))


if __name__ == "__main__":
    main()

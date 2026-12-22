#!/usr/bin/env python3
"""A cell-by-cell ledger of one call of the lake evaporation solve, from the LAKECELL probe lines.
Usage: ledger.py <stderr of a probed run> [call number, default the last]"""
import collections, sys
rows = []
for l in open(sys.argv[1], errors="replace"):
    if l.startswith("LAKECELL"):
        try: rows.append({k: float(v) for k, v in (x.split("=") for x in l.split()[1:])})
        except ValueError: pass
calls = sorted({int(r["call"]) for r in rows})
call = int(sys.argv[2]) if len(sys.argv) > 2 else calls[-1]
rs = [r for r in rows if int(r["call"]) == call]
r0 = rs[0]
def state(r):
    if r["eq_rate"] <= r["land"] * (1 + 1e-12): return "dry"
    if r["eq_rate"] >= r["open"] * (1 - 1e-12): return "wet"
    return "edge"
groups = collections.defaultdict(list)
for r in rs: groups[round(r["z"], 6)].append(r)
A = lambda g: sum(r["area"] for r in g)
vol = lambda g, key: sum(r[key] * r["area"] for r in g)
print(f"source: {sys.argv[1]}, call {call} of {calls[-1]} (step {int(r0['step'])}), {len(rs)} candidate cells")
print(f"step length {r0['dt_yr']:.4f} yr; open-water evaporation {r0['open']:.4f} m per step; land evaporation {r0['land']:.4f} m per step; extinction depth {r0['d_ext']:.1f} m; porosity {r0['por']:.2f}")
print()
print("COLUMNS (every depth is m of water over the step; one row per ground elevation, cells of one elevation behave alike)")
print("  z         ground elevation of the cells, m")
print("  n         number of cells at that elevation")
print("  table     water table the pass just solved, m above the ground (positive = standing water); mean over the row")
print("  standing  standing water on the cell from that table, m (0 if the table is below ground)")
print("  owed      water the routing assigned to the cell that no solve has delivered yet, m")
print("  charged   evaporation the pass just solved had charged the cell, m (it is handed back to the lake's budget)")
print("  BUDGET    standing + owed + charged: what the cell brings to its lake, m")
print("  pore      empty pore space under the cell, m of water; charged to the lake only if the lake reaches the cell")
print("  RATE      evaporation the lake equation gives the cell, m")
print("  state     wet = open-water rate; edge = partial rate (the lake level sits on this elevation); dry = land rate")
print("  frac      where RATE lies between the land rate (0) and the open-water rate (1)")
print("  A(w)      the depth ramp on land evaporation at the cell's table (1 at the surface, 0 at the extinction depth)")
print("  final     what the cell is finally charged: RATE if wet or edge, land rate x A(w) if dry")
print()
hdr = f"{'z':>9} {'n':>3} {'table':>10} {'standing':>9} {'owed':>10} {'charged':>8} {'BUDGET':>8} {'pore':>7} {'RATE':>7} {'state':>5} {'frac':>6} {'A(w)':>5} {'final':>7}"
print(hdr); print("-" * len(hdr))
mean = lambda g, key: sum(r[key] * r["area"] for r in g) / A(g)
for z in sorted(groups):
    g = groups[z]; st = {state(r) for r in g}
    frac = (mean(g, "eq_rate") - mean(g, "land")) / (mean(g, "open") - mean(g, "land"))
    standing = sum(max(0.0, r["wtd"]) * r["area"] for r in g) / A(g)
    print(f"{z:9.3f} {len(g):3d} {mean(g,'wtd'):10.4f} {standing:9.4f} {mean(g,'owed'):10.2e} {mean(g,'charged'):8.4f} {mean(g,'budget'):8.4f} {mean(g,'deficit'):7.4f} "
          f"{mean(g,'eq_rate'):7.4f} {'/'.join(sorted(st)):>5} {frac:6.3f} {mean(g,'ramp'):5.3f} {mean(g,'final_rate'):7.4f}")
wet = [r for r in rs if state(r) == "wet"]; edge = [r for r in rs if state(r) == "edge"]; dry = [r for r in rs if state(r) == "dry"]
print()
print("THE LAKE'S BUDGET FOR THE STEP, as volumes (m^3). All candidate cells are treated here as one lake.")
B = vol(rs, "budget"); E_eq = vol(rs, "eq_rate"); E_fin = vol(rs, "final_rate")
pore_filled = vol(wet + edge, "deficit")
left = B - E_eq - pore_filled
print(f"  budget brought by the cells                        {B: .6e}")
print(f"    of which standing water                          {sum(max(0.0, r['wtd']) * r['area'] for r in rs): .6e}")
print(f"    of which owed                                    {vol(rs, 'owed'): .6e}")
print(f"    of which evaporation handed back                 {vol(rs, 'charged'): .6e}")
print(f"  evaporation by the lake equation (RATE)            {E_eq: .6e}")
print(f"    wet cells ({len(wet):3d}) at the open-water rate            {vol(wet, 'eq_rate'): .6e}")
print(f"    edge cells ({len(edge):3d}) at a partial rate                {vol(edge, 'eq_rate'): .6e}")
print(f"    dry cells ({len(dry):3d}) at the full land rate              {vol(dry, 'eq_rate'): .6e}")
print(f"  pore space filled under wet and edge cells         {pore_filled: .6e}")
print(f"  left as standing water = budget - evaporation - pore {left: .6e}")
if wet:
    h = (left + sum(r["z"] * r["area"] for r in wet)) / A(wet)
    print(f"  the level at which the wet cells hold that water   {h:.6f} m   (= (left + sum z a) / sum a over the wet cells)")
    if edge: print(f"  elevation of the edge cells                        {min(r['z'] for r in edge):.6f} to {max(r['z'] for r in edge):.6f} m")
    print(f"  lake surface in the routing's record (z + stage)   {min(r['z'] + r['stage'] for r in wet):.6f} to {max(r['z'] + r['stage'] for r in wet):.6f} m over the wet cells")
print()
print("WHAT IS FINALLY CHARGED against what the equation budgeted")
print(f"  evaporation finally charged (final)                {E_fin: .6e}")
print(f"  budgeted by the equation and not charged           {E_eq - E_fin: .6e}   (dry cells: land rate x (1 - A(w)))")
print(f"  as a share of the evaporation                      {(E_eq - E_fin) / E_eq if E_eq else 0: .3e}")
if edge:
    e = edge[0]
    print()
    print("ONE EDGE CELL, in full")
    print(f"  row {int(e['j'])}, column {int(e['i'])}: ground {e['z']:.4f} m, table {e['wtd']:.3e} m above ground, routing's ceiling {e['stage']:.3e} m")
    print(f"  charged by the pass {e['charged']:.6f} m; given by the lake equation {e['eq_rate']:.6f} m")
    print(f"  = land {e['land']:.4f} + {(e['eq_rate'] - e['land']) / (e['open'] - e['land']):.4f} x (open {e['open']:.4f} - land {e['land']:.4f})")

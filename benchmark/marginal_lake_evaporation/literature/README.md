# Breadth-first literature search, 2026-12-18

Andy asked for a broad search before going deep: any problem that is MATHEMATICALLY compatible with
ours, in any field. Four search agents were given the same written scenario (`SCENARIO.md`) and one
angle each. Their files are here as they wrote them.

| file | angle | methods |
|---|---|---|
| `01_coupling_acceleration.md` | speeding up an exchange between two solvers | 16 |
| `02_switch_sliding_complementarity.md` | a right-hand side that switches; sliding on the switch | 15 |
| `03_group_unknowns_and_partial_cells.md` | a group of cells that acts as one unknown; partly wet cells | 15 |
| `04_wildcard_analogs.md` | restatements of the problem in unrelated fields | 13 |

READ THESE AS LEADS, NOT AS FINDINGS. Every agent reports that it confirmed its references from
search results and abstracts only and opened no paper in full; unconfirmed details are marked
UNVERIFIED in each file. The mappings of each method onto our problem are the agents' own reasoning
and none has been run. Nothing here has been checked by Andy or by a second reading.

All four, independently, put the same idea first: one small equation per lake for the lake's level,
with the high evaporation rate on the wet area and the low rate elsewhere, solved by walking the
lake's cells in order of elevation. Two of them also computed, from the scenario's own numbers, that
the sharing of a change across the lake (a factor 1 - 8/32 = 0.75 per pass) does not account for
the measured rates (0.87, 0.83, 0.98, 0.96), so a fixed scaling of the correction is unlikely to be
enough by itself.

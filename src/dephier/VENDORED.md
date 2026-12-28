# The depression hierarchy, vendored

The seven headers in this folder are a copy, byte for byte, of the depression hierarchy repository's
`include/dephier/` at one commit. WTM builds every depression hierarchy it makes with them: the network of the
fully coupled model's cells, and the raster of `model: sequentially_coupled` as a network of its cells (`src/network_of_cells.hpp`).

| | |
|---|---|
| repository | Barnes2019-DepressionHierarchy (the MNiMORPH fork; Andy Wickert's checkout `~/dataanalysis/Barnes2019-DepressionHierarchy`) |
| branch | `network-hierarchy` |
| commit | `114326d154b14ed5e54539642306e69a467790a4` ("Cells of equal elevation: those the flood has reached before pits it has not, so a flat makes no depression without depth"; see FLAT_ORDER_REPORT.md there) |
| copied | 2026-12-26 (first at `897297e` the same day; again at `114326d` for the order of equal-elevation cells, `flood_order.hpp`) |
| files | `dephier.hpp`, `flood_order.hpp`, `network_hierarchy.hpp`, `network_of_cells.hpp`, `sill.hpp`, `radix_heap.hpp`, `DisjointDenseIntSet.hpp` (`handle_edge.hpp` is not included by any of them, and is not copied) |

**Local edits are forbidden.** A change goes upstream first, into that repository with its tests, and comes here as
a new copy of all the files at the new commit, with this table updated. WTM's own meanings (the kinds of exit, its
record of a depression, the hint about outlets and closed outlines) live in WTM's adapter, `src/network_hierarchy.hpp`
and `src/network_of_cells.hpp`, and nowhere in this folder.

What the copy holds, and the rule it follows, are in that repository's `NETWORK_HIERARCHY_REPORT.md`: a full
depression spills over its lowest sill and, where sills tie, toward the lower ground beyond, then by cell number,
whatever box the terrain was cut out with. Cells of one elevation are taken in the order of `flood_order.hpp`
(that repository's `FLAT_ORDER_REPORT.md`): exits, then cells the flood has reached (from the highest ground first),
then ocean cells, then pits it has not reached, by cell number among what is still equal; so no depression is without
depth.

## The check that the copy is unedited

```
cd src/dephier && sha256sum -c <<'EOF'
3e8a038e5d2edf3b6c9431dd08966688ceabdf64c075b379eec1739a3024023d  dephier.hpp
1267d659b8b749a1fc8e2acc013836a1b3e26a558c9f8e3f99dbc4ae29045965  flood_order.hpp
f9992e8726fef7727bd2bddcfc131073ff237def59068c8518722247b59ca907  network_hierarchy.hpp
01479e96fe452ba4e67b7a38da1102edd8c2a7e9b04d95632d5da317f0c9ca18  network_of_cells.hpp
3e037514701afa47dbad25538e6cbf3fda3f9ec97d6fbd15235432a19b982f0e  sill.hpp
13e7297896b22ead440a69fdc8cbffb0c4e0d2e5739c206463ebfdefaf6351fa  radix_heap.hpp
1d6204578db22b79a42cda393b39231930547c7291001a1162636643a203d8c6  DisjointDenseIntSet.hpp
EOF
```

The sums are those of the files at that commit (`git show 114326d:include/dephier/<file> | sha256sum` in that
repository gives the same).

## What it replaced

`src/dephier.hpp` (a copy of richdem's `depression_hierarchy.hpp`, forked 2022-05-14 at richdem `0ffc4c2`, with WTM's
own additions), `src/radix_heap.hpp` and `src/DisjointDenseIntSet.hpp`. WTM's additions went to these places:

| WTM's addition to the old copy | now |
|---|---|
| area-weighted volumes (`CalculateMarginalVolumes` with `cell_area`) | `CalculateNetworkVolumes`, here, for every network; the raster gets them as a network |
| `dep_area`, `my_cells` on `Depression` | `NetworkDepression`, here |
| `final_label` | `NetworkHierarchy::final_label`, here |
| `wtd_vol`, `wtd_only`, `is_full` on `Depression` | `wtm::Depression`, derived from `NetworkDepression` (`src/network_hierarchy.hpp`) |
| `BuildHierarchyFromOutlets` | `ConstructHierarchy`, here |
| the network flood (`wtm::hierarchy_of_network`, `src/network_hierarchy.hpp`) | `GetNetworkDepressionHierarchy`, here; WTM's adapter keeps the name |

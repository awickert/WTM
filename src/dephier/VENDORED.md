# The depression hierarchy, vendored

The six headers in this folder are a copy, byte for byte, of the depression hierarchy repository's
`include/dephier/` at one commit. WTM builds every depression hierarchy it makes with them: the network of the
integrated model's cells, and the raster of `model: separate` as a network of its cells (`src/network_of_cells.hpp`).

| | |
|---|---|
| repository | Barnes2019-DepressionHierarchy (the MNiMORPH fork; Andy Wickert's checkout `~/dataanalysis/Barnes2019-DepressionHierarchy`) |
| branch | `network-hierarchy` |
| commit | `897297e0e2a4e158ad91b37653268d357a5dc062` ("NETWORK_HIERARCHY_REPORT: Andy confirms the five choices; WTM vendors a pinned copy") |
| copied | 2026-12-26 |
| files | `dephier.hpp`, `network_hierarchy.hpp`, `network_of_cells.hpp`, `sill.hpp`, `radix_heap.hpp`, `DisjointDenseIntSet.hpp` (`handle_edge.hpp` is not included by any of them, and is not copied) |

**Local edits are forbidden.** A change goes upstream first, into that repository with its tests, and comes here as
a new copy of all six files at the new commit, with this table updated. WTM's own meanings (the kinds of exit, its
record of a depression, the hint about outlets and closed outlines) live in WTM's adapter, `src/network_hierarchy.hpp`
and `src/network_of_cells.hpp`, and nowhere in this folder.

What the copy holds, and the rule it follows, are in that repository's `NETWORK_HIERARCHY_REPORT.md`: a full
depression spills over its lowest sill and, where sills tie, toward the lower ground beyond, then by cell number,
whatever box the terrain was cut out with.

## The check that the copy is unedited

```
cd src/dephier && sha256sum -c <<'EOF'
ca9f0dbabf53b8cc34e2a98a47f94b8501a9e1a913bb7c1096a23eee0102da45  dephier.hpp
76f21e11e51f4d0eb17bc6673697b3865d9932d8df41b9cf1df47e57eed1989d  network_hierarchy.hpp
01479e96fe452ba4e67b7a38da1102edd8c2a7e9b04d95632d5da317f0c9ca18  network_of_cells.hpp
3e037514701afa47dbad25538e6cbf3fda3f9ec97d6fbd15235432a19b982f0e  sill.hpp
e0ef40c33dc978f181f2511fad044a34a7b9a018ab576adb4e05b09ae06e8fe6  radix_heap.hpp
1d6204578db22b79a42cda393b39231930547c7291001a1162636643a203d8c6  DisjointDenseIntSet.hpp
EOF
```

The sums are those of the files at that commit (`git show 897297e:include/dephier/<file> | sha256sum` in that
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

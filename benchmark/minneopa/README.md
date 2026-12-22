# Minneopa Creek HUC-10

The updated model (`routing: in_solve`) on the Minneopa Creek watershed (HUC-10 0702000709, Blue Earth
County, Minnesota), from the 1 m lidar, to equilibrium. Set up 2026-12-22 as a test useful for Uma
Ashrani's doctoral work.

- `make_inputs.py <cells per degree>`: stitches the twelve USGS 3DEP 1 m tiles and averages them onto a
  latitude-longitude grid (the model takes no other), masks to the HUC-10, writes uniform climate from
  the ERA5 reanalysis. Its header says what is data and what is not. `3600` gives about 30 m cells,
  `10800` about 10 m.
- `make_config.sh`: the run's configuration, from `benchmark/red_lakes/config.yaml`.
- `results.txt`: the 30 m run to equilibrium, the settled water table, and what was found about a
  saturated start.

The tiles, the boundary and the runs are in `/home/awickert/models/WTM-data/minneopa/`, outside the
repository (3.4 GB of tiles).

Not done: the 10 m and 3 m grids; culverts and bridges cut through the lidar surface; ground
properties from data.

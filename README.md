[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4265369.svg)](https://doi.org/10.5281/zenodo.4265369)

# The Water Table Model (WTM)

***This model combines groundwater flow and dynamic lake simulation to output the elevation of the water table relative to the land surface at a given time.***

The model is intended for determining the depth or elevation of the water table, given a certain topography and set of climate inputs. Water table can be below ground (groundwater) or above ground (lake surfaces).

## This fork

This is the development line of [awickert/WTM](https://github.com/awickert/WTM). It is not a release. The released model is version 2.0.1, at [KCallaghan/WTM](https://github.com/KCallaghan/WTM).

Since v2.0.1:

1. Groundwater and lakes are one solve. Each lake fills, spills, merges, splits, and evaporates inside the groundwater solve as the water table moves.
2. Time stepping is second order (TR-BDF2), with a step length that the model can choose for itself.
3. The lakes, like the groundwater, are computed in parallel across MPI ranks.
4. The water budget is kept at every step and reported.

Results differ from those of v2.0.1, and the differences are not yet all accounted for (see `benchmark/minneopa/results.txt`, section 21). [`CHANGELOG.md`](CHANGELOG.md) holds every change.

This code has not been tested on Windows and may only work on Unix-based systems.

Please contact us if you have questions or suggestions!

## How it works

The groundwater component moves water cell-to-cell by solving the 2D groundwater flow equation for a heterogeneous, horizontally isotropic medium. It uses PETSc's SNES component to do so. The model is structured with a single layer of vertically integrated hydraulic conductivity.

The dynamic lake component was collaboratively written by R Barnes and KL Callaghan. It works by creating a hierarchy of depressions for the topography. For more details on the depression hierarchy, see:

**Barnes, R, Callaghan, KL, and Wickert, AD, (2020), [Computing water flow through complex landscapes, Part 2: Finding hierarchies in depressions and morphological segmentations](https://esurf.copernicus.org/articles/8/431/2020/), *Earth Surf. Dynam.*, doi:10.5194/esurf-8-431-2020**

In v2.0.1, Fill-Spill-Merge moved water across the land surface between groundwater solves, filling depressions and spilling from one depression into another:

**Barnes, R, Callaghan, KL, and Wickert, AD, (2020), [Computing water flow through complex landscapes, Part 3: Fill-Spill-Merge: Flow routing in depression hierarchies](https://esurf.copernicus.org/preprints/esurf-2020-31/), *Earth Surf. Dynam. Discuss.*, doi:10.5194/esurf-2020-31**

The first line of every configuration file chooses among three models. Two of them step through time, and find the lakes along with the groundwater. The third takes no step: you give it the lakes, and it gives you the water table between them.

* `model: fully_coupled` steps through time, and at each step solves the lakes of that same hierarchy and the groundwater together, in one simultaneous solve. With `surface_water.routing: off` it solves the groundwater alone, without lakes.
* `model: sequentially_coupled` steps through time, and at each step solves the groundwater, then moves the surface water by Fill-Spill-Merge, in turn, as v2.0.1 does. It must also state how, as `surface_water.routing`: `continuous`, `impulse` (v2.0.1's own), or `off` (groundwater only).
* `model: bvp` is the boundary-value problem (the BVP): given known lake levels (for example, a raster of mapped or lidar water surfaces), it solves once for the water table that rests between them. It holds each lake cell at its level, and solves every other land cell with the cell equation of the fully coupled model, the same code, with no storage and no time step. Its answer can also start a run of either time-stepping model.

The BVP has one known limit, at a lakeshore. It places each lake's edge at a cell edge, whereas the time-stepping model can also rest with a lake stopped at the ground of a shore cell, which it keeps wetting from above. Around such a cell the BVP's water table stands too low. On Minneopa Creek at 30 m, given the lakes of a settled run of the fully coupled model, the BVP's water table lies within 1 mm of that run's at about 94 % of the cells between the lakes and within 1 cm at more than 99 %; it is lower by up to 0.2058 m, within 26 cells of a lake ([`benchmark/BVP_DESIGN.md`](benchmark/BVP_DESIGN.md), section 10).

Each model has its own reference file: [`config_fully_coupled.yaml`](config_fully_coupled.yaml), [`config_sequentially_coupled.yaml`](config_sequentially_coupled.yaml), and [`config_bvp.yaml`](config_bvp.yaml). A setting that more than one model uses has the same name in each. A run stops if its file has no `model:` line, or holds a setting that its model does not take, and names the setting.

## Required data inputs

Data inputs are GeoTIFF (.tif) rasters on a latitude–longitude grid. (A single NetCDF file may be used instead; see `io.source` in either reference configuration file.)

The following files are required:
* Topography - elevation in meters
* Slope - determined from your topography
* Mask - indicating the location of land (1) and ocean (0). A cell without data (the no-data value that the file itself declares) is outside the study area: no groundwater crosses the boundary towards it, and surface water that reaches it leaves the model. The integrated model counts that water apart from what goes to the sea (`total_loss_over_boundary` in the run log). A cell of 2 is an outlet (either model, with its surface water routed; not with `surface_water.routing: off`): just beyond the watershed, its own ground is a fixed water level for groundwater and surface water, like the sea at another level, and there may be several at different elevations. Where the mask has an outlet, the rest of the outline is closed to surface water too: water ponds against it until it spills towards an outlet, and the run prints those ponds at startup. Water that leaves through an outlet is counted as groundwater to the ocean, and its surface water over the catchment boundary in the integrated model and with the loss to the ocean in the separate one, which books there all surface water that leaves it
* Precipitation - in meters per year
* Evapotranspiration - in meters per year
* Winter air temperature - in degrees Celsius
* Hydraulic conductivity - in meters per second
* Porosity - unitless
* Open-water evaporation - in meters per year

The code looks for each file as `source` + `region` + `time_start` + `_name.tif`. With

```yaml
io:
  source: surfdata/
  region: North_America_
  time_start: "10000"
```

the topography is `surfdata/North_America_10000_topography.tif`. The names are `topography`, `slope`, `mask`, `precipitation`, `evaporation`, `winter_temperature`, and `open_water_evaporation`. Hydraulic conductivity and porosity do not change with time and carry no time in their names: `North_America_horizontal_ksat.tif` and `North_America_porosity.tif`.

## Dependencies

* A C++ compiler and CMake
* MPI
* PETSc (3.17.1 or newer)
* GDAL
* OpenMP (RichDEM requires it of the compiler; WTM runs one thread for each MPI rank)
* RichDEM 3, the depression hierarchy (Barnes2019-DepressionHierarchy), fmt, and yaml-cpp (these come with the
  repository as submodules, in `common/`)

## Downloading with dependencies

The best way to obtain this code is by cloning the repository, and then its four submodules:
```sh
git clone https://github.com/awickert/WTM
cd WTM
git submodule update --init
```

WTM builds one RichDEM, version 3 (`common/richdem`, r-barnes/richdem at `a6f0a76`, three commits past `v3.0.0rc1`), as a library: it reads and
writes WTM's rasters, and the depression hierarchy is built on it. WTM uses the depression hierarchy's repository
directly (`common/dephier`), at the commit that this repository pins: CMake takes it in for its headers, and they
use WTM's own RichDEM. Leave out `--recursive`. It would also fetch the RichDEM that the depression hierarchy carries
for its own programs, and RichDEM's documentation; WTM builds neither.

**Until the depression hierarchy's port to RichDEM 3 is pushed** (as of 2026-12-29 the pin, `5639e73`, is in Andy
Wickert's clone alone, and the branch `network-hierarchy` on GitHub ends at `5c0c4f4`), `git submodule update --init`
clones `common/dephier` and then fails to find the pin. Bring the pin from a clone that has it, and run the update
again:
```sh
(cd common/dephier && git fetch <path to that clone> network-hierarchy)
git submodule update --init
```

After a `git pull`, bring the submodules to the commits that the new version pins:
```sh
git submodule update --init
```

## Compilation

To build with `cmake` use:
```sh
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release -DUSE_GDAL=ON ..
make
```

CMake finds PETSc through `pkg-config`. If it does not, add the folder that holds PETSc's `.pc` file to `PKG_CONFIG_PATH`.

For building on HPC clusters (e.g. MSI) with module- or conda-based toolchains, and for running with MPI under Slurm, see [BUILD_HPC.md](BUILD_HPC.md).

## Running the code

Ensure that all of the data files are located together in a folder. Then copy [`config_fully_coupled.yaml`](config_fully_coupled.yaml), or [`config_sequentially_coupled.yaml`](config_sequentially_coupled.yaml) for Fill-Spill-Merge between solves, or [`config_bvp.yaml`](config_bvp.yaml) for the water table between known lakes, and edit your copy. Each lists every setting of its model, with its options and its default.

The two time-stepping models each have two run types: equilibrium and transient. An equilibrium run assumes that the topography and climate are not changing, and runs until the water table settles. A transient run starts from a water table that you supply and runs for a set length of time, during which topography and climate may change. The BVP has no run type: it reads the inputs of an equilibrium run and a raster of lake levels, and solves once.

To run, use:
```sh
mpirun -n 4 ./build/wtm.x your_config.yaml
```
Here, 4 is the number of MPI ranks. Hold each rank on its own core: with PETSc's MPICH, `mpiexec -n 4 -bind-to core`; under Slurm, `srun --mpi=pmi2 --cpu-bind=cores` (see [BUILD_HPC.md](BUILD_HPC.md)). On a busy node, ranks left free to move were the larger part of the time above 8 ranks. To use OpenMP threads within each rank as well, set `parallel.threads_per_rank`.

## Outputs

By default, each run writes into its own new folder inside `output.directory`.

The main output is a GeoTIFF file that supplies the depth to/elevation of the water table. Negative values indicate a water table below the surface, while positive values indicate a water table above the surface (i.e. a lake). One is written at every report interval.

A run log gives the change in groundwater and surface water over each report interval, and the terms of the water budget.

To continue a run, give the path of a water table that it saved as `run.initial_water_table`.

## Tests

To list the test areas and how long each takes, use:
```sh
tests/check.sh
```

To run the unit tests, or the tests for one area of the model, use:
```sh
tests/check.sh unit
tests/check.sh <area>
```

The suites are also sorted by the model they test. To run those for the fully coupled model, those for the sequentially coupled model, or those for the BVP, use:
```sh
tests/check.sh --model fully_coupled
tests/check.sh --model sequentially_coupled
tests/check.sh --model bvp
```
`tests/README.md` says which to run for which change.

## Finding your way

| | |
|---|---|
| `src/` | the model |
| `config_fully_coupled.yaml`, `config_sequentially_coupled.yaml`, `config_bvp.yaml` | every setting of each model |
| `tests/` | the test suites |
| `benchmark/` | measurements and the records behind them; `benchmark/minneopa/` is the most recent |
| `examples/` | a run on an island, with figures (written for an earlier solver) |
| `STATUS.md` | where the work stands |
| `CHANGELOG.md` | what changed and why |
| `docs/history/` | earlier hand-off notes, roadmap, and porting plan |
| `BUILD_HPC.md` | building and running on a cluster |
| `scripts/` | build and run scripts for the cluster |
| `CONTRIBUTING.md` | linters and conventions |

## Citing

When you use the Water Table Model, please cite it as [`CITATION.cff`](CITATION.cff) gives, along with the two papers above.

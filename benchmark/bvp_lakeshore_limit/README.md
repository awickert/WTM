# The BVP's limit at a lakeshore, measured on Minneopa

What `benchmark/BVP_DESIGN.md`, section 10, reports (2026-12-29): how far the BVP (`model: bvp`; `run.type: bvp` of
the fully coupled model when the jobs below ran, the same solve), given a settled time
run's lakes, stands from that run's water table on Minneopa Creek at 30 m, and where the difference comes from. The
numbers there are pasted from the job outputs named here.

RUN AGAIN ON 2026-12-29 IN THE NEW FORM (`model: bvp`, `AT_GROUND` imported): `bvp_arms.sbatch`, `CASE=landmark`, job
11564747, the build of bc4428da, on a copy of job 11555929's settled run (`$G/runs/modelbvp/arms`). Every
`BVP run` exits 0, and the five arms' water tables are the same files byte for byte as job 11557606's; their seepage
and lake-exchange rasters are equal as arrays.

## The files

- `time_run.sbatch`: the settled time run (`model: fully_coupled`, from saturation, 8 pinned MPI ranks,
  `benchmark/minneopa/make_config.sh 3600 <dir> eq 5000yr 50yr`), with the extended FSM's give traced on every rank
  (`WTM_TRACE_GIVE`, one file a rank). `CASE=landmark`: `inputs_3600`, rectangles. `CASE=dem`:
  `inputs_3600_dem_outlet_1m`, layout regions with an owner map, the case of the 2026-12-26 comparison.
  `EQTOL=<m>` sets a tighter `run.equilibrium_stop.tol`; `NAME=<dir>` names the run's directory.
- `bvp_arms.sbatch`: the BVP given that run's lakes three ways (`wet`, `at1e-6`, `at1e-9`), the BVP's cell equation
  evaluated at the settled table (`WTM_BVP_CELL_EQUATION`), that equation against the give, and the switch test.
- `lakeshore.py`: the lake rasters, the statistics, and the residual against the give. Every definition and every
  threshold is printed above its numbers.
- `fixture_arms.sbatch`: the fixture `bowl_spilling_flat_sill` of `tests/bvp_equals_equilibrium`, its lake given four
  ways, on the same build.

## The instrument

`WTM_BVP_CELL_EQUATION=1` (`src/transient_groundwater.cpp`, commit 3cbba16e) makes a BVP run evaluate its cell equation
once at its starting table and write it, cell by cell, as `<prefix>bvp_cell_equation.tif` (m/yr; F > 0: the source that
cell would need for the BVP's equation to hold there). It solves nothing. With the variable unset nothing differs.
Checked in every `bvp_arms.sbatch` job (the `CEQSELF` line): at the BVP's own answer F is within the solve's tolerance
at every cell not pinned, and minus the seepage at the pinned cells.

## To reproduce (Agate; `G=/projects/standard/awickert/awickert/claude-wtm`)

The tree is `$G/WTM-bvplimit`: master 30094f78's model source and the instrument, built by job 11555571
(`~/models/WTM-data/layout/build_two.sbatch`). Outputs are in `O=$G/runs/bvplimit`.

    cd $G/WTM-bvplimit; S=benchmark/bvp_lakeshore_limit
    # the landmark's case: jobs 11555929 (time run), 11557606 (BVP arms)
    sbatch --output=$O/time-landmark-%j.out --export=ALL,TREE=$PWD,OUT=$O,CASE=landmark $S/time_run.sbatch
    sbatch --output=$O/bvp-landmark-%j.out  --export=ALL,TREE=$PWD,OUT=$O,CASE=landmark $S/bvp_arms.sbatch
    # the case of 2026-12-26: jobs 11555930 (time run), 11557605 (BVP arms)
    sbatch --output=$O/time-dem-%j.out --export=ALL,TREE=$PWD,OUT=$O,CASE=dem,OWNERS=$G/runs/steady_11252631/minneopa_owner_8.tif $S/time_run.sbatch
    sbatch --output=$O/bvp-dem-%j.out  --export=ALL,TREE=$PWD,OUT=$O,CASE=dem $S/bvp_arms.sbatch
    # the landmark's case settled 100 times tighter: jobs 11558050 (time run), 11558572 (BVP arms)
    sbatch --output=$O/time-landmark_tight-%j.out --export=ALL,TREE=$PWD,OUT=$O,CASE=landmark,NAME=landmark_tight,EQTOL=1e-5 $S/time_run.sbatch
    sbatch --output=$O/bvp-landmark_tight-%j.out  --export=ALL,TREE=$PWD,OUT=$O,CASE=landmark,NAME=landmark_tight $S/bvp_arms.sbatch
    # the fixture: job 11556836
    sbatch --output=$O/fixture-%j.out --export=ALL,TREE=$PWD,OUT=$O $S/fixture_arms.sbatch

The jobs 11557606 and 11557605 ran the script of commit 5b7e2155, which did not yet print the time run's last report
at the differing cells; that line for the landmark's case was made afterwards from the same files:

    python3 $S/lakeshore.py stats $O/landmark/sheet_at1e-9_000000000_0yr.tif $O/landmark/eq_000000003_150yr.tif \
        $O/landmark/at1e-9.tif $PWD/benchmark/minneopa/inputs_3600 sheet_at1e-9 $O/landmark/eq_000000002_100yr.tif

The BVP arms job reads the time run of the same `CASE` (or `NAME`) under `OUT`, so it goes second.

## Which line holds which number

| number in section 10 | line of the output |
|---|---|
| the time run is settled | the `SETTLED` lines (the time run's output) |
| the time run still moving where the BVP stands higher | `STATS <arm>: the time run's last report` |
| cells over 1 mm and 1 cm, median, max, sign, patches, distance | `STATS at1e-9:` and `STATS at1e-6:` (BVP arms) |
| the instrument's check | `CEQSELF` |
| F against the give at the cells given a sheet | `RESIDUAL (a)` |
| F at the other cells below their ground | `RESIDUAL (b)` |
| cells kept at their ground from above | `RESIDUAL (c)` |
| share of the source that the give accounts for | `RESIDUAL (d)` |
| the lakes by what they are doing | `RESIDUAL   PRESENT`, and the lines after it |
| the switch test | `STATS sheet_at1e-9:` and `STATS sheet_at1e-6:` |
| the fixture | the `SSE` lines of the fixture job (`max` is the largest difference in stored water, m) |

## Thresholds, all proposals

- "At its ground": the settled table within 1e-6 m of the ground or above it (`at1e-6`; the arm A3 of 2026-12-26).
  NOT A PROPOSAL ANY MORE: 1e-6 m was accepted by Andy on 2026-12-29, and it is one value, `AT_GROUND` of
  `tests/bvp_equals_equilibrium/compare.py`, which `lakeshore.py` imports. It must exceed the solver's scatter at a
  full cell, measured up to 1.472e-08 m. The arm `at1e-9` is the width the suite had when these jobs ran (1e-9 m); the
  two differ on the `dem` case, and section 10 says by how much.
- 1 mm and 1 cm for the counts, 8-connected patches, and the distance in cells to the nearest held cell: the statistics
  of 2026-12-26.
- 1e-3 m/yr for "the equation is out at this cell". The counts at 1e-4 and 1e-2 m/yr are printed beside it.
- The BVP's `tolerance_share: 1e-6` and Newton, as on 2026-12-26.
- `EQTOL=1e-5` for the tighter time run: 100 times `make_config.sh`'s stop.

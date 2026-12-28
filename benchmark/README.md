# Benchmarks and records

Each folder here holds one measurement or one investigation: its inputs, its scripts, and what was found. The loose `.md` files are design notes and write-ups. Start with a folder's own `README.md` or `results*.txt` where it has one.

On 23 December 2026, four small folders moved into [`archive/`](archive/). Older notes and the changelog cite them at their former paths.

## Since the lakes went into the solve (18 December 2026 on)

| Folder | What it holds |
|---|---|
| `minneopa/` | The Minneopa Creek HUC-10 from 1 m lidar: two starts settling on one equilibrium, timing and scaling on Agate, and the comparison with v2.0.1. The most recent. |
| `red_lakes/` | A lake-rich tile used to check and time the extended FSM. |
| `adaptive_in_solve/` | Adaptive steps under `model: fully_coupled`: accuracy and cost against fixed steps. |
| `marginal_lake_evaporation/` | Evaporation at a thin lake edge. `path_in_solve/` is the design record of the lakes in the solve. |
| `first_steps/` | The first steps of a run started from a water table alone. |
| `step_control/` | Whether the coupling of lakes and groundwater can be second order in time. |
| `sync_audit/` | The coupling loop audited: measured against applied. |
| `corsica_validation/` | Corsica under the shipped defaults of 18 December. |
| `corsica_transient/` | Corsica, transient. |
| `adaptive_dt_lake_fill/` | A filling lake that lost half its water under `routing: continuous`, and the five defects behind it. |
| `impulse_storage_measure/` | `routing: impulse` making water, found and repaired. |
| `transient_ocean_elevation/` | Transient runs putting ocean cells back at their raster elevation. |
| `island/` | A small ocean-ringed island of the Esquibel domain. `v201_vs_in_solve/` times v2.0.1 against the current model. |

## Before that (July to December 2026)

| Folder | What it holds |
|---|---|
| `esquibel/` | The Esquibel domain (384,703 cells) on MSI: cost of FillSpillMerge and the depression hierarchy, scaling, solver sweeps. |
| `scaling/` | Strong and weak scaling on Agate without FillSpillMerge. The cluster build guide still uses its job script. |
| `scheme_bench/` | Time-stepping schemes compared at matched precision. |
| `adaptive_dt/` | The adaptive step controller. |
| `picard/` | The semi-implicit Picard solver. |
| `chain_numerics/`, `twocell_numerics/`, `oscillator_ablation/` | Reduced models of the Corsica oscillation. |
| `lc103_knob_sweep/` | Issue #103: which parameters permit the surface limit cycle. |
| `n78_first_step/` | Issue #78: a first-step mass error on a saturated cold start. |
| `surfdata/` | The topography and slope rasters of the early solver benchmarks (`SOLVER_NOTES.md`). |

## Archive

| Folder | What it holds |
|---|---|
| `archive/tbar_suite/` | Drivers and results for time-averaged transmissivity (`-wtm_Tbar`). |
| `archive/speedtest/` | An early island speed test. |
| `archive/n50_newton_coldstart/` | Issue #50: Newton and the step ramp on cold starts. |
| `archive/n64_adaptive_yardstick/` | Issue #64 re-measured. |

The other folders stay where they are because source comments, tests, or the build guide refer to them by path.

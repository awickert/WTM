STATUS: COMPLETE

# Ramp source vs flat source on the Corsica chain reduction

Produced by `benchmark/chain_numerics/ramp_source.py`. Every block below is pasted verbatim from that script's output (the script appends each block here as it finishes).

```
## 0. Provenance

INPUT FILES AND ROLES
  /home/awickert/models/WTM/examples/island_equilibrium/_work_111/annual_restart_630yr  -- last 220 annual wtd rasters of the MODEL run: initial state (last raster) and the
        amplitude map that selects the free set (chain.build, FREE_MIN = 0.10 m) and the boundary heads
  /home/awickert/models/WTM/examples/island_equilibrium/_work_corsica  -- corsica_t0_{precipitation,evaporation,runoff_ratio}.tif: forcing values read to VERIFY P, ET, rr
  examples/island_equilibrium/corsica_gebco.tif  -- DEM: topography and fdepth (chain.load)
  src/et_access_ramp.hpp  -- A(w), transcribed into ramp_A / ramp_dA (checked in section 2)
  src/WTM.cpp ET_eff block  -- sign rule: rech = P - ET*A; runoff split rr*rech only where rech > 0

PARAMETERS AND SOURCES
  free cells 22, boundary cells as chain.build/et_sigmoid.build (unchanged)
  fixture precipitation over the free set: min 0.219999999  max 0.219999999
  fixture evaporation   over the free set: min 0.100000001  max 0.100000001
  fixture runoff_ratio  over the free set: min 0.5  max 0.5
  P = 0.22 m/yr, rr = 0.5  -- nominal values of the fixture rasters above (float32 0.2199999988)
  ET -- set per row so the NEAR-SURFACE source (A = 1) takes the listed value:
        v > 0:  ET = P - v/(1-rr);   v <= 0:  ET = P - v   (no runoff split where P - ET*A <= 0)
  d_ext = 8 m default (src/et_access_ramp.hpp header text, ET_EFF_DESIGN.md)
  integrator: constant_source.go (backward Euler, FD-Jacobian Newton, tol 1e-11 m, 80 its,
        surface cap h = min(h, 0)), run 1600 yr at dt 0.25 yr, started from the model's last raster
  ramp source evaluated IMPLICITLY (at the unknown head in the residual) -- my choice; the
        model build evaluates it at starting_wtd once per step
  lead cells: site1 (120,63) index 16, site2 (98,75) index 4 (constant_source.py)

COLUMN DEFINITIONS (all for the lead cell of the site; 'window' = second half of the run,
  years 800-1600, the window et_sigmoid.describe measures over)
  source  near-surface source (A = 1) in m/yr, i.e. the FLAT arm's constant
  arm     FLAT = constant source (constant_source.py instrument); RAMP = S(w) above
  d_ext   extinction depth, m ('-' for FLAT)
  span    max - min of w over the window (et_sigmoid.describe), m
  per     mean spacing of minima below the window's mid-level, separated by > 20 yr
          (et_sigmoid.describe), yr; '-' if fewer than two such minima
  w min, w max   min and max of w over the window, m (w = wtd, negative below ground)
  mean A  time-mean of A(w) over the window (RAMP only)
  drift   mean w over years 1200-1600 minus mean w over years 800-1200, m
  q4/q3   span over years 1200-1600 divided by span over years 800-1200 ('-' if the latter is 0)
  status  'finite' if every stored w is finite; Newton steps that did not reach 1e-11 in 80
          iterations; LinAlgErrors (cs.go breaks out of Newton silently on these)
```

```
## 1. Known-answer check: ramp DISABLED vs constant_source.py
  recorded = constant_source.py RESULTS block; cs.go = constant_source.go rerun now;
  gen-flat = go_general with the same constant; byte-id = np.array_equal(cs.go, gen-flat) over all
  6400 steps x all cells; ramp-off = go_general with source_ramp(ramp_on=False), ET = et_for(v)
  (should equal the constant up to float rounding of (P-ET)(1-rr)); max|dH| = max abs difference
  of ramp-off vs cs.go over the full trajectory, m
    net | source    |  s1 span s1 per  s2 span s2 per | note
  0.060 | recorded  |    0.000     -    0.000     - |
        | cs.go     |    0.000     -    0.000     - |
        | gen-flat  |    0.000     -    0.000     - | byte-id True; nc 0 le 0
        | ramp-off  |    0.000     -    0.000     - | ET 0.1000; max|dH| 0.000e+00; nc 0 le 0
  0.040 | recorded  |    0.021    93    0.000     - |
        | cs.go     |    0.021    93    0.000     - |
        | gen-flat  |    0.021    93    0.000     - | byte-id True; nc 0 le 0
        | ramp-off  |    0.021    93    0.000     - | ET 0.1400; max|dH| 3.340e-13; nc 0 le 0
  0.030 | recorded  |    0.841   115    2.903    99 |
        | cs.go     |    0.841   115    2.903    99 |
        | gen-flat  |    0.841   115    2.903    99 | byte-id True; nc 0 le 0
        | ramp-off  |    0.841   115    2.903    99 | ET 0.1600; max|dH| 0.000e+00; nc 0 le 0
  0.020 | recorded  |   13.787   145    6.111   131 |
        | cs.go     |   13.787   145    6.111   131 |
        | gen-flat  |   13.787   145    6.111   131 | byte-id True; nc 0 le 0
        | ramp-off  |   13.787   145    6.111   131 | ET 0.1800; max|dH| 1.513e-12; nc 0 le 0
  0.010 | recorded  |   24.581   217    9.908   188 |
        | cs.go     |   24.581   217    9.908   188 |
        | gen-flat  |   24.581   217    9.908   188 | byte-id True; nc 0 le 0
        | ramp-off  |   24.581   217    9.908   188 | ET 0.2000; max|dH| 1.088e-11; nc 0 le 0
  0.005 | recorded  |   26.930   306   12.377   239 |
        | cs.go     |   26.930   306   12.377   239 |
        | gen-flat  |   26.930   306   12.377   239 | byte-id True; nc 0 le 0
        | ramp-off  |   26.930   306   12.377   239 | ET 0.2100; max|dH| 6.700e-12; nc 0 le 0
all gen-flat byte-identical to cs.go: True
```

```
## 2. Ramp transcription check (d_ext = 8 m)
  expected values are analytic from the header's formula: A(0)=1, A(-d/2)=p(1/2)=0.5,
  A(-d)=0, A(-2d)=0, A(+1)=1;  es.access_taper = et_sigmoid.py's independent earlier transcription
       w m         ramp_A       expected es.access_taper
     0.000   1.0000000000   1.0000000000   1.0000000000
    -4.000   0.5000000000   0.5000000000   0.5000000000
    -8.000   0.0000000000   0.0000000000   0.0000000000
   -16.000   0.0000000000   0.0000000000   0.0000000000
     1.000   1.0000000000   1.0000000000   1.0000000000
    -1.000   0.9839477539              -   0.9839477539
    -6.000   0.1035156250              -   0.1035156250
A' peak (grid of 160001 on [-d,0]): 0.2343750000 at w = -4.0000;  30/(16 d) = 0.2343750000
max |ramp_dA - finite-difference dA/dw| on that grid: 7.147e-11
max |ramp_A - es.access_taper| on [-2d, 1]: 0.000e+00
```

```
## 3. Sweep: P = 0.22, rr = 0.5, d_ext = 8 m; ET raised so the near-surface source takes each value
  deep source (A = 0) is P(1-rr) = 0.110 m/yr in every RAMP row
source   arm   site  d_ext |    span m  per yr   w min m   w max m mean A   drift m   q4/q3 | status
0.060    FLAT  site1     - |     0.000       -    -8.212    -8.212      -    0.0000   0.001 | finite; newton-unconverged steps 0; linalg errors 0
0.060    FLAT  site2     - |     0.000       -     0.000     0.000      -    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.060    RAMP  site1     8 |     0.000       -    -6.023    -6.023 0.1005    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.060    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.1000 m/yr; near-surface source check source_ramp(0) = 0.0600; 22.9 s
0.040    FLAT  site1     - |     0.021      93    -9.452    -9.431      -    0.0002   0.035 | finite; newton-unconverged steps 0; linalg errors 0
0.040    FLAT  site2     - |     0.000       -     0.000     0.000      -    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.040    RAMP  site1     8 |     0.000      20    -6.048    -6.048 0.0973    0.0000   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.040    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.1400 m/yr; near-surface source check source_ramp(0) = 0.0400; 22.1 s
0.030    FLAT  site1     - |     0.841     115   -10.650    -9.809      -   -0.0071   0.221 | finite; newton-unconverged steps 0; linalg errors 0
0.030    FLAT  site2     - |     2.903      99    -2.903     0.000      -   -0.0058   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.030    RAMP  site1     8 |     0.000       -    -6.060    -6.060 0.0958    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.030    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.1600 m/yr; near-surface source check source_ramp(0) = 0.0300; 21.9 s
0.020    FLAT  site1     - |    13.787     145   -18.070    -4.283      -    0.2652   0.904 | finite; newton-unconverged steps 0; linalg errors 0
0.020    FLAT  site2     - |     6.111     131    -6.111     0.000      -   -0.0000   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.020    RAMP  site1     8 |     0.000       -    -6.071    -6.071 0.0943    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.020    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.1800 m/yr; near-surface source check source_ramp(0) = 0.0200; 22.5 s
0.010    FLAT  site1     - |    24.581     217   -24.581     0.000      -    0.0150   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.010    FLAT  site2     - |     9.908     188    -9.908     0.000      -   -0.3443   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site1     8 |     0.000       -    -6.082    -6.082 0.0929    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2000 m/yr; near-surface source check source_ramp(0) = 0.0100; 21.7 s
0.005    FLAT  site1     - |    26.930     306   -26.930     0.000      -   -2.4136   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.005    FLAT  site2     - |    12.377     239   -12.377     0.000      -   -0.9405   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.005    RAMP  site1     8 |     0.000       -    -6.088    -6.088 0.0923    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.005    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2100 m/yr; near-surface source check source_ramp(0) = 0.0050; 23.2 s
0.000    FLAT  site1     - |    30.280       -   -30.280     0.000      -   -7.5910 282.672 | finite; newton-unconverged steps 0; linalg errors 0
0.000    FLAT  site2     - |    15.380     333   -15.380     0.000      -    0.8943   1.000 | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site1     8 |     0.000       -    -6.093    -6.093 0.0916    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2200 m/yr; near-surface source check source_ramp(0) = 0.0000; 21.7 s
-0.010   FLAT  site1     - |     0.000       -     0.000     0.000      -    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
-0.010   FLAT  site2     - |    24.793       -   -56.893   -32.100      -  -12.3105   0.999 | finite; newton-unconverged steps 0; linalg errors 0
-0.010   RAMP  site1     8 |     0.000      20    -6.098    -6.098 0.0910    0.0000   1.000 | finite; newton-unconverged steps 0; linalg errors 0
-0.010   RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2300 m/yr; near-surface source check source_ramp(0) = -0.0100; 29.6 s
-0.040   FLAT  site1     - |   127.960       -  -263.060  -135.100      -  -64.0000   1.000 | finite; newton-unconverged steps 0; linalg errors 0
-0.040   FLAT  site2     - |   127.960       -  -254.438  -126.478      -  -64.0000   1.000 | finite; newton-unconverged steps 0; linalg errors 0
-0.040   RAMP  site1     8 |     0.000       -    -6.114    -6.114 0.0891    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
-0.040   RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2600 m/yr; near-surface source check source_ramp(0) = -0.0400; 28.8 s
```

```
## 4. d_ext sensitivity, RAMP arm only
source   arm   site  d_ext |    span m  per yr   w min m   w max m mean A   drift m   q4/q3 | status
0.010    RAMP  site1     2 |     0.000       -    -5.949    -5.949 0.0000   -0.0000   0.000 | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site2     2 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2000; 14.8 s
0.010    RAMP  site1     4 |     0.000       -    -5.949    -5.949 0.0000    0.0000   0.000 | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site2     4 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2000; 16.5 s
0.010    RAMP  site1     8 |     0.000       -    -6.082    -6.082 0.0929    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2000; 15.0 s
0.010    RAMP  site1    16 |     0.000       -    -7.582    -7.582 0.5489    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.010    RAMP  site2    16 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2000; 16.1 s
0.000    RAMP  site1     2 |     0.000       -    -5.949    -5.949 0.0000   -0.0000   0.000 | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site2     2 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2200; 18.3 s
0.000    RAMP  site1     4 |     0.000      21    -5.949    -5.949 0.0000   -0.0000   0.005 | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site2     4 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2200; 14.4 s
0.000    RAMP  site1     8 |     0.000       -    -6.093    -6.093 0.0916    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site2     8 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2200; 14.5 s
0.000    RAMP  site1    16 |     0.000       -    -7.722    -7.722 0.5326    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
0.000    RAMP  site2    16 |     0.000       -     0.000     0.000 1.0000    0.0000       - | finite; newton-unconverged steps 0; linalg errors 0
         ET = 0.2200; 16.3 s
```

```
Wall time, whole script: 587.1 s
```


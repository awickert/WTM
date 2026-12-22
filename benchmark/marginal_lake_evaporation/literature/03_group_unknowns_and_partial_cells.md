STATUS: COMPLETE (23 searches; no page opened in full, verification is from search results only)

# 03. Group unknowns (one number per basin) and partial cells

Angle: a set of n cells tied by a common level behaves as one object; find its state with a small scalar solve,
and find how much of its edge is wet. Scenario: `SCENARIO.md` in this folder.

Verification convention: a reference is VERIFIED only if its title, authors, year, and a URL or DOI appeared in a
search result or a page opened in this session. Otherwise it is marked UNVERIFIED.

## Methods

### M1. Lake as one stage unknown with a stage-area-volume table (MODFLOW LAK3 / MODFLOW 6 LAK)
1. Field: groundwater modeling (USGS MODFLOW).
2. Problem: a lake occupying many grid cells has ONE unknown, its stage h_L. A scalar water budget
   V(h_L^new) - V(h_L^old) = dt * [P - E*A(h_L) + runoff + sum_j C_j(h_L)*(h_gw,j - h_L) - outflow(h_L)] is solved for h_L
   by Newton-Raphson on that one equation (MODFLOW 6: per-lake Newton, default cap 100 iterations, stage closure
   1e-5), inside each outer iteration of the groundwater solve. V(h) and A(h) come from a tabulated hypsometric curve.
3. Mapping: unknown per basin = lake level L_b. Equation: V_b(L_b) = V_b(old) + inflow_b - dt*[HIGH*A_wet,b(L_b)
   + LOW*(A_b - A_wet,b(L_b))] + exchange. V_b and A_wet,b are exact, piecewise-linear and piecewise-constant
   functions of level, obtainable from the sorted cell elevations of the basin (Part B already has them). Evaporation
   is then charged on the wetted AREA AT THE SOLVED STAGE, which is the lake-scale form of "fraction of the edge that
   is wet". The scalar solve replaces the m/n-per-pass relaxation by a direct solve of the shared-level problem.
4. Edge drying/wetting: A(h) shrinks continuously along the table, so evaporation volume falls as the lake recedes;
   a lake can dry fully and rewet (LAK3 test simulation 1c). A dry lakebed is the awkward case: LAK3 added SURFDEPTH,
   a small depth over which exchange is ramped, "to reduce numerical oscillations caused by vertical groundwater
   discharge across a dry lakebed". That is their own admission of the flip-flop we see.
5. Cost: low. Per-basin sorted elevations give V(L), A(L); the scalar Newton or bisection is trivial and serial on
   the Part B rank. The work is in deciding where it sits relative to the black box (before B: pre-debit the shed
   volume; after B: correct the level B returned).
6. Failure modes: A(h) from a table of step functions is discontinuous in h, so Newton can cycle; use a
   monotone bracketed solve (the budget residual is monotone in L, so bisection or regula falsi always works).
   Evaporation tied to end-of-step area is first order in time and dt-dependent unless the area is time-averaged
   (LAK3 uses a THETA time weighting between old and new stage). Basin merging at a spill changes the table.
7. References (VERIFIED in search results):
   - Merritt, M.L., Konikow, L.F. (2000). Documentation of a computer program to simulate lake-aquifer interaction
     using the MODFLOW ground-water flow model and the MOC3D solute-transport model. USGS WRIR 00-4167, 146 p.
     https://pubs.usgs.gov/publication/wri004167
   - MODFLOW 6 LAK input reference (MAXIMUM_ITERATIONS, MAXIMUM_STAGE_CHANGE, SURFDEPTH):
     https://modflow6.readthedocs.io/en/6.6.0/_mf6io/gwf-lak.html
   - LAK3 readme (SURFDEPTH and dry lakebed oscillations):
     https://water.usgs.gov/nrp/gwsoftware/mf2005_fmp/Guide/readme_LAK3.pdf

### M2. Subgrid bathymetry: wet fraction as a function of level, solved implicitly (Casulli 2009; Defina 2000)
1. Field: shallow-water / coastal hydrodynamics.
2. Problem: each coarse cell carries a table V_i(eta) built from fine bathymetry, so volume (and wet area
   p_i(eta) = dV_i/d eta) is a nondecreasing piecewise-linear function of free-surface level. The implicit step is a
   MILDLY NONLINEAR system V(eta) + T eta = b, with T a symmetric M-matrix. Casulli shows a (nested) Newton iteration
   on it converges monotonically and gives nonnegative volumes with exact mass conservation, with no dry/wet flag.
   Defina derives the same idea by statistical averaging: a storage coefficient eta(h) in [0,1] multiplies d h/dt.
3. Mapping: two readings. (a) Per cell: our S(w) with a corner at w = 0 is exactly Casulli's V(eta); nothing new.
   (b) Per basin, which is the useful one: treat the whole basin as one "coarse cell" whose subgrid bathymetry is its
   n fine cells. Then V_b(L) and wet area A_b(L) are the lookup table, and the sink is E_b(L) = HIGH*A_wet(L) +
   LOW*A_dry(L), a monotone function of the single unknown L. The sliding mode becomes an ordinary root of a
   monotone scalar equation. With a time-centered or time-integrated A (see M2 item 6), the charged volume is the
   fraction of the step each marginal cell is wet.
4. Edge drying/wetting: this is the method's purpose. The wet fraction varies continuously with level, and the
   nonlinear solve finds the level and the wet fraction together. No cell is ever classified.
5. Cost: per-basin version is low (same tables as M1). The per-cell version would mean replacing the HIGH/LOW
   switch by E(w) inside Part A's residual, i.e. making the sink implicit in w, which the active-set machinery
   already tolerates in kind.
6. Failure modes: Casulli's convergence proof needs V nondecreasing with nonnegative, bounded-variation
   derivative; a sink that DECREASES with falling level is the right sign (E grows with L), so monotonicity holds.
   If wet area is not monotone in level in the right sense (Casulli and Stelling 2011 treat the confined /
   pressurized case with a nested iteration) Newton needs the nested form. A step-function A(L) from flat cells has
   zero derivative almost everywhere; regularize by giving each cell a small sub-cell relief, which is the same
   move as the "lightly rounded corner" already in S(w).
7. References (VERIFIED in search results):
   - Casulli, V. (2009). A high-resolution wetting and drying algorithm for free-surface hydrodynamics. Int. J.
     Numer. Meth. Fluids 60(4), 391-408. doi:10.1002/fld.1896. https://iris.unitn.it/handle/11572/79798
   - Defina, A. (2000). Two-dimensional shallow flow equations for partially dry areas. Water Resources Research
     36(11), 3251-3264 (pages UNVERIFIED). doi:10.1029/2000WR900167.
     https://www.research.unipd.it/handle/11577/1342535

### M3. Newton-type iteration for piecewise-linear systems (Brugnano and Casulli 2008)
1. Field: numerical linear algebra, motivated by free-surface hydrodynamics; equivalent to a class of linear
   complementarity problems.
2. Problem: solve [P(x) + T] x = b style systems whose coefficient matrix is a piecewise-constant function of the
   solution (each unknown is "wet" or "dry", which selects a slope). A simple Newton-type iteration has a FINITE
   TERMINATION property and monotone convergence under M-matrix-type conditions.
3. Mapping: once the basin is one unknown L, the budget is piecewise LINEAR in L (V(L) piecewise linear, A_wet(L)
   piecewise constant between cell elevations, if evaporation is charged on area at one level). The scalar version
   terminates in at most (number of marginal cell elevations crossed) steps: sort the m marginal cells by
   elevation and walk the breakpoints. For several basins linked by spill, the unknown vector is one L per basin
   and the theory still applies if the coupling matrix is an M-matrix.
4. Edge drying/wetting: the wet/dry state of each edge cell is exactly the piece being selected; the iteration finds
   the consistent set, like an active-set method, and cannot cycle under the stated conditions.
5. Cost: very low for the scalar version (a sort and a walk).
6. Failure modes: the monotone/finite-termination proof needs the nonlinearity to have the right sign (storage
   increasing in level; sink increasing in level is on the helpful side). If evaporation is charged for the whole
   step on area at the END level, the root may fall in a jump of A(L) (no L satisfies the budget): that IS the
   sliding mode, and the answer is then L = cell elevation with a fractional rate on that cell. The scalar solver
   must return (L, fraction) in that case, not fail. This is the set-valued (Filippov) completion at the breakpoint.
7. References (VERIFIED in search results):
   - Brugnano, L., Casulli, V. (2008). Iterative solution of piecewise linear systems. SIAM J. Sci. Comput. 30(1),
     463-472. doi:10.1137/070681867. https://people.dimai.unifi.it/brugnano/papers/sisc_30_%282008%29_463-472.pdf
   - Brugnano, L., Sestini, A. (2011, year from search summary). Iterative solution of piecewise linear systems for
     the numerical solution of obstacle problems. https://arxiv.org/abs/0912.3222
   - Sun, Wu, Liu (2015). Damped semismooth Newton method for a class of piecewise linear systems. BIT Numer.
     Math. doi:10.1007/s10543-014-0514-0 (title paraphrased from search summary; exact title UNVERIFIED).

### M4. Sorted-elevation floodplain profile: storage is prognostic, level and flooded area are diagnosed (CaMa-Flood)
1. Field: global river routing / land-surface hydrology.
2. Problem: within each unit catchment, fine pixel elevations are sorted into a monotone floodplain elevation
   profile. Storage is the single prognostic variable per catchment; water level and inundated area are DIAGNOSED
   from storage by inverting the profile. No fine-cell unknowns exist.
3. Mapping: unknown per basin = stored surface volume V_b. Level L_b = V_b^{-1}, flooded fraction f_b = A_wet(L_b)/A_b.
   Evaporation is then E_b = LOW*A_b + (HIGH - LOW)*A_wet(V_b), a continuous, monotone function of the one number.
   The basin ODE dV_b/dt = inflow - E_b(V_b) can be integrated EXACTLY over a step piece by piece (it is piecewise
   linear in V between breakpoints of the profile), which gives the time-integrated wet fraction of every marginal
   cell, with no dependence on dt. This is the cheapest way to get "the fraction of the step the cell is wet".
4. Edge drying/wetting: continuous; a cell at the margin is inundated for the part of the profile below the level.
5. Cost: low. Part B already levels by sorted elevation, so the profile exists implicitly; it needs to be exposed.
6. Failure modes: CaMa-Flood itself is explicit and treats evaporation outside this scheme; the sub-step exact
   integration is my extension (not in the paper). The profile changes when basins merge at a spill (hysteresis in
   which profile applies). Groundwater exchange through the lake bed is not in the scalar ODE unless lagged.
7. Reference (VERIFIED in search results): Yamazaki, D., Kanae, S., Kim, H., Oki, T. (2011). A physically based
   description of floodplain inundation dynamics in a global river routing model. Water Resources Research 47,
   W04501. https://hydro.iis.u-tokyo.ac.jp/~yamadai/cama-flood (DOI not seen in results: UNVERIFIED
   doi:10.1029/2010WR009726).

### M5. Multi-cell well with one bottom-hole pressure, coupled by Schur complement; control switching (reservoir simulation)
1. Field: petroleum reservoir simulation (Peaceman well index; standard and multi-segment wells).
2. Problem: a well perforates many grid cells but has ONE pressure unknown (bottom-hole pressure, BHP). Each
   perforation exchanges q_j = WI_j * mobility * (p_cell,j - p_bhp - head_j). One extra "control equation" closes
   it: either total rate = target (rate control) or p_bhp = limit (pressure control). The well unknowns are
   eliminated from the grid system by a Schur complement (OPM Flow does exactly this), so the grid solver sees a
   low-rank dense coupling among the perforated cells.
3. Mapping: lake = well, lake level = BHP, lake cells = perforations, lake-bed exchange = perforation flow. The
   control equation is the lake volume budget. "Rate control vs pressure control" is the same kind of switch as
   HIGH vs LOW evaporation: a different closing equation depending on state. In a matrix-free setting the Schur
   complement is applied as an operator: for each residual evaluation of Part A, solve the scalar lake equation
   given the current cell values (this is nonlinear elimination, M7).
4. Edge drying/wetting: perforations can shut or cross-flow; standard practice is to re-evaluate the control inside
   the Newton loop and, to stop control flip-flop, to limit the number of switches per step or freeze the control
   after a few iterations. This is a heuristic, and it is what we want to avoid, but it is the field's standard
   answer to the same oscillation.
5. Cost: medium. Requires the lake unknown inside Part A's residual, i.e. Part A stops seeing a per-cell source and
   sees a level-dependent exchange. Part B stays a black box only if it is used to assign volumes to basins
   (routing) and not to level them.
6. Failure modes: the MRST user list documents rate spikes at the step where control switches; the Stanford work
   notes that sequential (partitioned) well-reservoir coupling converges only linearly, and that adding a Newton
   update on the interface restores quadratic convergence ("sequential implicit Newton").
7. References (VERIFIED in search results):
   - Rasmussen, A.F., et al. The Open Porous Media Flow reservoir simulator. arXiv:1910.06059 (well equations
     solved with the reservoir equations "using a Schur complement approach"). https://arxiv.org/abs/1910.06059
   - Li, Wong, Tomin, Tchelepi (2019, per search summary). Sequential Implicit Newton Method for Coupled
     Multi-Segment Wells. SPE Reservoir Simulation Conference.
     https://suetri-b.stanford.edu/publications/conference-papers/sequential-implicit-newton-method-coupled-multi-segment-wells
   - Jiang, Y. (2007). Stanford PhD thesis on multi-segment wells (title UNVERIFIED).
     https://pangea.stanford.edu/ERE/pdf/pereports/PhD/Jiang07.pdf
   - MRST user thread "Spike in production when switching to a bhp mode":
     https://groups.google.com/g/sintef-mrst/c/pwSN4LOfCwA
   - Peaceman (1978) well-index paper: NOT searched, UNVERIFIED.

### M6. Floating-potential conductor: one unknown potential plus one total-charge (flux) equation
1. Field: computational electrostatics / device simulation (also COMSOL "Floating Potential", circuit-field coupling).
2. Problem: all nodes of a conductor share one unknown potential; that unknown is fixed by one scalar condition,
   total flux through the conductor surface = given charge. In matrix terms: collapse the conductor's rows and
   columns into one (a constraint-reduced system), or add one global unknown and one integral constraint.
3. Mapping: unknown per basin = level; scalar condition = integral water budget of the basin (sum of all fluxes
   into the group = change in its stored volume). Exactly our lake, with "charge" = volume.
4. Edge drying/wetting: no analog in the linear electrostatic problem; the conductor's extent is fixed. Our edge
   that moves with level is the part this literature does not cover.
5. Cost: for us, same as M5 (the group unknown enters Part A).
6. Failure modes (from the reference): standard FE implementations are awkward; the "virtual permittivity" trick
   (give the conductor a very large conductivity so it levels itself) depends on the chosen value and degrades
   conditioning. The analog for us is leveling the lake by a very large surface-water conductance inside Part A,
   which is known to be stiff.
7. Reference (VERIFIED in search results): Chen, L., Dong, M., Bagci, H. (2020). A hybridizable discontinuous
   Galerkin method for simulation of electrostatic problems with floating potential conductors.
   arXiv:2006.02549. https://arxiv.org/abs/2006.02549 ; COMSOL Floating Potential documentation:
   https://doc.comsol.com/6.3/doc/com.comsol.help.acdc/acdc_ug_electric_fields.07.021.html

### M7. Nonlinear elimination of a few strongly nonlinear unknowns (Lanzkron, Rose, Wilkes 1996; Cai and Li 2011; NEPIN)
1. Field: nonlinear solvers (semiconductor device simulation origin; later CFD).
2. Problem: F(x, y) = 0 where a small set y carries the hard nonlinearity. For each outer iterate x, solve the
   small subproblem G(x, y) = 0 for y(x) exactly, and run the outer method on the reduced problem F(x, y(x)) = 0.
   The outer iteration then never sees the stiff/local nonlinearity, and its plateau disappears.
3. Mapping: y = (level and fractional evaporation rate of each marginal basin), a handful of scalars; x = the grid
   field. Inside EACH Anderson residual evaluation of Part A (not once per coupling pass), solve each marginal
   basin's scalar budget for its level and wet fraction. Cost per evaluation: a few scalar root-finds, versus one
   full implicit solve per pass now. This is the general principle behind M1 and M5.
4. Edge drying/wetting: handled inside the scalar subproblem, where a bracketed solve copes with the kink.
5. Cost: medium. Needs a cheap surrogate of what Part B does for a single basin (level a known volume over known
   elevations), valid while no spill occurs; the real Part B still runs once per pass for routing. Needs the
   basin membership of marginal cells from the last B call.
6. Failure modes: y(x) is only piecewise smooth, so Anderson sees a kinked residual (it already does at w = 0).
   If a basin spills or merges during the inner solve the surrogate is wrong until the next B call. On MPI, a basin
   spanning ranks needs a reduction (sum of volumes) per residual evaluation.
7. References (VERIFIED in search results):
   - Lanzkron, P.J., Rose, D.J., Wilkes, J.T. (1996). An analysis of approximate nonlinear elimination. SIAM J. Sci.
     Comput. 17(2), 538-559. https://epubs.siam.org/doi/10.1137/S106482759325154X
   - Cai, X.-C., Li, X. (2011). Inexact Newton methods with restricted additive Schwarz based nonlinear
     elimination for problems with high local nonlinearity. SIAM J. Sci. Comput. (volume/pages UNVERIFIED).
     https://www.fst.um.edu.mo/personal/wp-content/uploads/2022/01/cl_sisc.pdf
   - Liu, L., Hwang, F.-N., Luo, L., Cai, X.-C., Keyes, D.E. (2022). A nonlinear elimination preconditioned inexact
     Newton algorithm. SIAM J. Sci. Comput. https://www.fst.um.edu.mo/personal/wp-content/uploads/2023/07/lulu2022.pdf

### M8. Iterative aggregation-disaggregation: accelerate a slow fixed-point iteration with one unknown per group (Chatelin and Miranker 1982)
1. Field: numerical linear algebra (also Markov chains, input-output economics, dynamic programming); the ancestor of
   aggregation multigrid.
2. Problem: a successive-approximation iteration x <- T(x) converges slowly because of a few slow modes that are
   nearly constant on known groups. After each sweep, form the residual, AGGREGATE it to p group totals, solve a
   p x p system for group corrections, DISAGGREGATE (additively or multiplicatively), continue.
3. Mapping: this is the direct cure for "each pass achieves m/n of its aim". The slow mode is "constant over a
   basin". After a pass, sum the evaporation mismatch over each basin's marginal cells (one number r_b per basin).
   The aggregated equation says how the basin responds: a change dE in total sink changes each of its n cells'
   level by dE/A_b. So scale the per-cell update by the known gain n/m (more exactly A_b / A_marginal): 
   E_new = E_old + (A_b/A_marg) * (mismatch), then clamp to [LOW, HIGH]. p = number of marginal basins; the p x p
   system is diagonal if basins do not interact within a pass. No derivative of Part B is needed, only its known
   leveling property. Conservation is untouched because only the sink estimate changes, not the placement.
4. Edge drying/wetting: the clamp to [LOW, HIGH] can bind on some cells; then m changes and the gain must be
   recomputed over the cells still unclamped (an active-set flavor of the aggregated solve; equivalently solve the
   scalar piecewise-linear basin equation of M3 for the level).
5. Cost: lowest of all. A few lines in the existing pass loop plus a per-basin reduction. A fair test on the 32-cell
   bowl: does 0.28, 0.16, 0.036 at 4, 8, 16 passes become convergence in 2 to 3 passes.
6. Failure modes: gain is exact only if the basin is truly leveled and the groundwater response during the step is
   small relative to the surface storage; otherwise the gain is an overestimate and could overshoot (damp it, or
   estimate the scalar gain per basin from two successive passes: a scalar secant per basin, which is black-box
   safe). Convergence theory in the paper is for linear problems.
7. Reference (VERIFIED in search results): Chatelin, F., Miranker, W.L. (1982). Acceleration by aggregation of
   successive approximation methods. Linear Algebra and its Applications 43, 17-47.
   doi:10.1016/0024-3795(82)90242-7. https://portal.mardi4nfdi.de/wiki/Item:Q1164373

### M9. Prairie-pothole fill-and-spill parameterizations (WDPM, PCM, HGDM, HDS)
1. Field: cold-region / prairie hydrology.
2. Problem: thousands of depressions that fill, spill, merge, and evaporate. WDPM moves water on the DEM itself;
   PCM replaces each wetland by a conceptual store with an area-volume relation and applies runoff and evaporation
   fluxes to the stores; HGDM/HDS collapse all depressions into one "meta" depression with a hysteretic
   storage-to-contributing-fraction curve.
3. Mapping: PCM is the closest to "one number per basin with evaporation on the water area". Unknown = volume per
   depression; evaporation = rate * A(V). Confirms the M1/M4 form is the field's standard; adds the observation
   (Shook and Pomeroy 2011) that water-area versus storage is HYSTERETIC at the complex scale because filling and
   drying follow different connection paths.
4. Edge drying/wetting: through A(V) only; explicit daily steps, so a pond can be over-drawn and is clipped at zero.
6. Failure modes: these are explicit, clipped schemes; they do not address an implicit groundwater coupling.
   Hysteresis warns that a single-valued A(L) per basin holds only within one node of the depression tree.
5. Cost: nothing to implement beyond M1/M4; value is as a check on the functional form.
7. References (VERIFIED in search results):
   - Shook, K.R., Pomeroy, J.W. (2011). Memory effects of depressional storage in Northern Prairie hydrology.
     Hydrological Processes. https://research-groups.usask.ca/hydrology/documents/pubs/papers/shook_pomeroy_2011.pdf
   - WDPM: the Wetland DEM Ponding Model. https://harvest.usask.ca/items/2cb52972-210f-4901-88ac-036d24466e9a
   - HGDMr vignette (Hysteretic and Gatekeeping Depressions Model):
     https://cran.r-project.org/web/packages/HGDMr/vignettes/HGDMr_examples.html
   - HDS revised formulation, EGU24-13230 (abstract only): https://meetingorganizer.copernicus.org/EGU24/EGU24-13230.html

### M10. Statistical microtopography: inundated fraction as a smooth function of water level (CLM surface water; TOPMODEL family)
1. Field: land-surface models.
2. Problem: within a grid cell, sub-cell elevations are assumed normally distributed with standard deviation
   sigma_micro; the inundated fraction f_h2osfc is an error function of the surface water level d relative to the
   mean elevation. Fluxes to the atmosphere are area-weighted by this fraction.
3. Mapping: a per-CELL regularization. Replace the HIGH/LOW switch by
   E(w) = LOW + (HIGH - LOW) * f(w), f(w) = 0.5*(1 + erf(w / (sqrt(2)*sigma))), with sigma a declared sub-cell relief.
   The sink is then a smooth, monotone function of the cell's own unknown and can sit inside Part A's implicit
   residual. No basin unknown; the group effect is left to the coupling passes.
4. Edge drying/wetting: a marginal cell is fractionally wet by construction, so the sliding mode becomes an
   ordinary equilibrium at the w where E(w) balances supply.
5. Cost: low to medium (the sink becomes implicit in w; the lagged per-pass E disappears).
6. Failure modes: sigma is a new parameter that Andy did not ask for and it sets the settled state of thin films
   (it is a proposal, not a detail). As sigma -> 0 the stiffness of the switch returns. It does not by itself fix
   the m/n leveling slowdown if the sink stays lagged between passes; it fixes it only if E(w) is evaluated inside
   the solve. A whole-step sink evaluated at end-of-step w can still over-draw unless treated implicitly.
7. References (VERIFIED in search results):
   - Ekici, A., Lee, H., Lawrence, D.M., Swenson, S.C., Prigent, C. (2019). Ground subsidence effects on simulating
     dynamic high-latitude surface inundation under permafrost thaw using CLM5. Geosci. Model Dev. 12, 5291-5300
     (end page UNVERIFIED). https://gmd.copernicus.org/articles/12/5291/2019/
   - CLM4.5 Technical Note (surface water store): https://docs.cesm.ucar.edu/models/cesm2/land/CLM45_Tech_Note.pdf
   - TOPMODEL saturated-area fraction: NOT searched, UNVERIFIED.

### M11. Power-law volume-area-depth relation for a depression (Hayashi and van der Kamp 2000)
1. Field: wetland hydrology.
2. Problem: A(h) = s*(h/h0)^(2/p), V(h) by integration: two constants per depression replace the full table.
3. Mapping: a smooth closed-form A(L), V(L) per basin for the scalar solves of M1/M3/M4; gives an analytic
   derivative for Newton and removes the step-function problem of a table built from flat cells.
4. Edge drying/wetting: area goes continuously to zero with depth.
5. Cost: trivial, but it is an approximation to geometry we already hold exactly.
6. Failure modes: breaks exact consistency with Part B's leveling (the level it implies will not match the cells),
   so it would violate exact conservation unless used only as a preconditioner/gain estimate. Low priority for us.
7. Reference (VERIFIED in search results): Hayashi, M., van der Kamp, G. (2000). Simple equations to represent the
   volume-area-depth relations of shallow wetlands in small topographic depressions. Journal of Hydrology
   237(1-2), 74-85. doi:10.1016/S0022-1694(00)00300-0.

### M12. Multipoint constraints: master-slave elimination vs penalty vs Lagrange multiplier (finite elements)
1. Field: structural finite elements (rigid links, tied nodes, hanging nodes).
2. Problem: impose u_i = u_master for a set of nodes. Three standard ways: (a) eliminate the slaves (reduces the
   system; the group becomes one unknown); (b) penalty (a stiff fictitious element; exact only as weight -> inf);
   (c) Lagrange multipliers (saddle-point system; exact; adds unknowns).
3. Mapping: (a) is "one level per basin" inside Part A: a prolongation P (basin level -> its wet cells) and the
   reduced residual P^T F(P L). In matrix-free form this costs a gather and a scatter per residual. (b) is a large
   lateral surface conductance that makes the solver level the lake itself. (c) is Part B seen as an exact
   projection onto the constraint set.
4. Edge drying/wetting: the set of constrained nodes changes with the solution (which cells are under the level),
   which makes the constraint NONLINEAR and non-smooth; the search summary notes master-slave elimination is
   classically limited to linear constraints, with a 2024 extension to smooth nonlinear ones. Ours is non-smooth.
5. Cost: high (changes Part A's unknowns) for (a); low but stiff for (b).
6. Failure modes: (b) ill-conditioning; (a) eliminating constraints can densify the operator; dependent constraints.
7. References (VERIFIED in search results): Master-slave elimination scheme for arbitrary smooth nonlinear
   multi-point constraints, Computational Mechanics (2024). doi:10.1007/s00466-024-02463-7 (authors UNVERIFIED);
   Kratos MPC interface wiki (lists Felippa's MultiFreedom Constraint notes):
   https://github.com/KratosMultiphysics/Kratos/wiki/%5BKratosAPI%5D-MultiPoint-Constraint-(MPC)-interface/2de29993aec2d2e5c70217cc05e516956e72be48
   Felippa's notes themselves: UNVERIFIED (not opened).

### M13. Bordered systems / Sherman-Morrison-Woodbury for a low-rank coupling
1. Field: numerical linear algebra.
2. Problem: (A + U C V^T) x = b with rank p << N: solve with A alone p+1 times and a p x p capacitance system; or
   keep the border and use block elimination. Benzi and Faccio treat (A + gamma U U^T) x = b by preconditioned
   Krylov methods when direct SMW is too costly.
3. Mapping: linearized, the basin leveling is a rank-(number of marginal basins) update to Part A's operator: each
   basin contributes one vector (indicator of its cells / area). In principle the leveled response is obtained from
   p extra solves with A. For us each solve with A is the expensive thing, so SMW as such is a poor fit; its value
   is conceptual: it says the missing information is ONE scalar gain per basin, which M8 supplies from geometry
   and a secant supplies from two passes.
4. Edge drying/wetting: none (linear theory).
5. Cost: high if done literally (p extra implicit solves); low in the degenerate scalar-gain form.
6. Failure modes: the Sherman-Morrison formula can be numerically unstable (Hashemi 2025 analyzes this and
   stabilizes by iterative refinement); dense capacitance matrix if basins interact.
7. References (VERIFIED in search results):
   - Benzi, M., Faccio, C. (2022, arXiv date). Solving linear systems of the form (A + gamma U U^T) x = b by
     preconditioned iterative methods. arXiv:2206.10444. https://arxiv.org/abs/2206.10444
   - Hashemi, B. (2025, author per search summary). Instability of the Sherman-Morrison formula and stabilization
     by iterative refinement. arXiv:2510.01696. https://arxiv.org/abs/2510.01696

### M14. Interface quasi-Newton for black-box partitioned coupling, restricted to the group unknowns (IQN-ILS)
1. Field: fluid-structure interaction.
2. Problem: two black-box solvers coupled through interface data; the fixed-point residual on the INTERFACE
   unknowns only is driven to zero with a least-squares approximation of the inverse Jacobian built from the
   history of passes. No derivatives of either solver are needed.
3. Mapping: choose the interface unknown to be small and aggregated: one number per marginal basin (total
   evaporation charged to the basin this step, or its level). The coupling residual per basin is R_b(E_b) =
   (water that left at the surface) - E_b. With one unknown per basin and basins nearly independent, IQN reduces to
   a SCALAR SECANT per basin: two passes give the slope (which should come out near m/n), the third lands on the
   root. This is the black-box, derivative-free version of M8 and does not need the leveling gain to be known.
   Our existing Anderson loop is inside Part A; this would be a second, tiny acceleration on the outer pass loop,
   acting on aggregated numbers.
4. Edge drying/wetting: the slope changes when a cell enters or leaves the marginal set; a secant then
   mispredicts once and recovers. Safeguard with a bracket [LOW*A, HIGH*A_wet-capable] and bisection fallback.
5. Cost: low. Three passes expected instead of tens, if the scalar picture holds.
6. Failure modes: distributing the basin total back to cells needs a rule (the water-limited clamp already gives
   one: fill cells in elevation order, as M3); basins that exchange water within a pass are not independent, then a
   small dense least-squares (true IQN-ILS) replaces the scalar secants.
7. References (VERIFIED in search results):
   - Degroote, J., Bathe, K.-J., Vierendeels, J. (2009). Performance of a new partitioned procedure versus a
     monolithic procedure in fluid-structure interaction. Computers and Structures (title from search summary;
     journal and DOI UNVERIFIED).
   - Lindner et al. / Spenke et al. (2020). A multi-vector interface quasi-Newton method with linear complexity for
     partitioned fluid-structure interaction. arXiv:2001.07947 (author list UNVERIFIED).
     https://arxiv.org/abs/2001.07947

### M15. Level-pool (Modified Puls) reservoir routing
1. Field: engineering hydrology (HEC-HMS, WRF-Hydro, NWS SSARR).
2. Problem: a reservoir with a horizontal surface: dS/dt = I - O(h), S = S(h) from a storage-elevation(-area)
   table; solved per step by an implicit scalar relation (storage-indication curve) or iteration.
3. Mapping: the same scalar budget as M1 with outflow O(h) = spill over the sill. Confirms that the basin budget
   including the SPILL can be one monotone scalar equation; Part B already does the spill exactly, so the scalar
   solve only needs the no-spill branch plus a cap at the sill level.
4. Edge drying/wetting: through the elevation-area table (HEC-HMS conic formula between table rows).
5. Cost: nil beyond M1.
6. Failure modes: none new. The sources found do not describe evaporation on a varying area or the solver.
7. References (VERIFIED in search results): WRF-Hydro model physics documentation ("simple level pool routing
   scheme"): https://wrf-hydro.readthedocs.io/en/latest/model-physics.html ; NWS SSARR reservoir note:
   https://www.weather.gov/media/owp/oh/hrl/docs/24ssarresv.pdf . HEC-HMS Technical Reference: not opened,
   UNVERIFIED.

Additional verified references that belong to M2 (found later):
- Casulli, V., Stelling, G.S. (2011). Semi-implicit subgrid modelling of three-dimensional free-surface flows. Int.
  J. Numer. Meth. Fluids 67(4), 441-449. doi:10.1002/fld.2361.
  https://repository.tudelft.nl/record/uuid:93d77706-4df2-4531-a18f-74798c07bbe0
- 3Di "Subgrid method" documentation (an operational code built on these tables):
  https://docs.3di.lizard.net/h_subgrid.html (seen in results, not opened).
- Nonlinear multilevel solution strategies for diffusive wave flood models in perforated domains.
  arXiv:2406.06189 (two-level coarse correction wrapped as a fixed-point map and accelerated with Anderson; authors
  UNVERIFIED). https://arxiv.org/abs/2406.06189 . Closest hit for "coarse space + Anderson" on a diffusive-wave
  problem like Part A.

## Sources checked

- Q1 "MODFLOW 6 LAK package lake stage Newton-Raphson water budget stage-area-volume table wetted area drying lake":
  useful (mf6 readthedocs gwf-lak, ModelMuse help, LAK3 readme). No page describing the MF6 wetted-area formula.
- Q2 "Casulli 2009 high-resolution wetting and drying algorithm ... subgrid bathymetry": useful (iris.unitn.it,
  doi 10.1002/fld.1896; arXiv 2505.18743 cites it for DG).
- Q3 "Defina 2000 two-dimensional shallow flow equations for partially dry areas": useful (unipd handle, DOI).
- Q4 "Merritt Konikow 2000 Lake package LAK3 ... dry lake": useful (pubs.usgs.gov wri004167; MODFLOW-NWT modified
  LAK3 input). Nothing on LAK under the NWT Newton solver specifically (dead end).
- Q5 "multisegment well model ... well constraint switching rate control pressure control Newton convergence":
  useful (OPM arXiv 1910.06059; Stanford SFI/MSWell pages). Several patents: dead ends.
- Q6 "floating potential conductor finite element constraint equipotential ... total charge condition": useful
  (arXiv 2006.02549; COMSOL docs).
- Q7 "nonlinear elimination ... Lanzkron Rose Wilkes; Cai Li": useful (um.edu.mo PDFs of Cai-Li and NEPIN).
- Q8 "Yamazaki 2011 CaMa-Flood ... subgrid topography flooded area fraction": useful (u-tokyo pages). DOI not shown.
- Q9 "Chatelin Miranker 1982 acceleration by aggregation": useful (MaRDI portal, DOI).
- Q10 "Brugnano Casulli iterative solution of piecewise linear systems": useful (author PDF, arXiv 0912.3222).
- Q11 "prairie pothole fill-and-spill hysteretic depressional storage ...": useful (Shook and Pomeroy 2011, WDPM,
  HGDMr, EGU24-13230). No primary HDS paper found.
- Q12 "Lanzkron Rose Wilkes 1996 analysis of approximate nonlinear elimination": useful (SIAM DOI page).
- Q13 "OPM Flow well control switching oscillation ... limit number of switches": DEAD END for OPM specifics
  (patents, one MRST mailing-list thread on a rate spike at the switch).
- Q14 "Community Land Model ... h2osfc microtopography fractional area standing water Swenson Lawrence": useful
  (GMD 12, 5291, 2019). Nothing on lake evaporation.
- Q15 "multipoint constraints finite element master-slave elimination penalty Lagrange ... Felippa": partly useful
  (Springer 10.1007/s00466-024-02463-7, Kratos wiki). Felippa notes not retrieved.
- Q16 "two-level coarse correction Anderson acceleration fixed-point iteration deflation slow modes aggregation":
  one hit (arXiv 2406.06189). Nothing on deflation/aggregation of slow modes in a nonlinear partitioned iteration.
- Q17 "HydroGeoSphere OR ParFlow lake representation ... switching potential evaporation numerical oscillation":
  DEAD END (application papers; a 2025 HESS ParFlow reservoir module).
- Q18 "Sedillot Casulli Stelling 2011 subgrid ... nested Newton": the author list in my query was wrong; results
  point to Casulli and Stelling 2011 and Casulli's nested-Newton confined/unconfined work.
- Q19 "level pool reservoir routing implicit solve storage-elevation-area evaporation ... WRF-Hydro OR HEC-HMS":
  weak (WRF-Hydro docs, SSARR note); no solver detail.
- Q20 "Sherman-Morrison-Woodbury low-rank update matrix-free Krylov ... bordered system": partly useful (arXiv
  2206.10444, 2510.01696, 1808.07677).
- Q21 "Hayashi van der Kamp 2000 ... volume-area-depth": useful (DOI).
- Q22 "Casulli Stelling 2011 semi-implicit subgrid modelling ...": useful (TU Delft record, DOI).
- Q23 "interface quasi-Newton partitioned coupling black-box ... IQN-ILS Degroote 2009": partly useful (arXiv
  2001.07947; core.ac.uk PDFs not opened).

## Ranking

Top 3 to try first for THIS scenario:

1. **Per-basin scalar solve on the sorted-elevation profile (M1 + M3 + M4).** One unknown per marginal basin, its
   level L (or stored volume). The basin water budget with evaporation charged on wetted area is a monotone,
   piecewise-linear scalar equation; walk its breakpoints (finite termination, Brugnano and Casulli) and return
   the level plus the fractional rate on the one cell where the root lands in a jump. That fraction IS the sliding
   mode. Why first: it removes the m/n factor at its source (the group is solved as a group), it uses only
   geometry Part B already has, it conserves exactly because it only chooses E, and it is what MODFLOW LAK and
   CaMa-Flood do. Integrating the scalar basin ODE piece by piece over the step gives time-of-wetness per cell and
   so no dependence on step size. Open design point to bring to Andy: whether the scalar solve sits once per
   coupling pass (cheap, Part B untouched) or inside every residual evaluation of Part A (M7, stronger, more work).

2. **Aggregated gain or per-basin secant on the existing pass loop (M8, M14).** Keep the water-limited rule but
   multiply the correction by the basin gain A_basin / A_marginal (iterative aggregation-disaggregation), or
   estimate the gain from two passes with a scalar secant per basin (interface quasi-Newton reduced to one number
   per basin). Why second: it is the smallest change (a few lines and one per-basin reduction), is fully
   black-box with respect to Part B, and directly tests the diagnosis "each pass achieves m/n of its aim" on the
   8-of-32 bowl. If the diagnosis is right, 0.28 at 4 passes should become near-converged in about 3. It is ranked
   below 1 only because the gain changes when the clamp binds or the marginal set changes.

3. **Wet fraction as a continuous function of level inside the implicit solve (M2, M10).** Make the sink
   E = LOW + (HIGH - LOW) * f(w) with f a subgrid wet fraction (Casulli's porosity function; CLM's error function),
   evaluated inside Part A's residual so no cell is ever classified. Why third: it is the most principled removal
   of the switch and has a convergence theory for monotone tables, but it introduces a sub-cell relief parameter
   that sets the thin-film state (a proposal for Andy, not an implementation detail), and it does not by itself
   address leveling, which happens in Part B after the solve.

Looked for and did not find:
- Any integrated code (HydroGeoSphere, ParFlow, MIKE SHE, GSFLOW) documenting the ponded/not-ponded evaporation
  switch or its oscillation. The search returned application papers only. Not searched: MIKE SHE, GSFLOW, LISFLOOD,
  Noah-MP, MODFLOW SFR/UZF, TOPMODEL, Peaceman, volume-of-fluid / cut-cell.
- The MODFLOW 6 LAK formula for wetted area and evaporation limiting on a drying lake (only input-option pages).
- OPM or other simulator documentation of how well-control flip-flop is suppressed (my statement in M5 item 4 is
  from memory, UNVERIFIED).
- A paper that combines a matrix-free operator, a Krylov or Anderson solve, and a bordered system with a few global
  unknowns in one method.
- Any source that treats a group constraint whose membership (the wet edge) changes non-smoothly with the group
  unknown, other than the Casulli line of work. That combination appears to be covered only there.
- No page was opened in full; all verification is from search-result titles, URLs, and summaries. Page ranges,
  volumes, and theorem statements should be checked against the DOIs before any of this is cited in writing.

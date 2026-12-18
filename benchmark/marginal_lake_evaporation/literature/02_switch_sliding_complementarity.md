STATUS: COMPLETE

# Angle 02: the switch (discontinuous right-hand side, sliding modes, complementarity)

Scenario: /tmp/claude-1000/-home-awickert-models-WTM/5cda2eec-2805-4e04-8db5-e1ddd57882d4/scratchpad/lit/SCENARIO.md

Each method: (1) name and field; (2) problem solved; (3) mapping onto our scenario; (4) sliding answer in one implicit
step, or still iterated; (5) cost to try; (6) failure modes; (7) references.

Provenance rules for this file:
- "Verified" = the reference appeared in search results in this session with the stated authors/title/venue, or its
  page was returned. No full text was read. Anything else is marked UNVERIFIED.
- Every "mapping" paragraph is MY derivation from the cited idea, not a claim made by the cited paper. Treat each as
  a hypothesis. Worked numbers are hand arithmetic on the scenario's values (HIGH 2.0, LOW 0.1, film 0.1, slopes 1 and
  0.25, dt = 1), not output of any run.

## The common formulation (what most of the methods below reduce to)

Notation: dE = HIGH - LOW; theta in [0,1] is the wet fraction of the step for a cell; E = LOW + theta * dE.

The switch as a set-valued law: theta in H(w), with H(w) = {1} for w > 0, {0} for w < 0, and the whole interval [0,1]
at w = 0. The sink grows with w, so -E(w) is a monotone (dissipative) set-valued term, the same sign structure as dry
friction. A backward-Euler step on this inclusion has a unique solution and lands ON w = 0 with a fractional theta
whenever HIGH would overdraw and LOW would leave water. Three equivalent ways to write it per cell:

(a) Second complementarity pair inside Part A (the form asked about). Split w = wp - wm, wp >= 0, wm >= 0.
      0 <= theta      perp  wm >= 0     (theta can exceed 0 only if the cell is not below ground)
      0 <= 1 - theta  perp  wp >= 0     (theta can be below 1 only if the cell has no standing water)
    together with the cell balance S(w) - S(w_old) = dt * (flux divergence + q - LOW - theta * dE).
    With the existing obstacle 0 <= (w_max - w) perp shed >= 0, each cell is in one of four states: dry-free
    (theta = 0), sliding (w = 0, theta unknown), wet-free (theta = 1), capped (w = w_max, shed unknown).
(b) Projection (semismooth) form, one equation, same style as the existing obstacle:
      theta - proj_[0,1]( theta + c * w ) = 0   for any c > 0.
(c) Enthalpy form, no extra unknown: define the monotone "storage plus step evaporation" graph
      h = S(w) + dt * dE * theta,   theta in H(w).
    h has a vertical jump of height dt * dE at w = 0, so its inverse w = beta(h) is single-valued, continuous and
    piecewise linear with a FLAT piece of width dt * dE. Solve the balance for h; recover w = beta(h) and
    theta = (h - S(0)) / (dt * dE) clipped to [0,1]. A cell on the flat piece is the "mushy" (sliding) cell.

What this does and does not buy in OUR coupled problem (hypothesis, to be measured): it removes the flip-flop and the
overdraft inside one Part A solve for a GIVEN source q. It does not by itself remove the m/n factor, because that
factor comes from Part B re-leveling the basin after the marginal cells change. See methods 6 and the ranking for the
basin-level version that does.

## Methods

### 1. Implicit (backward) Euler on the differential inclusion; set-valued sliding-mode control (control theory)
(2) Discretizes x' in f(x) - Sgn(x) with the set-valued term evaluated at the END of the step. Each step solves a
    generalized equation that, in simple cases, is a projection onto an interval. Explicit or lagged evaluation gives
    a limit cycle (numerical chattering); the implicit form removes it and reaches the surface in finite steps.
(3) Exactly our flip-flop: lagging E by one pass is the explicit scheme. The implicit multiplier theta is the wet
    fraction. Form (b) above is their projection.
(4) Yes within Part A for fixed q: one implicit step gives w = 0 and fractional theta with no pass-to-pass iteration
    on the switch. Outer A-B passes still needed for the basin leveling.
(5) Low to moderate: one more pointwise projection in the Part A residual; theta stored per cell.
(6) Only first-order accurate through a switch. Hand example: film 0.1 with no supply; the exact answer dries at
    t = 0.05 and ends at w = -0.38 (evaporated 0.195); backward Euler ends at w = 0 with theta = 0 (evaporated 0.1).
    No sawtooth, steady states exact, but the transient is O(dt). Higher-order or theta-method treatment of the
    set-valued term brings chattering back in the multiplier (my recollection of Huber et al.; UNVERIFIED), so in a
    second-order one-step scheme with an explicit (trapezoidal) stage, the switch term should be taken fully implicit.
(7) Acary and Brogliato, "Implicit Euler numerical simulations of sliding mode systems", INRIA RR-6886 (2009); journal
    version Systems and Control Letters 59 (2010) (volume UNVERIFIED). Huber, Acary, Brogliato 2016, "Lyapunov
    stability and performance analysis of the implicit discrete sliding mode control", IEEE TAC 61(10), 3016-3030,
    DOI 10.1109/TAC.2015.2506991, https://tripop.inrialpes.fr/people/acary/publications/Huber.ea_IEEETAC2015.pdf

### 2. Filippov systems: event-driven versus time-stepping; regularization (dynamical systems)
(2) Solutions of x' = f1 or f2 across a surface; on the surface the Filippov vector field is the convex combination
    that keeps the state on it. Event-driven codes locate the switch time and integrate the sliding field; time-stepping
    codes step across; regularization replaces the jump by a steep ramp of width eps.
(3) Filippov's convex-combination coefficient IS theta. Event-driven per cell: time to dry t* = film / (HIGH - net
    supply rate); charge HIGH for t*, LOW for dt - t*. Regularization: E = LOW + dE * clip(w/eps, 0, 1) inside Part A.
(4) Event-driven gives the time-weighted answer for a single cell exactly (it reproduces the 0.195 of the hand
    example) but cannot be used globally with 1e8 cells and a single implicit step; it is usable as a per-cell
    PREDICTOR for theta. Regularization gives sliding in one step only if the ramp is treated implicitly.
(5) Predictor: very low. Ramp: very low (one line in the sink), provided it is inside the implicit solve.
(6) Ramp: a new parameter eps; stiff (sink slope dE/eps); the settled state depends on eps (film of thickness
    theta * eps), though not on dt. If the ramp is lagged instead of implicit, stability needs eps > about dt * dE,
    which reintroduces the step-size dependence. In higher-codimension cases the regularized limit can depend on the
    ramp shape (Guglielmi and Hairer); ours is codimension 1 per cell, where it does not.
(7) Dieci and Lopez 2012, "A survey of numerical methods for IVPs of ODEs with discontinuous right-hand side",
    J. Comput. Appl. Math. 236, 3967-3991, https://people.math.gatech.edu/~dieci/preps/DieciLopez-Fili5.pdf
    Guglielmi and Hairer, "Solutions leaving a codimension-2 sliding", https://www.unige.ch/~hairer/preprints/leaving-cod2.pdf
    and "An efficient algorithm for solving piecewise-smooth dynamical systems",
    https://www.unige.ch/~hairer/preprints/comput-pws.html (years/venues UNVERIFIED).

### 3. Stewart's reformulation: Filippov system as a dynamic complementarity system; FESD (optimization / control)
(2) Writes the set-valued step function as the solution map of a small linear program; its KKT conditions turn the
    Filippov system into a dynamic complementarity system (DCS). FESD additionally lets the step size vary so a switch
    falls exactly on a step boundary (full order of accuracy recovered).
(3) Form (a) above is this construction for one switching function w. It is the precise statement of "a second
    complementarity condition inside the same solve".
(4) Yes within Part A (it is method 1 written as complementarity). FESD's exact switch detection is per-system, not
    per-cell, so it does not transfer to a grid with one global dt.
(5) Moderate: two more inequality pairs per cell in the active-set logic; in practice only marginal cells are ever in
    the sliding state.
(6) Degenerate cells (w = 0 and theta exactly 0 or 1) make the active set cycle; standard for min-type NCP functions.
(7) Nurkanovic, Sperl, Albrecht, Diehl, "Finite Elements with Switch Detection for Direct Optimal Control of Nonsmooth
    Systems", arXiv:2205.05337. Nurkanovic, Frey, Pozharskiy, Diehl 2023, "Finite Elements with Switch Detection for
    Direct Optimal Control of Nonsmooth Systems with Set-Valued Step Functions", arXiv:2303.18066.

### 4. Differential variational inequalities; maximal monotone operators (applied analysis)
(2) x' = f(x,u), u solves a variational inequality in x. Unifies ODEs with discontinuous right-hand sides, DAEs and
    complementarity systems; solved by Euler time-stepping with one finite-dimensional VI per step. For monotone
    set-valued terms the implicit step is the resolvent, always well-posed.
(3) Supplies the well-posedness argument: because E increases with w, the implicit step with the set-valued sink has
    exactly one solution per step for any dt. That is the theoretical reason no dt-dependence or flip-flop survives.
(4) Yes (it is the theory behind methods 1 and 3).
(5) None; it is a framework, not an algorithm.
(6) Monotonicity is essential. If the high rate applied when DRY the same construction would be non-unique.
(7) Pang and Stewart 2008, "Differential variational inequalities", Math. Program. 113(2), 345-424,
    DOI 10.1007/s10107-006-0052-x. Peypouquet and Sorin, "Evolution equations for maximal monotone operators:
    asymptotic analysis in continuous and discrete time", arXiv:0905.1270. Brezis and Lions 1978, "Produits infinis de
    resolvantes", Israel J. Math., https://sites.math.rutgers.edu/~brezis/PUBlications/65-journal.pdf

### 5. Enthalpy method for the Stefan problem; mushy cells (heat transfer)
(2) Phase change on a fixed grid: enthalpy H(T) jumps by the latent heat at the melting temperature; solve for H and
    recover T through the single-valued inverse. A cell with H inside the jump is partly solid, partly liquid.
(3) Form (c) above. "Latent heat" = dt * dE; "temperature" = w; "liquid fraction" = theta. Standing water that must
    evaporate before the level can drop below ground is latent heat that must be removed before the cell can cool.
    Source-based variant (Voller): keep w as the unknown and carry theta as a source term updated by a pointwise
    correction each inner iteration; this fits a matrix-free fixed-point solver with Anderson directly.
(4) Yes within Part A. No extra unknown in the enthalpy form.
(5) Low to moderate. The pointwise inverse beta(h) is closed-form because S is nearly piecewise linear.
(6) Known: slow or stalling nonlinear convergence when many cells sit in the mushy state, since d(w)/d(h) = 0 there
    (the cell has zero response of level to storage); "apparent heat capacity" variants (a ramp) can miss latent heat
    when a cell jumps over the interval in one step; source-based is the robust one.
(7) "Fixed grid techniques for phase change problems: a review" (Voller, Swaminathan, Thomas 1990, Int. J. Numer.
    Methods Eng.; authors and venue UNVERIFIED, title seen at
    https://experts.umn.edu/en/publications/fixed-grid-techniques-for-phase-change-problems-a-review/).
    Comparative study of fixed-grid methods, Energies 14, 354 (2021), https://epub.uni-bayreuth.de/6430/1/energies-14-00354-v2.pdf
    (title UNVERIFIED).

### 6. Casulli wetting and drying with subgrid bathymetry; piecewise-linear systems; nested Newton (coastal hydrodynamics)
(2) Semi-implicit free-surface flow where cell volume V(eta) is a piecewise-linear, monotone function of the water
    level (wet area changes with level). The system V(eta) + T eta = b is "mildly nonlinear"; a Newton-type iteration
    with finite termination solves it exactly, conserves mass and never produces negative depth.
(3) Two mappings. (i) Cell level: S(w) + dt * E(w) is such a piecewise-linear monotone function, with a jump; the
    Brugnano-Casulli 2009 paper treats the two-sided-kink case with nested inner-outer iterations. (ii) BASIN level,
    the important one: a leveled basin with level L is one Casulli subgrid cell. Its volume V(L) is the hypsometric
    curve, its wet area A_wet(L) = dV/dL, and its step evaporation is dt * (HIGH * A_wet(L) + LOW * (A - A_wet(L))),
    set-valued only where L equals a cell's ground elevation. The basin balance V(L) + dt * Evap(L) = V_available is
    ONE scalar monotone equation per basin, solvable exactly by sorting the marginal cells' ground elevations. It
    needs no derivative of Part B: it is a wrapper that tells Part B how much volume to place.
(4) (ii) is the only item in this file that attacks the m/n factor directly: it resolves the marginal cells of a basin
    together with the basin's level in one scalar solve, instead of m/n per pass.
(5) Moderate: a per-basin sorted scan on the Part B rank. Needs the split of each basin's evaporation between
    "standing water" (this solve) and "below ground" (Part A) to be defined once and conserved.
(6) Groundwater exchange between the marginal cells and the lake is still Part A's, so outer passes remain, but the
    surface-water part of the switch no longer drives them. Basins that merge or spill inside the step change the
    hypsometric curve mid-solve (Part B already knows the spill elevations). Whether the remaining iteration is fast
    is unmeasured.
(7) Casulli 2009, "A high-resolution wetting and drying algorithm for free-surface hydrodynamics", Int. J. Numer.
    Methods Fluids 60(4), 391-408, DOI 10.1002/fld.1896. Brugnano and Casulli 2008, "Iterative solution of piecewise
    linear systems", SIAM J. Sci. Comput. 30, 463-472,
    https://people.dimai.unifi.it/brugnano/papers/sisc_30_%282008%29_463-472.pdf ; Brugnano and Casulli 2009,
    "Iterative solution of piecewise linear systems and applications to flows in porous media", SIAM J. Sci. Comput.
    31, 1858-1873, https://people.dimai.unifi.it/brugnano/papers/sisc_31_%282009%29_1858-1873.pdf ; Casulli and
    Zanolli 2012, "Iterative solutions of mildly nonlinear systems", J. Comput. Appl. Math. 236, 3937-3947 (seen in a
    reference list only).

### 7. Primal-dual active set = semismooth Newton (optimization with inequality constraints)
(2) Obstacle and bound-constrained problems solved by guessing the active set from the sign of (multiplier + c *
    constraint), solving the reduced system, repeating. Equivalent to semismooth Newton on the min/projection
    function; superlinear locally and mesh-independent for obstacle problems.
(3) This is what Part A already does for the upper bound. The evaporation switch adds a second, two-sided set: cells
    predicted sliding get w pinned to 0 and theta read off the residual; theta outside [0,1] releases the cell to
    dry-free or wet-free. Same data structures, same loop.
(4) Yes within Part A.
(5) Moderate (extend existing code path).
(6) Active-set cycling when a cell is degenerate; with a matrix-free Anderson fixed point (not a true Newton solve)
    the superlinear theory does not apply.
(7) Hintermuller, Ito, Kunisch, "The primal-dual active set strategy as a semismooth Newton method", SIAM J. Optim.,
    DOI 10.1137/S1052623401383558 (year UNVERIFIED).

### 8. Phase appearance and disappearance as nonlinear complementarity (multiphase porous media, reactive transport)
(2) A phase or mineral is either present (its amount > 0, equilibrium holds) or absent (amount = 0, undersaturated).
    Written as min(amount, deficit) = 0 and solved with semismooth Newton inside the global implicit step, replacing
    trial-and-error "primary variable switching" between Newton iterations.
(3) Standing water is the phase. "Present": w > 0, theta = 1. "Absent": w <= 0. The transition cell holds the
    constraint (w = 0) and frees the rate (theta), just as a mineral at equilibrium has an unknown dissolution rate.
    Kraeutle's one-step reactive-transport formulation is the closest structural match: transport (our diffusion)
    plus pointwise complementarity.
(4) Yes within the implicit solve.
(5) Moderate.
(6) Reported convergence difficulties of semismooth and smoothing Newton on these systems motivated interior-point
    alternatives (IFPEN group, HAL hal-03124622; details UNVERIFIED). Variable switching itself is reported to give
    non-smooth transitions at the saturated-unsaturated interface (arXiv:2510.13012).
(7) Lauser, Hager, Helmig, Wohlmuth 2011, "A new approach for phase transitions in miscible multi-phase flow in porous
    media", Adv. Water Resour. 34(8), 957-966. Kraeutle 2011, "The semismooth Newton method for multicomponent
    reactive transport with minerals", Adv. Water Resour. 34, 137-151, DOI 10.1016/j.advwatres.2010.10.004. Bui and
    Elman 2018, arXiv:1805.05801. Ben Gharbia and Jaffre 2014, Math. Comput. Simul. 99, 28-36 (title not opened).
    Forsyth, Wu, Pruess 1995, "Robust numerical methods for saturated-unsaturated flow with dry initial conditions in
    heterogeneous media", Adv. Water Resour.,
    https://wpfiles.mines.edu/wp-content/uploads/emg/EMG_papers/1995-B,_Forsyth-Wu_Pruess,%20Advances%20in%20water%20resources.pdf
    Diersch and Perrochet 1999, "On the primary variable switching technique for simulating unsaturated-saturated
    flows" (venue UNVERIFIED).

### 9. Atmospheric boundary-condition switching and Signorini conditions in Richards-equation codes (hydrology)
(2) Surface evaporation is a prescribed flux (potential rate) until the surface pressure head reaches a threshold,
    then the node becomes a fixed-head (Dirichlet) node and the flux becomes the unknown, limited by the soil. Seepage
    faces are the mirror case and are written rigorously as Signorini-type variational inequalities.
(3) Same structure as the sliding state: pin the level, solve for the flux, release when the flux leaves its bounds.
    CATHY, SWAP and others switch between nonlinear iterations (a lagged active set); Berninger, Kornhuber and Sander
    put the unilateral condition inside the solve by convex minimization, with no regularization parameter.
(4) Lagged switching: no, it is our current flip-flop with a different trigger. Variational-inequality version: yes.
(5) Low (it is methods 1/7 in hydrological language); useful mainly as precedent and vocabulary for the paper.
(6) Lagged switching is known to oscillate between the two boundary types (my recollection; UNVERIFIED in this
    session). Camporese et al. find the switching scheme adequate only for shallow root depths (a physical, not a
    numerical, limit).
(7) EGU2014-3272 abstract (CATHY psi_min switch), https://opac.geologie.ac.at/ais312/dokumente/EGU/EGU2014-3272.pdf ;
    Camporese et al. 2015, https://espace.inrs.ca/id/eprint/3815/1/P2750.pdf (title UNVERIFIED); SWAP manual App. E,
    https://swap.wur.nl/manual/E_numerical_scheme_soil_water_boundary_conditions.html ; Berninger and Sander,
    "Substructuring of a Signorini-type problem and Robin's method for the Richards equation in heterogeneous soil",
    https://refubium.fu-berlin.de/bitstream/fub188/19394/1/Pr-A-09-03.pdf ; Gatti et al., arXiv:2407.07865 (seepage as
    unilateral constraints; title not recorded).
    NOT FOUND: any paper that writes EVAPORATION (rather than seepage) as a complementarity condition.

### 10. Patankar and modified Patankar schemes (reactive flow, ocean biogeochemistry)
(2) Production-destruction systems where a sink must not drive a positive quantity negative. The sink is multiplied by
    (new value / old value), making it linearly implicit; the "modified" version weights the matching source the same
    way so the scheme stays conservative. Unconditionally positive for any dt.
(3) Charge the film f = S(w) - S(0) the high-rate excess as dE * f_new / f_old. By hand, with net supply rate s and
    dt = 1: f_new = f_old (f_old + s) / (f_old + dE), so the film decays geometrically (ratio tending to s / dE) and the
    effective excess rate tends to s: the sliding value, with no switch and no iteration. The film never reaches zero
    and the cell never flips.
(4) Yes, and it is linear in the unknown, so it sits naturally inside Part A.
(5) Very low: one weighting factor in the sink.
(6) Undefined for a cell that starts the step dry (f_old = 0) and receives water during it, so it needs a floor or a
    fallback, which is a parameter. First order in the standard form. Patankar-type schemes are documented to show
    spurious steady states and oscillations at large steps (arXiv:2108.07347, seen in results; I believe this is
    Torlo, Oeffner, Ranocha, "Issues with positivity-preserving Patankar-type schemes"; title UNVERIFIED). The
    conservative pairing needs a named destination for the water (here the atmosphere, so plain Patankar suffices).
(7) Burchard, Deleersnijder, Meister 2003, "A high-order conservative Patankar-type discretisation for stiff systems
    of production-destruction equations", Appl. Numer. Math., DOI 10.1016/S0168-9274(03)00101-6. Kopecz and Meister,
    "On order conditions for modified Patankar-Runge-Kutta schemes", arXiv:1702.04589; "Unconditionally positive and
    conservative third order modified Patankar-Runge-Kutta discretizations of production-destruction systems",
    arXiv:1703.05052. Patankar 1980, Numerical Heat Transfer and Fluid Flow (source-term linearization with
    non-positive slope; seen only through https://www.cfd-online.com/Wiki/Source_term_linearization).

### 11. Implicit and limited sink terms at wet-dry fronts (shallow-water finite-volume codes)
(2) Friction (and rain/infiltration) sources become stiff as depth tends to zero; codes treat them implicitly or
    semi-implicitly per cell after the flux update and cap the source so it cannot reverse the flow or empty the cell.
(3) The operator-split, pointwise-implicit version of our switch: after the flux update, solve the scalar cell problem
    f_new = f* - dt * dE * theta exactly (closed form: theta = clip(f* / (dt * dE), 0, 1)). This is the user's
    water-limited clamp, but applied inside each inner iteration rather than once per A-B pass.
(4) Yes per cell, if applied inside Part A's fixed-point map.
(5) Very low.
(6) Splitting error between the flux and the sink; well-balancing (lake at rest) must be rechecked.
(7) Michel-Dansac, Berthon, Clain, Foucher, well-balanced scheme with topography and Manning friction,
    https://www.math.sciences.univ-nantes.fr/~berthon/articles/friction_wb.pdf (year/venue UNVERIFIED). Chertock, Cui,
    Kurganov, Wu 2015, Int. J. Numer. Meth. Fluids, https://chertock.wordpress.ncsu.edu/files/2018/05/CCKW.pdf
    (title not recorded).

### 12. Nonsmooth contact dynamics: Moreau-Jean time-stepping, dry friction (mechanics)
(2) Rigid bodies with unilateral contact and Coulomb friction as a measure differential inclusion; one implicit step
    with velocities and step IMPULSES as unknowns, complementarity at the end of the step, no event detection, many
    contacts changing status in one step.
(3) Stick-slip is the same law: stick = sliding state (w = 0, force inside its interval), slip = force at a bound.
    The transferable idea is the choice of unknown: the step-integrated evaporation (an impulse, dt * E), not the
    rate. The solver never asks "which rate applies", only "how much left the cell this step".
(4) Yes; designed for exactly that.
(5) None beyond methods 1/7; a framing.
(6) First order; projected Gauss-Seidel solvers used in that field converge slowly on large coupled contact networks,
    which is the analog of our basin coupling.
(7) Ansys documentation of the Moreau-Jean method, https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_sim/rbd_mj_method.html ;
    Acary and Collins-Craft, JTCAM, https://jtcam.episciences.org/15960/pdf ; Moreau 1999, "Numerical aspects of the
    sweeping process", https://hal.archives-ouvertes.fr/hal-01349847/file/JJM2c.pdf (front matter only).

### 13. Equivalent control, duty cycle, averaging (relay and thermostat control, power electronics)
(2) A relay switching infinitely fast on a surface acts as its average, the "equivalent control", which is the value
    that makes the surface invariant; a PWM duty cycle realizes it.
(3) theta is the duty cycle. Equivalent control gives it WITHOUT iterating on the switch: evaluate the cell balance
    with w held at 0 and solve for the rate that keeps it there, theta_eq = (net supply at w = 0 - LOW) / dE, clipped.
(4) Yes; same result as method 7's sliding branch.
(5) None beyond method 7.
(6) Valid only while the cell is actually on the surface; entering and leaving are the active-set logic.
(7) Batlle et al., IMA J. (2016), https://web.mat.upc.edu/carles.batlle/fitxers/IMA2016.pdf (title UNVERIFIED).
    Utkin's original texts were NOT retrieved.

### 14. Caution for the solver: Anderson acceleration on a nonsmooth fixed-point map (numerical analysis)
(2) Convergence of Anderson acceleration is proved when the map is a smooth contraction plus a nonsmooth part with
    small Lipschitz constant; newer work treats max-type nonsmoothness by smoothing or active-manifold identification.
(3) Adding a second projection to Part A's map adds nonsmoothness that Anderson sees. Once the sliding set stops
    changing the map is smooth again, which is the "active manifold identification" regime.
(4) Not a method for the switch; a condition on methods 1, 5, 7.
(5) None; possibly restart the Anderson history when the sliding set changes.
(6) Stagnation while the active set is still changing.
(7) Bian, Chen, Kelley 2021, "Anderson acceleration for a class of nonsmooth fixed-point problems", SIAM J. Sci.
    Comput. 43(5), S1-S20, DOI 10.1137/20M132938X. "Anderson Acceleration in Nonsmooth Problems: Local Convergence via
    Active Manifold Identification", arXiv:2410.09420. Li and Bian 2024, arXiv:2412.07317.

### 15. Precedent in conceptual hydrology (context only)
Clark and Kavetski 2010, "Ancient numerical daemons of conceptual hydrological modeling: 1. Fidelity and efficiency of
time stepping schemes", Water Resour. Res. (https://agris.fao.org/search/en/records/6712240b7f591113e2a47a84): numerical
error from explicit fixed-step treatment of threshold fluxes can exceed structural error; they recommend fixed-step
implicit Euler or adaptive explicit Heun. Supports the direction (take the switch implicitly); offers no method beyond
those above. Their threshold-smoothing recommendations were not in the results (UNVERIFIED).

## Ranking

Top 3 to try first for this scenario.

1. The basin as one Casulli subgrid cell (method 6, mapping ii). Solve one scalar monotone equation per basin for the
   level, with evaporation HIGH on the wet area and LOW elsewhere, by a sorted scan over ground elevations; hand Part B
   the resulting volume. It is the only item here aimed at the measured cause of the slow convergence (each pass
   achieving about m/n), it keeps Part B a black box, it is exact and conservative, and the settled level cannot
   depend on dt because the equation's set-valued term absorbs the switch. Untested; the open question is how much
   iteration the groundwater exchange of the marginal cells still drives.

2. The switch as a second complementarity (or enthalpy) condition inside Part A (methods 1, 3, 5, 7; forms a, b, c).
   Removes the flip-flop and the overdraft within a single implicit solve, reuses the existing active-set machinery,
   and has a uniqueness guarantee because the sink is monotone in w. Take the switch term fully implicit even inside
   the second-order scheme. On its own it likely leaves the m/n factor; with item 1 the two cover the surface and the
   subsurface side of the same marginal cells.

3. The one-line implicit sinks as a cheap probe before building either (methods 10 and 11): Patankar weighting
   dE * f_new / f_old, or the pointwise closed-form clamp applied inside every inner iteration of Part A instead of
   once per A-B pass. An afternoon's test of whether moving the water limit inside the solve changes the pass count at
   all. Both carry a floor or a splitting error that would have to be Andy's call if kept.

Looked for and not found:
- Evaporation (as opposed to seepage) written as a variational inequality or complementarity condition in a Richards
  or integrated hydrology code.
- The HYDRUS atmospheric-boundary switching algorithm in detail; ParFlow and HydroGeoSphere equivalents (not searched
  separately).
- Numerical (min(supply, demand), oscillation) treatment of water-limited evaporation in land-surface-model papers.
- A convergence-rate statement for implicit Euler with a discontinuous monotone right-hand side.
- Kirkland, Hills, Wierenga 1992 and Kavetski's variable-switching or smoothing papers.
- A sub-step "time to ponding" scheme under the name "time compression approximation".
- Any work combining a discontinuous sink with a non-differentiable leveling (fill-spill) operator; the basin-level
  mapping in method 6 is my construction, not a published method.

## Sources checked

Batch 1 (queries):
- "Acary Brogliato implicit Euler numerical chattering-free sliding mode control set-valued signum" - useful
- "Dieci Lopez survey numerical methods Filippov systems sliding motion event-driven regularization" - useful
- "nonlinear complementarity formulation phase appearance disappearance ... Lauser Hager Helmig Wohlmuth" - Lauser paper
  not returned; Bui and Elman, Ben Gharbia and Jaffre returned
- "Hintermuller Ito Kunisch primal-dual active set strategy as a semismooth Newton method" - useful
- "modified Patankar Runge-Kutta ... Burchard Deleersnijder Meister 2003" - useful
- "atmospheric boundary condition switching Richards equation ... CATHY HYDRUS" - CATHY found, HYDRUS not described

Batch 2 (queries):
- Lauser Hager Helmig Wohlmuth title query - confirmed
- "enthalpy method Stefan problem mushy cell fixed grid Voller source-based method phase change review" - review title found
- "Moreau-Jean time-stepping scheme nonsmooth contact dynamics Coulomb friction ..." - useful
- "Brezis maximal monotone operator implicit Euler differential inclusion resolvent Yosida ..." - background only; no
  result on convergence rate for a discontinuous monotone right-hand side
- "shallow water wetting drying sink term ... 'cannot remove more water than available'" - exact phrase not found;
  friction limiting found
- "Casulli 2009 high-resolution wetting and drying ..." - confirmed; "nested Newton" not confirmed in that paper
- "Kirkland Hills Wierenga 1992 Kavetski variable switching Forsyth Wu Pruess 1995 ..." - Forsyth, Diersch found;
  Kirkland and Kavetski NOT found

Batch 3 (queries):
- "Nurkanovic Diehl 'finite elements with switch detection' Stewart reformulation ..." - useful
- "Brugnano Casulli 'iterative solution of piecewise linear systems' nested Newton ..." - useful
- "Clark Kavetski 'ancient numerical daemons' ..." - confirmed; nothing on smoothing
- "Stewart Anitescu time-stepping differential variational inequalities Pang Stewart 2008 ..." - Pang and Stewart confirmed
- "evaporation boundary condition Richards equation variational inequality Signorini ..." - seepage only; dead end for evaporation
- "relay hysteresis thermostat sliding mode equivalent control Utkin duty cycle averaging ..." - power-electronics
  papers only; Utkin not retrieved
- "Anderson acceleration nonsmooth fixed point ... Bian Chen Kelley" - confirmed

Batch 4 (queries):
- "Patankar source term linearization negative slope ... 1980" - secondary sources only (CFD-Wiki)
- "time to ponding within time step ... 'time compression approximation' sub-step" - dead end; SWAP manual found
- "land surface model evaporation limited by available water supply ... min formulation numerical oscillation" - dead end
- "Guglielmi Hairer 'solutions leaving a codimension-2 sliding' ..." - Hairer preprints found
- "Kraeutle 'The semismooth Newton method for multicomponent reactive transport with minerals'" - confirmed

No page was opened in full; all verification is at the level of search-result records and abstracts.

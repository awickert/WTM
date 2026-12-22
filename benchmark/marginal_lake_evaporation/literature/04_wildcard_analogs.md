STATUS: COMPLETE

# 04 Wild-card analogs: mathematically compatible problems from other fields

Angle: restate the problem until it matches a solved one. Deliberately not covered (other searchers): Aitken /
Anderson / interface quasi-Newton acceleration; discontinuous right-hand sides, sliding modes and complementarity as
such; lake-wise unknowns and partial cells as such. Where an idea below touches one of those, it is because the
analog field arrives at it by a different road, and the overlap is flagged.

**Verification standard used here.** "VERIFIED (search)" means the reference appeared in web-search results in this
session with matching authors, title, venue and a URL or DOI. I did NOT open any full text. Statements about what a
paper contains come from abstracts and search snippets only. Every mapping onto our scenario (item 4 of each idea) is
my own HYPOTHESIS, untested, not something the cited paper claims.

**One number computed here** (python, from the residuals in SCENARIO.md: 0.28, 0.16, 0.036, 0.024, 0.0015 at passes
4, 8, 16, 40, 100). Geometric per-pass contraction factor of the residual between successive reported passes:
4->8: 0.869; 8->16: 0.830; 16->40: 0.983; 40->100: 0.955; overall 4->100: 0.947. The scenario's own model "each pass
achieves m/n of its aim" predicts 1 - m/n = 0.75 for m = 8, n = 32. The observed factors are all SLOWER than 0.75, and
are not constant. So the m/n explanation is at best part of the story, and any fix that only rescales by n/m (ideas 1
and 2) should be expected to help, not to finish the job. This matters for the ranking.

---

## Findings

### 1. Projected Uzawa with the wrong step length (contact mechanics with bounded friction; Bingham flow)

1. **Name, field.** Uzawa iteration and its preconditioned / inexact / accelerated variants; saddle-point problems,
   frictional contact (Tresca friction: a multiplier confined to a box), viscoplastic (Bingham) flow.
2. **Restatement.** E on a marginal cell is a Lagrange multiplier for the constraint "w = 0 on this cell", and it is
   confined to the box [LOW, HIGH]. Inside the box the cell "sticks" at the surface (the sliding mode); at a bound it
   "slips" (fully wet or fully dry). That is the structure of Tresca friction (stick / slip with a bounded tangential
   multiplier) and of Bingham flow (unyielded / yielded with a bounded stress).
3. **Problem it solves.** Find (u, lambda) with A(u) + B^T lambda = f, lambda in a convex set K, complementarity
   between lambda and the constraint residual g(u). Uzawa: solve for u with lambda frozen, then
   lambda <- Proj_K(lambda + rho g(u)). Convergence is linear with factor governed by rho times the spectrum of the
   Schur complement S = B A^-1 B^T; it is slow when rho is far from 1/S, and the standard cure is a preconditioner
   for S (search summary of the Hu & Zou and Bramble-Pasciak-Vassilev line; Wikipedia "Uzawa iteration").
4. **Mapping (hypothesis).** The rule we tried, E_new = clamp(E_old + [S(w) - S(0)], LOW, HIGH), IS a projected Uzawa
   step with rho = 1. The scenario says the response of a marginal cell's water to its own E is about m/n because
   Part B levels the basin; that is the Schur complement, so the textbook step is rho ~ n/m per basin (4 here), with
   n and m read off Part B's output (no derivatives needed). Conservation is untouched: E is still charged exactly.
   The second lesson from this field is that Uzawa is known to be linear and slow in general, and that people moved
   to (a) accelerated dual methods (FISTA on the dual, reported "orders of magnitude" faster than ALG2/ADMM for
   Bingham, needing only the same sub-solves) and (b) primal-dual active set = semismooth Newton (idea 5).
5. **Cost.** A few lines: one multiplier per basin on the update. One of the cheapest things on this list.
6. **Why it might not fit.** (i) The observed contraction (0.83 to 0.98 per pass) is slower than the 0.75 the m/n
   model predicts, so the true "Schur complement" is not just m/n; over-relaxing by n/m could overshoot on some
   basins and under-correct on others. (ii) m changes between passes as cells enter and leave the marginal set, which
   is exactly when Uzawa-type methods stall. (iii) Momentum (FISTA) overlaps the acceleration searcher's ground.
7. **References.**
   - "Uzawa iteration", Wikipedia, https://en.wikipedia.org/wiki/Uzawa_iteration . VERIFIED (search).
   - Q. Hu, J. Zou, inexact Uzawa papers (SIAM J. Matrix Anal. Appl. 2001; Numer. Math. 2002; SIAM J. Optim. 2006),
     PDFs listed at https://www.math.cuhk.edu.hk/~zou/publication/ . VERIFIED (search) as to existence; exact titles
     not confirmed, treat titles as UNVERIFIED.
   - J. Koko (2008), Uzawa block relaxation domain decomposition for two-body contact with Tresca friction,
     HAL hal-00678467. VERIFIED (search); venue not confirmed.
   - T. Treskatis, M. A. Moyers-Gonzalez, C. J. Price (2016), "An accelerated dual proximal gradient method for
     applications in viscoplasticity", arXiv:1509.05084 (J. Non-Newtonian Fluid Mech.). VERIFIED (search).
   - S. Hueber, G. Stadler, B. Wohlmuth, "A primal-dual active set algorithm for three-dimensional contact problems
     with Coulomb friction", SIAM J. Sci. Comput., https://cims.nyu.edu/~stadler/papers/friction3d.pdf .
     VERIFIED (search); year (2008) from memory, UNVERIFIED.

### 2. Water-filling / continuous knapsack: one scalar root-find per basin (communications, resource allocation, economic dispatch)

1. **Name, field.** Water-filling; projection onto the (capped) simplex; the continuous quadratic knapsack problem;
   breakpoint-search algorithms. Convex optimization, communications, operations research.
2. **Restatement.** A fixed supply (the basin's water for the step) is shared LEVEL across n members, each with a
   floor (its ground elevation) and a member-specific piecewise-linear response (evaporation is HIGH if the level is
   above its ground, LOW if below, capped by what it holds). Find the level.
3. **Problem it solves.** min sum_i f_i(x_i) s.t. sum_i x_i = V, l_i <= x_i <= u_i. The KKT conditions reduce it to
   ONE monotone piecewise-linear scalar equation in the multiplier (here: the lake level), solved exactly by sorting
   the breakpoints, O(n log n), or by median search, O(n) (Brucker 1984; Kiwiel 2007, 2008), or by Newton on the
   scalar equation (Ang et al. 2021, "roughly O(n) on average").
4. **Mapping (hypothesis).** Because Part B levels a basin, the basin's end-of-step state is one number, its level
   eta. Basin balance: Vol(eta) + dt * Etot(eta) = (water delivered to the basin this pass), where Vol is the
   hypsometric volume and Etot(eta) = sum over cells of the step-averaged rate implied by eta (HIGH for cells well
   under water, LOW for cells well above, fractional for the cells the level passes through or that run dry within
   the step). Both terms are monotone in eta, so the root is unique and a breakpoint search over the basin's sorted
   cell elevations finds it exactly. Run this per basin BETWEEN Part A solves to set all the marginal E values in one
   shot, instead of nudging them cell by cell at gain m/n. It is derivative-free, exact, conservative by
   construction, O(n log n) per basin, and trivially cheap next to a Part A solve.
5. **Cost.** Moderate: needs each basin's sorted cell elevations (Part B very likely already has them, since it
   levels) and the per-cell step-average rate as a function of level (idea 6 supplies the closed form). No change to
   Part A. Part B stays a black box if the root-find is a separate post-processing pass over its output; it would be
   cleaner inside B.
6. **Why it might not fit.** (i) It assumes the water delivered to the basin is known for the pass; in fact Part A's
   lateral exchange responds to the level, so this is an exact inner solve inside an outer iteration, not a
   one-shot answer. (ii) Basins merge and spill; the scalar problem must follow B's tree (a level that reaches the
   spill elevation changes which basin it is). (iii) This IS a lake-wise unknown, so it overlaps searcher (c); what
   this field adds is the exact, sort-based algorithm and the uniqueness argument.
7. **References.**
   - W. Wang, C. Lu (2015), "Projection onto the capped simplex", arXiv:1503.01002. VERIFIED (search).
   - A. M. S. Ang, J. Ma, N. Liu, K. Huang, Y. Wang (2021), "Fast projection onto the capped simplex with
     applications to sparse regression in bioinformatics", arXiv:2110.08471. VERIFIED (search) for title and arXiv
     number; the author list is from memory, UNVERIFIED.
   - K. C. Kiwiel (2008), "Breakpoint searching algorithms for the continuous quadratic knapsack problem",
     Math. Programming, doi 10.1007/s10107-006-0050-z. VERIFIED (search).
   - K. C. Kiwiel (2007), "On linear-time algorithms for the continuous quadratic knapsack problem", J. Optim.
     Theory Appl. 134, 549-554, doi 10.1007/s10957-007-9259-0. VERIFIED (search).
   - P. Brucker (1984), O(n) algorithm for quadratic knapsack problems (Oper. Res. Lett.). Cited by the above per
     search summary; exact title UNVERIFIED.
   - M. Patriksson, C. Stromberg (2015), "Algorithms for the continuous nonlinear resource allocation problem: new
     implementations and numerical studies", arXiv:1501.07035. VERIFIED (search) for title and arXiv number; authors
     from memory, UNVERIFIED.

### 3. The enthalpy method for melting: a "mushy" cell pinned at the switching value (heat transfer, solidification)

1. **Name, field.** Fixed-grid enthalpy / source-based methods for Stefan problems; Voller and Swaminathan's
   linearized source update.
2. **Restatement.** A cell undergoing isothermal phase change sits AT the melting temperature while its liquid
   fraction moves between 0 and 1. Our marginal cell sits AT w = 0 while its rate fraction moves between LOW and
   HIGH. The free boundary (shoreline / melt front) is captured, not tracked.
3. **Problem it solves.** Implicit heat conduction with a latent-heat source that switches on at T = Tm. The naive
   iteration "solve temperatures with the liquid fraction frozen, then update the liquid fraction from the
   temperature overshoot" is the exact analog of our pass, and it is documented as slow: ANSYS Fluent's theory guide
   says updating the liquid fraction directly "usually results in poor convergence of the energy equation", and a
   2021 Energies review says Swaminathan and Voller showed the source-term method "was rather slow for isothermal
   phase change" (both from search snippets). The cure (Voller & Swaminathan 1991) is to LINEARIZE the source in the
   unknown and put its slope into the implicit operator, then correct the fraction afterwards.
4. **Mapping (hypothesis).** Move the switch inside Part A instead of between passes: write the sink on a
   near-marginal cell as E_old + (dE/dw)(w - w_old) with a steep slope, so the diagonal of the implicit operator
   knows that evaporation rises as the cell floods. In the sharp limit this is a pinned cell: w = 0 enforced, E read
   back from the residual and clipped to [LOW, HIGH]. Part A already has active-set / semismooth machinery for the
   upper obstacle; this is a second, two-sided constraint handled the same way.
5. **Cost.** Moderate to high: a change inside the matrix-free residual of Part A plus set logic; no extra solves.
6. **Why it might not fit.** In our problem the level of a flooded marginal cell is set by Part B's leveling, not by
   Part A; a cell pinned at w = 0 inside A may sit in a lake whose level B then moves. The enthalpy analogy is exact
   only for cells at the edge of standing water that A itself resolves. The steep slope also stiffens the Anderson
   fixed-point solve.
7. **References.**
   - V. R. Voller, C. R. Swaminathan (1991), "General source-based method for solidification phase change",
     Numerical Heat Transfer B 19(2), 175-189. VERIFIED (search, scilit.net record).
   - C. R. Swaminathan, V. R. Voller (1992), "A general enthalpy method for modeling solidification processes",
     Metallurgical Transactions B. VERIFIED (search, experts.umn.edu record).
   - V. R. Voller, C. R. Swaminathan, B. G. Thomas (1990), "Fixed grid techniques for phase change problems: a
     review", Int. J. Numer. Methods Eng. Title VERIFIED (search, experts.umn.edu); authors, year and venue from
     memory, UNVERIFIED.
   - ANSYS Fluent Theory Guide, section 15.4 "Energy Equation" (solidification and melting). VERIFIED (search).
   Note: Voller is at the University of Minnesota (experts.umn.edu), should Andy want to ask in person.

### 4. Piecewise-linear systems with finite termination (semi-implicit free-surface hydrodynamics)

1. **Name, field.** Brugnano-Casulli Newton-type and nested Newton methods for "mildly nonlinear" systems; Casulli's
   wetting and drying algorithm. Coastal / shallow-water numerics.
2. **Restatement.** Part A's stored-water law S(w) with a corner is a piecewise-linear volume function on top of a
   linear (M-matrix) exchange operator: V(eta) + T eta = b.
3. **Problem it solves.** Systems max-type or V(eta) + T eta = b with V monotone piecewise linear and T an M-matrix.
   Existence, uniqueness, and a Newton-type iteration that reaches the EXACT solution in a finite number of steps,
   monotonically; the nested version handles V that is a difference of two convex pieces, with finite bounds on inner
   and outer iterations. Mass is conserved exactly through wetting and drying (2008 and 2009 abstracts, via search).
4. **Mapping (hypothesis).** Two uses. (a) If the step-averaged evaporation is written as a monotone piecewise-linear
   function of the cell's water (it is: LOW, then a ramp limited by what is present, then HIGH), it can be folded
   into V and the whole marginal-cell problem becomes part of one monotone piecewise-linear system with a finite,
   monotone Newton iteration and no flip-flop. (b) The monotone-convergence proof explains why the either-or rule
   cycles: a jump DOWN in the sink as water rises is the wrong sign for monotonicity; the water-limited ramp has the
   right sign.
5. **Cost.** High if adopted as the solver for Part A (it wants an assembled T or at least a linear inner solve);
   low if used only as the design rule "make the sink a monotone piecewise-linear function of the unknown and
   linearize it by pieces".
6. **Why it might not fit.** Our exchange law is a nonlinear diffusion, not a fixed M-matrix, and the solver is a
   matrix-free Anderson fixed-point iteration, not Newton with a linear solve. Part B is not in this framework at
   all. Overlaps searcher (c) on the wetting-and-drying side.
7. **References.**
   - L. Brugnano, V. Casulli (2008), "Iterative solution of piecewise linear systems", SIAM J. Sci. Comput. 30,
     463-472. https://people.dimai.unifi.it/brugnano/papers/sisc_30_%282008%29_463-472.pdf . VERIFIED (search).
   - L. Brugnano, V. Casulli (2009), "Iterative solution of piecewise linear systems and applications to flows in
     porous media", SIAM J. Sci. Comput. 31, 1858-1873.
     https://people.dimai.unifi.it/brugnano/papers/sisc_31_%282009%29_1858-1873.pdf . VERIFIED (search).
   - V. Casulli (2009), "A high-resolution wetting and drying algorithm for free-surface hydrodynamics", Int. J.
     Numer. Methods Fluids 60(4), 391-408, doi 10.1002/fld.1896. VERIFIED (search).
   - Z. Sun, L. Wu, Z. Liu (2015), damped semismooth Newton method for the Brugnano-Casulli piecewise linear system,
     BIT Numer. Math., doi 10.1007/s10543-014-0514-0. VERIFIED (search); exact title UNVERIFIED.

### 5. Policy iteration (Howard's algorithm) = primal-dual active set (dynamic programming, American options)

1. **Name, field.** Howard's policy iteration; stochastic control, option pricing.
2. **Restatement.** Each cell chooses a "policy" from a finite list; with the policy frozen the problem is smooth;
   the policy is then re-chosen from the solution. Our either-or rule is a two-policy iteration (HIGH / LOW) that
   cycles because the correct answer needs a THIRD policy: "pinned at w = 0, rate free in [LOW, HIGH]".
3. **Problem it solves.** min over policies of (A_alpha x - b_alpha) = 0. Policy iteration is a semismooth Newton
   method; with monotone matrices it converges monotonically and terminates in finitely many steps (at most N + 1
   for the American-option obstacle problem, per search snippet), and for the obstacle problem it is identical to
   the primal-dual active set method of Hintermuller, Ito and Kunisch (Bokanowski, Maroso, Zidani 2009). A double
   obstacle version with finite termination exists in the same paper.
4. **Mapping (hypothesis).** Replace "update E by a relaxation" with "update the SET": classify each marginal cell as
   dry-LOW, wet-HIGH or pinned; with the set frozen, pinned cells have w = 0 imposed and E is an output. Re-classify
   from signs only (E outside [LOW, HIGH] releases the pin; w crossing 0 sets it). Convergence is then counted in
   set changes, typically a handful, rather than in a geometric tail.
5. **Cost.** Moderate: set bookkeeping in the coupling loop; the pinned constraint must be expressible to Part A
   (see idea 3) or to the per-basin scalar solve (idea 2).
6. **Why it might not fit.** The finite-termination and no-cycling results need monotone (M-matrix-like) structure
   for every frozen policy; Part B's leveling is a nonlocal, non-differentiable map and may break it. Overlaps
   searcher (b) in content (complementarity); what this field adds is the framing as a three-state policy and the
   termination count.
7. **References.**
   - O. Bokanowski, S. Maroso, H. Zidani (2009), "Some convergence results for Howard's algorithm", SIAM J. Numer.
     Anal. VERIFIED (search, academia.edu copy); volume and pages not confirmed.
   - M. Hintermuller, K. Ito, K. Kunisch (2002), "The primal-dual active set strategy as a semismooth Newton
     method", SIAM J. Optim. 13, 865-888. VERIFIED (search, cited with volume and pages inside the above); title
     from memory.
   - C. Reisinger, J. H. Witte, "On the use of policy iteration as an easy way of pricing American options",
     arXiv:1012.4976. VERIFIED (search) for title and arXiv number; authors from memory, UNVERIFIED.
   - M. Gargiani et al., policy iteration as exact semismooth Newton for finite MDPs, arXiv:2203.08678. VERIFIED
     (search); exact title UNVERIFIED.

### 6. The duty-ratio constraint of a converter in discontinuous conduction (power electronics)

1. **Name, field.** State-space averaging of switched (PWM) converters, and its extension to discontinuous
   conduction mode (DCM).
2. **Restatement.** A quantity that switches inside a period is replaced by its period average. In DCM the inductor
   current falls to ZERO part-way through the period and stays there, so the length of the conducting interval is not
   a control input: it is set by the state running out. That is our cell: the wet fraction of the step is set by the
   water running out.
3. **Problem it solves.** x' = A_k x + B_k u with k switching; averaged model x' = sum_k d_k (A_k x + B_k u). In DCM
   one of the d_k is unknown and is closed by an algebraic "duty-ratio constraint" derived from the within-period
   waveform. Sun et al. (2001) report that WHICH constraint is used decides the accuracy: one choice gives the older
   reduced-order models, a corrected one gives full-order models "more accurate than all previous models".
4. **Mapping (hypothesis).** Write E_eff = d * HIGH + (1 - d) * LOW with d the wet fraction, and close d
   algebraically from the within-step waveform of the cell's water rather than by iteration on E: for a cell that
   starts with surface water h0 and receives net inflow r per unit time, d = min(1, h0 / ((HIGH - r) dt)) when
   r < HIGH, else 1 (a cell fed faster than it evaporates stays wet). The lesson carried over is specific: derive d
   from the actual waveform (including the inflow during the step), because the "obvious" constraint gave the wrong
   dynamics there. Note the denominator: with r close to HIGH the wet fraction is very sensitive, which is the same
   sensitivity that makes the pass-to-pass iteration slow.
5. **Cost.** Low per cell (closed form). The real cost is obtaining r and h0 consistently with Part B's leveling,
   which is what idea 2 does per basin.
6. **Why it might not fit.** Averaging theory assumes the switching period is short compared with the dynamics; our
   "period" is the time step, which is not small, so the averaged model's accuracy guarantee does not transfer; only
   the closure idea does. The inflow r is itself an output of Parts A and B.
7. **References.**
   - R. D. Middlebrook, S. Cuk (1976), "A general unified approach to modelling switching-converter power stages"
     (IEEE PESC 1976); NASA NTRS record https://ntrs.nasa.gov/citations/19780021408 . VERIFIED (search).
   - S. Cuk (1977), Caltech PhD thesis, https://thesis.caltech.edu/1157/ (Part II treats discontinuous conduction).
     VERIFIED (search); year from memory.
   - J. Sun, D. M. Mitchell, M. F. Greuel, P. T. Krein, R. M. Bass (2001), "Averaged modeling of PWM converters
     operating in discontinuous conduction mode", IEEE Trans. Power Electron. 16(4), 482-492,
     doi 10.1109/63.931052. VERIFIED (search).

### 7. The Skorokhod reflection map: the exact "cannot go below zero" operator (queueing theory, probability)

1. **Name, field.** The one-sided Skorokhod problem / reflection map; fluid queues, reflected processes.
2. **Restatement.** A buffer (the cell's surface water) is drained at a demanded rate but cannot go negative. The
   shortfall between demand and what was actually taken is the "regulator". Event location inside the step (when does
   the cell run dry) is the same object seen as a time.
3. **Problem it solves.** Given a free path psi(t) (content if the floor were ignored), find the constrained path
   phi = psi + eta with phi >= 0, eta nondecreasing, eta growing only when phi = 0. Closed form:
   eta(t) = sup_{s <= t} [ -psi(s) ]^+ . The map is Lipschitz in the input path (constant 2 for the two-sided map on
   [0, a], per Kruk et al.), which is a well-posedness statement the either-or rule lacks.
4. **Mapping (hypothesis).** For each marginal cell, with psi(t) = h0 + (r - HIGH) t over the step, the unevaporated
   demand is eta(dt) = max(0, (HIGH - r) dt - h0), so the water actually taken at the high rate is
   HIGH * dt - eta(dt), exact, no iteration, never more than is present, and Lipschitz in (h0, r). This is the
   closed form behind ideas 2 and 6. A two-sided version (floor at 0 AND a cap at the obstacle) has the explicit
   formula of Kruk et al. if the upper obstacle should ever be folded in the same way.
5. **Cost.** Low: a formula. Same dependence on a consistent (h0, r) as idea 6.
6. **Why it might not fit.** The formula is exact for a single buffer with a known input path. Our buffers are
   coupled through Part B (the level is shared), so the "input path" of one cell depends on the others: the
   multidimensional Skorokhod problem with coupled buffers has no such closed form in general, which is why the
   per-basin aggregate (idea 2) is the natural carrier.
7. **References.**
   - L. Kruk, J. Lehoczky, K. Ramanan, S. Shreve (2007), "An explicit formula for the Skorokhod map on [0, a]",
     Annals of Probability 35(5), arXiv:0710.2977, https://projecteuclid.org/euclid.aop/1189000926 .
     VERIFIED (search).
   - L. Dieci, L. Lopez (2012), "A survey of numerical methods for IVPs of ODEs with discontinuous right-hand side",
     J. Comput. Appl. Math. 236, 3967-3991 (event-driven versus time-stepping methods). VERIFIED (search). Belongs
     to searcher (b); listed only as the entry point for event location.
   - L. Lopez, S. Maset (2018), "Time-transformations for the event location in discontinuous ODEs", Math. Comp. 87,
     doi 10.1090/mcom/3305. VERIFIED (search).

### 8. Modified Patankar schemes: a sink that cannot take more than is there (ocean biogeochemistry)

1. **Name, field.** Patankar and modified Patankar-Runge-Kutta (MPRK) schemes for production-destruction systems;
   marine ecosystem and chemistry models.
2. **Restatement.** A destruction (sink) term that, charged explicitly for a whole step, would drive a positive
   quantity negative.
3. **Problem it solves.** c_i' = sum_j (p_ij - d_ij). The Patankar trick weights each destruction term by
   c_i^{n+1} / c_i^n (making it implicit and linear in the unknown), and the "modified" version weights the matching
   production term the same way so that mass is conserved. Result: unconditionally positive AND conservative, at
   first, second and third order (Burchard et al. 2003; Kopecz & Meister 2018).
4. **Mapping (hypothesis).** Charge the high-rate evaporation on surface water h as HIGH * dt * (h_new / h_ref): a
   linear, implicit sink in Part A's diagonal, with no switch and no possibility of removing more than is present.
   A thin film then decays geometrically towards zero instead of overshooting below ground.
5. **Cost.** Low: one term in Part A's residual.
6. **Why it might not fit.** This is the idea I would be most careful with. (i) The Patankar weight is a numerical
   device whose transient depends on dt; the scenario forbids reintroducing a step-size dependence of the settled
   state, and that would have to be measured, not assumed. (ii) It never produces an exactly dry cell, so the
   wet/dry classification that drives HIGH versus LOW never switches cleanly. (iii) The choice of h_ref is a free
   parameter. (iv) It keeps evaporation proportional to depth for thin films, which is a different physical law
   from "HIGH for the wet fraction of the step".
7. **References.**
   - H. Burchard, E. Deleersnijder, A. Meister (2003), "A high-order conservative Patankar-type discretisation for
     stiff systems of production-destruction equations", Appl. Numer. Math., doi 10.1016/S0168-9274(03)00101-6.
     VERIFIED (search).
   - S. Kopecz, A. Meister, "On order conditions for modified Patankar-Runge-Kutta schemes", arXiv:1702.04589, and
     "Unconditionally positive and conservative third order modified Patankar-Runge-Kutta discretizations of
     production-destruction systems", arXiv:1703.05052. VERIFIED (search).

### 9. Balanced / rebalanced splitting and well-balanced schemes: design the split so the steady state is exact (combustion, shallow water)

1. **Name, field.** Balanced splitting (Speth, Green, MacNamara, Strang); well-balanced schemes for balance laws.
2. **Restatement.** Two operators solved in turn (A, then an instantaneous B) leave a splitting error that does NOT
   vanish at steady state, and that depends on the step size.
3. **Problem it solves.** u' = A(u) + B(u). Balanced splitting adds and subtracts a constant c_n,
   [A(u) + c_n] + [B(u) - c_n], chosen so each sub-step is separately at rest when the sum is; "rebalanced" splitting
   updates c_n from the previous step's result. The well-balanced literature makes the same point for source terms:
   fractional-step methods "have difficulty preserving such steady states" (LeVeque 1998 abstract, via search).
4. **Mapping (hypothesis).** Our q <- q + (P_new - P_old) is already a rebalancing constant: it is the part of B's
   action handed to A as a source so that A alone sits at the coupled steady state. The same device applies to E:
   carry each marginal cell's fractional E (and the marginal set) from the END of the previous step as the starting
   value for the next, rather than re-deriving it from the wet/dry state. At or near a settled state the first pass
   then starts on the fixed point, and the tens of passes are paid once, spread over the spin-up, not every step.
   This attacks the cost per step without touching the convergence rate.
5. **Cost.** Very low if E is not already warm-started (I do not know whether it is; that is a question for the
   code, and I did not read the code). One extra per-cell field in the checkpoint.
6. **Why it might not fit.** It helps only when the state changes slowly between steps (spin-up towards
   equilibrium, which is this model's main use, fits; a fast transient does not). Speth et al. also report that the
   stability of balanced splitting depends on the choice of c_n (per a 2017 arXiv follow-up), so a carried-over E
   can in principle sustain an oscillation between steps rather than damp it: the sawtooth would need to be checked.
7. **References.**
   - R. L. Speth, W. H. Green, S. MacNamara, G. Strang (2013), "Balanced splitting and rebalanced splitting", SIAM J.
     Numer. Anal. 51(6), 3084-3105, doi 10.1137/120878641; https://dspace.mit.edu/handle/1721.1/86001 .
     VERIFIED (search).
   - J. M. Greenberg, A. Y. LeRoux (1996), "A well-balanced scheme for the numerical processing of source terms in
     hyperbolic equations", SIAM J. Numer. Anal. 33, 1-16. VERIFIED (search, as cited in a reference list).
   - R. J. LeVeque (1998), quasi-steady wave-propagation algorithm (J. Comput. Phys.); preprint
     https://www.math.ntnu.no/conservation/1998/004.html . VERIFIED (search); exact title UNVERIFIED.
   - "Efficient time stepping for reactive turbulent simulations with stiff chemistry", arXiv:1712.00953 (stability
     of balanced splitting depends on c_n). VERIFIED (search); authors not recorded.

### 10. Nonlinear elimination: solve the few troublesome unknowns locally first (domain decomposition, reservoir simulation)

1. **Name, field.** Nonlinear elimination (Lanzkron, Rose, Wilkes); nonlinear-elimination preconditioned inexact
   Newton (Cai, Li; NEPIN).
2. **Restatement.** A global nonlinear iteration is held back by a small set of unknowns with strong LOCAL
   nonlinearity. Only a small share of our cells are marginal, and each global pass costs a full Part A solve.
3. **Problem it solves.** F(x) = 0 where an (inexact) Newton or fixed-point method "converges slowly at first".
   Identify the offending equations and variables, eliminate them by a cheap subspace nonlinear solve, then take the
   global step on the remainder. With the elimination, "full inexact Newton steps become acceptable" on problems
   where they were not (Cai & Li 2011 abstract, via search).
4. **Mapping (hypothesis).** Between global passes, iterate E (and B) to convergence on the SUBDOMAIN made of the
   basins that contain marginal cells, with everything outside frozen (lateral fluxes across the subdomain edge held
   at their last values). Tens of passes there cost tens of small solves, not tens of global ones. Since Part B is
   serial and cheap, and the marginal basins are a small share of the grid, the inner loop is cheap; the global pass
   count should then be set by how fast the frozen edge fluxes settle, not by m/n.
5. **Cost.** High in code: Part A must be runnable on a masked subdomain with frozen boundary fluxes (under MPI),
   and Part B on a subset of its tree.
6. **Why it might not fit.** If marginal basins are scattered over every rank and every large lake has a marginal
   rim, the "subdomain" is most of the lake area and the saving shrinks. The elimination theory is stated for Newton
   methods; for an Anderson fixed-point outer loop it is a heuristic.
7. **References.**
   - P. J. Lanzkron, D. J. Rose, J. T. Wilkes (1996), "An analysis of approximate nonlinear elimination", SIAM J.
     Sci. Comput. 17(2), 538-559, doi 10.1137/S106482759325154X. VERIFIED (search).
   - X.-C. Cai, X. Li (2011), "Inexact Newton methods with restricted additive Schwarz based nonlinear elimination
     for problems with high local nonlinearity", SIAM J. Sci. Comput. 33(2), 746-762. VERIFIED (search).
   - L. Liu, F.-N. Hwang, L. Luo, X.-C. Cai, D. E. Keyes (2022), NEPIN (nonlinear elimination preconditioned inexact
     Newton), SIAM J. Sci. Comput. VERIFIED (search); exact title UNVERIFIED.

### 11. Iterative aggregation / disaggregation: a small exact solve for the slow, group-level modes (Markov chains, input-output economics)

1. **Name, field.** Iterative aggregation-disaggregation (IAD) for nearly completely decomposable Markov chains.
2. **Restatement.** A system made of blocks that are tightly coupled inside and weakly coupled to each other (cells
   within a basin are tied by leveling; basins talk through spills and groundwater). Plain iteration is slow because
   of modes that are constant within a block.
3. **Problem it solves.** Stationary vector of a block-structured stochastic matrix with eigenvalues close to 1.
   IAD alternates (i) an exact solve of a small AGGREGATED problem with one unknown per block and (ii) a block
   Gauss-Seidel sweep that redistributes within blocks. It removes precisely the slow block-constant modes.
4. **Mapping (hypothesis).** The slowly converging part of our iteration is, by the scenario's own diagnosis, a
   basin-constant mode (a change on m cells smeared over n). An aggregate step with one unknown per basin (total
   evaporation, or level) solved exactly, followed by the existing per-cell pass as the "disaggregation", is the IAD
   pattern. Idea 2 is the exact aggregate solve for one basin; IAD adds the coupling BETWEEN basins as a small
   (thousands of unknowns) system.
5. **Cost.** Moderate; mostly the cost of idea 2 plus a basin-to-basin coupling matrix, which Part B's tree already
   encodes for spills.
6. **Why it might not fit.** Overlaps searcher (c). IAD theory is for linear stochastic matrices, and even there only
   LOCAL convergence is established in general (a 2025 paper states it knows no general global proof, per search
   snippet). Our aggregate problem is piecewise linear, not linear.
7. **References.**
   - R. Koury, D. F. McAllister, W. J. Stewart (1984), "Iterative methods for computing stationary distributions of
     nearly completely decomposable Markov chains", SIAM J. Algebraic Discrete Methods. VERIFIED (search).
   - "Nearly completely decomposable Markov chain", Wikipedia. VERIFIED (search).
   - "On mixed-precision iterative methods and analysis for nearly completely decomposable Markov processes",
     arXiv:2504.06378. VERIFIED (search); authors not recorded.

### 12. Generator limit switching in power-flow solvers: the same flip-flop, in another industry (power systems)

1. **Name, field.** PV-PQ bus-type switching for generator reactive-power limits in Newton power flow.
2. **Restatement.** An outer loop re-classifies units between two discrete types according to the solution of an
   inner solve, and the classification changes the equations. That is our either-or rule, pass by pass.
3. **Problem it solves.** A generator holds its voltage (PV) until its reactive output hits a limit, then holds the
   limit instead (PQ). Standard codes solve, check limits, switch types and re-solve; the literature calls the
   switching "a piecewise discontinuous function within a power flow simulation" and notes buses converted back and
   forth. The modern replacements put the condition INSIDE the solve: mixed-complementarity formulations,
   continuously differentiable "clip" models, semismooth Newton.
4. **Mapping (hypothesis).** Mostly a confirmation from an unrelated field that the cure is to carry a continuous
   third state (limit active, multiplier free) inside the solve, as in ideas 3 and 5. One practical device is also
   transferable at almost no cost: restrict switching within a step to one direction (a cell that has been moved
   from HIGH to fractional may not go back to HIGH in the same step), which guarantees termination of the set
   iteration.
5. **Cost.** The one-way rule: a few lines. The complementarity version: as ideas 3 and 5.
6. **Why it might not fit.** One-way rules terminate but can terminate on the wrong set. I found no paper that
   analyzes the cycling itself; the support is descriptive.
7. **References.**
   - "A mixed complementarity problem approach for steady-state voltage and frequency stability analysis",
     arXiv:2112.08308. VERIFIED (search); authors not recorded.
   - "Continuously differentiable analytical models for implicit control within power flow", arXiv:1811.02000.
     VERIFIED (search); authors not recorded.
   - "Bus type switching to reduce ...", arXiv:2511.08643. VERIFIED (search); title truncated in results.

### 13. Robust time stepping of bucket models with thresholds (conceptual hydrology)

1. **Name, field.** Kavetski, Kuczera, Clark: numerical artifacts of thresholds and fixed-step explicit schemes in
   conceptual rainfall-runoff models.
2. **Restatement.** A store with a threshold-switched flux, charged at a rate fixed over the step.
3. **Problem it solves.** Shows that sawtooth and step-size-dependent behavior of bucket models comes from the
   numerics, not the model; the remedy is unconditionally stable (implicit) integration plus careful SMOOTHING of
   thresholds. Clark & Kavetski (2010) report that numerical errors of fixed-step explicit schemes "routinely dwarf
   the structural errors" and recommend fixed-step implicit Euler or adaptive explicit Heun.
4. **Mapping (hypothesis).** The home-field statement of our problem, and a second opinion on idea 3: smooth the
   HIGH/LOW switch over a small depth and treat it implicitly inside Part A. The scenario's S(w) corner is already
   "lightly rounded", so the precedent for rounding exists in the code.
5. **Cost.** Low to moderate: a smoothed E(w) inside Part A's residual.
6. **Why it might not fit.** A smoothing width is a parameter Andy did not ask for, and the settled state then
   depends on it (though not on dt). A steep smoothed switch stiffens the Anderson iteration. It does not address the
   m/n dilution through Part B.
7. **References.**
   - D. Kavetski, G. Kuczera, S. W. Franks (2006), "Calibration of conceptual hydrological models revisited: 1.
     Overcoming numerical artefacts", J. Hydrol. VERIFIED (search). <!-- spelling: ok (title as published) -->
   - M. P. Clark, D. Kavetski (2010), "Ancient numerical daemons of conceptual hydrological modeling: 1. Fidelity and
     efficiency of time stepping schemes", Water Resour. Res. VERIFIED (search).
   - D. Kavetski, M. P. Clark (2010), "Ancient numerical daemons ...: 2." Water Resour. Res. VERIFIED (search);
     subtitle not recorded.

---

## Sources checked

All were web searches (standard mode); no full text was opened. 21 searches.

1. "projection onto capped simplex algorithm O(n) breakpoint search water-filling box constraints sum constraint" - hit (idea 2).
2. "Speth Green MacNamara Strang balanced splitting steady-state error operator splitting" - hit (idea 9).
3. "Kavetski Kuczera analytical solution within time step bucket model threshold fixed-step" - hit for the artifact papers (idea 13); NO analytical within-step solution paper found.
4. "policy iteration Howard algorithm obstacle problem semismooth Newton equivalence finite termination monotone M-matrix" - hit (idea 5).
5. "Brugnano Casulli iterative solution of piecewise linear systems wetting drying nested Newton finite termination" - hit (idea 4).
6. "state-space averaging switched converter Middlebrook Cuk duty cycle averaged model discontinuous conduction mode" - hit (idea 6).
7. "Burchard Deleersnijder Meister 2003 modified Patankar Runge-Kutta" - hit (idea 8).
8. "Voller Swaminathan 1991 general source-based method solidification phase change liquid fraction update convergence" - hit (idea 3).
9. "Uzawa algorithm convergence rate step size Schur complement preconditioned Uzawa contact friction bounded multiplier Tresca" - hit for general theory; no explicit rate for the bounded-multiplier case (idea 1).
10. "PV-PQ bus switching oscillation power flow complementarity formulation reactive power limits Newton cycling" - partial; no analysis of cycling found (idea 12).
11. "Skorokhod reflection map fluid queue regulator discrete time explicit formula" - hit for continuous-time formulas; no discrete-time numerical source (idea 7).
12. "iterative aggregation disaggregation Markov chains Koury McAllister Stewart" - hit (idea 11).
13. "Sun Mitchell Greuel Krein Bass 2001 Averaged modeling of PWM converters operating in discontinuous conduction mode" - hit (idea 6).
14. "nonlinear elimination Lanzkron Rose Wilkes; Cai Li ..." - hit for Cai & Li (idea 10).
15. "continuous quadratic knapsack problem linear time breakpoint algorithm Brucker 1984 Kiwiel 2008" - hit (idea 2).
16. "land surface model wet canopy fraction evaporation limited by interception storage within time step numerical oscillation implicit analytical solution" - DEAD END. Only model tech notes (Noah-MP, CLM, Mosaic); nothing on the storage-limited wet fraction as a numerical problem.
17. "Casulli 2009 high-resolution wetting and drying algorithm" - hit (idea 4).
18. "Dieci Lopez survey numerical methods IVPs ODEs discontinuous right-hand side event location" - hit (idea 7; belongs to searcher b).
19. "Lanzkron Rose Wilkes 1996 An analysis of approximate nonlinear elimination" - hit (idea 10).
20. "Bingham flow augmented Lagrangian Uzawa slow convergence ... Treskatis Moyers-Gonzalez Price" - hit (idea 1).
21. "well-balanced scheme source term steady state fractional step splitting error Greenberg LeRoux; LeVeque 1998" - hit (idea 9).

Restatements from the brief that I did NOT search (no budget, or judged to belong to another searcher): Baiocchi
transformation / dam problem; Hele-Shaw; level-set and front tracking; DAE index and projection methods;
asymptotic-preserving schemes (Jin); exponential integrators; Tarski fixed points; Walrasian tatonnement; local
time-stepping; economic dispatch "lambda iteration" (same mathematics as idea 2).

---

## Ranking

Read with the caveat at the top: the measured contraction (0.83 to 0.98 per pass) is slower than the 0.75 that the
m/n model predicts, so a pure gain correction is unlikely to be the whole cure.

**First: idea 2, the per-basin scalar root-find (water-filling / continuous knapsack), with the closed form of
ideas 6 and 7 for each cell's step-averaged rate.** It uses the one fact that makes our problem special (Part B
makes a basin a one-unknown object), it is exact and derivative-free, it conserves by construction, its cost is a
sort per basin against a full Part A solve per pass, and the monotone scalar equation has a unique root, so there is
nothing to tune. It replaces the slow tail of the E iteration by an exact inner solve.

**Second: idea 1, read the current rule as projected Uzawa and fix its step (gain about n/m per basin).** It is a
few lines and is the cheapest experiment on the list, so it is the right FIRST measurement even though I rank the
method second: if the per-pass factor does not drop to near zero with the n/m gain, that measures how much of the
slowness is NOT the leveling dilution, which decides how much idea 2 can deliver.

**Third: ideas 3 and 5 together, a three-state set iteration (dry-LOW, wet-HIGH, pinned at w = 0 with E as the
multiplier), i.e. the enthalpy method's mushy cell handled by policy iteration / primal-dual active set.** It is the
structurally complete answer (the flip-flop exists because the third state is missing), convergence is counted in
set changes, and Part A already has active-set machinery. It costs the most and its interaction with Part B's
leveling is the open risk.

Cheap add-on regardless of the above: idea 9 (carry E and the marginal set across steps), if the code does not
already do it. I did not check the code.

**Looked for and did not find.**
- A land-surface or hydrology paper that treats "evaporation limited by a thin store within a step" as a numerical
  problem with a wet-fraction closure (search 16). The Kavetski line covers thresholds in general, by smoothing.
- An analytical within-step solution for a bucket with a capped sink in the Kavetski / Kuczera papers (search 3).
- An explicit convergence rate or optimal step for Uzawa with a BOX-bounded multiplier (search 9).
- An analysis of cycling in PV-PQ switching (search 10); only descriptions and replacements.
- Any analog in which one side of the coupling is a non-differentiable, instantaneous LEVELING operator. Every
  analog above handles the switch; none handles the switch seen through a black-box projection. The per-basin
  scalar (idea 2) is my construction for that gap, not a cited method.

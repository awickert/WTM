STATUS: COMPLETE

# Accelerating / stabilizing a partitioned fixed-point iteration between two black-box solvers

Angle: breadth-first search across fields. Scenario: SCENARIO.md in this folder.
Notation used below: the outer iterate is x = (q, E) per cell (or E on the marginal cells only);
one pass is H(x) = "solve Part A with x, run Part B, apply the water-limited rule"; residual r = H(x) - x.
m = marginal cells in a basin, n = cells in the basin; a local update achieves about m/n of its aim.

Verification convention: a reference is listed as VERIFIED only if its title/authors/venue appeared in a
search result or a page opened in this session (URL given). Otherwise it is marked UNVERIFIED.

## Methods

### 1. Aitken dynamic relaxation (fluid-structure interaction, FSI)

1. Origin: partitioned FSI (Irons and Tuck 1969 form; popularized by Mok and Wall; journal treatment by Kuettler and Wall 2008).
2. Problem: x = H(x) between two black-box solvers; replaces x <- H(x) by x <- x + omega_k r_k with ONE scalar omega_k
   recomputed every pass from the last two residuals (a secant in the direction of the residual change):
   omega_k = -omega_{k-1} (r_{k-1} . (r_k - r_{k-1})) / |r_k - r_{k-1}|^2.
3. Mapping: x = the vector of E (or q) on the marginal cells; r = (water-limited rule's E_new) - E_old. If every pass
   achieves m/n of its aim, the residual contracts by (1 - m/n) per pass and Aitken finds omega ~ n/m after two passes
   (over-relaxation, omega > 1). A SINGLE global scalar is wrong here because m/n differs by basin. The natural variant
   is ONE AITKEN FACTOR PER BASIN (the dot products taken over that basin's marginal cells only). The basin partition is
   already known from Part B's graph. Needs from A and B: nothing but the iterates.
4. Black box / switch: needs no derivatives. With clamps (LOW/HIGH) the map is piecewise linear; Aitken is a secant and
   works on each linear piece; omega must be bounded (e.g. cap at n/m plus margin) and reset when the active set of
   clamped cells changes.
5. Cost: no extra solves; two stored vectors; ~20 lines. Per-basin version needs a basin label per cell (exists).
6. Failure modes: omega can go negative or huge when r_k - r_{k-1} is tiny or noisy (inner solve tolerance); one scalar
   cannot fix more than one slow mode; over-relaxation with a clamp can overshoot into the other branch. Carrying omega
   from the previous time step is standard and saves the first two passes.
7. Reference (VERIFIED in search results): U. Kuettler and W. A. Wall (2008), "Fixed-point fluid-structure interaction
   solvers with dynamic relaxation," Computational Mechanics 43, 61-72, doi:10.1007/s00466-008-0255-5.
   https://link.springer.com/doi/10.1007/s00466-008-0255-5 (abstract seen via search; full text not opened).

### 2. Interface quasi-Newton, IQN-ILS (FSI)

1. Origin: partitioned FSI, Degroote, Bathe and Vierendeels 2009.
2. Problem: same x = H(x); builds a least-squares approximation of the INVERSE Jacobian of the residual from the
   differences of past iterates and residuals (matrices V of residual differences, W of iterate differences), then takes
   a quasi-Newton step. Mathematically close to Anderson acceleration (type II).
3. Mapping: x = E (or q) restricted to the marginal cells (the "interface"). The defect in the scenario is exactly a
   low-rank coupling: within a basin the Jacobian of the pass is approximately I - (1/n) 1 1^T restricted to the m
   marginal cells, i.e. identity minus rank one PER BASIN. A secant method needs about one difference pair per
   independent slow mode. With thousands of basins iterating simultaneously, a GLOBAL least squares with a few columns
   cannot resolve one mode per basin unless the basins are decoupled (block-diagonal: solve a tiny least-squares per
   basin). Per-basin IQN with 1 column = per-basin Aitken (method 1).
4. Black box / switch: yes, designed for two black boxes; no derivatives. Not designed for clamps: when cells hit
   LOW/HIGH the secant information is stale; standard practice is filtering (QR with column dropping) and restarts.
5. Cost: no extra solves; stores k pairs of interface vectors (k ~ 3-10); QR of a k-column matrix. Code: ~100 lines,
   or use the preCICE library (method 3).
6. Failure modes: linearly dependent columns (needs filtering); stale columns after a regime change; the first pass is
   plain relaxation, so gains begin at pass 3.
7. Reference (VERIFIED in search results): J. Degroote, K.-J. Bathe and J. Vierendeels (2009), "Performance of a new
   partitioned procedure versus a monolithic procedure in fluid-structure interaction," Computers and Structures
   87(11-12), 793-801. Seen via https://core.ac.uk/download/55885097.pdf (citing record). DOI not opened: UNVERIFIED DOI.

### 3. Anderson acceleration of the OUTER iteration, and its nonsmooth theory

1. Origin: Anderson 1965 (integral equations); Pulay/DIIS in quantum chemistry is the same idea; modern numerical
   analysis from Walker and Ni 2011.
2. Problem: x = H(x); the new iterate is the combination of the last k iterates that minimizes the combined residual
   (a small least-squares problem). Equivalent to GMRES for linear H; a multisecant quasi-Newton method otherwise.
3. Mapping: Part A already uses Anderson INSIDE the implicit solve. This is Anderson on the OUTER pass, with
   x = (q, E) on marginal cells and H = one pass. Same caveat as IQN: one global Anderson with depth k resolves at
   most ~k slow modes per k passes; with thousands of basins each owning one slow mode with a different m/n, eigenvalues
   (1 - m/n) are spread over (0, 1) and a global depth-3 Anderson does not collapse them all. Block (per-basin) Anderson
   does.
4. Black box / switch: no derivatives. Theory for nonsmooth maps exists but is limited: Bian, Chen and Kelley prove
   local q-linear convergence of Anderson(1) when the map is a smooth contraction plus a nonsmooth part with SMALL
   Lipschitz constant; follow-ups treat max/clamp ("composite max") maps and smoothing variants. A clamp is covered in
   spirit; there is no acceleration guarantee across a change of active set.
5. Cost: no extra solves; k stored pairs; ~50 lines (or reuse the existing inner Anderson code).
6. Failure modes: Anderson iterates are affine combinations, so they can leave [LOW, HIGH] and can break exact
   conservation unless the accelerated quantity is one whose affine combinations still conserve (E on cells is fine if
   the budget is closed from the final E; an extrapolated P from Part B is NOT guaranteed to be a level placement).
   Stagnation with nonsmooth maps; needs damping/safeguard (accept the Anderson step only if the residual falls).
7. References (VERIFIED in search results): H. F. Walker and P. Ni (2011), "Anderson acceleration for fixed-point
   iterations," SIAM J. Numer. Anal. 49(4), 1715-1735, doi:10.1137/10078356X (https://en.wikipedia.org/wiki/Anderson_acceleration,
   https://core.ac.uk/download/47187107.pdf). W. Bian, X. Chen and C. T. Kelley (2021), "Anderson acceleration for a
   class of nonsmooth fixed-point problems," SIAM J. Sci. Comput. 43(5), S1-S20, doi:10.1137/20M132938X
   (https://www.polyu.edu.hk/ama/staff/xjchen/Anderson_Nonsmooth.pdf). W. Bian and X. Chen (2022), "Anderson
   acceleration for nonsmooth fixed point problems," arXiv:2209.10336 (https://arxiv.org/abs/2209.10336). Also seen:
   "Anderson acceleration in nonsmooth problems: local convergence via active manifold identification,"
   arXiv:2410.09420 (authors per search summary: Li, Bai, Wang, Wang; not opened).

### 4. Multi-vector quasi-Newton with reuse across time steps (IQN-IMVJ, preCICE)

1. Origin: FSI; Bogaers et al. and Lindner et al.; implemented in the open-source coupling library preCICE.
2. Problem: as IQN-ILS, but the inverse-Jacobian approximation from the PREVIOUS time step is kept and only updated
   (Broyden-like minimal change), so each new step starts with a good secant model rather than from nothing.
3. Mapping: the m/n ratios change slowly from step to step (the basin membership and the set of marginal cells move
   slowly). Whatever is learned (per-basin omega ~ n/m, or a per-basin secant matrix) should be CARRIED to the next
   step. In our case the "Jacobian" is cheap to store because it is block-diagonal by basin and rank one per block.
4. Black box / switch: yes for black boxes; switches make the carried model stale; preCICE uses restarts (RS-LS,
   RS-SVD) and filtering of near-dependent columns.
5. Cost: no extra solves; storage of a dense interface Jacobian in the original form (quadratic in interface size,
   infeasible at 1e8 cells unless blocked by basin); a 2020 linear-complexity variant (IQN-IMVLS) exists.
6. Failure modes: stale information after a regime change; cost of the dense Jacobian; tuning of restart/filter.
7. References (VERIFIED in search results): T. Spenke, N. Hosters and M. Behr (2020), "A multi-vector interface
   quasi-Newton method with linear complexity for partitioned fluid-structure interaction," arXiv:2001.07947
   (https://arxiv.org/pdf/2001.07947; authors from memory of the arXiv record, title verified: AUTHORS UNVERIFIED).
   preCICE class documentation for IQNIMVJAcceleration, https://precice.org/doxygen/main/classprecice_1_1acceleration_1_1IQNIMVJAcceleration.html.
   Original IMVJ papers (Bogaers et al. 2014; Lindner et al. 2015): named in search summaries, not opened: UNVERIFIED.

### 5. Kerker-preconditioned Pulay/DIIS mixing (electronic structure, SCF)

1. Origin: density-functional theory codes. Kerker 1981 (preconditioner); Pulay 1980 (DIIS); the standard pair in
   plane-wave codes.
2. Problem: self-consistent field x = H(x) for the charge density. "Charge sloshing": the response of the output to a
   small input change is dominated by LONG-WAVELENGTH components (a shared, collective response through the Coulomb
   interaction), so plain mixing oscillates or crawls. Kerker multiplies the residual by a diagonal operator in
   Fourier space, G^2/(G^2 + k0^2), that damps exactly those collective components; Pulay then accelerates the rest.
3. Mapping: this is the closest structural analogue found. The idea transfers as: DO NOT accelerate blindly;
   PRECONDITION THE RESIDUAL WITH A MODEL OF THE SHARED RESPONSE, then accelerate. Kerker damps the collective mode
   because there the response is too STRONG; ours is too WEAK by m/n, so our preconditioner AMPLIFIES the per-basin
   mean of the residual by n/m and leaves the within-basin deviation alone:
   dE = (r - mean_basin(r)) + (n/m) mean_basin(r)   [means over the basin's marginal cells].
   This is the exact inverse of the model Jacobian I - (1 - m/n) (1/m) 1 1^T restricted to marginal cells (inverse by
   Sherman-Morrison). "Basin index" plays the role of the Fourier wavevector; m and n come from Part B's graph and a
   count of marginal cells; no derivative of B is needed. Then run Anderson/Pulay (method 3) on the PRECONDITIONED
   residual to mop up model error.
4. Black box / switch: needs no derivatives, only a response MODEL. Tolerates the switch as well as the underlying
   mixing does; the clamp must be applied after the preconditioned update and m recounted each pass.
5. Cost: no extra solves; one pass over cells to form per-basin sums (an MPI reduction keyed by basin label); ~50 lines.
6. Failure modes: a wrong response model (Kerker fails for inhomogeneous systems such as slabs, where the response is
   not that of a homogeneous electron gas; the analogue here is a basin where water is NOT leveled within the pass, e.g.
   spill to a neighbor basin or merging basins, so the effective n changes); amplification of noise when m/n is tiny
   (n/m huge) so a cap is needed.
7. References (VERIFIED in search results): Y. Zhou et al. (2017/2018), "Applicability of Kerker preconditioning scheme
   to the self-consistent density functional theory calculations of inhomogeneous systems," arXiv:1707.00848
   (https://arxiv.org/pdf/1707.00848; first-author name from memory: AUTHORS UNVERIFIED, title verified).
   "Robust mixing in self-consistent linearized augmented planewave calculations," arXiv:2003.13533
   (https://ar5iv.labs.arxiv.org/html/2003.13533; title verified, authors not seen).
   G. P. Kerker (1981), Phys. Rev. B 23, 3082 and P. Pulay (1980), Chem. Phys. Lett. 73, 393: originals named in
   those papers' summaries but not opened: UNVERIFIED.

### 6. Robin-type / added-mass-corrected coupling conditions (FSI)

1. Origin: FSI in hemodynamics. Causin, Gerbeau and Nobile 2005 diagnosed WHY the staggered iteration fails (the
   fluid acts on the structure as an "added mass", a shared, instantaneous response of the incompressible fluid to any
   interface motion); Badia, Nobile and Vergara 2008 fixed it by changing what the solvers exchange.
2. Problem: a Dirichlet-Neumann staggered iteration converges slowly or diverges when one solver's response to the
   other's data is strong and nonlocal. Remedy: put a MODEL of solver B's response INSIDE solver A's boundary condition
   (a Robin condition, flux + alpha * state = data), with alpha derived from a simplified model of B.
3. Mapping: instead of fixing the iteration from outside, tell Part A what Part B will do. Part B's response to
   water shed on a basin is "level it over n cells". A Robin-like version: inside Part A's implicit solve, give each
   basin ONE extra scalar unknown (a basin-level offset or a per-basin evaporation multiplier) with the constraint
   "basin water budget closes", so the shared response is solved IMPLICITLY in A, and B only corrects the remainder.
   Roles: alpha <-> the per-basin leveling operator (1/n) 1 1^T; needs the basin labels inside A (a per-cell integer
   field, available) and a per-basin MPI reduction inside the residual evaluation.
4. Black box / switch: B stays a black box; A gains a low-rank term. The switch itself is untouched (still needs the
   water-limited rule or a complementarity treatment).
5. Cost: no extra outer solves, but changes Part A's residual (one global reduction per residual evaluation; matrix-
   free so no assembly problem); moderate code; affects the inner Anderson convergence (a rank-one-per-basin dense
   coupling is benign for Anderson but is a nonlocal term).
6. Failure modes: wrong alpha gives no gain or instability; basins that spill or merge during the step break the
   one-scalar-per-basin model; more invasive than methods 1-5.
7. References (VERIFIED in search results): P. Causin, J.-F. Gerbeau and F. Nobile (2005), "Added-mass effect in the
   design of partitioned algorithms for fluid-structure problems," Comput. Methods Appl. Mech. Engrg. 194(42-44),
   4506-4527, doi:10.1016/j.cma.2004.12.005 (https://infoscience.epfl.ch/record/176343). S. Badia, F. Nobile and
   C. Vergara (2008), "Fluid-structure partitioned procedures based on Robin transmission conditions," J. Comput.
   Phys. 227(14), 7027-7051, doi:10.1016/j.jcp.2008.04.006 (https://infoscience.epfl.ch/record/176354).

### 7. Coarse-mesh rebalance (CMR) and CMFD acceleration (reactor physics, neutron transport)

1. Origin: neutron transport source iteration. CMR is the older, simpler form; CMFD (K. Smith 1983) is the modern
   standard; both are "nonlinear diffusion acceleration".
2. Problem: an expensive fine-grid iteration (a transport sweep) converges slowly because its slow error modes are
   smooth / collective. After each fine pass, solve a SMALL problem with ONE UNKNOWN PER COARSE CELL that enforces the
   exact particle BALANCE of that coarse cell, and correct the fine solution by a per-coarse-cell factor (CMR: multiply
   all fine values in the coarse cell by one rebalance factor so the coarse balance closes). Conservation is built in.
3. Mapping: THE DIRECT ANALOGUE OF "ONE UNKNOWN PER BASIN". Coarse cell = basin (partition given by Part B's graph).
   Fine pass = one pass of A + B. Coarse balance equation for basin b: (water placed in b by B) - (evaporation charged
   in b over the step) - (net exchange with groundwater from A) = (change of stored water at the leveled state).
   Coarse unknown: one scalar per basin (the leveled water surface elevation, or equivalently the wet fraction of the
   step / the total E charged to the basin). Solve the per-basin scalar balance EXACTLY (it is a monotone scalar
   equation, by bisection or closed form using the basin's hypsometry, which Part B already has), then distribute the
   result to the marginal cells. The fine passes then only have to converge the within-basin distribution and the
   groundwater exchange, which are local and fast. Needs from A: per-basin sums of S(w) and of the exchange flux. Needs
   from B: basin labels and the volume-to-level relation per basin (B has both; no derivative).
4. Black box / switch: yes; the coarse problem is a balance, not a derivative. The switch becomes a scalar
   complementarity per basin ("basin is wet for fraction theta of the step"), which a scalar solve handles exactly.
5. Cost: no extra solves of A; per-basin reductions (MPI) and thousands of scalar solves on one rank (trivial); code
   moderate (~150 lines) because the coarse balance must be written down carefully.
6. Failure modes (known in the reactor literature): CMR is only conditionally stable and can diverge when coarse cells
   are optically thick or thin relative to the fine problem; CMFD needs stabilization (Jarrett et al. 2016; "optimally
   diffusive" CMFD, Zhu et al. 2016). Analogue here: if the coarse correction over-corrects (e.g. groundwater exchange
   responds strongly within the pass), under-relax the coarse factor. Basins that merge/spill within the step need the
   coarse unknown defined on the merged basin (the depression tree gives this).
7. References (VERIFIED in search results): N. Z. Cho (2022), comparative review of coarse-mesh acceleration methods
   (CMR, CMFD, p-CMFD) with Fourier convergence analysis, seen as https://rpg.jaea.go.jp/else/rpd/annual_report/pdf74/No74-02-02.pdf
   (exact title not captured: TITLE UNVERIFIED). OpenMOC documentation, "Coarse Mesh Finite Difference Acceleration,"
   https://mit-crpg.github.io/OpenMOC/methods/cmfd.html. OpenMC documentation, "Nonlinear Diffusion Acceleration -
   Coarse Mesh Finite Difference," https://docs.openmc.org/en/stable/methods/cmfd.html. Named in those summaries but
   not opened (UNVERIFIED): K. S. Smith (1983) original CMFD; A. Yamamoto (2005) generalized CMR, Nucl. Sci. Eng.;
   Jarrett et al. (2016) CMFD stabilization; Zhu et al. (2016) odCMFD.

### 8. Picard with relaxation vs. Anderson vs. JFNK in reactor multiphysics

1. Origin: coupled neutronics / thermal hydraulics / fuel performance (CASL: VERA, Tiamat; MOOSE).
2. Problem: black-box single-physics codes coupled by Picard (block Gauss-Seidel) with hand-tuned damping; each pass
   is a full solve of each code. Exactly our cost structure.
3. Mapping: their finding is the relevant one: Anderson on the outer Picard removed the need for hand-tuned damping
   and cut passes, at negligible cost per pass; JFNK needs residual evaluations of BOTH codes in a differentiable-enough
   form and a preconditioner, which a non-differentiable graph algorithm does not offer. So JFNK is a poor fit to
   Part B; Anderson is the fit.
4. Black box / switch: Anderson yes; JFNK no (finite-difference directional derivatives through Part B are
   meaningless at a switch).
5. Cost: Anderson: none beyond storage. JFNK: many residual evaluations per Newton step, each a pass.
6. Failure modes: Anderson sensitive to inner-solve tolerance noise (inexact function evaluations); depth must be small.
7. References (VERIFIED in search results): S. Hamilton et al. (2016), "An assessment of coupling algorithms for
   nuclear reactor core physics simulations," J. Comput. Phys., https://www.osti.gov/pages/biblio/1291340.
   A. Toth, C. T. Kelley, S. Slattery, S. Hamilton, K. Clarno and R. Pawlowski (2015), "Analysis of Anderson
   acceleration on a simplified neutronics/thermal hydraulics system," M&C 2015, https://www.osti.gov/biblio/1265290
   (URL-title pairing from search list; not opened). A. Toth and C. T. Kelley (2015), "Convergence analysis for
   Anderson acceleration," SIAM J. Numer. Anal. (named in summary; UNVERIFIED volume/pages).

### 9. Vector extrapolation: MPE, RRE, epsilon algorithms (numerical analysis)

1. Origin: sequence transformation. MPE (Cabay and Jackson), RRE (Eddy; Mesina), vector epsilon (Wynn); survey by
   Smith, Ford and Sidi 1987.
2. Problem: given a slowly converging vector sequence x_0, x_1, ... from ANY fixed-point iteration, compute its limit
   from k+2 consecutive iterates, assuming the error is a sum of a few geometric modes. Used in "cycling" mode: run k+1
   plain passes, extrapolate, restart. Cycling converges quadratically when k matches the number of dominant modes.
3. Mapping: the scenario's error is, per basin, ONE geometric mode with ratio (1 - m/n). So k = 1 PER BASIN suffices:
   three iterates give the limit (this is Aitken's delta-squared applied to the basin-mean of E). Applied globally,
   k would have to equal the number of distinct ratios, i.e. it must be done per basin. Purely a post-processing of
   stored iterates: the passes themselves are untouched, so conservation of each pass is untouched; but the
   extrapolated E must be followed by one real pass to restore a consistent, conservative state.
4. Black box / switch: fully black box. Assumes locally linear behavior: an active-set change between the stored
   iterates spoils the extrapolation (detectable: the ratio of successive differences leaves (0,1)).
5. Cost: no extra solves beyond the 2-3 passes it consumes; then typically 1 more. With our cap of 4 passes: 3 plain
   passes + extrapolate + 1 confirming pass. ~30 lines.
6. Failure modes: division by a near-zero second difference; noise from inexact inner solves; non-geometric
   convergence (the measured sequence 0.28, 0.16, 0.036, 0.024, 0.0015 at 4, 8, 16, 40, 100 passes is NOT a single
   geometric rate, so more than one mode or changing m is present).
7. References (VERIFIED in search results): D. A. Smith, W. F. Ford and A. Sidi (1987), "Extrapolation methods for
   vector sequences," SIAM Review 29 (https://asidi.cswp.cs.technion.ac.il/wp-content/uploads/sites/142/2023/03/P033_SIREV.S-F-S.pdf;
   volume/pages not captured). A. Sidi (2015), arXiv:1503.02552 on MPE/RRE and their relation to Krylov methods
   (https://arxiv.org/abs/1503.02552; exact title not captured). "A survey of scalar and vector extrapolation,"
   arXiv:2602.01301 (https://arxiv.org/abs/2602.01301; attributed to Jbilou in the search summary). "Acceleration
   methods for fixed point iterations," arXiv:2507.11746 (https://arxiv.org/pdf/2507.11746; authors not captured).

### 10. Schwarz (waveform relaxation) iterations between atmosphere and ocean (earth-system modeling)

1. Origin: domain decomposition; applied to climate coupling by Lemarie, Blayo, Debreu and co-workers.
2. Problem: two models exchange boundary data once per coupling window; this is ONE pass of a Schwarz iteration,
   hence not converged. Convergence speed is set by the transmission condition; optimized (Robin) conditions and a
   relaxation parameter theta on the interface are derived from a simplified model of each side.
3. Mapping: (a) diagnosis: the present 4-pass cap is a truncated Schwarz iteration, and the literature shows the
   truncated state can carry a time-step-dependent error, the same symptom as here; (b) cure: same as method 6, put a
   model of the other side's response in the exchanged condition; (c) their nonlinear transmission conditions (bulk
   formulae with regime switches) are an analogue of our HIGH/LOW switch, and the discrete analysis with a relaxation
   parameter is the closest published treatment of a switch-like interface law inside a Schwarz iteration.
4. Black box / switch: black-box solvers yes; nonlinear (not discontinuous) interface laws treated by linearization.
5. Cost: analysis effort rather than code; the outcome is a formula for theta or a Robin coefficient.
6. Failure modes: optimized parameters derived for the simplified model can be far from optimal for the real one.
7. References (VERIFIED in search results): "Optimized Schwarz methods in the context of ocean-atmosphere coupling,"
   HAL hal-00749195 (https://hal.archives-ouvertes.fr/hal-00749195; authors not shown in result: AUTHORS UNVERIFIED).
   "Discrete analysis of Schwarz waveform relaxation for a simplified air-sea coupling problem with nonlinear
   transmission conditions," arXiv:2111.09688 (https://arxiv.org/pdf/2111.09688; authors not captured).

### 11. Iterative aggregation / disaggregation, IAD (Markov chains, queueing, statistical physics)

1. Origin: steady states of nearly completely decomposable (nearly uncoupled) Markov chains; Cao and Stewart 1985;
   input-output economics before that.
2. Problem: a stationary iteration on a huge state space converges slowly because groups of states equilibrate
   internally fast but exchange between groups slowly (or the reverse). Alternate: (a) AGGREGATE to one unknown per
   group and solve the small group-level problem exactly; (b) DISAGGREGATE by rescaling the within-group distribution to
   the new group totals; (c) one fine relaxation sweep. A multiplicative two-level method; conserves total probability.
3. Mapping: the same structure as method 7 from a different field, with a convergence theory. Group = basin; group
   total = basin water volume (or basin-total E); within-group distribution = which marginal cells carry the E.
   The fine sweep = one pass A + B.
4. Black box / switch: the fine sweep can be any black box; the aggregated problem must be writable. Theory is for
   linear (Markov) problems; local convergence proofs exist, global do not.
5. Cost: as method 7.
6. Failure modes: IAD can fail to converge or converge slower than the plain iteration when the groups are badly
   chosen; only LOCAL convergence is proved in general (Earle and Van Koten).
7. References (VERIFIED in search results): "Aggregation methods for computing steady-states in statistical physics,"
   arXiv:2209.11164 (https://arxiv.org/pdf/2209.11164; authors Earle and Van Koten per search summary).
   W.-L. Cao and W. J. Stewart (1985), "Iterative aggregation/disaggregation techniques for nearly uncoupled Markov
   chains," J. ACM (named in a bibliography in results; not opened: UNVERIFIED volume/pages).
   Koury, McAllister and Stewart (1984): searched for, NOT found: UNVERIFIED.

### 12. Periodic / alternating Anderson (periodic Pulay) (electronic structure)

1. Origin: SCF acceleration; Banerjee, Suryanarayana and Pask 2016; restarted variant by Pratapa and Suryanarayana 2015.
2. Problem: Anderson/Pulay extrapolation applied EVERY pass can stagnate; apply it only every p-th pass with plain
   damped (linear) mixing in between. Reported more robust and faster on their tests.
3. Mapping: a cheap variation of method 3 if every-pass Anderson stagnates on the clamped map: the in-between plain
   passes re-establish a feasible, conservative, clamp-respecting state. With only ~4 passes per step, "periodic" means
   one extrapolation per step, i.e. it degenerates to method 9 (extrapolate once from three iterates).
4. Black box / switch: as Anderson.
5. Cost: none extra.
6. Failure modes: an independent thesis found it LESS robust than standard Pulay on some systems (failed on three),
   and the theory is thin. Treat as a tuning variant, not a method to bet on.
7. Reference (VERIFIED in search results): A. S. Banerjee, P. Suryanarayana and J. E. Pask (2016), "Periodic Pulay
   method for robust and efficient convergence acceleration of self-consistent field iterations," Chem. Phys. Lett.
   647, 31, arXiv:1512.01604 (https://arxiv.org/pdf/1512.01604).

### 13. Safeguarded / globalized Anderson for nonsmooth, nonexpansive maps (optimization)

1. Origin: first-order convex optimization solvers (SCS 2.0, COSMO), built on Krasnoselskii-Mann (averaged) iteration.
2. Problem: x = H(x) with H only NONEXPANSIVE and NONSMOOTH (projections, clamps). Plain Anderson has no guarantee.
   Safeguard: take the Anderson step only if it passes a residual-decrease test; otherwise fall back to the plain
   (averaged) step, which is guaranteed to converge. Plus regularization and restarts.
3. Mapping: gives the ACCEPTANCE RULE any of methods 1-5 needs here: after an accelerated update, if the residual
   norm (per basin) did not fall by a set factor, discard the accelerated step for that basin and take the plain
   water-limited update. The plain update is known to converge, so the safeguarded method inherits that.
   Note: a rejected step costs a pass unless the test is made on quantities available before the next solve of A.
4. Black box / switch: designed for exactly this (projections onto sets are the nonsmoothness). No derivatives.
5. Cost: none in solves if the test uses the residual already computed; a few lines.
6. Failure modes: too-strict safeguard removes the acceleration; theory assumes nonexpansive H, and it is not shown
   that our pass is nonexpansive in any norm (the plain iteration converging is evidence, not proof).
7. References (VERIFIED in search results): J. Zhang, B. O'Donoghue and S. Boyd (2018/2020), "Globally convergent
   type-I Anderson acceleration for non-smooth fixed-point iterations," arXiv:1808.03971
   (https://arxiv.org/pdf/1808.03971). M. Garstka, M. Cannon and P. Goulart (2022), "Safeguarded Anderson acceleration
   for parametric nonexpansive operators," arXiv:2208.02847 (https://arxiv.org/pdf/2208.02847).

### 14. Nonlinear elimination / nonlinear preconditioning (ASPIN, NEPIN) (computational fluid dynamics)

1. Origin: Newton-Krylov-Schwarz methods; Cai and Keyes 2002 (ASPIN); Lanzkron, Rose and Wilkes 1996 (nonlinear
   elimination); Hwang, Lin, Cai; Luo, Cai, Keyes 2020; Liu et al. 2022 (NEPIN).
2. Problem: a global nonlinear iteration is held back by a SMALL set of unknowns with strong local nonlinearity
   (shocks, fronts). Identify those unknowns, solve them to convergence in a cheap local sub-iteration with the rest
   frozen ("eliminate" them), and only then take the expensive global step.
3. Mapping: only a small share of cells are marginal. Sub-iterate the marginal cells' E and the basin leveling
   (Part B is cheap) WITHOUT re-solving Part A, using a frozen local model of A's response for those cells (e.g.
   A's response frozen: dS = dq dt cell by cell, or zero groundwater-exchange change). Iterate E <-> B to convergence
   in this cheap inner loop (tens of B calls cost little), THEN do one full solve of A. The m/n under-correction is
   then absorbed by cheap B calls rather than expensive A solves. Needs: Part B callable repeatedly within a pass
   (it is cheap and serial), and a surrogate for A on marginal cells.
4. Black box / switch: yes; B is called as a black box many times; no derivative. The switch is resolved in the inner loop.
5. Cost: extra B calls only (cheap); code moderate; the surrogate for A is the design choice.
6. Failure modes: if A's true response on marginal cells differs much from the frozen surrogate (strong groundwater
   exchange under the lake margin), the outer loop still needs several passes; choosing the eliminated set badly can
   destabilize.
7. References (VERIFIED in search results): X.-C. Cai and D. E. Keyes (2002), "Nonlinearly preconditioned inexact
   Newton algorithms," SIAM J. Sci. Comput. (https://www.fst.um.edu.mo/personal/wp-content/uploads/2022/01/aspin.pdf;
   volume/pages not captured). L. Liu, F.-N. Hwang, L. Luo, X.-C. Cai and D. E. Keyes (2022), nonlinear-elimination
   preconditioned inexact Newton (NEPIN), SIAM J. Sci. Comput. (https://www.fst.um.edu.mo/personal/wp-content/uploads/2023/07/lulu2022.pdf;
   exact title not captured). L. Luo, X.-C. Cai, Z. Yan, L. Xu and D. E. Keyes (2020), multilayer nonlinear
   elimination, SIAM J. Sci. Comput. (https://www.fst.um.edu.mo/personal/wp-content/uploads/2022/01/Luo_Multilayer_SISC_2020.pdf).
   Lanzkron, Rose and Wilkes (1996): searched for, NOT found in results: UNVERIFIED.

### 15. Multisecant / Broyden family with a PHYSICS-BASED initial Jacobian (numerical linear algebra, FSI)

1. Origin: Broyden 1965; unified by Fang and Saad 2009 (Anderson is one member of the Broyden-like multisecant
   family); FSI variants seed the secant model with a surrogate (IQN-ILSM, multi-level IQN-ILS, reduced-physics
   Jacobians, space mapping).
2. Problem: every quasi-Newton method is "initial Jacobian guess G0 + low-rank secant corrections". Plain Anderson
   and IQN-ILS use G0 = -beta I (scalar mixing). If a better G0 is known from the physics, the secant updates only
   have to learn the model error.
3. Mapping: THIS IS THE FORMAL HOME OF THE m/n OBSERVATION. The scenario states the response structure in closed
   form: per basin, on the marginal cells, d(residual)/dE ~ -[ I - (1 - m/n) (1/m) 1 1^T ]. Use its exact inverse as
   G0 (see method 5: amplify the basin-mean residual by n/m, leave deviations alone), then let Anderson / Broyden learn
   what is left. "Surrogate model" in the FSI sense = the leveling rule.
4. Black box / switch: no derivatives of B; uses a structural model plus secants. Clamps: as methods 2-3.
5. Cost: no extra solves; per-basin sums; ~50 lines on top of an Anderson routine.
6. Failure modes: Fang and Saad report Type-II (Anderson-like) usually beats Type-I (Broyden-like) in practice;
   a wrong G0 is worse than a scalar one if it over-amplifies (cap n/m).
7. References (VERIFIED in search results): H. Fang and Y. Saad (2009), "Two classes of multisecant methods for
   nonlinear acceleration," Numer. Linear Algebra Appl., doi:10.1002/nla.617 (https://zendy.io/title/10.1002/nla.617).
   Y. Saad (2025), "Acceleration methods for fixed point iterations," Acta Numerica
   (https://www.cambridge.org/core/services/aop-cambridge-core/content/view/2FABE7BD50568960C8CD86A6F4D77D72/S0962492924000096a.pdf;
   same title as arXiv:2507.11746 in method 9, presumably the same work). IQN-ILSM / multi-level IQN-ILS: described in
   search summaries of theses (TU Delft repository; Ghent via core.ac.uk), titles not captured: UNVERIFIED.
   Also seen: Nuca et al., Schur-complement-based relaxation to stabilize sequential coupling, arXiv:2212.11111
   (https://www.arxiv.org/pdf/2212.11111v1; title not captured), a relaxation OPERATOR built from a model of the
   other field's response, i.e. the same idea.

### 16. Aitken-Schwarz: mode-by-mode Aitken (domain decomposition)

1. Origin: Garbey and Tromeur-Dervout 2002.
2. Problem: the interface error of a linear Schwarz iteration contracts LINEARLY with a fixed operator P. Expand the
   interface trace in a basis that diagonalizes P (Fourier modes on Cartesian grids); each mode is then a scalar
   geometric sequence, and scalar Aitken on each mode gives the limit from three iterates.
3. Mapping: the published precedent for "one Aitken factor per MODE instead of one global factor". Our diagonalizing
   basis is known without computation: per basin, the mean over marginal cells (ratio 1 - m/n) and the deviations from
   the mean (ratio ~0). So per-basin Aitken on the basin-mean of E is Aitken-Schwarz with basins as modes, and it
   MEASURES the ratio rather than assuming m/n, which covers basins where the model is off.
4. Black box / switch: black box; assumes linear contraction, so it needs the active set to hold still over the
   three iterates used.
5. Cost: three plain passes, then one extrapolation, then a confirming pass; or, carrying the measured ratio from the
   previous time step, extrapolate from pass 1.
6. Failure modes: non-linear convergence (ratio drifting); coupled modes if basins exchange water during the step.
7. References (VERIFIED in search results as cited works; originals not opened): M. Garbey and D. Tromeur-Dervout
   (2002), Aitken-like acceleration of the Schwarz method (exact title/venue not captured: UNVERIFIED details).
   Seen directly: "ARAS: fully algebraic two-level domain decomposition preconditioning technique with approximation on
   coarse interfaces," arXiv:1303.6883 (https://ar5iv.arxiv.org/html/1303.6883); Baranger, Garbey and Oudin-Dardun,
   DD15 proceedings (https://www.ddm.org/DD15/pdf/075.pdf); Sambataro and Tezaur (2026), Schwarz with Aitken and
   Anderson acceleration, arXiv:2603.17143 (https://arxiv.org/abs/2603.17143; exact title not captured).

## A check of the scenario's own numbers against the one-mode model (computed in this session)

The model "each pass achieves m/n of its aim" predicts a per-pass contraction of 1 - m/n. Output of a short Python
computation on the scenario's sequence (0.28, 0.16, 0.036, 0.024, 0.0015 at 4, 8, 16, 40, 100 passes):

    4 -> 8 per-pass ratio 0.869
    8 -> 16 per-pass ratio 0.830
    16 -> 40 per-pass ratio 0.983
    40 -> 100 per-pass ratio 0.955
    model 1-m/n = 0.75

The measured contraction is SLOWER than the model's 0.75 everywhere and is not constant. Hypothesis only: more than
one slow mode is present (the groundwater response of Part A under the margin, a changing m, or the oscillation
amplitude being a step-to-step quantity rather than a within-step residual). Consequence for method choice: a fixed
n/m amplification alone will likely not close the gap; the options that MEASURE the ratio (per-basin Aitken, 1 and 16)
or SOLVE the basin balance outright (7, 11) do not depend on the model being right.

## Ranking

Top 3 to try first for this scenario:

1. PER-BASIN COARSE BALANCE CORRECTION (methods 7 and 11: coarse-mesh rebalance / aggregation-disaggregation; method 6
   is its "inside Part A" form). One scalar unknown per basin, solved exactly from the basin's water balance, then
   distributed to the marginal cells. It attacks the stated defect directly (the shared response IS the coarse
   unknown), conserves water by construction, resolves the wet-fraction switch as a scalar problem per basin, needs no
   derivative of Part B, and its cost is per-basin sums plus scalar solves. Because the balance is written for the
   whole step, it should not reintroduce a time-step dependence, but that must be tested, not assumed. Known risk
   from the reactor literature: the rebalance can over-correct and needs damping in some regimes.

2. MODEL-PRECONDITIONED UPDATE WITH A MEASURED, PER-BASIN FACTOR (methods 5, 15, 1, 16, with the safeguard of 13).
   Split each basin's residual into its mean over marginal cells and the deviation; amplify the mean by a factor
   omega_b that starts at n/m and is then corrected by a per-basin Aitken secant, carried from step to step (method 4);
   reject the amplified step for a basin if its residual does not fall. About 50 lines, no extra solves, and the
   smallest change to the existing code. This is the cheapest thing to try and a useful diagnostic: if the measured
   omega_b sits far from n/m, the m/n explanation is incomplete.

3. NONLINEAR ELIMINATION OF THE MARGINAL CELLS (method 14). Iterate E <-> Part B to convergence in a cheap inner loop
   with Part A's response frozen, then take one full solve of A. It spends cheap B calls instead of expensive A
   solves. It is complementary to 1 and 2 and is the fallback if the slow mode turns out to live in the B leveling and
   not in A.

Not recommended as first tries: global Anderson / IQN-ILS on the outer loop (3, 2, 8), since a few global secant
columns cannot resolve one slow mode per basin across thousands of basins with different m/n, and affine combinations
of iterates can leave [LOW, HIGH] or break the level placement; JFNK (8), since Part B is not differentiable; periodic
Pulay (12), thin theory and mixed independent results.

Looked for and NOT found:
- Any paper treating a partitioned iteration whose secant under-corrects by a KNOWN group ratio m/n with a per-group
  correction. The pieces exist (Kerker for a known collective response; Aitken-Schwarz for mode-wise Aitken; CMR for
  per-group balance) but the combination for this defect was not found in ~20 searches.
- A published per-subdomain / component-wise Aitken or block Anderson study for partitioned coupling with different
  convergence rates per block (one code's documentation, BELFEM, mentions block-Anderson per field; no general study).
- A physics-derived low-rank INITIAL Jacobian for IQN-ILS (only surrogate / multi-level / reduced-physics variants).
- Anderson acceleration that preserves bounds or conservation by construction (found safeguarding and globalization
  only; no projected or conservative variant).
- Convergence theory for Anderson across a change of active set (found local results near a fixed active manifold).
- Koury-McAllister-Stewart (1984) and Lanzkron-Rose-Wilkes (1996): not surfaced by the searches; left UNVERIFIED.

Caveat on this file: the "Mapping" entries are this agent's own translation of each method to the scenario. They are
not claims made in the cited papers and none has been run. No full text was opened; verification is at the level of
search-result records (title, authors, venue, URL), and gaps are flagged item by item.

## Sources checked

- Q1 WebSearch: Kuettler Wall 2008 fixed-point FSI dynamic relaxation -> found (Springer DOI, MaRDI record).
- Q2 WebSearch: Degroote Bathe Vierendeels 2009 IQN-ILS -> found via core.ac.uk citing records.
- Q3 WebSearch: Walker Ni 2011 Anderson acceleration -> found (Wikipedia ref list, WPI PDF).
- Q4 WebSearch: Bian Chen Kelley nonsmooth Anderson -> found (PolyU PDF, NSF PAR, arXiv follow-ups 2209.10336, 2410.09420, 2412.07317).
- Q5 WebSearch: Kerker preconditioning charge sloshing Pulay -> found arXiv:1707.00848, 2003.13533, 2009.01665, 1701.04490 (last two not used).
- Q6 WebSearch: preCICE IQN-IMVJ multi-vector reuse filtering -> found arXiv:2001.07947, preCICE doxygen, arXiv:2502.03265 and 2001.02654 (quasi-Newton waveform iteration; not used). Scheufele: nothing.
- Q7 WebSearch: Causin Gerbeau Nobile 2005 added-mass -> found (EPFL Infoscience, DOI).
- Q8 WebSearch: Badia Nobile Vergara 2008 Robin transmission -> found (EPFL Infoscience, DOI, MOX report 11/2007).
- Q9 WebSearch: coarse mesh rebalance / CMFD review -> found Cho 2022 review (JAEA PDF), OpenMOC and OpenMC docs, MPACT theory manual (not opened).
- Q10 WebSearch: Anderson for coupled neutronics/thermal hydraulics (Toth, Kelley, Hamilton) -> found OSTI records, Toth NCSU dissertation.
- Q11 WebSearch: Sidi vector extrapolation MPE RRE -> found Smith-Ford-Sidi SIAM Review PDF, arXiv:1503.02552, 2602.01301, 2507.11746.
- Q12 WebSearch: Schwarz waveform relaxation ocean-atmosphere (Lemarie, Blayo, Debreu) -> found hal-00749195, arXiv:2111.09688, hal-03434816; author names not shown in results.
- Q13 WebSearch: iterative aggregation/disaggregation Markov chains (Koury McAllister Stewart) -> found arXiv:2209.11164, Cao-Stewart in a bibliography; KMS paper itself NOT found (dead end).
- Q14 WebSearch: periodic Pulay Banerjee Suryanarayana Pask -> found arXiv:1512.01604; a thesis reporting mixed robustness (arXiv:1803.01763 listing).
- Q15 WebSearch: safeguarded / projected Anderson, bounds, Krasnoselskii-Mann -> found arXiv:1808.03971, 2208.02847, 2609.28950; nothing on bounds- or conservation-preserving Anderson (dead end for that part).
- Q16 WebSearch: nonlinear elimination / ASPIN / NEPIN -> found Cai-Keyes, Liu et al. 2022, Luo et al. 2020 PDFs (um.edu.mo); Lanzkron-Rose-Wilkes NOT found.
- Q17 WebSearch: Fang Saad multisecant -> found (doi:10.1002/nla.617), Saad 2025 Acta Numerica.
- Q18 WebSearch: IQN with known Jacobian structure / surrogate / low-rank initial guess -> found IQN-ILSM and multi-level variants in theses; no physics-derived low-rank G0 (dead end).
- Q19 WebSearch: block Anderson / component-wise Aitken / per-subdomain relaxation -> found arXiv:2603.17143, BELFEM docs, arXiv:2212.11111; no general per-block study (dead end).
- Q20 WebSearch: Aitken-Schwarz Garbey Tromeur-Dervout -> found arXiv:1303.6883, DD15 paper, Comptes Rendus items; the 2002 original not surfaced directly.
- Local: python3 one-liner for the per-pass ratios in the section above. No pages were opened with WebFetch.


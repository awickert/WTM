COMPLETE

# PETSc options for non-rectangular partition of a regular grid: sources

Started 2026-12-24. Each entry: URL, verbatim quote in quotation marks, then inference marked as such.

## Source log (every source checked, dead ends included)

Method: pages were downloaded with curl from petsc.org and read as text (copies in scratchpad/agents/petsc_pages/). Quotes are copied from that text.

NOTE ON VERSION: petsc.org/release/ on 2026-12-24 serves PETSc 3.26.2 (download page lists "petsc-3.26.2.tar.gz"), NOT 3.24. Where it matters, 3.24 is checked at petsc.org/release-3.24/ (see section f).

## (a) DMDA

A1. https://petsc.org/release/manualpages/DMDA/DMDACreate2d/
- "m - corresponding number of MPI processes in the x dimension (or PETSC_DECIDE to have calculated)"; "n - corresponding number of MPI processes in the y dimension"
- "lx - arrays containing the number of nodes in each cell along the x coordinates, or NULL." "ly - arrays containing the number of nodes in each cell along the y coordinates, or NULL."
- "If lx or ly are non-null, these must be of length as m and n, and the corresponding m and n cannot be PETSC_DECIDE. The sum of the lx entries must be M, and the sum of the ly entries must be N."
- Inference: the only ownership controls are m, n, lx[], ly[]: an m-by-n tensor product of rectangles. No per-cell owner argument exists.

A2. https://petsc.org/release/manualpages/DMDA/DMDA/
- "In the global representation of the vectors each process stores a non-overlapping rectangular (or slab in 3d) portion of the grid points."

A3. https://petsc.org/release/manualpages/DMDA/DMDASetOwnershipRanges/
- "lx - array containing number of nodes in the X direction on each process, or NULL. If non-null, must be of length da->m" (same tensor-product form; no other ownership setter found in the DMDA index).

## (b) DMPlex (manual pages)

B1. https://petsc.org/release/manualpages/DMPlex/DMPlexCreateBoxMesh/
- "Creates a mesh on the tensor product of unit intervals (box) using simplices or tensor cells (hexahedra)." "simplex - PETSC_TRUE for simplices, PETSC_FALSE for tensor cells"; "faces - Number of faces per dimension"
- Inference: a regular quad grid of any Nx-by-Ny is a supported Plex mesh.

B2. https://petsc.org/release/manualpages/DMPlex/DMPlexFilter/
- "Extract a subset of mesh cells defined by a label as a separate mesh"; "cellLabel - The DMLabel marking cells contained in the new mesh"; "comm - The communicator you want the mesh on (currently supports only a sequential communicator or the same communicator of the original mesh)". Level: developer.
- Inference: box mesh + label of active cells + DMPlexFilter gives a masked regular grid.
- NOTE: DMPlexCreateSubmesh is NOT the cell-subset tool: "Extract a hypersurface from the mesh using vertices defined by a label" (https://petsc.org/release/manualpages/DMPlex/DMPlexCreateSubmesh/).

B3. https://petsc.org/release/manualpages/DMPlex/DMPlexCreateFromCellListParallelPetsc/ (the name DMPlexCreateFromCellListParallel without "Petsc" returns 404 in the current docs)
- "Create distributed DMPLEX from a list of vertices for each cell (common mesh generator output) where all cells have the same celltype"; "numCells - The number of cells owned by this process"; "cells - An array of numCells*numCorners numbers, the global vertex numbers for each cell"
- Inference: each rank can hand PETSc exactly the cells it owns, so an arbitrary per-cell owner map can be imposed at creation, with no partitioner involved.

B4. https://petsc.org/release/manualpages/DMPlex/DMPlexDistribute/
- Signature: "DMPlexDistribute(DM dm, PetscInt overlap, PeOp PetscSF *sf, DM *dmParallel)"; "overlap - The overlap of partitions, 0 is the default"; "The user can control the definition of adjacency for the mesh using DMSetAdjacency()."
- No weights argument in DMPlexDistribute itself. Weights enter through the partitioner (B6, B7).
- https://petsc.org/release/manualpages/DMPlex/DMPlexDistributeOverlap/ : "Add partition overlap to a distributed non-overlapping DM."

B5. Partitioner types. https://petsc.org/release/manualpages/MatGraphOperations/PetscPartitionerType/ (3.26 page) lists:
"#define PETSCPARTITIONERPARMETIS "parmetis"", "PETSCPARTITIONERPTSCOTCH "ptscotch"", "PETSCPARTITIONERCHACO "chaco"", "PETSCPARTITIONERSIMPLE "simple"", "PETSCPARTITIONERSHELL "shell"", "PETSCPARTITIONERGATHER "gather"", "PETSCPARTITIONERMULTISTAGE "multistage"".
- "matpartitioning" has its own page (https://petsc.org/release/manualpages/MatGraphOperations/PETSCPARTITIONERMATPARTITIONING/ : "“matpartitioning” - A PetscPartitioner object") but is not in the typedef list on the PetscPartitionerType page.
- Note the pages live under MatGraphOperations/, not DMPlex/.

B6. User-supplied partition. https://petsc.org/release/manualpages/MatGraphOperations/PetscPartitionerShellSetPartition/
- "Set an artificial partition for a mesh"; "size - The number of partitions"; "sizes - array of length size (or NULL) providing the number of points in each partition"; "points - array of length sum(sizes) (may be NULL iff sizes is NULL), a permutation of the points that groups those assigned to each partition in order (i.e., partition 0 first, partition 1 next, etc.)". Level: developer.
- Inference: this is the direct "arbitrary owner rank per cell" hook for DMPlexDistribute.

B7. Weights.
- https://petsc.org/release/manualpages/MatGraphOperations/PetscPartitionerSetFromOptions/ : "-petscpartitioner_use_vertex_weights - Uses weights associated with the graph vertices"
- https://petsc.org/release/manualpages/MatGraphOperations/PetscPartitionerPartition/ : "vertexSection - the absolute weight of each local vertex (can be NULL)"; "edgeSection - the absolute weight of each local edge (can be NULL)"; "targetSection - the absolute weight of each partition (can be NULL)"
- https://petsc.org/release/manualpages/DMPlex/PetscPartitionerDMPlexPartition/ : "If the DM has a local section associated, each point to be partitioned will be weighted by the total number of dofs identified by the section in the transitive closure of the point."
- Inference: cell weights are given through a PetscSection (dof count = weight); DMPlexDistribute has no explicit weights argument.

B8. Finite-volume support in Plex (manual pages, 3.26 docs).
- https://petsc.org/release/manualpages/DMPlex/DMPlexComputeGeometryFVM/ : "Computes the cell and face geometry for a finite volume method"; outputs "cellgeom - A Vec of PetscFVCellGeom data", "facegeom - A Vec of PetscFVFaceGeom data". Level: developer.
- https://petsc.org/release/manualpages/DMPlex/DMPlexGetAdjacency/ : "Return all points adjacent to the given point".
- https://petsc.org/release/manualpages/DM/DMSetBasicAdjacency/ : "FVM: Two points p and q are adjacent if q \in support(p+cone(p)), useCone = PETSC_TRUE, useClosure = PETSC_FALSE"; "FVM++: Two points p and q are adjacent if q \in star(closure(p)), useCone = PETSC_TRUE, useClosure = PETSC_TRUE".
- https://petsc.org/release/manual/dmplex/ ("Influence of Variables on One Another"): "in most finite volume methods, cells couple only across faces, and not through vertices, so we set the flag to useClosure = PETSC_FALSE." and "If we wanted a finite volume method that coupled all cells around a vertex, we could easily prescribe that by changing to useClosure = PETSC_TRUE."
  Inference: FVM adjacency = 5-point (star) coupling; FVM++ = 9-point (box) coupling on a quad grid.
- https://petsc.org/release/manualpages/DMPlex/DMPlexConstructGhostCells/ : "Construct ghost cells which connect to every boundary face". Inference: these are BOUNDARY-condition ghost cells, not parallel halo cells. The parallel halo is the overlap argument of DMPlexDistribute (B4): "overlap - The overlap of partitions, 0 is the default"; also option "-dm_distribute_overlap num - Number of cells to overlap for distribution" (https://petsc.org/release/manualpages/DMPlex/DMPLEX/).
- https://petsc.org/release/manualpages/DMPlex/DMPlexSetAdjacencyUseAnchors/ : "Define adjacency in the mesh using the point-to-point constraints." Inference: this is for constrained (hanging-node) points, not needed for a conforming quad grid.
- https://petsc.org/release/manualpages/FV/PetscFV/ : "PETSc object that manages a finite volume discretization".
- https://petsc.org/release/manualpages/DMPlex/DMPLEX/ : "“plex” - A DM object that encapsulates an unstructured mesh (or grid)... Ownership in the global representation is determined by ownership of the underlying DMPLEX points."; option "-dm_plex_partition_balance (true|false) - Attempt to evenly divide points on partition boundary between processes".

## (c) DMStag and DMForest (manual pages and source)

C1. https://petsc.org/release/manualpages/DMStag/DMStagCreate2d/
- "m - number of MPI processes in the x direction (may be PETSC_DECIDE)"; "lx - array of local x element counts, of length equal to m, summing to M, or NULL"; "ly - array of local y element counts, of length equal to n, summing to N, or NULL".
- https://petsc.org/release/manualpages/DMStag/DMSTAG/ : "This implementation parallels the DMDA implementation in many ways, but allows degrees of freedom to be associated with all “strata” in a logically-rectangular grid."
- Also from the same page, a statement on indexing cost: "This uniformity makes it possible to more efficiently “index into” (using a computable offset) vectors and arrays than for DMPLEX where each point may have a different number of degrees of freedom so the each offset (as well as the dof) must be explicitly stored."
- Inference: DMStag has the same tensor-product rectangle decomposition as DMDA. No other decomposition found.

C2. DMForest pages (3.26 docs):
- https://petsc.org/release/manualpages/DMForest/DMFOREST/ : "“forest” - A DM object that encapsulates a hierarchically refined mesh. Forests usually have a base DM (see DMForestGetBaseDM()), from which it is refined. The refinement and partitioning of forests is considered immutable after DMSetUp() is called."
- https://petsc.org/release/manualpages/DMForest/DMForestSetBaseDM/ : "Currently the base DM must be a DMPLEX". Inference: the macro mesh (coarse blocks = trees) can be any Plex, so a non-rectangular union of coarse blocks is allowed as the base.
- https://petsc.org/release/manualpages/DMForest/DMForestSetTopology/ : "The topology is a string (e.g. “cube”, “shell”) and can be interpreted by subtypes of DMFOREST) to construct the base DM of a forest during DMSetUp()."
- https://petsc.org/release/manualpages/DMForest/DMForestSetCellWeights/ : "weights are used to determine parallel partitioning."
- https://petsc.org/release/manualpages/DMForest/DMForestSetWeightCapacity/ : "After partitioning, the ratio of the weight of each process’s cells to the process’s capacity will be roughly equal for all processes. A capacity of 0 indicates that the current process should not have any cells after repartitioning."
- https://petsc.org/release/manualpages/DMForest/DMForestSetPartitionOverlap/ : "set the amount of cell-overlap present in parallel partitions of a forest".
- There is no manual page for DMP4EST or DMP8EST in the 3.26 docs (URLs manualpages/DMForest/DMP4EST/ and DMP8EST/ return 404; not in singleindex).

C3. IMPORTANT, from PETSc source at tag v3.24.0, https://gitlab.com/petsc/petsc/-/raw/v3.24.0/src/dm/impls/forest/p4est/pforest.h line 1116 (same line still present on the release branch, line 1133):
  PetscCheck(!forest->cellWeights && forest->weightCapacity == 1. && forest->weightsFactor == 1., ..., PETSC_ERR_PLIB, "Non-uniform partition cases not implemented yet");
  followed by: p4est_partition_ext, (pforest->forest, (int)pforest->partition_for_coarsening, NULL)
- Inference: in PETSc 3.24 (and 3.26) the DMForest cell weights, weight capacity and weight factor are documented API but the p4est implementation raises an error if any is set; the partition is p4est's uniform (equal cell count) partition with weight function NULL.
- Same file: DMConvert_pforest_plex and DMConvert_plex_pforest are registered (lines 5148-5149), and line 4407 "if (!pforest->plex) PetscCall(DMConvert_pforest_plex(dm, DMPLEX, NULL));" Inference: the forest builds and caches a DMPlex internally; discretization work goes through that Plex.
- Same file, brick topology options: "-dm_p4est_brick_size", "-dm_p4est_brick_periodicity", "-dm_p4est_brick_bounds", "-dm_p4est_brick_use_morton_curve"; uses p4est_connectivity_new_brick.

## (d) No-DM / light-DM route (manual pages and users manual)

D1. SNES does not need a DM. https://petsc.org/release/manualpages/SNES/SNESSetFunction/ : "PetscErrorCode SNESSetFunction(SNES snes, Vec r, SNESFunctionFn *f, PetscCtx ctx)"; "r - vector to store function values, may be NULL". https://petsc.org/release/manualpages/SNES/SNESSetDM/ : "Sets the DM that may be used by some SNES nonlinear solvers or their underlying preconditioners" (note "may be used").
- Source, v3.24.0 src/snes/impls/ngmres/snesngmres.c, SNESSetUp_NGMRES: "if (!snes->vec_sol) { PetscCall(SNESGetDM(snes, &dm)); PetscCall(DMCreateGlobalVector(dm, &snes->vec_sol)); }". Inference: the DM is consulted only when no solution Vec has been given; with SNESSolve(snes, b, x) passing x, no DM type is touched.

D2. VecCreateGhost. https://petsc.org/release/manualpages/Vec/VecCreateGhost/ : "Creates a parallel vector with ghost padding on each processor."; "ghosts - global indices of ghost points, these do not need to be in increasing order (sorted)"; "Use VecGhostGetLocalForm() to access the local, ghosted representation of the vector. This also automatically sets the ISLocalToGlobalMapping() for this vector."
- https://petsc.org/release/manualpages/Vec/VecGhostUpdateBegin/ : "Use the following to update the ghost regions with correct values from the owning process VecGhostUpdateBegin(v,INSERT_VALUES,SCATTER_FORWARD);"
- Users manual https://petsc.org/release/manual/vec/ ("Global Vectors with locations for ghost values"): "An alternative approach is to allocate global vectors with space preallocated for the ghost values."; "The vector l is a sequential representation of the parallel vector g that shares the same array space (and hence numerical values); but allows one to access the “ghost” values past “the end of the” array."

D3. Low-level route in the users manual, https://petsc.org/release/manual/vec/ ("Low-level Vector Communication"): "Most users of PETSc who can utilize a DM will not need to utilize the lower-level routines discussed in the rest of this section"; "To facilitate creating general vector scatters and gathers used, for example, in updating ghost points for problems for which no DM currently exists PETSc employs the concept of an index set, via the IS class."; "Scatters provide a very general method for managing the communication of required ghost values for unstructured grid computations."

D4. PetscLayout: contiguous ownership. https://petsc.org/release/manualpages/IS/PetscLayout/ : "The first MPI process that shares the vector owns the first n0 entries of the vector, the second MPI process the next n1 entries, etc."
- Inference (important for the design): a PETSc Vec ALWAYS has contiguous global index ranges per rank. An arbitrary owner-per-cell partition is done by RENUMBERING cells so that each rank's cells are contiguous in the PETSc numbering; the rank's cells may be any shape on the grid.

D5. AO. https://petsc.org/release/manualpages/AO/AO/ : "An application ordering is usually a mapping between an application-centric numbering (the ordering that is “natural” for the application) and the parallel numbering (0 to n_0-1 on the first MPI process, n_0 to n_1 - 1 on the second MPI process, etc) that PETSc uses."
- Manual (vec chapter): "The AO routines are first used to map from an application global ordering (that has no relationship to parallel processing, etc.) to the PETSc ordering scheme (where each process has a contiguous set of indices in the numbering). Then, to perform function or Jacobian evaluations locally on each process, one works with a local numbering scheme that includes ghost points. The mapping from this local numbering scheme back to the global PETSc numbering can be handled with the ISLocalToGlobalMapping routines."

D6. ISLocalToGlobalMapping. https://petsc.org/release/manualpages/IS/ISLocalToGlobalMappingCreate/ : "Creates a mapping between a local (0 to n) ordering and a global parallel ordering."; "For large problems ISLOCALTOGLOBALMAPPINGHASH is used, this is scalable."

D7. PetscSF. https://petsc.org/release/manualpages/PetscSF/PetscSF/ : "PETSc object for managing the communication of certain entries of arrays and Vec between MPI processes."; "The leave nodes represent “ghost locations” for the root nodes."

D8. MatPartitioning. https://petsc.org/release/manualpages/MatGraphOperations/MatPartitioningApply/ : "partitioning - the partitioning. For each local node this tells the MPI rank that that node is assigned to."; types "(current|average|square|parmetis|chaco|party|ptscotch|hierarch)".
- Users manual https://petsc.org/release/manual/mat/ ("Partitioning"): "For almost all unstructured grid computation, the distribution of portions of the grid across the process’s work load and memory can have a very large impact on performance."; "PETSc does not currently provide directly support for dynamic repartitioning, load balancing by migrating matrix entries between processes, etc."; after MatPartitioningApply + ISPartitioningToNumbering: "Now that a new numbering of the nodes has been determined, one must renumber all the nodes and migrate the grid information to the correct process. The command AOCreateBasicIS(isg,NULL,&ao); generates ... an AO object".
- Inference: the manual's own recipe for a user-managed grid is: get an owner per node (from MatPartitioning or, equally, from the user's own subcatchment map), ISPartitioningToNumbering, AO, then ghost scatters.

D9. DMSLICED. https://petsc.org/release/manualpages/DM/DMSLICED/ : "“sliced” - A DM object that is used to manage data for a general graph. Uses VecCreateGhost() ghosted vectors for storing the fields".
- https://petsc.org/release/manualpages/DM/DMSlicedCreate/ : "Creates a DM object, used to manage data for a unstructured problem"; args "nlocal - number of vector entries on this process", "ghosts - global indices of all ghost points for this process", "d_nnz"/"o_nnz" preallocation; "This DM does not support DMCreateLocalVector(), DMGlobalToLocalBegin(), and DMGlobalToLocalEnd() instead one directly uses VecGhostGetLocalForm() and VecGhostRestoreLocalForm() to access the local representation and VecGhostUpdateBegin() and VecGhostUpdateEnd() to update the ghost points." Level: advanced.
- Present in the 3.26 docs and in the v3.24.0 header include/petscdmsliced.h (DMSlicedCreate, DMSlicedSetPreallocation, DMSlicedSetBlockFills, DMSlicedSetGhosts) and include/petscdm.h ("#define DMSLICED "sliced""). No deprecation notice found on the pages or in changes 3.23-3.26.

D10. DMSHELL. https://petsc.org/release/manualpages/DM/DMSHELL/ : "A DM object that allows users to provide the DM functionality".
D11. DMNETWORK. https://petsc.org/release/manualpages/DMNetwork/DMNETWORK/ : "“network” - A DM object that encapsulates an unstructured network. The implementation is based on the DM object DMPlex that manages unstructured grids. Distributed networks use a non-overlapping partitioning of the edges."
D12. FAQ, https://petsc.org/release/faq/ ("Do you have examples of doing unstructured grid Finite Element Method (FEM) with PETSc?"): "There are at least three ways to write finite element codes using PETSc: Use DMPLEX, which is a high level approach to manage your mesh and discretization... Use packages such as deal.ii, libMesh, or Firedrake, which use PETSc for the solvers. Manage the grid data structure yourself and use PETSc PetscSF, IS, and VecScatter to communicate the required ghost point communication. See src/snes/tutorials/ex10d/ex10.c."
- Inference: the self-managed route is a documented, supported pattern with a tutorial (ex10d).

## (e) SNESANDERSON / SNESNGMRES

E1. https://petsc.org/release/manualpages/SNES/SNESANDERSON/ : "The Anderson Mixing method combines m previous solutions into a minimum-residual solution by solving a small linearized optimization problem at each iteration."; "This algorithm ignores any Jacobian provided with SNESSetJacobian()"; "Only supports left non-linear preconditioning."
E2. https://petsc.org/release/manualpages/SNES/SNESNGMRES/ : "it stores a collection of previous solutions and the residuals F(x) - b at those solutions."; "This algorithm ignores any Jacobian provided with SNESSetJacobian()".
E3. Users manual https://petsc.org/release/manual/snes/ : "Nonlinear GMRES (SNESNGMRES), and Anderson Mixing (SNESANDERSON) methods combine the last m iterates, plus a new fixed-point iteration iterate, into an approximate residual-minimizing new iterate."
E4. Source v3.24.0 src/snes/impls/ngmres/anderson.c and snesngmres.c: the solve works on snes->vec_sol, snes->vec_func and work Vecs (VecDuplicateVecs, VecNorm); the only DM call is the fallback in D1.
- Inference: neither solver depends on DM type or on how cells are laid out across ranks; they see only Vecs and the residual callback. NOT FOUND: any doc statement specifically about SNESANDERSON and parallel layout. (Own note, not sourced: the Anderson iterates use global dot products, so results are the same up to floating-point summation order under a different partition.)

## (f) Versions

F1. petsc.org/release/ serves 3.26.2 on 2026-12-24: https://petsc.org/release/install/download/ lists "petsc-3.26.2.tar.gz".
F2. No versioned HTML docs for 3.24 found: https://petsc.org/release-3.24/ and sub-pages return 404; https://web.cels.anl.gov/projects/petsc/vault/petsc-3.24/docs/index.html returns 200 but its manualpages sub-URLs tried returned 404.
F3. So 3.24 was checked in the SOURCE at tag v3.24.0 (https://gitlab.com/petsc/petsc/-/raw/v3.24.0/include/..., petscversion.h says MAJOR 3, MINOR 24, SUBMINOR 0). Present in v3.24.0 headers:
- petscpartitioner.h: PETSCPARTITIONERPARMETIS, PTSCOTCH, CHACO, SIMPLE, SHELL, GATHER, MULTISTAGE, MATPARTITIONING ("matpartitioning", line 79); PetscPartitionerPartition (with vertex, edge and target sections); PetscPartitionerShellSetPartition(PetscPartitioner, PetscInt, const PetscInt[], const PetscInt[]).
- petscdm.h: DM types da, composite, sliced, shell, plex, redundant, patch, moab, network, forest, p4est, p8est, swarm, product, stag; DMSetAdjacency, DMSetBasicAdjacency.
- petscdmplex.h: DMPlexCreateBoxMesh, DMPlexFilter, DMPlexCreateFromCellListParallelPetsc, DMPlexDistribute, DMPlexDistributeOverlap, DMPlexComputeGeometryFVM, DMPlexGetAdjacency, DMPlexSetAdjacencyUseAnchors, DMPlexConstructGhostCells, DMPlexSetPartitioner, DMPlexCreateSubmesh, DMPlexSetOverlap, PetscPartitionerDMPlexPartition.
- petscdmforest.h: DMForestSetTopology, SetBaseDM, SetPartitionOverlap, SetCellWeights, SetCellWeightFactor, SetWeightCapacity (but see C3: weights error out in the p4est implementation).
- petscdmsliced.h: all four DMSliced functions. petscsnes.h: SNESNGMRES "ngmres", SNESANDERSON "anderson". petscvec.h: VecCreateGhost, VecGhostUpdateBegin.
F4. API differences between 3.24 and the 3.26 docs quoted above:
- DMPlexFilter in v3.24.0 has 7 arguments: "DMPlexFilter(DM, DMLabel, PetscInt, PetscBool, PetscBool, PetscSF *, DM *)" (no MPI_Comm). https://petsc.org/release/changes/325/ : "Add an extra communicator argument to DMPlexFilter() to allow extracting local meshes".
- https://petsc.org/release/changes/324/ : "Add PETSCPARTITIONERMULTISTAGE for improved load balance, edge cut, and performances of large scale unstructured mesh partitioning." (new in 3.24).
- https://petsc.org/release/changes/326/ (NOT in 3.24): "Add DMPlexReorderCellListByCurve() and DMPlexReorderCellListByCurveFromCentroids() to sort and equidistribute a cell list along a space-filling curve before DMPlexCreateFromCellListParallelPetsc(); add DMPlexCurveType and DMPLEXCURVEMORTON".
- DMPlexCreateFromCellListParallel (without "Petsc") is not in the 3.24 header grep nor the 3.26 docs; the current name is DMPlexCreateFromCellListParallelPetsc.

## (g) General statements

G1. https://petsc.org/release/manual/dmbase/ : "Some of the model classes DM currently supports are PDEs on structured and staggered grids with finite difference methods (DMDA ... and DMSTAG ...), PDEs on unstructured grids with finite element and finite volume methods (DMPLEX ...), PDEs on quad and octree-grids (DMFOREST), models on networks (graphs) such as the power grid or river networks (DMNETWORK ...), and particle-in-cell simulations (DMSWARM)."
G2. FAQ https://petsc.org/release/faq/ ("What kind of parallel computers or clusters are needed to use PETSc? Or why do I get little speedup?"): "High per-core memory performance. Each core needs to have its own memory bandwidth of at least 2 or more gigabytes/second. Most modern computers are not bottlenecked by how fast they can perform calculations; rather, they are usually restricted by how quickly they can get their data."
G3. DMSTAG page (see C1) on computable offsets vs DMPLEX explicitly stored offsets.
- NOT FOUND in the FAQ: a direct statement comparing DMDA and DMPLEX speed. Searched faq text for: unstructured, structured, bandwidth, DMPLEX, DMDA, irregular, non-rectangular, masked, indirect.

F5. CORRECTION to F2: 3.24 HTML docs DO exist in the vault, with ".html" page names (not trailing slash): https://web.cels.anl.gov/projects/petsc/vault/petsc-3.24/docs/manualpages/DM/DMSLICED.html (200). Pages fetched there, all 200: DMSLICED, DMPlexFilter, PetscPartitionerShellSetPartition, DMDACreate2d, DMForestSetCellWeights, SNESANDERSON, VecCreateGhost, DMPlexCreateFromCellListParallelPetsc, PetscPartitionerSetFromOptions, DMPlexConstructGhostCells, DMPlexComputeGeometryFVM. So each of these has a 3.24 manual page.

## Mailing list (petsc-users). NOTE: lists.mcs.anl.gov/pipermail refused connections on 2026-12-24 (curl timeout, WebFetch ECONNREFUSED); messages were read from the mirror www.mail-archive.com/petsc-users@mcs.anl.gov/ (copies in scratchpad/agents/ml_pages/). The pipermail URLs given are from search results and were not opened.

M1. "Load balancing problem with DMDA", Oct 2015. The closest match to our question (structured FV code on DMDA, one rank's rectangle is all inactive cells).
- Question (Xiao, Jianjun, 14 Oct 2015), https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg26848.html : "We have a finite volume code with structured grid. We use the DMDA data structure. Now we have the load balancing problem... The sub-domain in black (proc 2) is solid which is of no interest... Does DMDA now support multi-block with communication between blocks?... Or I have to do it using DMPLEX? ... is there any "simple way" to switch from DMDA to DMPLEX without changing the loop structure in the code?"
- Barry Smith, 14 Oct 2015, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg26849.html (pipermail: https://lists.mcs.anl.gov/pipermail/petsc-users/2015-October/027337.html region): to multi-block: "No"; to simple switch: "No" and "DMDA is for simple structured grids."
- Matthew Knepley, 15 Oct 2015, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg26864.html : "Using Plex would be some work since no one has ever used it to do FD. In fact, now I think the way to do this is to only represent the vertices and edges. I would help you if you want to experiment with that."
- Matthew Knepley, 15 Oct 2015, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg26866.html : "I would take a small 2D problem that you care about and try to make an equivalent Plex code to the DMDA code. I think it will be slower than DMDA, but trying a simple thing does not hurt. I can make you a simple 2D lattice in Plex."
- Note: this is from 2015; "no one has ever used it to do FD" may be out of date. No numbers given for "slower".

M2. "A partition of DMPlex mesh similar to what DMDA provides?", Dec 2025 (the reverse question: user-dictated partition of a structured mesh in Plex).
- Matthew Knepley, 22 Dec 2025, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg49690.html (pipermail 2025-December/052513 region; hyperkitty thread https://mailman.cels.anl.gov/archives/list/petsc-users@lists.mcs.anl.gov/thread/E2VYPKX6JSSBGIR4YCO2FA5LWZNTJKOB/): "This is trivial in 2D because triangles nicely tile the box, but in 3D tetrahedra are harder to handle.I can see three avenues: 1) Manually You can use PlexPartitioner type user, which allows you to explicitly indicate the cell numbers that go to each process. This is probably more work than you want. 2) Mesh Partitioner + Refinement You can run a partitioner on a small mesh, for which they are pretty good, and then refine that. This is mostly what I do."
- Inference: "PlexPartitioner type user" is not a type name in petscpartitioner.h; the type that takes explicit cell lists per process is "shell" with PetscPartitionerShellSetPartition (B6). Knepley confirms that an explicit per-cell owner assignment is a supported path.

M3. "Structured (DMDA) vs Unstructured (DMPlex) meshes", Jul 2023.
- Barry Smith, 17 Jul 2023, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg46551.html : "The largest potential advantage of DMDA is likely the possibility of easily using geometric multigrid if it is appropriate for the problem... The second advantage is, this depends on your PDE and discretization, the simplicity of your code, and what part of PETSc it depends on, if it doesn't depend on DMPLEX (and doesn't need to) then that is a good thing. Disadvantage of DMDA is lack of flexibility in discretization, handling of non-standard boundary conditions, geometry."
- Matthew Knepley, 17 Jul 2023, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg46561.html : "DMDA supports collocated discretizations. If you have this, I would definitely recommend it, since the array programming style is easy." and "There should be no difference in the solver since all the DMs just build Vec and Mat objects and hand them off. There is a potential difference for matrix-free operation. Right now, Plex is slow there, so we are putting in an interface to libCEED for that."
- Inference for WTM: the model is matrix-free in effect (Anderson on residual evaluations), so the cost that matters is the residual loop, which is the place Knepley says Plex is slow (he was speaking of FEM matrix-free operators; a hand-written FV loop over a precomputed neighbor list is not the same code path).

M4. "Structured grid in DMPlex?", May 2015.
- Matthew Knepley, 8 May 2015, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg25081.html : "RIght now, I think the best thing to do is use DMPlexCreateHexBoxMesh(), which gives you a structured mesh."
- Justin Chang (user), https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg25083.html : "The issue I am having is the amount of time it takes to distribute the mesh across multiple processes." Knepley reply, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg25085.html : "Ah, yes that is a bottleneck as you get larger. If that is the problem, for now just use -dm_refine <num>."
- Inference: serial creation followed by DMPlexDistribute was a known setup-time bottleneck in 2015; -dm_refine of a coarse distributed mesh was the workaround. (-dm_refine does not suit a grid with a per-cell mask and per-cell owners. Parallel creation with DMPlexCreateFromCellListParallelPetsc avoids the serial step; see B3.)

M5. "Load imbalance in DMSwarm & DMDA simulations", Mar 2026.
- Mark Adams, 17 Mar 2026, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg49834.html : "The tool that PETSc has is you can repartition your mesh. Create a dual graph (any petsc examples?) put weights on the "vertice" (now elements, use particle count) and repartition."
- Matthew Knepley, 17 Mar 2026, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg49837.html : "DMPlex can definitely do point location and load balancing, which is an advantage. A disadvantage is that you have to work harder to get structured variable access, which DMDA has automatically. Depending on your discretization on this grid, this can be restored, but it is some work."
- Matthew Knepley, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg49839.html : "Oh, you can make DMPlex be geometrically structured very easily." "You just create a BoxMesh (I ould probably do it from the command line), and then have it load balanced exactly as Mark said."

M6. "Consistent domain decomposition between DMDA and DMPLEX", Mar 2019 (forcing a Plex partition to follow a given one).
- Matthew Knepley, 28 Mar 2019, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg36759.html : "You know the vertex division from DMDA. You can easily make a cell partition by assigning a cell to the process of its first vertex (or any vertex really). You can do this by using a PlexPartitionerShell as in the example I linked." and "In DMPlexCreatePointSF(), we decide who will own the parts of the boundary. Normally, everyone votes for the points that they have, and the highest rank process wins (we also have a randomized version)."
- Mark Adams, 22 Mar 2019, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg36707.html : points to PetscPartitionerRegister for a custom partitioner: "your partitioner function will pick the processor that each local vertex belongs to."
- Inference: for a cell-centered FV model only CELL ownership matters (one dof per cell), and the shell partitioner sets that exactly. Ownership of shared faces/vertices is decided by PETSc and does not affect cell dofs.

M7. "DMPlex memory problem in scaling test", Oct 2019 (a groundwater code, Danyang Su, comparing DMDA and DMPlex versions).
- Dave May, quoted in https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg37711.html : "I'd guess that there is a sequential (non-partitioned) mesh hanging around in memory. Is it possible that he's created the PLEX object which is loaded sequentially (stored and retained in memory and never released), and then afterwards distributed? This can never happen with the DMDA and the table verifies this."
- Matthew Knepley, same message: "Dang it, Dave is always right. How to prevent this? Since it looks like you are okay with fairly regular meshes, I would construct the coarsest mesh you can, and then use -dm_refine <k> ... It will regularly refine in parallel and should show good memory scaling as Dave says." Knepley also cites his own memory breakdown paper: https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/jgrb.50217 and says "If the subdomains, the halo sizes can overwhelm the basic storage."
- The user's memory table itself was not read here (earlier message in thread not in the mirror search hits).

M8. "using petsc tools to solve isolated irregular domains with finite difference", Oct-Nov 2013 (DMDA with masked cells; 25 messages in the mirror).
- Matthew Knepley, 25 Oct 2013, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg19265.html (pipermail 2013-October/019412 region): "It sounds like the right solution for this is to use PetscSection on top of DMDA. I am working on this, but it is really alpha code. If you feel comfortable with that level of development, we can help you. If not, just put the identity into the rows you do not use on the full cube. It will not hurt scalability or convergence."
- Matthew Knepley, 25 Oct 2013, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg19268.html : (on identity rows) "It can change the exact iteration, but it does not make the matrix conditioning worse."
- Matthew Knepley, 28 Oct 2013, https://www.mail-archive.com/petsc-users@mcs.anl.gov/msg19303.html : "You mask out the (i,j,k) that you do not want in that loop" (the PetscSection setup loop over DMDA cells).
- Later status of that "PetscSection on top of DMDA" path, Knepley 8 May 2015 (M4, msg25081): "there is so much DA specific stuff coded and no one really wanted to use it, so its not maintained or consistent."
- Inference: for masked cells on a DMDA the developers' standing advice is identity rows on the full rectangle. That fixes correctness but not load balance (ranks whose rectangle is mostly masked sit idle), which is the M1 problem, where the answer was "No" / "DMDA is for simple structured grids."
- NOT FOUND: a Jed Brown reply on non-rectangular DMDA decomposition (Jed is quoted in M8 only on a pressure constraint). Searches: web search "petsc-users DMDA non-rectangular domain decomposition irregular domain masked cells", "DMDA inactive cells / land mask / irregular domain identity rows".

## Papers (abstracts read from arxiv.org/abs; full texts NOT read, so no numbers are taken from them)

P1. Knepley, Lange, Gorman, "Unstructured Overlapping Mesh Distribution in Parallel", https://arxiv.org/abs/1506.06194 : "We present a simple mathematical framework and API for parallel mesh and data distribution, load balancing, and overlap generation... the same algorithm applies to any representable mesh, such as hybrid meshes, meshes embedded in higher dimension, and overlapped meshes in parallel. We present evidence, both theoretical and experimental, that the algorithms are scalable and efficient."
P2. Lange, Mitchell, Knepley, Gorman, "Efficient mesh management in Firedrake using PETSc-DMPlex", https://arxiv.org/abs/1506.07749 : "We describe how Firedrake utilises DMPlex to provide the indirection maps required for finite element assembly... while utilising data layout optimisations that improve cache coherency and ensure overlapped communication during assembly computation." <!-- spelling: ok (verbatim quote) -->
P3. Hapla, Knepley, et al., "Fully Parallel Mesh I/O using PETSc DMPlex with an Application to Waveform Modeling", https://arxiv.org/abs/2004.08729 : "This paper details our recent implementation of parallel mesh reading and topological interpolation (computation of edges and faces from a cell-vertex mesh) into DMPlex... The principal motivation is to overcome single-node memory limits and reach mesh sizes which were impossible before. Moreover, we demonstrate that scalability of I/O and topological interpolation goes beyond 12'000 cores, and memory-imposed limits on mesh size vanish."
P4. Isaac, Knepley, "Support for Non-conformal Meshes in PETSc's DMPlex Interface", https://arxiv.org/abs/1508.02470 : "...use it to convert forests of quadtrees and forests of octrees from the p4est library to DMPlex meshes." (supports C3: DMForest work goes through a Plex conversion.)
P5. Burstedde, Fonseca, Kollet, "Enhancing speed and scalability of the ParFlow simulation code", https://arxiv.org/abs/1702.06898 (a structured-grid groundwater code moved to p4est partitioning, not PETSc): "We identify ParFlow's way of parallelization of the computational mesh as a central bottleneck. We propose to reorganize this subsystem using fast mesh partition algorithms provided by the parallel adaptive mesh refinement library p4est. We realize this in a minimally invasive manner by modifying selected parts of the code to reinterpret the existing mesh data structures."

## p4est (source headers, github.com/cburstedde/p4est master)

Q1. https://raw.githubusercontent.com/cburstedde/p4est/master/src/p4est.h
- p4est_partition(p4est, allow_for_coarsening, weight_fn): "weight_fn A weighting function or NULL for uniform partitioning... Otherwise, called in order for all quadrants if not NULL."
- weight callback: "return a 32bit integer >= 0 as the quadrant weight."
- struct fields: "global_first_quadrant; /**< first global quadrant index for each process and 1 beyond */" and "global_first_position; /**< first smallest possible quad for each process and 1 beyond */"
Q2. https://raw.githubusercontent.com/cburstedde/p4est/master/src/p4est_algorithms.h : p4est_partition_given: "Given the desired number of quadrants per proc num_quadrants_in_proc the forest p4est is partitioned."
- Inference: a p4est partition is fully described by one cut point per process along the ordered (space-filling-curve) list of quadrants. The user can move the cuts (weights, or counts per process) but cannot give an arbitrary owner per cell. Each rank's region is a contiguous curve segment, which is connected-ish but not a subcatchment.
Q3. https://raw.githubusercontent.com/cburstedde/p4est/master/src/p4est_connectivity.h : "p4est_connectivity_new_brick for a rectangular grid of trees"; p4est_connectivity_new(num_vertices, num_trees, num_corners, num_ctt) "Allocate a connectivity structure." Inference: a general macro mesh of trees (any union of coarse quads) is allowed, so a non-rectangular domain as a union of coarse blocks is possible; ownership would still follow the curve order of trees, not a user map.

## Examples in the PETSc v3.24.0 source (gitlab.com/petsc/petsc, tag v3.24.0)

X1. src/dm/impls/plex/tests/ex12.c ("Partition a mesh in parallel, perhaps with overlap"): line 138 "PetscPartitionerShellSetPartition(part, size, sizes, points)" followed at line 140 by "DMPlexDistribute(*dm, overlap, NULL, &pdm)". A tested example of a user-supplied partition plus overlap. https://gitlab.com/petsc/petsc/-/raw/v3.24.0/src/dm/impls/plex/tests/ex12.c
X2. src/snes/tutorials/ex10d/ex10.c ("An Unstructured Grid Example"): help text "The mesh and partitioning information is read in an application defined ordering,which is later transformed into another convenient ordering (called the local ordering)... After partitioning is done, scatters are created between local (sequential)and global (distributed) vectors. Finally, we set up the nonlinear solver context in the usual way as a structured grid". Uses AOCreateBasic, VecScatterCreate, ISLocalToGlobalMappingCreate, and "SNESSetFunction(snes, r, FormFunction, (void *)&user)" with no DM. A tested example of the no-DM route with SNES. https://gitlab.com/petsc/petsc/-/raw/v3.24.0/src/snes/tutorials/ex10d/ex10.c
X3. src/ts/tutorials/ex11.c ("Second Order TVD Finite Volume Example."): uses DMPlexConstructGhostCells, PetscFVCreate, DMPlexTSComputeRHSFunctionFVM. The stock Plex FV example (hyperbolic, with TS; not a hand-coded 5-point diffusion residual). https://gitlab.com/petsc/petsc/-/raw/v3.24.0/src/ts/tutorials/ex11.c

## NOT FOUND (with what was searched)

- A published or mailing-list MEASURED comparison of DMPlex vs DMDA for a structured 5-point problem (time per residual, cache behavior, memory). Only qualitative statements: Knepley 2015 "I think it will be slower than DMDA" (M1); Knepley 2023 "no difference in the solver... Plex is slow [matrix-free]" (M3); DMSTAG page on computable vs stored offsets (C1); Dave May 2019 on serial-mesh memory (M7). Searches: "petsc-users DMPlex vs DMDA performance structured grid slower overhead Knepley"; "DMPlex versus DMDA performance comparison structured grid finite volume residual evaluation time memory benchmark PETSc". Full texts of P1-P3 were not read, so whether they contain such a comparison is unchecked (their abstracts do not claim one).
- A PETSc GitLab issue on non-rectangular or masked DMDA decomposition. Search: "gitlab.com petsc issues DMDA non-rectangular / irregular decomposition / inactive cells / masked"; hits were unrelated merge requests (!7120, !7175).
- A FAQ statement comparing structured and unstructured performance (see G3).
- A manual page for DMP4EST / DMP8EST (404 in 3.26 docs).
- Any statement about SNESANDERSON and parallel layout.
- Jed Brown on this topic.

## Dead ends / access log

- lists.mcs.anl.gov/pipermail/petsc-users/*: connection refused or timed out (curl and WebFetch), 24 URLs tried. Used www.mail-archive.com mirror instead (search by quoted subject; 8 threads, 60 messages saved in ml_pages/).
- mailman.cels.anl.gov hyperkitty thread page for M2 loaded (200) but shows only the first message without JavaScript.
- petsc.org/release/manualpages/DMPlex/PetscPartitioner*: 404 (pages moved to MatGraphOperations/). petsc.org/release/manualpages/PetscPartitioner/*: 404.
- petsc.org/release/manualpages/MatOrderings/MatPartitioning*: 404 (now MatGraphOperations/).
- petsc.org/release/manualpages/DMPlex/DMPlexCreateFromCellListParallel/: 404 (name is ...ParallelPetsc).
- petsc.org/release/manualpages/DM/{DMSTAG,DMPATCH,DMMOAB,DMSWARM,DMSetCellWeights}/, DMPlex/DMPlexSetAdjacencyUseCone/, SNES/SNESAndersonSetBeta/, MatGraphOperations/MatPartitioningType/: 404.
- petsc.org/release-3.24/*: 404 (9 URLs). 3.24 docs are at web.cels.anl.gov/projects/petsc/vault/petsc-3.24/docs/ with .html names.
- gitlab raw v3.24.0 src/dm/impls/forest/p4est/pforest.c: 404 (the code is in pforest.h).
- Pages fetched and read but adding nothing beyond the above: manual/dmstag, manual/dmnetwork, manual/performance, manual/profiling, overview/nutshell, DMPATCH, DMPlexMigrate, DMPlexRebalanceSharedPoints, DMCreateDomainDecomposition, changes/322, changes/323. (manual/performance, manual/profiling and overview/nutshell were downloaded but NOT searched in detail.)

G4. Users manual, https://petsc.org/release/manual/performance/ ("Maximizing Memory Bandwidth"): "almost all PETSc operations are limited by the rate at which data can be loaded or stored (memory bandwidth limited) rather than by the rate of floating point operations."
- Inference (mine, not sourced): an indirect-addressed residual (neighbor index list) reads more bytes per cell than an (i,j) loop on a DMDA array, so it costs more per cell by this argument; no PETSc source gives the size of that cost for a 5-point stencil.

End of log. A background curl loop to lists.mcs.anl.gov (started before the host was known to refuse connections) may still be timing out; it writes only small html files in ml_pages/ and ends by itself.

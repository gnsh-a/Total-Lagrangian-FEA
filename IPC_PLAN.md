# Frictionless IPC in TL-FEA

The first milestone is an undamped SVK T10 block that approaches a fixed triangulated plate, develops the expected normal reaction, and stays on its original side of the plate. The second is two deformable T10 bodies exchanging equal and opposite contact forces in one Newton solve.

Use the existing backward Euler `SyncedNewtonSolver`, cuDSS and T10 boundary extractor. One small CPU contact module owns the IPC Toolkit collision mesh. Give it trial surface positions to obtain normal barrier energy, gradient and Hessian, and a swept start/end position to obtain a safe step. Use one fixture through the first milestone. Friction and GPU contact are follow-up work.

## Phase 0 verification

Completed on branch `gnsh/ipc-frictionless` at `5bf62b1`, based on `2fffca8`. The baseline sparse-mass and cuDSS targets passed all four GoogleTest cases before the change. Afterward the same two targets passed again, as did all three cases in `utest_t10_mass_positive`. The unit-density reference tetrahedron has total mass 1/6 within 1e-14. The test also checks positive definiteness, independence from moving constraint targets, and rejection of inverted reference geometry. The cuDSS test checks that setup preserves its pre-applied 5,000 N load. Its two final residual norms were 8.438e-3 and 7.656e-3 against a tolerance of 1e-2.

Reproduce on the RTX 3070 Ti with CUDA 12.8 and Bazel 9.2.0. This checkout's lockfile format is 18 while Bazel 9.2 expects 28, so both runs used the same command-line lockfile override. Test-result caching was disabled.

```sh
USE_BAZEL_VERSION=9.2.0 bazel test \
  --repo_env=CUDA_PATH=/usr/local/cuda-12.8 --lockfile_mode=off \
  --nocache_test_results --local_test_jobs=1 --test_output=errors \
  //lib_utest:utest_sparse_mass //lib_utest:utest_feat10_cudss \
  //lib_utest:utest_t10_mass_positive
```

## Phase 1 verification

CPU IPC Toolkit 1.6.1 built with Bazel 9.3.1 using the dependency and edge-order patch from `f2f5a9a`. All three standalone GoogleTest cases passed.

| Check | Measured result |
|---|---|
| Normal barrier between triangles | At gap 0.2 with activation distance 0.1, energy and force were zero. At gap 0.03 and stiffness 100, energy was 0.311566. The upper and lower normal forces were +12.734599 and −12.734599. |
| Continuous collision detection | Moving from z = 0.2 to −0.2 hits the plate at step fraction 0.5. Toolkit returned a safe fraction of 0.499748 and rejected the full step. For motion to z = 0.15 it accepted the full step of 1.0. |
| Nearly parallel patches | All 40 contact-set rebuilds produced 72 active stencils and reproduced the reference energy and gradient within tolerance. A central difference of the energy agreed with the gradient at the selected surface coordinate. |

```sh
bazel test -c opt //lib_utest:utest_ipc_toolkit --nocache_test_results --test_output=errors
```

## Phase 2 verification

The adapter builds a single Toolkit displacement map using the extractor's global node IDs. The fixed triangle has three zero rows in this map. For FE positions `x` and reference positions `X`, `mesh.displace_vertices(x - X)` gathers trial surface positions and `mesh.to_full_dof` maps either barrier derivative into FE node order.

The six-element cube supplied 26 boundary vertices and 48 triangles from 27 FE nodes. Distinct trial displacements reached the corresponding boundary nodes and the three plate vertices stayed fixed. Both derivatives had 81 FE coordinates. The contact gradient and Hessian had nonzero contributions at a bottom midside node, and all contributions at the interior node were zero.

At active contact with a slightly tilted plate, central differences in all 81 FE coordinates (step `1e-6`) gave relative errors of `4.56e-10` for the gradient and `1.90e-9` for the raw Hessian, against a tolerance of `1e-7`. Both mapping tests and the three Phase 1 cases passed.

```sh
bazel test -c opt //lib_utest:utest_t10_ipc_surface //lib_utest:utest_ipc_toolkit --nocache_test_results --test_output=errors
```

## Phase 3 verification

The optional T10 contact input evaluates the area-weighted normal barrier on the CPU. The first contact-enabled evaluation forms the trial positions from the previous positions and the current velocity guess. Every subsequent residual evaluation, including line-search trials, uses the current FE positions. The solver adds the mapped gradient before evaluating the residual norm and adds the nonzero entries of the raw Hessian times the timestep to the existing GPU CSR matrix before cuDSS factorization. The assembly checks each requested CSR entry.

The test reads the actual cuDSS right-hand side and the stored upper triangle on the six-element cube against the interior of the fixed triangle. Subtracting the contact-off system isolates contact. A second check central-differences the contact residual with respect to a nonuniform trial velocity, including an independent midside perturbation.

| Timestep | Relative residual error vs Toolkit | Relative matrix error vs Toolkit | Relative tangent error vs velocity finite difference |
|---|---:|---:|---:|
| 0.002 | 0 | 6.28e-13 | 4.73e-10 |
| 0.005 | 0 | 3.86e-14 | 1.19e-10 |

With the plate outside the activation band, the loaded solution differed from the contact-disabled solution by 2.58e-24 in position norm and 8.25e-22 in velocity norm. At active contact the existing line search converged to a residual norm of 2.99e-9 against a tolerance of 1e-8. This check covers one initially feasible active step. Swept feasibility and the sustained-load acceptance case belong to Phases 5 and 6.

All 15 GoogleTest cases in the six targets passed on the RTX 3070 Ti with CUDA 12.8 and Bazel 9.3.1.

```sh
bazel test -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  --nocache_test_results --local_test_jobs=1 --test_output=errors \
  //lib_utest:utest_t10_ipc_newton //lib_utest:utest_t10_ipc_surface \
  //lib_utest:utest_ipc_toolkit //lib_utest:utest_feat10_cudss \
  //lib_utest:utest_t10_mass_positive //lib_utest:utest_sparse_mass
```

## Phase 4 verification

For the undamped SVK T10 problem, let `h` be the timestep, `v_n` the previous velocity, and `x = x_n + h v`. The potential, up to a velocity-independent constant, is

```text
Φ(v) = (v − v_n)ᵀ M (v − v_n)/(2h)
     + (U_SVK(x) + B_IPC(x))/h − f_extᵀ v
     + λᵀ c(x) + (ρ/2) ‖c(x)‖².
```

The calculation uses the residual's consistent mass, the deformation gradient and reference volume weight from each of its five elastic quadrature points, the same IPC contact set, and the evaluated constraint rows. With IPC and line search enabled, `LastT10TrialPotential()` returns the value at the most recently evaluated trial, using the multipliers at that evaluation. The solver checks the slope of each IPC Newton direction before applying it. Phase 5 will use the potential for step acceptance and add continuous collision detection.

On the six-element cube with a constant load, 16 directional finite differences covered active and inactive contact, free and fixed-node cases, two velocity directions, and two timesteps. One direction moved only an active midside coordinate. The previous velocity and multipliers stayed fixed between probes. The constrained case also independently checked the multiplier and penalty energies.

| Timestep | Worst absolute slope error divided by max(1, absolute residual slope) |
|---|---:|
| 0.002 | 3.89e-10 |
| 0.005 | 3.26e-10 |

The tolerance was 1e-7. The descent check rejected the assembled nonzero residual used as an uphill direction, and the test verified the trial velocity was unchanged. All 17 GoogleTest cases passed across the six targets on the RTX 3070 Ti. Reproduce with the Bazel command in Phase 3.

## Phase 5 verification

With T10 contact enabled, the existing Newton solver checks the starting geometry, caps the initial velocity predictor and each Newton direction with Toolkit CCD, and backtracks using the Phase 4 incremental potential. A capped step starts at 90% of the Toolkit bound. A clear direction starts at 100%. For predicted energy decreases below floating-point resolution, acceptance also requires the residual norm to decrease. The solver checks the direct sweep from the beginning of the timestep to the converged positions before promoting the velocity.

The material check uses the existing five quadrature points in each T10. At a given point, the deformation gradient varies linearly along the nodal motion. Its determinant is cubic, so the check evaluates both endpoints and any interior stationary points. This covers the entire motion at those sampled points. The geometric CCD test covers the triangulated boundary.

| Check | Result |
|---|---|
| Initial predictor | A downward rigid predictor crossing the plate was capped. A clear upward predictor was accepted in full. |
| First Newton direction | A manufactured 0.14 m downward motion started 0.11 m above the plate. Toolkit returned a bound of 0.785000 and the solver accepted a fraction of 0.706500. The clear upward case took the full step. Both satisfied the energy decrease check. |
| Final physical sweep | Rejected a motion with clear endpoints on opposite sides of the plate. Independently rejected an interior inversion and a tangential singularity, each with positive endpoint determinants. |
| Failed solve | A deliberately stiff barrier exhausted the energy search. A separate constrained solve exhausted its outer iterations after its multipliers had changed. The checked positions, trial and previous velocities, and multipliers exactly matched their values before the failed attempts. |

The retried and fresh solves used the same tolerances and loads. Their final positions differed by 1.66e-20 in Euclidean norm. With the plate out of range, contact-on and contact-off solutions differed by 1.20e-19 in velocity norm. The active contact regression reached a residual norm of 2.99e-9 against its original tolerance of 1e-8.

All 22 GoogleTest cases in the six Phase 3 targets passed. The ten Newton cases also passed on three additional runs with the same build and `--runs_per_test=3 --nocache_test_results --local_test_jobs=1`.

## Phase 6 verification

The six-element T10 cube (1 m on each side, 1000 kg) started at rest 0.12 m above a horizontal fixed triangle. Applying a uniform vertical acceleration of −0.1 m/s² through the consistent mass matrix gave a constant total load of −100 N. The test used undamped SVK, a fixed backward Euler timestep of 0.25 s, a 0.10 m activation distance, and the fixture's physical barrier stiffness of 100 Pa. The reported reaction is the upward force on the block, computed by summing the negative vertical barrier gradient over its nodes.

| Check | Measured result |
|---|---|
| Free approach | Zero initial contact force. The first-step gap matched the free backward Euler prediction of 0.11375 m. The first positive reaction occurred on step 3 (0.75 s). |
| Feasibility | All 66 accepted physical sweeps passed CCD. The minimum signed gap was 0.0466311 m. The smallest endpoint deformation-gradient determinant across all 30 material quadrature points and all steps was 0.995214. The solver also checked intermediate determinants as in Phase 5. |
| Settling | Steps 57–66 satisfied both acceptance thresholds consecutively. The worst force-balance error in that window was 0.13309% (limit 1%). The highest nodal speed in the window was 7.845e-5 m/s (limit 1e-4 m/s). |
| Final state at 16.5 s | Upward reaction 99.98186 N, force-balance error 0.01814%, maximum nodal speed 2.422e-5 m/s. |

All 23 GoogleTest cases passed across the six Phase 3 targets with test-result caching disabled. To reproduce just the acceptance case, run

```sh
bazel test -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  --nocache_test_results --test_output=errors \
  --test_filter=IpcNewton.LoadedBlockSettlesOnFixedPlate //lib_utest:utest_t10_ipc_newton
```

## Phase 7A verification

The CPU adapter accepts two extracted T10 surfaces that share one global FE node array. Both surfaces contribute displacement-map rows. The collision filter admits only pairs from different bodies. The fixed-triangle overload and the two-body overload use the same barrier energy, gradient, raw Hessian and CCD routines.

The test loaded two copies of the six-element cube into one mesh manager (54 FE nodes, 52 boundary vertices). The upper cube was rotated so that its lowest corner approached the interior of a lower-cube triangle. Distinct displacements at every FE node verified the gather on both boundaries. The activation distance was 0.05 m and the physical barrier stiffness was 100 Pa.

| Check | Measured result |
|---|---|
| Normal reactions | At the initial 0.16 m gap, the FE contact gradient was zero. At a 0.025 m gap, the vertical forces were −27.0590 N on the lower cube and +27.0590 N on the upper cube. The relative norm of the summed force vectors was zero in this run (limit 1e-10). |
| Cross-body Hessian | Centered differences of the lower cube's gradient in all 81 upper-cube coordinates, with 1e-6 m perturbations, agreed with the raw 81 × 81 cross block to a relative Frobenius error of 3.29e-10 (limit 1e-6). The opposite cross block matched its transpose. |
| Two-body CCD | Moving either cube alone by 0.10 m toward the other was clear. Moving both crossed at a step fraction of 0.8. Toolkit rejected the full sweep and returned a bound of 0.799500. |

All 26 GoogleTest cases in the six Phase 3 targets passed with test-result caching disabled. The two-body cases exercise the CPU contact adapter. Phase 7B adds the cross-body entries to the GPU Newton matrix.

## Phase 7B verification

The GPU Newton matrix grows when an active contact entry first needs a missing row/column pair. The solver merges those entries and their transposes with the existing FE and constraint pattern, rebinds the sparse matrix, and runs cuDSS symbolic analysis before factorization. Subsequent assemblies clear the values and reuse the stored slots. Pattern growth runs on the CPU only when the GPU assembly detects a missing slot. The cuDSS handle and solver data persist across these analyses. [cuDSS 0.8 data types](https://docs.nvidia.com/cuda/cudss/0.8.0/types.html)

The test uses the two Phase 7A cubes and explicitly sets separated and active configurations to inspect a known Newton linearization. It reads the matrix and solved direction from GPU memory. The test also runs a timestep that starts clear over another triangle and acquires new contact entries between Newton iterations.

| Check | Measured result |
|---|---|
| First activation | Stored entries grew from 7,074 to 7,088. Every GPU row matched the sorted union of its original entries and the active symmetric contact pattern. |
| Cross-body block | Relative errors against the raw Toolkit block times the timestep were 0 at 0.002 s and 0 at 0.005 s. The tolerance was 1e-7. Subtracting the FE matrix also verified the full contact contribution, including the on-body blocks. |
| Separation and reuse | The cross block returned to zero. Repeated activation, separation, and the timestep change reused the same stored pattern and symbolic analysis. The largest relative linear residual over these matrix probes was 5.24e-16. |
| Activation inside a solve | cuDSS performed one analysis for the separated cubes and a second for their first contact. Contact on a different triangle during a Newton timestep brought the total to 3. |

All 27 GoogleTest cases across the six Phase 3 targets passed with test-result caching disabled. CUDA 12.8 Compute Sanitizer memcheck also passed the focused matrix-growth test with zero errors. To reproduce the assembly case, run

```sh
bazel test -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  --nocache_test_results --test_output=errors \
  --test_filter=IpcNewton.TwoBodyContactGrowsAndReusesNewtonPattern //lib_utest:utest_t10_ipc_newton
```

## Phase 7C verification

**Current decision.** Use an absolute Newton residual tolerance of `1e-5` for this two-cube example. The line-search experiment in `e10bc1c` moved the `1e-7` failure to later timesteps. The simpler solver already completed impact and separation at `1e-5`, so we restored `SyncedNewton.cu` to its `30ee66b` version. The `1e-7` case stays enabled to track the precision issue.

After the revert, the six-target run passed 28 of 29 cases. At `1e-5` the cubes completed 217 steps, reached a minimum endpoint gap of 0.0260223 m and a peak contact force of 25.1600 N, and had a maximum relative momentum drift of 2.72e-16. The sole failure was the `1e-7` line search at step 39. Run the verified example by itself with

```sh
bazel test -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  --nocache_test_results --test_filter=IpcNewton.FreeCubesExchangeMomentumAndSeparate \
  //lib_utest:utest_t10_ipc_newton
```

Two free 1000 kg cubes started 0.06 m apart. Each had a normal speed of 0.025 m/s toward the other and a common sideways speed of 0.01 m/s. The test used the Phase 7B orientation, a 0.05 m activation distance, a 100 Pa barrier, a fixed 0.01 s timestep, zero applied load, and zero constraints. Initial positions and velocities were set once. Two cases used identical physics and acceptance checks with different absolute Newton residual tolerances.

| Measurement | Completed trajectory, Newton tolerance 1e-5 |
|---|---:|
| Steps with first and last nonzero contact force | 20 and 212 (0.20 s and 2.12 s) |
| Consecutive separating steps with zero force | 213–217 |
| Minimum triangulated surface gap at accepted endpoints | 0.0260223 m |
| Final surface gap | 0.0523983 m |
| Peak magnitude of contact force on the upper cube | 25.1600 N |
| Worst relative imbalance of the two force vectors | 3.71e-16 (limit 1e-10) |
| Worst relative total momentum drift | 2.09e-16 (limit 1e-7) |
| Upward contact impulse and vertical momentum gained by the upper cube | 26.352309 N·s and 26.352307 kg·m/s |

Each accepted physical sweep passed Toolkit CCD and the continuous material-determinant check at all five quadrature points in each of the twelve T10 elements. The test sums nodal momentum using the consistent mass matrix. The scale for relative drift is the sum of the two initial body momentum magnitudes. The net initial momentum was 20 kg·m/s sideways. Five force-free steps counted toward separation only while the measured surface gap increased outside the activation band.

**Tight-tolerance case remains open.** With an absolute Newton tolerance of 1e-7, step 39 exhausted the energy line search. The solver restored the positions to the last accepted state. Over its 38 accepted steps, the minimum endpoint gap was 0.0418713 m and the maximum relative momentum drift was 2.72e-16.

A test-only diagnostic replay read the existing solver's energy, residual, and CCD bound. On step 39 a feasible full correction reduced the residual norm from 3.18e-6 to 2.22e-11. At a base potential of 1.27283, its directional slope was −1.08e-14, the evaluated potential change was +8.02e-14, and the current roundoff allowance was 9.04e-15. The energy comparison rejected that correction. The discrepancy is consistent with finite-precision evaluation near convergence. The subsequent recheck experiment isolated the elastic contribution on this step.

The six-target regression run passed all 27 earlier cases and the completed free trajectory. The tight-tolerance trajectory is enabled and was the sole failure (28 of 29 passed). This commit changes the test fixture and this record. Reproduce both tolerances with

```sh
bazel test -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  --nocache_test_results --test_output=errors \
  '--test_filter=IpcNewton.FreeCubesExchangeMomentumAndSeparate*' //lib_utest:utest_t10_ipc_newton
```

## Phase 7C line-search experiment (reverted)

At the original step 39 failure, the error in the evaluated elastic change was about 8.37e-14. An independent calculation using the nodal velocity increment gave a decrease of 5.39e-15 in the total velocity potential. The full correction reduced the residual to 2.22e-11.

Commit `e10bc1c` rechecked Armijo for feasible trials that reached Newton’s configured tolerance but failed the usual energy comparison. It computed the SVK strain-energy increment from the nodal velocity correction, factored the kinetic and augmented-Lagrangian differences, included external work, and used the difference of Toolkit’s endpoint barrier energies.

The focused run at 1e-7 passed step 39 and accepted 178 steps before exhausting the search at step 179. The six-target run passed 28 of 29 cases. Its 1e-5 trajectory completed all 217 steps, and its 1e-7 case stopped at step 144. The uphill-direction, exhausted-search rollback, and swept-feasibility cases passed. The exact later failure step varies between runs.

A separate replay with an observer captured a rejection at step 69. One feasible full correction reduced the residual from 6.22e-7 to 2.38e-11. The independent SVK change agreed with elastic force work to about 2e-22. The scaled Toolkit barrier endpoint difference disagreed with the change estimated from its gradients by 3.18e-13. Combining the factored FE terms with the endpoint barrier difference gave approximately +3.18e-13. With the gradient-based barrier estimate, the total change was approximately -1.47e-16. This identifies the remaining precision issue on that trial. The two-body acceptance milestone at 1e-7 remains open.

## Phase 8 standalone two-cube demo

Run the Phase 7C collision from the IPC worktree with

```sh
bazel run -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 //lib_bin/collision_system:ipc_two_cubes
```

The example in `lib_bin/collision_system/ipc_two_cubes.cc` extracts the two T10 boundary meshes, passes them to `T10IpcContact`, and attaches the contact object with `solver.SetT10Contact(&contact)`. Each call to `solver.Solve()` advances both bodies by 0.01 s. The example uses the verified absolute Newton tolerance of `1e-5` and stops after five consecutive separating steps outside the activation distance with zero contact force.

| Measurement | Standalone demo | Phase 7C regression |
|---|---:|---:|
| Accepted steps | 217 | 217 |
| First and last contact steps | 20 and 212 | 20 and 212 |
| Minimum endpoint gap (m) | 0.0260223 | 0.0260223 |
| Peak contact force on upper cube (N) | 25.16004 | 25.16004 |
| Maximum relative momentum drift (limit `1e-7`) | 2.72e-16 | 2.72e-16 |

The demo and the regression both reached contact at 0.20 s and completed separation at 2.17 s. To save a run, execute `./scripts/run_ipc_two_cubes.sh` from the worktree root. It writes `build.log` and `run.log` under `output/logs/ipc_two_cubes/`.

## Implementation order

Each row is one reviewable change. Its check should pass before building the next behavior on top.

| Phase | Change | Verification |
|---|---|---|
| 0. Baseline | Run the existing T10 sparse-mass and cuDSS tests. Bring over the isolated consistent-mass correction and its reference-element test from `ee61a44`. Use this same mass for every contact-on/off comparison. | The reference T10 mass is positive definite, rigid translation has the expected total mass, and both existing test targets pass. |
| 1. Toolkit in isolation | Reuse the pinned CPU Toolkit 1.6.1 build and edge-order fix from `5b322bc`. Build a movable triangle above a fixed triangle. | Outside the activation distance the barrier is zero. Inside it the normal reaction is repulsive. A swept crossing is rejected. The earlier nearly parallel triangle regression passes. |
| 2. T10 surface mapping | Reuse the extractor's global node IDs to gather surface positions and scatter Toolkit derivatives. Hold plate vertices fixed. | At a smooth, active contact, finite-difference the energy and then the gradient in FE coordinates. Compare with the raw gradient and Hessian. Fixed plate coordinates add no solver unknowns. |
| 3. Newton assembly | Add an optional contact input to the existing solver. For its velocity unknown, add the mapped gradient to the residual and the mapped Hessian times the timestep to the Newton matrix. Use the existing six-element cube against the interior of one large fixed triangle, with self-contact off. Only moving vertex–fixed face contacts are active, so the dynamic contact blocks fit the existing FE graph. | At two timestep sizes, compare the raw contact tangent applied to a direction with the finite difference of the contact residual. With contact disabled or out of range, recover the corrected FE baseline to solver tolerance. |
| 4. Line-search energy | For the first case use undamped SVK, constant loads and fixed or linear constraints. Evaluate the matching incremental potential with the same elastic quadrature and augmented-Lagrangian scaling used by the residual. Reuse the current Newton direction if it gives descent. | Finite-difference the scalar objective along a trial velocity direction and compare with the assembled residual dotted into that direction. Reject a non-descent direction explicitly. |
| 5. Safe step and rollback | Reuse the line-search loop with CCD capping and energy backtracking. Start from a feasible iterate. Check the physical segment from old to new state for crossing and sampled material inversion before committing. | A crossing trial is shortened. A separated motion succeeds. A deliberately exhausted solve restores positions, velocities and multipliers, and can be retried from the same state. |
| 6. Block-on-plate acceptance | Run the six-element cube under a known normal load, starting outside the activation band. | Zero initial contact force, no swept crossing and positive sampled Jacobians. At settled equilibrium the total plate reaction balances the applied load within the proposed 1% tolerance. Record force balance and minimum gap. |
| 7A. Map two deformable bodies | Map both extracted surfaces to their global FE nodes. | Verify equal and opposite forces, the cross-body raw Hessian by finite differences, and CCD with both bodies moving. |
| 7B. Grow the Newton matrix | Add missing active contact entries to the existing sparse pattern and refresh cuDSS symbolic analysis when that pattern grows. | Inspect the assembled cross block, trigger contact after the initial analysis, and verify reuse when the pattern stays the same. |
| 7C. Two-body timestep acceptance | Use the existing Newton solve to advance two free bodies through approach, contact, and separation. | Check swept feasibility, equal and opposite contact reactions, and total linear momentum balance without external load. |

The cube in `data/meshes/T10/cube.1.{node,ele}` has 27 nodes and six T10 elements. Place the plate edges outside the test trajectory. The collision check applies to the triangulated boundary. The material check covers sampled points in the volume.

## Code boundaries

- `lib_utils/surface_trimesh_extract.cc` already triangulates a T10 face using its corner and midside nodes.
- `lib_src/solvers/SyncedNewton.cu` owns the velocity residual, sparse assembly, line search and step commitment. Keep the current behavior when the contact module is absent.
- Prefer Toolkit's assembled derivatives and existing Eigen/CSR utilities. Keep the exact gradient for residuals. If a projected Hessian is used for a descent direction, compare finite differences against the **raw** Hessian.
- Reuse the two prerequisite changes and selected tests from `gnsh/ipc-implementation`. Add only the normal contact adapter and the changes needed by the existing solver. Measure the handwritten diff separately from the dependency lockfile and reused code.

References include the [IPC Toolkit simulation guide](https://ipctk.xyz/tutorials/simulation.html), [tagged CCD interface](https://github.com/ipc-sim/ipc-toolkit/blob/v1.6.1/src/ipc/ipc.hpp), and the [high-order FE collision-proxy formulation](https://zferg.us/research/high-order-ipc/).

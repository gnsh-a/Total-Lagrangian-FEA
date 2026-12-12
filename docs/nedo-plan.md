# NeDO for TL-FEA

**Working plan · Proposed, no implementation yet**

Can the released NeDO weights solve a quadratic FEAT10 beam with TL-FEA's mass matrix and material law? If so, can they reach a specified accuracy faster than Newton/cuDSS, VBD or AdamW on the same GPU?

The first deliverable is a reproducible result for one implicit step, followed by a 50-step trajectory. Keep the weights frozen until we know how far they transfer. All thresholds below are proposed research criteria.

## 1. Establish a reference

- Use the [beam resolution driver](../lib_bin/beam_sag/test_feat10_resolution.cc) at resolution 0 (105 nodes, 36 elements). Fix the face at $x=0$ and distribute 5,000 N in the positive x direction across the face at $x=3$. Start at rest with a 1 ms time step, SVK material, the existing five-point quadrature and consistent mass. Disable damping and contact.
- Run Newton/cuDSS, VBD and non-cooperative AdamW. Record the solver parameters, mesh, GPU, software versions and repository revision. Save the starting state, full displacement and velocity fields, fixed-node errors and tracked corner displacement. The current CSV contains only the tracked x coordinate.
- Tighten Newton tolerances and increase iteration limits until further tightening changes the displacement trajectory by less than 0.1% in relative L2 norm. Check the result against the [FEniCS beam](../test-scripts/validation/fenics/beam_dynamic.py), documenting differences in quadrature and boundary treatment. Flag unconverged reference steps.

**Exit condition.** A saved step can be replayed from identical initial data. A converged Newton trajectory and measured baseline errors are available.

## 2. Verify the two interfaces independently

**Mechanics.** Evaluate the free-node position gradient using the force convention in [SyncedAdamWNocoop](../lib_src/solvers/SyncedAdamWNocoop.cu). With the previous state fixed throughout the solve,

$$
v=(x-x_n)/h,\qquad
g_x=M(v-v_n)/h+f_{\rm int}(x)-f_{\rm ext},\qquad
\Delta v=\Delta x/h.
$$

Use the [Python T10 reference](../test-scripts/T10-tets/f-form-T10-beam-newton.py) for a small independent check, matching the driver's loads and node ordering. Verify the gradient against directional finite differences of the incremental potential and the CUDA residual at rest and at perturbed states. Include midside perturbations. Check a zero-load equilibrium separately.

**Network.** Pin the [standalone release](https://github.com/zhojyu/nedo) to a commit and record the checkpoint hash. Run a supplied volumetric beam as a control. Save a one-iteration fixture with gradient, mask, graph, history, predicted displacement and next scale. Follow the [released network](https://github.com/zhojyu/nedo/blob/main/nedo/nn/network.py) for checkpoint compatibility. It uses nine inputs per node, comprising the current gradient, previous gradient and previous applied displacement. The [paper's main experiments](https://zhoujingyu.com/nedo.pdf#page=5) use a longer history.

**Exit condition.** The force and network checks pass independently. Resolve sign, unit, connectivity, precision or checkpoint differences before judging transfer.

## 3. Test frozen weights on FEAT10

1. Start with a small Python experiment under `test-scripts/nedo/` using the verified FEAT10 equations and upstream PyTorch model. Retain double precision for mechanics and apply the checkpoint's precision and normalization at the network boundary.
2. Build the graph from all ten nodes per element using the [VBD adjacency convention](../lib_utils/cpu_utils.cc). Deduplicate neighbors and exclude self edges. Mask fixed nodes before normalization and enforce their positions after every update. Use the free-node residual and report boundary errors separately for all solvers, including those using augmented Lagrangian constraints.
3. Use the same predictor $x^{(0)}=x_n+h v_n$ for step comparisons, projecting fixed nodes onto their targets. Evaluate the gradient before the first update. Record the applied displacement and carry history and scale between steps as in the [upstream solver](https://github.com/zhojyu/nedo/blob/main/nedo/solver/solver.py). Reset history between independent trials.
4. Record residuals at 1, 2, 4, 8, 16, 32 and 64 iterations. Inspect the first step before running 50 steps at resolutions 0 and 2. Stop on nonfinite values or element inversions and save the last valid state and failing inputs. Keep fallback solves out of this experiment.

**Proposed decision criteria**

| Measure | Initial target |
|---|---|
| Free-node force imbalance at each accepted step | $\lVert g_{\rm free}\rVert_2 \le 10^{-4}\lVert f_{\rm ext,free}\rVert_2$ for this loaded beam |
| Fixed nodes | Maximum position error below $10^{-8}$ m |
| Trajectory | Relative L2 error below 1% for both the displacement field over time and the tracked corner's axial displacement history against converged Newton |
| Stability | All 50 steps finite, with positive deformation determinants at all quadrature points |

If the model misses the targets, separate a poor initial scale, an unsuitable graph and a precision limit with one change per trial. If it reduces the residual but stalls, test a NeDO warm start followed by Newton and count both costs. Consider self-supervised FEAT10 fine-tuning only after these checks, reserving unseen meshes and load cases for evaluation.

## 4. Integrate and measure promising variants

- Add an optional `SyncedNeDO` solver and `--solver=nedo` to the beam driver. Reuse FEAT10 CUDA force assembly. Keep network dependencies isolated from existing Bazel targets. Validate the GPU path against the saved one-iteration fixture and small trajectories before optimizing it.
- Keep graph, history and state on the GPU. Measure setup separately from warmed solves. Include residual evaluation, inference, conversions, constraints and synchronization. Exclude CSV output and diagnostic printing. Report median and p95 step time, peak GPU memory, iterations and failure counts over repeated runs.
- Replay identical saved states to plot residual versus elapsed time. Run independent trajectories to measure accumulated error and time to the same accuracy. Sweep resolutions 4, 8, 16 and 32 as memory allows, then vary time step, stiffness and material individually. Report every missed tolerance. Claim a speedup only for cases meeting the same criteria.

## 5. Extend after beam validation

Test augmented Lagrangian terms first on fixed nodes, then a single engineering joint. Validate multiplier updates and constraint drift. Treat ANCF slope coordinates as a separate scaling and representation problem. Evaluate contact last, measuring penetration and contact forces explicitly. The [NeDO contact method](https://zhoujingyu.com/nedo.pdf#page=5) uses geometric truncation, which would need its own implementation and validation for TL-FEA.

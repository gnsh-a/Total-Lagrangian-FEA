# Frozen NeDO on quadratic tetrahedra

The [beam driver](../../lib_bin/beam_sag/test_feat10_resolution.cc) and this Python experiment use a 3 × 2 × 1 m beam, 5,000 N axial loading, a 1 ms backward Euler step and undamped SVK elasticity. The prototype evaluates the five-point T10 quadrature and consistent mass in NumPy/SciPy FP64 on the CPU. The [upstream optimizer](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/nedo/nn/network.py) uses FP32. Each graph connects all pairs of nodes in each element, including midside nodes. We project fixed nodes exactly and carry gradient, applied displacement and scale history across steps. The CUDA baselines enforce constraints with an augmented Lagrangian.

## TL-FEA CUDA sweep through resolution 8

[run_gpu.py](run_gpu.py) drives the frozen PyTorch network on CUDA. The [native bridge](../../lib_src/bindings/NeDOBindings.cc) calls [TL-FEA](../../lib_src/solvers/SyncedNeDO.cu) on the same CUDA stream to compute the FP64 position gradient and deformation determinants. NeDO supplies the displacement increment at every iteration. The bridge supports the undamped SVK beam with stationary pins. It is a separate experimental entry point. It leaves the existing solvers in the C++ driver unchanged.

### How one step works

The experiment uses NeDO as the iterative solver. TL-FEA evaluates the mechanics at each trial displacement. The network sees the current force imbalance, the previous imbalance and the last applied correction, giving nine scalar features per node. It averages information from mesh neighbors, predicts a 3D direction per node and adjusts a shared step scale for each axis. The [adapter](nedo_optimizer.py) zeros the correction on fixed nodes.

```python
predictor = u + dt * v
trial = predictor.copy()
for k in range(updates):
    g = M @ (trial - predictor) / dt**2 + internal_force(trial) - external_force
    du, history = nedo(g, history, graph, pinned)
    du[pinned] = 0
    history.last_update = du
    trial += du
v = (trial - u) / dt
u = trial
```

This pseudocode leaves out the diagnostic trace. For 64 updates the code evaluates the gradient 65 times because it measures the final residual once more after the last correction. A fixed iteration count determines when the step ends. The optimizer carries its history into the next physical step and resets it for each independent trial. The loop uses neither a Newton linear solve nor an AdamW update.

### Single-run observations

We ran 50 steps from rest at each resolution and at each fixed update count, without training, tuning, early stopping or fallback. Each cell below gives the relative L2 displacement error in percent over all nodes, components and steps against the tighter Newton reference on that mesh.

| Res | Nodes | 4 updates | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 105 | 1894 | 855.95 | 80.66 | 1.476 | 0.0165 | 0.0202 |
| 2 | 466 | 1194 | 575.98 | 300.56 | 11.53 | 0.3955 | 0.0616 |
| 4 | 2,013 | 1908 | 640.45 | 330.24 | 153.65 | 12.48 | 0.1972 |
| 8 | 9,050 | 2281 | 803.51 | 383.00 | 165.68 | 58.52 | 7.2745 |

All 24 runs completed with zero pin displacement and positive sampled determinants throughout. The minimum determinant was 0.98534. Across the 1,200 accepted steps, the independent NumPy calculation of the relative residual differed from the GPU trace by at most 7.6e-9 in absolute terms.

At resolution 8 the first update moved the corner 190.35 µm. After 64 and 128 updates the first step ended at 7.274 and 3.712 µm, respectively, against 3.444 µm for the reference. The force imbalance at the end of that step was 4.49 and 0.469 times the applied load norm, respectively.

| Resolution 8 | Displacement error | Von Mises stress error | Median ms per step |
|---|---:|---:|---:|
| Newton | 0.000503% | 0.000467% | 65.53 |
| AdamW | 0.00371% | 0.00258% | 71.50 |
| VBD | 0.00300% | 0.00230% | 160.07 |
| NeDO, 64 updates | 58.52% | 20.49% | 70.65 |
| NeDO, 128 updates | 7.27% | 2.00% | 141.09 |

Stress error uses the relative L2 norm over all elements and steps. We compute von Mises stress from the Cauchy stress and average the five values per element as in TL-FEA. The timings come from one instrumented run per configuration on an RTX 3070 Ti. They exclude setup, step one and file output. They include NeDO's per-iteration diagnostics or each native solver's logging. The native solvers use their own stopping rules.

To reproduce the CUDA experiment, use the upstream checkout and Bazel flags from the setup section below.

```bash
bazel build "${flags[@]}" //lib_src/bindings:libnedo.so //lib_bin/beam_sag:test_feat10_resolution
python test-scripts/nedo/baselines.py --out output/nedo/gpu/baselines --res 0 2 4 8
python test-scripts/nedo/run_gpu.py --res 0 2 4 8 --iterations 64 4 8 16 32 128
python test-scripts/nedo/summarize_gpu.py
python -m pytest -q test-scripts/nedo/tests
```

The [comparison plot](../../output/nedo/gpu/comparison.png), [summary](../../output/nedo/gpu/summary.csv) and [per-step measurements](../../output/nedo/gpu/steps.csv) are generated locally. Each `iterK/resR` directory contains the checkpoint and device metadata in `settings.json`, the full trace in `residuals.csv` and the state and timing arrays in `trajectory.npz`. Iteration zero is the predictor. Each trajectory starts with a fresh network history.

### Repeated timing comparison

After the first sweep, run two additional trials in alternating order. Use a Python environment with the NeDO dependencies. The script prints the directory containing each new pair of trials.

```bash
PYTHON_BIN=python REPEATS=2 bash scripts/bench_nedo.sh
# Substitute the output directory printed by the benchmark.
python test-scripts/nedo/timing.py output/logs/feat10_nedo/bench.XXXXXX/trial{1,2}
```

The [timing table](../../output/nedo/gpu/timing.csv) and [plot](../../output/nedo/gpu/timing.png) pool steps 2 through 50 from the original and repeated runs. The median and 95th percentile use synchronized elapsed time, including solver diagnostics and excluding setup and output. The separate 50-step total includes the first solve. Displacement error is the median of the full-trajectory errors against the same tight Newton reference. The comparison uses the native stopping criteria and fixed NeDO counts, so the achieved accuracies differ.

CUDA events measure the time for TL-FEA gradient and determinant evaluations. The other measured interval covers network inference, tensor conversions, pin enforcement, trace calculations, applying the update and any GPU idle time between launches. These intervals omit the predictor and final state update. Their medians are computed independently.

## Earlier NumPy mechanics prototype

50 steps from rest, 64 updates per step, metre coordinates, checkpoint 2026-12-05, no early stopping or fallback. All 6,400 updates had positive sampled deformation determinants. The first learned update moved the tracked corner 271 µm on the 105-node mesh. It corrected to 3.931 µm by the end of the first step, compared with 3.930 µm for the Newton reference. The overshoot occurred inside the solver.

| Nodes | Solver | Displacement field error | Peak corner difference | Median relative residual | Median ms per step |
|---:|---|---:|---:|---:|---:|
| 105 | Newton | 0.0220% | 3.12 nm | 2.43e-9 | 3.44 |
| 105 | VBD | 0.1202% | 16.29 nm | 5.61e-6 | 17.91 |
| 105 | AdamW | 0.1184% | 16.16 nm | 7.28e-7 | 13.54 |
| 105 | NeDO | 0.0182% | 1.31 nm | 1.42e-4 | 47.86 |
| 466 | Newton | 0.0066% | 0.93 nm | 6.54e-9 | 5.83 |
| 466 | VBD | 0.0362% | 4.98 nm | 9.88e-6 | 22.37 |
| 466 | AdamW | 0.0357% | 5.01 nm | 6.30e-7 | 12.45 |
| 466 | NeDO | 0.6015% | 36.69 nm | 6.52e-4 | 94.33 |

Field error is the relative L2 difference over all displacement components and steps against the tighter Newton run. Corner difference is the largest absolute difference in axial displacement at (3, 2, 1). Relative residual divides the free-node force imbalance by the L2 norm of the applied nodal load. We recompute it at every accepted state, excluding support reactions. Timings exclude step one and CSV writing. This is a single run with different stopping rules, CPU–GPU transfers for NeDO and diagnostic logging in the native solvers. It measures the prototype as run.

The two tighter Newton runs used relative tolerances of 1e-7 and 1e-8 with constraint tolerances of 1e-10 and 1e-11 m, respectively. Both used an absolute residual tolerance of 2e-4 N because smaller values stalled at the roundoff level of the constraint term. Their field histories differed by 0.000102% and 0.000050% on the two meshes. The repository's independent FEniCS corner histories differed from the tighter reference by 0.601% and 0.107%. FEniCS uses degree-five integration and direct boundary conditions.

Separate exploratory runs changed the displacement unit, initial scale or graph. The graph connecting only corner–midpoint segments inverted an element at update 24 of the first coarse step. These runs are excluded from the table.

## Reproduce from the repository root

Tested on an RTX 3070 Ti with Bazel 9.3.3, CUDA 12.8 and cuDSS 1.0. The Python environment used Python 3.12, PyTorch 2.9.1+cu128, Triton, Warp 1.18.0, NumPy 2.4.0, SciPy 1.16.3, Matplotlib, PyYAML, trimesh and pytest. Use a separate DOLFINx environment for the optional FEniCS comparison.

```bash
# One-time checkout, or set NEDO_ROOT to an existing checkout.
git clone https://github.com/zhojyu/nedo.git temp/nedo-upstream
git -C temp/nedo-upstream checkout --detach 50b39c715a5ccbe2599a58eaea6a425e58de780c

# Select the appropriate CUDA path and architecture for your GPU.
flags=(--repo_env=CUDA_PATH=/usr/local/cuda --cuda_archs=compute_86:sm_86 --lockfile_mode=off)
bazel test "${flags[@]}" --test_strategy=standalone //lib_utest:utest_sparse_mass //lib_utest:utest_feat10_mesh //lib_utest:utest_feat10_cudss
bazel build "${flags[@]}" //lib_bin/beam_sag:test_feat10_resolution
python test-scripts/nedo/baselines.py
python -m pytest -q test-scripts/nedo/tests
python test-scripts/nedo/simulate.py --device cuda --steps 50 --iterations 64
python test-scripts/nedo/benchmark.py
```

The network adapter verifies the SHA-256 of the checkpoint. To run only the Python prototype, use the checkout and simulate command. Use `--device cpu` for CPU inference. For a separate experiment, give both simulate and benchmark a distinct directory via `--out` and `--results`, respectively. The integration tests replay CUDA fields when available.

The [fixed run output](../../output/nedo/fixed/) includes a comparison plot, summary.csv and steps.csv. Per mesh, trajectory.npz contains displacements and velocities, first_update.npz records the first inference and residuals.csv records every iterate, including the predictor. Raw CUDA fields and solver logs live under output/nedo/res0 and output/nedo/res2. Output and temp directories are ignored by Git.

Optional controls used for this comparison follow. Run the first command with the NeDO dependencies and the last two with DOLFINx before generating the report.

```bash
python temp/nedo-upstream/infer.py --config temp/nedo-upstream/examples/configs/beam-stiffness-ratio.yaml --weights temp/nedo-upstream/checkpoints/2026-12-05.pt --output output/nedo/upstream-control
python test-scripts/validation/fenics/beam_dynamic.py --res 0
python test-scripts/validation/fenics/beam_dynamic.py --res 2
```

# Brick recovery, DEME baseline and IPC tolerance sweep

## Recovery

The `gnsh-ipc-implementation` directory and Git worktree registration were missing
on 2026-11-09; the branch and all seven IPC commits were intact at `5ee21ae`.
The cause of removal is unknown. The worktree was checked out again at its original
path. The twelve uncommitted brick-port files were restored by replaying the
original source-writing commands and successful patches from this chat's saved
transcript, in order. No commits were created.

The original raw simulation outputs were not recovered. The preceding results in
[BRICK_COMPARISON.md](BRICK_COMPARISON.md) are historical records, not newly
recreated raw data. Edit/source checksums are under `output/logs/recovery/`.
An additional source backup is outside the worktree under
`/home/ganesh/work/fea/ref-runs/ipc-recovery-2026-11-09-86yxxod5/`.

## Reproduce the investigation

```sh
BRICK_ACCURACY_OUT=output/logs/brick_accuracy_recovered \
  scripts/run_brick_accuracy.sh
# Recompute plots/reports without running simulations:
python3 scripts/brick_accuracy.py --plot-only \
  --out=output/logs/brick_accuracy_recovered
```

Use a fresh output directory for another simulation run. The runner builds both
native binaries, runs cases sequentially, records commands/source hashes/environment,
and preserves failures. DEME numerical environment overrides are cleared and
recorded so they cannot silently alter the reference parameters. Each case has
its own log and process exit/timing record. Expected parameter-isolation failures
are observations; IPC failure or mismatched initial states makes the runner fail.

## DEME baseline

The local paper source `tl_fea_num/chapters/07_unit_tests.tex`, Section
`brick_slope` and its parameter table, specifies dt=5e-4 s, E=1e7 Pa,
mu_s=.25, mu_k=.2, restitution=0, inner/outer tolerance=1e-6,
ALM penalty=1e12 and 10 inner / 3 outer iterations. The legacy demo additionally
sets both material damping coefficients to 2e4; the paper's brick parameter table
does not list these damping coefficients.

The fresh baseline uses these original demo settings on slope 04 for 600 steps.
All runs retain this branch's previously committed 125-point consistent-mass
correction. They reproduce the original settings on the current code, not the
exact historical executable. Separate archived paper-era DEME runs at `2fffca8`
complete 600 steps for all four slopes with finite residuals.

The original binary now accepts `--material_damping` (default remains 2e4) and
`--strict_convergence` (default false). Strict mode records solve status, stops
on failed convergence or nonfinite positions, and adds an initial motion sample.
It does not change the Newton solve. Legacy motion CSV uses the existing logger;
its mass weighting differs from the comparison binary's consistent-mass diagnostics.

## IPC pilot

The sweep holds the previous IPC scene fixed: slope 04, mu_s=mu_k=.2, zero material
damping, dt=5e-4 s, 20 steps, dhat=1e-4 m, stiffness=25, eps_velocity=1e-3 m/s,
relative force tolerance=1e-12, constraint tolerance=1e-8, and no retries.
It changes only absolute force and lagged-friction convergence tolerances:

| Case | Force tolerance | Friction tolerance |
|---|---:|---:|
| strict | 1e-6 | 1e-5 |
| force_relaxed | 1e-4 | 1e-5 |
| friction_relaxed | 1e-6 | 1e-3 |
| both_relaxed | 1e-4 | 1e-3 |

`--rtol` and `--friction_tol` are now explicit comparison-binary options. Defaults
remain the strict settings. CCD, inversion checks, timestep and quadrature are
unchanged. IPC material damping remains unsupported.

`phases.csv` records the solver's existing phase timers. Elastic timing includes
GPU constitutive evaluation, host transfer, CPU 30x30 element-Hessian projection
and sparse assembly. The CCD column includes Newton-direction collision and
material-feasibility bounds; the final committed-trajectory check and friction
refresh are part of `other_seconds`. Constraint assembly has a separate timer.
These aggregate timers locate expensive work; they are not a GPU kernel profile.

Timing comparisons use summed solver time, excluding setup and motion diagnostics.
Each setting is measured once, sequentially. The pilot covers contact startup
only; it does not establish full-duration error or stick/slip-threshold accuracy.

## Fresh results

All five DEME runs used the original 10-inner/3-outer iteration limits. Only the
listed physical parameter changes were made relative to the original baseline.

| DEME case | Accepted steps | Last accepted time | Outcome |
|---|---:|---:|---|
| original | 600 | 0.3000 s | Complete |
| no_material_damping | 10 | 0.0050 s | NaN at step 11 |
| cor_one | 41 | 0.0205 s | Unconverged at step 42; residual about 1.99e4 |
| mu_static_02 | 600 | 0.3000 s | Complete |
| all_modified | 255 | 0.1275 s | NaN at step 256 |

`cor_one` changes only restitution to 1; `mu_static_02` changes only static
friction to .2; `all_modified` combines zero material damping, restitution=1,
and static friction=.2. The original baseline completes in 53.1 s of process
time. Its legacy-logger downhill displacement is 24.85254 mm at 0.3 s.

Thus the previous DEME failure is reproducible under changed physical settings.
Static-friction reduction alone is stable here. Removing material damping produces
a nonfinite state, while removing contact dissipation leads to an unconverged
finite solve under the original iteration limits. These observations establish
parameter sensitivity; they do not identify a unique mathematical root cause or
show that every DEME configuration is unstable.

All four IPC settings complete 20 steps with zero retries, positive separation,
and minimum sampled det(F) greater than 0.99958. Coordinates, velocities, fixed
flags and connectivity match exactly. Mass-row/load differences are at most
6.94e-18 from floating-point accumulation. The harness now uses the existing
numerical matching rule (2e-12 relative / 2e-13 absolute), rather than comparing
CSV bytes; the initial harness exit was a false mismatch, not a simulation failure.
The analysis fix required no simulation reruns.

| IPC setting | Solver time | Speedup | Mean Newton evaluations | Max downhill difference | Max normal-force difference |
|---|---:|---:|---:|---:|---:|
| strict | 195.23 s | 1.00x | 15.90 | 0.0000 nm | 0.0000 mN |
| force_relaxed | 137.50 s | 1.42x | 10.80 | 0.0338 nm | 0.0206 mN |
| friction_relaxed | 149.95 s | 1.30x | 12.25 | 5.7310 nm | 1.1551 mN |
| both_relaxed | 111.05 s | 1.76x | 8.70 | 6.5032 nm | 1.1787 mN |

The combined relaxation reduces solver time by 43.1%. Its maximum gap difference
is 7.85 nm and maximum downhill velocity difference is about 1e-6 m/s. This is a
useful exploratory setting for the current scene, with full-duration error still
unmeasured. The new strict run reproduces the previously recorded three-step
IPC downhill displacement (0.00176586094 mm).

```sh
BRICK_LOG_DIR=output/logs/brick_ipc_relaxed scripts/run_brick_sliding.sh \
  --contact=ipc --slope=04 --mu_s=.2 --mu_k=.2 --steps=20 \
  --atol=1e-4 --friction_tol=1e-3
```

For the strict reference, measured phase shares are: elastic evaluation/Hessian
projection/assembly 59.3%, Newton collision/material step bounds 22.5%, linear
solve 5.9%, contact potentials 4.9%, constraint assembly 1.6%, other work 5.8%.
The largest stage includes per-element CPU eigenprojections and sparse triplet
assembly, even though constitutive evaluation runs on CUDA. The next useful
profiling split is inside this stage; the data do not justify blaming collision
detection alone. No GPU migration or weakening of feasibility checks was made.

Fresh artifacts: `output/logs/brick_accuracy_recovered/summary.json`,
`ipc_tolerances.png`, per-case logs/CSV/phase timing and process records.
`analysis_source_sha256.json` records the reporting code used after the matcher fix.
The four Bazel unit-test targets (27 cases) pass via their valid restored-source
cache. Both native targets rebuilt successfully; all simulations above executed
afresh. Shell syntax, Python compilation and `git diff --check` also pass.

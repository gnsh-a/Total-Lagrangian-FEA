# Native brick sliding: DEME and IPC

`//lib_bin/ptest:brick_sliding_compare` runs the existing ptest brick/slope
scene through either DEME + SyncedNewton or IPC Toolkit + IpcNewton. The original
`//lib_bin/ptest:brick_sliding` reuses the extracted scene builder and retains its
legacy solver, damping defaults, CLI and output behavior. Only the comparison
target depends on IPC.

## Run

Initialize the pinned DEME dependency in a fresh worktree:

```sh
git submodule update --init --recursive third_party/DEM-Engine
```

Build and run one configuration (choose a fresh output directory each time):

```sh
BRICK_LOG_DIR=output/logs/brick_ipc scripts/run_brick_sliding.sh \
  --contact=ipc --slope=04 --mu_s=.2 --mu_k=.2 --steps=20
BRICK_LOG_DIR=output/logs/brick_deme scripts/run_brick_sliding.sh \
  --contact=deme --slope=04 --mu_s=.2 --mu_k=.2 --steps=20
```

Run matched pairs sequentially and generate summaries/plots (Python matplotlib
required). A failed backend is recorded and the remaining cases still run;
the script exits nonzero if a run fails or its paired initial states differ.

```sh
python3 scripts/compare_brick_sliding.py --build --steps=20 \
  --out=output/logs/brick_comparison
# Full original duration: 600 * 0.0005 = 0.3 seconds.
python3 scripts/compare_brick_sliding.py --steps=600 --cases=sliding \
  --out=output/logs/brick_sliding_long
# Replot existing results without executing simulations.
python3 scripts/compare_brick_sliding.py --plot-only \
  --out=output/logs/brick_comparison
```

Available cases: `freefall`, `normal` (frictionless on the slope), `sliding`,
`sticking`, `threshold`, `deformable`. `--constraint_type=0` fixes the entire slope;
`1` uses the original bottom-node selection. `--steps=0` writes the initial state
without constructing either contact solver. `--export_interval=N` exports VTU
files at time zero and every N output intervals.

## Matched inputs and deliberate differences

Both paths load the same original TetGen brick and slope, use the same placement
and constraint selection, 1 kg brick, slope density 1500 kg/m³, SVK E=1e7 Pa,
nu=.3, zero material damping, backward Euler, and gravity on the brick only.
`initial_state.csv` includes coordinates, velocities, consistent-mass row sums,
loads and fixed-node flags; `elements.csv` stores connectivity. The pair harness
checks these numerically, not just their filenames. `--gap` is a shared placement
clearance; the original local-support lift is also preserved. Neither backend
gets an extra equilibrium offset.

The initial default gap of 2 µm is inside the default IPC activation band of
100 µm, and is not an equilibrated preload. The startup transient must not be
interpreted as steady sliding. To start outside that band, supply a larger shared
`--gap` and allow time for contact onset.

DEME uses start-of-step forces from its mesh contact engine. IPC evaluates
barrier/friction terms within its Newton solve and protects trajectories with
CCD. DEME restitution defaults to 1 in this comparison; IPC has no restitution
parameter. DEME contact stiffness, IPC barrier stiffness and friction smoothing
are separately recorded. Static/kinetic transition laws differ even when their
coefficients match. No equality of trajectories is assumed.

Mass integration is the shared corrected 125-point rule. Legacy elasticity uses
five points; IPC elasticity uses 125. Solver Hessians, constraints and acceptance
also differ. The force tolerance defaults to 1e-6 N, with IPC's additional relative
tolerance 1e-12. Constraint convergence uses an L2 norm in SyncedNewton and an
infinity norm in IPC. These are comparisons of complete contact/solver paths.

## Measurements and failure handling

- `steps.csv`: initial row and each attempted output interval, with displacement,
  velocity, angular velocity, rotation magnitude, contact resultants, separation
  diagnostics, energy, sampled det(F), convergence, retries and timing.
  Contact force/count in the initial row are placeholders; force plots use
  subsequent rows, where contact has actually been evaluated.
- CoM, momentum, inertia and kinetic energy use the consistent mass. Quadratic
  shape-function integrals can be negative; they are not discarded or treated as
  a positive diagonal lumped mass.
- `reference_plane_gap` is the brick's minimum signed distance to the initial
  slope plane. It is useful for a fixed slope, but is **not** the actual separation
  from a deformed slope. `active_min_distance` is an IPC-only stencil diagnostic;
  infinity means no active stencil. DEME leaves it unavailable (infinity).
- Shared elastic energy diagnostics use 125-point integration for both paths.
  Mechanical energy is KE + elastic + change in gravitational potential; it
  excludes barrier/penalty energy. The diagnostic does not change either solve.
- DEME contact force corresponds to the start of a step; IPC force to the accepted
  end. Contact counts represent different primitives and are not comparable.
- Newton counts also follow each solver's convention: SyncedNewton counts updates;
  IPC counts residual evaluations, including the final convergence check.
- `solve_seconds` excludes post-step measurements and VTU export. Setup time is
  included in process timing. First-step DEME JIT can also appear in solve timing;
  distinguish startup from steady steps when comparing performance.
  Summary `recorded_solve_seconds` sums emitted rows; an exception before a row
  is written is included only in `process_wall_seconds`.
- `status.json` records completion, last completed time and failure reason.
  IPC rolls back a failed interval. SyncedNewton preserves its legacy advancement
  behavior, but the comparison runner stops immediately and marks that row failed;
  subsequent plots and summaries exclude the failed state. Nonfinite states are
  reported in the status file before attempting matrix-based motion diagnostics.
- `attempts.log` retains IPC retry failures. Retries default to zero for equal
  internal timesteps. Enable `--max_retries` explicitly for a separate adaptive run.
- Resolved configurations, commands, source hashes, revision/dirty state, DEME
  revision and environment overrides are retained. Existing results are not
  silently overwritten.

The runners point DEME's runtime data/include paths at the pinned source checkout.
This avoids foreign-CC installed symlinks becoming dangling after an unrelated
Bazel target removes the DEME external-repository link from its execution tree.

## Historical validation results (before worktree recovery)

The worktree was found missing on 2026-11-09. Its committed branch was restored,
and the uncommitted port was replayed from the original chat's saved edit commands.
The results below are preserved from that record; the original raw CSV/log/plot
artifacts have not been recovered. Fresh verification is documented in
[BRICK_ACCURACY.md](BRICK_ACCURACY.md). Recovery edit and source checksums are in
`output/logs/recovery/`.

Validation on 2026-11-09, RTX 3070 Ti, CUDA 12.8, Bazel 9.3.1. All comparison
runs use dt=0.0005 s, zero material damping, DEME CoR=1, and no IPC retries.

- Four Bazel test targets pass (27 tests): IPC contact, IPC solver, positive T10
  mass, and the legacy cuDSS integration test with added convergence assertions.
  The three unchanged IPC/mass targets reused their valid test cache; the changed
  legacy test executed afresh.
- Initial states and common configurations match in every paired case.
- Three-step free fall agrees between solvers within 1.2e-16 m in CoM position;
  both match the discrete BE free-fall formula within 3.4e-16 m.
- Three-step frictionless and frictional contact smoke cases complete in both
  backends, without retries and with positive sampled material Jacobians.
- Deliberately limiting Newton to one iteration produces a failure exit/status
  in both paths. IPC restores the pre-step position and time. CLI validation and
  refusal to overwrite existing results also pass.
- VTU initial/final exports from both 20-step mode checks parse successfully and
  have the expected point/cell counts.

| Short case (20 steps, 0.01 s) | DEME downhill displacement | IPC downhill displacement | Outcome |
|---|---:|---:|---|
| Slope 01, mu_s=.25, mu_k=.2, fully fixed slope | 0.08627 mm | 0.02905 mm | Both complete |
| Slope 04, mu_s=mu_k=.2, bottom-fixed slope | 0.12014 mm | 0.05859 mm | Both complete |

These are startup checks, not proofs of equilibrated sticking/sliding accuracy.
The ideal-block curve uses discrete backward Euler motion under continuous rigid
support; it excludes the initial clearance/preload transient and deformability.

Artifacts: `output/logs/brick_compare_smoke`, `output/logs/brick_compare_modes`,
`output/logs/brick_port_checks`. The full-duration sliding attempt is under
`output/logs/brick_compare_030`, including `sliding/comparison.png`, per-backend
CSV/status/log files, and root `summary.json`/`summary.csv`.

| Full sliding attempt | Completed steps | Last accepted time | Downhill displacement | Outcome |
|---|---:|---:|---:|---|
| DEME | 255 / 600 | 0.1275 s | 11.01220 mm | Nonfinite state at next step |
| IPC | 600 / 600 | 0.3000 s | 24.60887 mm | Complete, zero retries |

At the common accepted time of 0.1275 s, IPC displacement is 4.73213 mm and
DEME displacement is 11.01220 mm. Initial states and common configurations match.
The full IPC run has zero rejected steps, minimum sampled det(F)=0.99958491,
minimum reference-plane gap 2.00 µm (the initial state), and minimum active-stencil
distance 7.06157 µm over solved steps. At 0.3 s its downhill velocity is
0.160066 m/s, normal force 9.51129 N, and reference-plane gap 20.45215 µm.
The ideal rigid-block BE reference gives 23.71065 mm at 0.3 s; IPC displacement
is 3.79% larger. This is not a calibrated accuracy test because the reference
excludes startup clearance/preload and deformation.
IPC process time was 4016.6 s (about 67 minutes).

The undamped DEME full-duration attempt has reproduced a nonfinite FE state at
the attempted 0.128 s step (255 completed steps, 0.1275 s). This does not describe
the original demo's damped defaults. No damping/contact-law calibration was made
to suppress the failure. The first attempt also exposed the Bazel runtime-path
issue described above; that startup failure and the first numerical failure are
retained separately from the current per-backend result directory.

Other correctness checks overlapped the long IPC run, so these timings must not
be used as a controlled performance comparison. The supplied pair harness itself
runs its cases sequentially.

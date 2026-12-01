# IPC brick timestep sweep

## Setup and reproduction

The slope-04 brick scene runs to 0.3 s using backward Euler with timesteps
5, 2, 1 and 0.5 ms (60, 150, 300 and 600 steps). All cases use the paper's
friction coefficients, mu_s=.25 and mu_k=.2, and zero material damping.
They share mesh, material, mass, gravity, constraints, initial state and contact
parameters. Tolerances are the relaxed pilot values: force atol=1e-4,
force rtol=1e-12, lagged-friction tolerance=1e-3, constraint tolerance=1e-8.
There are no adaptive retries. CCD tolerance, barrier parameters and material
Jacobian floor are unchanged.

```sh
BRICK_ACCURACY_OUT=output/logs/brick_timestep_030_verified \
  scripts/run_brick_accuracy.sh --study=timestep
# Analysis only:
python3 scripts/brick_accuracy.py --study=timestep --plot-only \
  --out=output/logs/brick_timestep_030_verified
```

Choose a fresh directory to rerun simulations. Optional `--duration`,
`--timesteps` and `--mu-s` configure the study. Each timestep must be an integer
multiple of the smallest one, and duration must be divisible by every step.
Runs execute sequentially. Logs, commands, process timing, source hashes,
configuration, initial state, connectivity, trajectories and phase timers are
retained per case.

Accuracy differences are evaluated at common physical times against the 0.5 ms
run. This is a timestep reference, not an exact solution or a strict-tolerance
reference. Speedups use total process wall time, including setup and diagnostics;
full-run speedup and final errors are reported only for completed runs. Initial
state checks allow different time grids but retain all physical-parameter,
connectivity and numerical initial-state checks. The earlier tolerance pilot
used mu_s=.2, so its trajectory is not a matched reference for this sweep.

## Final-trajectory check correction

The preliminary sweep under `output/logs/brick_timestep_030/` rejected the
5 ms case at attempted step 15 (last accepted time 0.07 s) and the 2 ms case at
attempted step 57 (last accepted time 0.112 s). The 1 ms run was interrupted for
diagnosis; the 0.5 ms reference had not started. These are partial runs and are
not speed benchmarks.

The final committed-trajectory guard reused `StepSize`, which is designed for
Newton line search. Pinned IPC Toolkit Tight Inclusion CCD adds an extra
relative-clearance margin with its default conservative rescaling of 0.8.
A shortened search step therefore does not imply an actual crossing of dmin.

`IpcContact::IsStepCollisionFree` now invokes Toolkit's Boolean swept-trajectory
check with rescaling 1.0, preserving the configured CCD tolerance and dmin.
Newton directions still use the original conservative limiter. Material path
checks, collision filters, line search and endpoint convergence remain intact.
Contact and material trajectory failures now have distinct messages. Both final
trajectory checks are included in the CCD/material phase timer; historical
phase timings before this fix counted them in the residual `other` category.

A regression uses triangles closing above a tilted plane: the Newton limiter
returns less than one, while the complete trajectory remains collision free.
Additional checks reject a true crossing and nonzero-dmin violations, accept a
separated nonzero-dmin trajectory, and honor excluded body pairs. The contact
and solver unit-test targets pass. CCD remains conservative; a failed Boolean
check means the trajectory was not certified, not a proof of physical impact.

## Results

The user stopped the broader sweep to limit further tuning. The corrected
5 ms run accepted 16 steps through 0.08 s, passing the previously rejected
step 15. Its earlier accepted trajectory matches the original run to roundoff.
The remaining cases were not started in this corrected sweep. No full-duration
speedup or accuracy result is available.

The recommended working IPC timestep is 1 ms (twice the previous 0.5 ms
reference step). This is a conservative engineering choice, not a measured
optimum; a full 0.3 s run at 1 ms remains unvalidated. Solver defaults are
unchanged; select it with `--dt=1e-3`. No further solver tuning was performed.

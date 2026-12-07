# Airless tire: mesh refinement and GPU timing

One script, `run_airless_tire.py`, builds the tire mesh, runs the GPU Newton demo and prints the
timing (RTF = wall time / simulated time) and the results.

## The test

1. Tire: 40 spokes (100 mm long, 200 mm wide, 2.5 mm thick) between a 0.30 m hub and a 10 mm ring
   (outer diameter 0.51 m, width 0.2 m). ANCF 3443 shell elements, St. Venant-Kirchhoff, E = 100 MPa,
   nu = 0.33, 2000 kg/m^3, Kelvin-Voigt damping.
2. Load: the hub nodes are driven. Pressed 10 mm into a flat frictionless ground over 0.2 s, spun up
   to 45 rpm over the next 0.5 s, then held at 45 rpm to t = 2 s.
3. Solver: implicit Euler, dt = 1 ms (2000 steps), Newton with a cuDSS direct solve, one GPU.
4. `--div D` splits every spoke, and the ring between two spokes, into D x D shell elements.

| `--div` | Shell elements | DOFs |
|---|---|---|
| 3 | 720 | 13,440 |
| 6 | 2,880 | 43,680 |
| 9 | 6,480 | 91,200 |
| 11 | 9,680 | 132,480 |
| 15 | 18,000 | 238,080 |
| 18 | 25,920 | 337,440 |
| 24 | 46,080 | 588,000 |

## Requirements

1. NVIDIA GPU and driver, CUDA Toolkit 12 (tested with 12.8), `nvidia-smi` on the PATH.
2. cuDSS 0.8 or newer, in the system CUDA library path.
3. Bazel 9 (easiest through bazelisk; tested with `USE_BAZEL_VERSION=9.2.0`).
4. Python 3, standard library only.

## Build

```bash
git clone https://github.com/gnsh-a/Total-Lagrangian-FEA.git
cd Total-Lagrangian-FEA
git checkout gnsh/ancf-tire-flags
git submodule update --init --recursive
USE_BAZEL_VERSION=9.2.0 CUDA_PATH=/usr/local/cuda bazel build //lib_bin/mesh_deform:test_ancf3443_mesh_newton
```

GPU architecture: the default build covers compute capability 7.5 and 8.6 and newer (RTX 20xx/30xx/40xx,
A6000, H100 through PTX). For other GPUs add the matching flag, from
`nvidia-smi --query-gpu=compute_cap --format=csv`:

1. A100 (8.0): `--cuda_archs='compute_80:sm_80,compute_80'`. Without it, the run fails with "no kernel image".
2. H100 (9.0): `--cuda_archs='compute_90:sm_90,compute_90'` (optional, avoids PTX JIT at start-up).
3. L40S / RTX 6000 Ada (8.9): `--cuda_archs='compute_89:sm_89,compute_89'` (optional).

## Run

```bash
cd test-scripts/3443-shell/airless-tire
python3 run_airless_tire.py --div 3 --steps 20     # smoke test, a few seconds
python3 run_airless_tire.py --div 3                # full 2 s run, about 4 min on an RTX 3070 Ti
for d in 3 6 9 11 15 18; do python3 run_airless_tire.py --div $d; done
```

1. Output goes to `./airless_tire_div<D>/`: the mesh, `run.log`, and with `--vtu` VTU frames every
   5 steps in `output/ancf3443_mesh/` (for ParaView; large at high `--div`).
2. At the end the script prints: steps done, elements and DOFs, wall time, RTF, Newton iterations per
   step, mean ground force while rolling (t = 1 to 2 s), peak GPU memory, NaN check, unconverged steps.

## Reference results (one RTX 3070 Ti, 8 GB)

| `--div` | Wall time | RTF | Newton iter / step | Ground force | Peak GPU memory |
|---|---|---|---|---|---|
| 3 | 3.7 min | 112 | 5.8 | 3,857 N | 4.4 GB |
| 6 | 14 min | 422 | 5.9 | 1,316 N | 4.6 GB |
| 9 | 31 min | 934 | 6.0 | 986 N | 4.9 GB |
| 11 | 46 min | 1,391 | 6.0 | 947 N | 5.4 GB |
| 15 | 89 min | 2,679 | 5.9 | 921 N | 6.0 GB |
| 18 | 130 min | 3,911 | 5.9 | 914 N | 6.8 GB |

1. These runs also wrote VTU frames (about 1% of the time). Peak memory is the whole card, including
   about 0.9 GB the desktop was using.
2. The ground force should match to within about 1% on any GPU; wall time and RTF depend on the GPU.
3. RTF grows linearly with the number of elements; Newton iterations per step stay near 6.

## Notes

1. `--div 12` fails: Newton stalls when the spokes buckle (about t = 0.07 s). Use 11 or 13.
2. Memory for the run itself is about 3.5 GB plus about 1 GB per 10,000 elements (6 GB at `--div 18`).
   Extrapolated, not measured: about 8 GB at `--div 24` and 10-11 GB at `--div 30`.
3. Out of memory or "CUDSS" errors at start-up: lower `--div`, or check that cuDSS is found.
4. Do not change the solver settings in the demo when comparing timings; they match the reference runs.

## If you are Claude Code

Goal: build the demo, check it, then time the requested meshes and report a table.

1. Run `nvidia-smi` and `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv`.
   Note the GPU name, compute capability and memory.
2. Check the toolchain: `nvcc --version`, `bazel --version` (or bazelisk), and that cuDSS is installed
   (`ldconfig -p | grep cudss`, or look under the CUDA library folders).
   If cuDSS is missing, stop and tell the user.
3. Build as in "Build", adding the `--cuda_archs` flag that matches the compute capability.
4. Smoke test: `python3 run_airless_tire.py --div 3 --steps 20`.
   Pass = return code 0, 20 of 20 steps, "NaN in log: no".
   The ground force at the last step should be about 42 N (t = 0.019 s).
5. Full run: `python3 run_airless_tire.py --div 3`. Compare the ground force with the reference
   table (3,857 N, within about 1%). If it is off by more, stop and report.
6. Run the other meshes the user asks for, one at a time, with nothing else on the GPU.
   Before each, check that the expected memory fits the GPU.
   Stop on NaN or a non-zero return code and report the last 40 lines of `run.log`.
7. Report one table: div, elements, DOFs, wall time, RTF, Newton iterations per step,
   ground force, peak GPU memory, with the GPU name. Put the reference numbers next to it.
8. Do not edit the demo, the solver settings or this script to make a run pass.

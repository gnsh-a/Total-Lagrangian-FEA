"""Fixed iteration TL-FEA + NeDO. All state stays on CUDA during a step."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from baselines import OUT
from cuda_physics import CudaMechanics
from feat10_physics import Beam, DT
from nedo_optimizer import Optimizer, REVISION, SHA256


@torch.inference_mode()
def run(beam, solver, net, steps, budget, folder):
    net.reset()
    device = solver.device
    u = torch.zeros(beam.X.shape, device=device, dtype=torch.float64)
    v = torch.zeros_like(u)
    pin = net.pinned[:, None]
    trace = u.new_empty(steps, budget + 1, 4)
    trajectory = u.new_empty(steps, *u.shape)
    # CUDA event pairs bracket the physics and the network separately.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * (budget + 1))]
    step_ms, physics_ms, network_ms = [], [], []
    solver.stream.synchronize()
    for step in range(steps):
        start = perf_counter()
        predictor = u + DT * v
        trial = predictor.clone()
        for k in range(budget + 1):
            events[2 * k].record()
            g, det = solver.residual(trial, predictor)
            events[2 * k + 1].record()
            if k < budget:
                dx = net.update_tensor(g)
            # Save the pre-update residual, including a final evaluation after
            # the last update. No host tensor reads inside the iteration loop.
            norm = torch.linalg.vector_norm(g.masked_fill(pin, 0))
            trace[step, k] = torch.stack(
                [norm, norm / beam.load_norm, det, trial[beam.tip, 0]]
            )
            if k < budget:
                trial.add_(dx)
        v = (trial - u) / DT
        u = trial
        trajectory[step].copy_(u)
        solver.stream.synchronize()
        step_ms.append(1000 * (perf_counter() - start))
        physics_ms.append(
            sum(a.elapsed_time(b) for a, b in zip(events[::2], events[1::2]))
        )
        network_ms.append(
            sum(a.elapsed_time(b) for a, b in zip(events[1::2], events[2::2]))
        )
        current = trace[step].cpu().numpy()
        invalid = (~np.isfinite(current).all(axis=1)) | (current[:, 2] <= 0)
        if invalid.any():
            k = int(np.flatnonzero(invalid)[0])
            print(f"invalid iterate at step {step}, update {k}", flush=True)
            break
    else:
        invalid = None
    observed = len(step_ms)
    step_ids, updates = np.indices((observed, budget + 1))
    history = np.column_stack(
        (
            step_ids.ravel(),
            updates.ravel(),
            trace[:observed].cpu().numpy().reshape(-1, 4),
        )
    )
    np.savetxt(
        folder / "residuals.csv",
        history,
        delimiter=",",
        comments="",
        header="step,iteration,norm_N,relative,min_det,tip_x_displacement_m",
        fmt=["%d", "%d", "%.12g", "%.12g", "%.12g", "%.12g"],
    )
    states = trajectory[:observed].cpu().numpy()
    if invalid is not None:
        np.savez(folder / "failure.npz", u=states, failed_step=step, failed_update=k)
        return {"status": "invalid", "failed_step": step, "failed_update": k}
    velocities = np.diff(states, axis=0, prepend=np.zeros_like(states[:1])) / DT
    np.savez(
        folder / "trajectory.npz",
        u=states,
        v=velocities,
        iterations=np.full(steps, budget),
        solve_ms=step_ms,
        physics_ms=physics_ms,
        network_and_trace_ms=network_ms,
    )
    return {
        "status": "complete",
        "min_det": float(history[:, 4].min()),
        "final_tip_um": float(states[-1, beam.tip, 0] * 1e6),
        "median_ms": float(np.median(step_ms[1:] or step_ms)),
        "peak_end_residual": float(history[budget :: budget + 1, 3].max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--res", type=int, nargs="+", default=[0, 2, 4, 8], choices=[0, 2, 4, 8]
    )
    parser.add_argument("--iterations", type=int, nargs="+", default=[64])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--out", type=Path, default=OUT / "gpu")
    args = parser.parse_args()
    if min(args.iterations + [args.steps]) <= 0:
        parser.error("Iterations and steps must be positive")
    torch.set_num_threads(1)
    failures = []
    for res in args.res:
        b = Beam(res)
        with CudaMechanics(b) as solver:
            net = Optimizer(b, device=solver.device)
            for budget in args.iterations:
                folder = args.out / f"iter{budget}" / f"res{res}"
                folder.mkdir(parents=True, exist_ok=True)
                config = dict(
                    res=res,
                    nodes=len(b.X),
                    elements=len(b.tets),
                    iterations=budget,
                    steps=args.steps,
                    dt=DT,
                    upstream=REVISION,
                    sha256=SHA256,
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                    fixed_nodes=int(b.fixed.sum()),
                    edges=net.edges.shape[1],
                )
                file = folder / "settings.json"
                file.write_text(json.dumps({**config, "status": "running"}, indent=2))
                result = run(b, solver, net, args.steps, budget, folder)
                file.write_text(json.dumps({**config, **result}, indent=2))
                print(f"res={res} iterations={budget}", result, flush=True)
                if result["status"] != "complete":
                    failures.append((res, budget))
    if failures:
        raise SystemExit(f"Invalid trajectories (res, iterations): {failures}")


if __name__ == "__main__":
    main()

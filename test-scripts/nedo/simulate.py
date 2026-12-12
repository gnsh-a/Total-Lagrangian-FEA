"""Run the small FEAT10 transfer experiment. No fallback or retraining."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from baselines import OUT
from feat10_physics import Beam, DT
from nedo_optimizer import Optimizer, REVISION, SHA256

CHECKS = [1, 2, 4, 8, 16, 32, 64]


def rollout(beam, optimizer, steps, iterations, out):
    """Carry the learned history between physical steps, never between trials."""
    out.mkdir(parents=True, exist_ok=True)
    optimizer.reset()
    u = np.zeros_like(beam.X)
    velocity = np.zeros_like(u)
    fields, trace, times, used = [], [], [], []
    fixture = None
    for step in range(steps):
        start = perf_counter()
        predictor = u + DT * velocity
        trial = predictor.copy()
        trial[beam.fixed] = 0
        for k in range(iterations + 1):
            g, min_det = beam.residual(trial, predictor)
            norm = np.linalg.norm(g[~beam.fixed])
            relative = norm / beam.load_norm if beam.load_norm else norm
            trace.append((step, k, norm, relative, min_det, trial[beam.tip, 0]))
            if not np.isfinite(relative) or not np.isfinite(min_det) or min_det <= 0:
                np.savez(
                    out / "failure.npz",
                    step=step,
                    k=k,
                    u=u,
                    velocity=velocity,
                    predictor=predictor,
                    failed=trial,
                    gradient=g,
                    trace=trace,
                )
                raise FloatingPointError(f"Invalid iterate at {step=}, {k=}")
            if k == iterations:
                break
            dx = optimizer.update(g)
            if step == 0 and k == 0:
                fixture = dict(
                    edges=optimizer.edges,
                    pinned=beam.fixed,
                    gradient=g,
                    dx=dx,
                    log_scale=optimizer.history.log_scale.cpu().numpy(),
                )
            trial += dx
        # Accept the last iterate at the fixed budget, even if residuals rose.
        velocity = (trial - u) / DT
        u = trial
        times.append((perf_counter() - start) * 1000)
        fields.append(u)
        used.append(k)
    if fixture is not None:
        np.savez(out / "first_update.npz", **fixture)
    np.savetxt(
        out / "residuals.csv",
        trace,
        delimiter=",",
        comments="",
        header="step,iteration,norm_N,relative,min_det,tip_x_displacement_m",
        fmt=["%d", "%d", "%.12g", "%.12g", "%.12g", "%.12g"],
    )
    u = np.stack(fields)
    v = np.diff(u, axis=0, prepend=np.zeros_like(u[:1])) / DT
    np.savez(out / "trajectory.npz", u=u, v=v, solve_ms=times, iterations=used)
    return u, np.array(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", type=int, nargs="+", default=[0, 2], choices=[0, 2])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=OUT / "fixed")
    parser.add_argument("--split-edges", action="store_true")
    parser.add_argument("--scale", type=float)
    parser.add_argument(
        "--unit", type=float, default=1.0, help="metres per network displacement unit"
    )
    args = parser.parse_args()
    if min(args.steps, args.iterations) < 1 or (
        args.scale is not None and args.scale <= 0
    ):
        parser.error("steps, iterations and optional scale must be positive")
    torch.set_num_threads(1)
    for res in args.res:
        beam = Beam(res)
        model = Optimizer(
            beam,
            device=args.device,
            split_edges=args.split_edges,
            scale=args.scale,
            unit=args.unit,
        )
        folder = args.out / f"res{res}"
        folder.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            vars(args),
            res=res,
            upstream=REVISION,
            sha256=SHA256,
            torch=torch.__version__,
            numpy=np.__version__,
            dt=DT,
        )
        (folder / "settings.json").write_text(
            json.dumps(metadata, default=str, indent=2)
        )
        _, trace = rollout(beam, model, args.steps, args.iterations, folder)
        print(f"res={res}, step 0 relative residuals", flush=True)
        for _, k, _, rel, _, _ in trace[trace[:, 0] == 0]:
            if k in CHECKS or k == args.iterations:
                print(f"  {k:3.0f}  {rel:.6g}")
        print(
            f"min det(F)={trace[:, 4].min():.6g}, last residual={trace[-1, 3]:.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Measure fixed-budget runs against saved CUDA fields at identical times."""

import argparse
import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import CASES, OUT
from feat10_physics import Beam, DT


SUMMARY_COLUMNS = [
    "res",
    "solver",
    "steps",
    "median_updates",
    "median_ms_excl_first",
    "field_error_pct",
    "tip_error_pct",
    "max_abs_tip_error_nm",
    "max_pin_error_m",
    "median_relative_residual",
    "peak_end_step_relative_residual",
    "min_end_step_det",
    "max_abs_cuda_gradient_diff_N",
]


STEP_COLUMNS = [
    "res",
    "solver",
    "step",
    "updates",
    "ms",
    "relative_residual",
    "min_det",
    "max_pin_error_m",
    "tip_m",
    "tip_delta_m",
    "cuda_gradient_diff_N",
]


def iteration_counts(log, name):
    """Count actual updates/sweeps per solve, including outer iterations."""
    counts = []
    for block in re.split(r"^Step \d+: node", log, flags=re.M)[:-1]:
        if name == "vbd":
            groups = re.split(r"VBD outer \d+:", block)
            count = sum(
                max(map(int, re.findall(r"VBD sweep\s+(\d+)", group)), default=-1) + 1
                for group in groups
            )
        elif name == "adamw":
            count = sum(
                map(
                    int,
                    re.findall(
                        r"inner loop (?:converged in |hit max_inner=)(\d+)", block
                    ),
                )
            )
        else:
            # Iteration zero is a residual evaluation before the first solve.
            count = sum(
                max(map(int, re.findall(r"Newton iter (\d+)", group)), default=0)
                for group in re.split(r"^Outer iter \d+", block, flags=re.M)
            )
        counts.append(count)
    return np.array(counts)


def read_cuda(folder, beam, name):
    a = np.loadtxt(folder / f"{name}.csv", delimiter=",", skiprows=1)
    a = a.reshape(-1, len(beam.X), 12)
    log = (folder / f"{name}.log").read_text()
    counts = iteration_counts(log, name)
    if len(counts) != len(a) or not np.isfinite(a).all():
        raise ValueError(f"Incomplete CUDA run for {name}")
    if name in ("reference", "tight") and "did not satisfy" in log:
        raise ValueError(f"Unconverged Newton run for {name}")
    return a[:, :, 2:5] - beam.X, a[:, 0, 11], counts, a[:, :, 8:11]


def measure(beam, u, ref, ms, counts, cuda=None):
    if u.shape != ref.shape:
        raise ValueError("The trajectory lengths differ")
    predictor = np.zeros_like(beam.X)
    previous = np.zeros_like(beam.X)
    rows = []
    for k, state in enumerate(u):
        g, det = beam.residual(state, predictor)
        r = np.linalg.norm(g[~beam.fixed]) / beam.load_norm
        fixed = np.linalg.norm(state[beam.fixed], axis=1).max()
        diff = np.max(abs(g - cuda[k])) if cuda is not None else None
        rows.append(
            [
                k,
                counts[k],
                ms[k],
                r,
                det,
                fixed,
                state[beam.tip, 0],
                state[beam.tip, 0] - ref[k, beam.tip, 0],
                diff,
            ]
        )
        predictor = 2 * state - previous
        previous = state

    def err(x, y):
        return 100 * np.linalg.norm(x - y) / np.linalg.norm(y)

    summary = [
        len(u),
        np.median(counts),
        np.median(ms[1:] if len(ms) > 1 else ms),
        err(u, ref),
        err(u[:, beam.tip, 0], ref[:, beam.tip, 0]),
        max(abs(row[7]) for row in rows) * 1e9,
        max(row[5] for row in rows),
        np.median([row[3] for row in rows]),
        max(row[3] for row in rows),
        min(row[4] for row in rows),
        max(row[8] for row in rows) if cuda is not None else None,
    ]
    return summary, rows


def report(root, results, resolutions):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    with (
        (results / "summary.csv").open("w", newline="") as s,
        (results / "steps.csv").open("w", newline="") as detail,
    ):
        summary, steps = csv.writer(s), csv.writer(detail)
        summary.writerow(SUMMARY_COLUMNS)
        steps.writerow(STEP_COLUMNS)
        for res in resolutions:
            color = {0: "#0c7582", 2: "#bd4a1e", 4: "#3853aa", 8: "#7b3587"}[res]
            b = Beam(res)
            cuda, net = root / f"res{res}", results / f"res{res}"
            runs = {name: read_cuda(cuda, b, name) for name in CASES}
            ref = runs["reference"][0]
            with np.load(net / "trajectory.npz") as state:
                u = state["u"]
                runs["nedo"] = (u, state["solve_ms"], state["iterations"], None)
            label = f"{len(b.X)} nodes"
            for name, (field, ms, counts, grad) in runs.items():
                stats, rows = measure(b, field, ref, ms, counts, grad)
                summary.writerow([res, name, *stats])
                steps.writerows([res, name, *row] for row in rows)
            trace = np.loadtxt(net / "residuals.csv", delimiter=",", skiprows=1)
            first = trace[trace[:, 0] == 0]
            time = (np.arange(len(ref)) + 1) * DT * 1000
            corner = ref[:, b.tip, 0]
            delta = u[:, b.tip, 0] - corner
            fenics = root.parent / f"node_xyz_history_fenics_res{res}_svk.csv"
            if fenics.exists():
                fe = (
                    np.loadtxt(fenics, delimiter=",", skiprows=2)[: len(ref), 1]
                    - b.X[b.tip, 0]
                )
                print(
                    f"{label}, FEniCS vs Newton tip L2 difference: "
                    f"{100 * np.linalg.norm(fe - corner) / np.linalg.norm(corner):.4g}%"
                )
            axes[0].semilogy(first[:, 1], first[:, 3], color=color, lw=2, label=label)
            axes[1].plot(time, corner * 1e6, color=color, lw=1.8)
            axes[1].plot(
                time[::3], u[::3, b.tip, 0] * 1e6, "o", color=color, ms=4, mfc="white"
            )
            axes[2].plot(time, delta * 1e9, color=color, lw=1.8)
    axes[0].legend(frameon=False)
    axes[1].plot([], [], color="#30384a", label="Newton")
    axes[1].plot(
        [], [], "o", color="#30384a", mfc="white", ms=4, label="NeDO, every third step"
    )
    axes[1].legend(frameon=False, loc="lower right")
    for ax, title, xlabel, ylabel in zip(
        axes,
        ["First implicit step", "Loaded corner", "Corner displacement difference"],
        ["NeDO updates", "Time (ms)", "Time (ms)"],
        [
            "Free residual / applied load (L2)",
            "Axial displacement (µm)",
            "NeDO − Newton (nm)",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(results / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--results", type=Path, default=OUT / "fixed")
    parser.add_argument(
        "--res", type=int, nargs="+", default=[0, 2], choices=[0, 2, 4, 8]
    )
    args = parser.parse_args()
    report(args.root, args.results, args.res)

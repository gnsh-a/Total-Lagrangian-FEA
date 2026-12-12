"""Pool the FEAT10 beam timings from the first sweep and repeated trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baselines import OUT
from benchmark import plt, read_cuda
from feat10_physics import Beam, DT

RESOLUTIONS = (0, 2, 4, 8)
NATIVE = ("newton", "adamw", "vbd")
BUDGETS = (4, 8, 16, 32, 64, 128)


def collect(roots):
    """Use one common Newton reference per mesh and retain all 50 error samples."""
    rows = []
    identity = None
    for res in RESOLUTIONS:
        beam = Beam(res)
        ref = read_cuda(roots[0] / "baselines" / f"res{res}", beam, "reference")[0]
        if len(ref) != 50:
            raise ValueError("Expected a 50-step reference")
        for name in (*NATIVE, *(f"nedo_{k}" for k in BUDGETS)):
            timings, errors, physics, updates, counts = [], [], [], [], []
            for root in roots:
                if name in NATIVE:
                    u, ms, n, _ = read_cuda(
                        root / "baselines" / f"res{res}", beam, name
                    )
                else:
                    k = int(name.split("_")[1])
                    folder = root / f"iter{k}" / f"res{res}"
                    cfg = json.loads((folder / "settings.json").read_text())
                    run = tuple(
                        cfg[key] for key in ("gpu", "torch", "sha256", "upstream")
                    )
                    if identity is None:
                        identity = run
                    if run != identity or (
                        cfg["status"],
                        cfg["dt"],
                        cfg["res"],
                        cfg["iterations"],
                    ) != ("complete", DT, res, k):
                        raise ValueError(f"Incompatible run in {folder}")
                    with np.load(folder / "trajectory.npz") as data:
                        u, ms, n = data["u"], data["solve_ms"], data["iterations"]
                        physics.extend(data["physics_ms"][1:])
                        updates.extend(data["network_and_trace_ms"][1:])
                    if not np.all(n == k):
                        raise ValueError(f"Unexpected iteration count in {folder}")
                if (
                    u.shape != ref.shape
                    or ms.shape != (50,)
                    or not np.isfinite(u).all()
                    or not np.isfinite(ms).all()
                    or np.any(ms <= 0)
                ):
                    raise ValueError(
                        f"Invalid {name} data at resolution {res} in {root}"
                    )
                errors.append(100 * np.linalg.norm(u - ref) / np.linalg.norm(ref))
                timings.append(ms)
                counts.extend(n[1:])

            # Pool steps 2–50 from each run for the timing percentiles.
            warm = np.stack(timings)[:, 1:]
            medians = np.median(warm, axis=1)
            rows.append(
                dict(
                    res=res,
                    nodes=len(beam.X),
                    solver=name,
                    trials=len(roots),
                    timed_steps=warm.size,
                    median_iterations=np.median(counts),
                    median_ms=np.median(warm),
                    p95_ms=np.percentile(warm, 95),
                    fastest_run_median_ms=medians.min(),
                    slowest_run_median_ms=medians.max(),
                    median_50_step_s=np.median(np.sum(timings, axis=1)) / 1000,
                    field_error_pct=np.median(errors),
                    min_field_error_pct=min(errors),
                    max_field_error_pct=max(errors),
                    physics_median_ms=np.median(physics) if physics else None,
                    network_and_trace_median_ms=np.median(updates) if updates else None,
                )
            )
    return rows


def plot(rows, path):
    series = [
        ("newton", "Newton", "#173653"),
        ("adamw", "AdamW", "#077970"),
        ("vbd", "VBD", "#7550a5"),
        ("nedo_64", "NeDO 64", "#d45b19"),
        ("nedo_128", "NeDO 128", "#9c2859"),
    ]
    fig, (mesh, bars) = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    for solver, label, color in series:
        data = [r for r in rows if r["solver"] == solver]
        mesh.plot(
            [str(r["res"]) for r in data],
            [r["median_ms"] for r in data],
            "o-",
            color=color,
            label=label,
            lw=2,
            ms=5,
        )
    mesh.set_title("Time per physical step", loc="left", weight="bold", pad=14)
    mesh.set(xlabel="Mesh resolution", ylabel="Median solve time (ms)", ylim=(0, None))
    mesh.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fine = {r["solver"]: r for r in rows if r["res"] == 8}
    for i, (solver, label, color) in enumerate(series):
        row = fine[solver]
        ms = row["median_ms"]
        bars.barh(i, ms, color=color, height=0.55)
        bars.text(ms + 3, i, f"{ms:.1f} ms", va="center", fontsize=10)
        bars.text(
            1,
            i,
            f"{row['field_error_pct']:.3g}%",
            transform=bars.get_yaxis_transform(),
            va="center",
            ha="right",
            fontsize=10,
        )
    bars.set_yticks(range(len(series)), [s[1] for s in series])
    bars.invert_yaxis()
    bars.set_xlim(0, max(fine[s]["median_ms"] for s, _, _ in series) * 1.6)
    bars.set_xticks([0, 50, 100, 150])
    bars.set_xlabel("Median solve time (ms)")
    bars.set_title("Resolution 8", loc="left", weight="bold", pad=14)
    bars.set_title("Displacement error", loc="right", pad=14, fontsize=10)
    for ax, direction in ((mesh, "y"), (bars, "x")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=direction, alpha=0.18)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=OUT / "gpu")
    parser.add_argument("trials", nargs="+", type=Path)
    args = parser.parse_args()
    sources = [args.original, *args.trials]
    if len(set(p.resolve() for p in sources)) != len(sources):
        parser.error("Each trial must be a separate directory")
    results = collect(sources)
    with (args.original / "timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot(results, args.original / "timing.png")

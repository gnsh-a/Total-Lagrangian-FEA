"""Compare the fixed NeDO sweep with native GPU solves on each mesh."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baselines import CASES, OUT
from benchmark import SUMMARY_COLUMNS, STEP_COLUMNS, measure, plt, read_cuda
from feat10_physics import Beam, DT


def load_run(folder, res, budget):
    config = json.loads((folder / "settings.json").read_text())
    if (config["status"], config["res"], config["iterations"], config["dt"]) != (
        "complete",
        res,
        budget,
        DT,
    ):
        raise ValueError(f"Invalid run in {folder}")
    with np.load(folder / "trajectory.npz") as data:
        u, ms, counts = data["u"], data["solve_ms"], data["iterations"]
    if (
        len(u) != config["steps"]
        or not np.all(counts == budget)
        or not np.isfinite(u).all()
    ):
        raise ValueError(f"Incomplete trajectory in {folder}")
    return u, ms, counts, None


def report(folder, resolutions, budgets):
    with (
        (folder / "summary.csv").open("w", newline="") as f,
        (folder / "steps.csv").open("w", newline="") as detail,
    ):
        summary, steps = csv.writer(f), csv.writer(detail)
        summary.writerow(
            [
                *SUMMARY_COLUMNS,
                "von_mises_error_pct",
                "final_tip_um",
                "p95_ms_excl_first",
            ]
        )
        steps.writerow(STEP_COLUMNS)
        for res in resolutions:
            beam = Beam(res)
            base = folder / "baselines" / f"res{res}"
            reference = read_cuda(base, beam, "reference")
            ref = reference[0]
            vm_ref = np.stack([beam.von_mises(s) for s in ref])
            runs = list(CASES) + [f"nedo_{k}" for k in budgets]
            for name in runs:
                if name == "reference":
                    run = reference
                elif name in CASES:
                    run = read_cuda(base, beam, name)
                else:
                    budget = int(name.split("_")[1])
                    run = load_run(folder / f"iter{budget}" / f"res{res}", res, budget)
                u, ms, counts, grad = run
                stats, rows = measure(beam, u, ref, ms, counts, grad)
                vm = np.stack([beam.von_mises(s) for s in u])
                vm_err = 100 * np.linalg.norm(vm - vm_ref) / np.linalg.norm(vm_ref)
                summary.writerow(
                    [
                        res,
                        name,
                        *stats,
                        vm_err,
                        u[-1, beam.tip, 0] * 1e6,
                        np.percentile(ms[1:] if len(ms) > 1 else ms, 95),
                    ]
                )
                steps.writerows([res, name, *row] for row in rows)
            print(f"Checked {len(runs)} trajectories at resolution {res}", flush=True)


def plot(folder, resolutions, budgets):
    with (folder / "summary.csv").open() as f:
        errors = {
            (int(r["res"]), r["solver"]): float(r["field_error_pct"])
            for r in csv.DictReader(f)
        }
    with (folder / "steps.csv").open() as f:
        fine = [r for r in csv.DictReader(f) if int(r["res"]) == max(resolutions)]
    fig, (force, field, tip) = plt.subplots(
        1, 3, figsize=(14, 4.6), layout="constrained"
    )
    colors = {0: "#087e75", 2: "#4257b2", 4: "#993470", 8: "#d25d16"}
    for res in resolutions:
        path = folder / f"iter{max(budgets)}" / f"res{res}" / "residuals.csv"
        trace = np.loadtxt(path, delimiter=",", skiprows=1, max_rows=max(budgets) + 1)
        force.semilogy(trace[:, 1], trace[:, 3], color=colors[res], lw=1.6)
        field.semilogy(
            budgets,
            [errors[res, f"nedo_{k}"] for k in budgets],
            "o-",
            color=colors[res],
            label=f"Res {res}",
            lw=2,
            ms=5,
        )
    field.set_xscale("log", base=2)
    field.set_xticks(budgets, [str(k) for k in budgets])
    field.legend(frameon=False, ncol=2, loc="lower left", fontsize=9)
    series = [("reference", "Newton reference", "#17263a", "-")]
    for k, color, style in zip(
        sorted(budgets)[-2:], ["#d25d16", "#087e75"], ["-", "--"]
    ):
        series.append((f"nedo_{k}", f"NeDO, {k} updates", color, style))
    for name, label, color, style in series:
        y = [float(r["tip_m"]) * 1e6 for r in fine if r["solver"] == name]
        tip.plot(
            np.arange(len(y) + 1) * DT * 1e3,
            [0, *y],
            style,
            lw=2,
            color=color,
            label=label,
        )
    tip.legend(frameon=False, fontsize=9, loc="lower right")
    for ax, title, xlabel, ylabel in [
        (
            force,
            "Force balance at the first step",
            "NeDO updates",
            "Free residual / applied load (L2)",
        ),
        (
            field,
            "Displacement over the full run",
            "NeDO updates per step",
            "Relative L2 error vs. Newton (%)",
        ),
        (
            tip,
            f"Loaded corner at resolution {max(resolutions)}",
            "Time (ms)",
            "Axial displacement (µm)",
        ),
    ]:
        ax.set_title(title, loc="left", weight="bold", pad=12, color="#17263a")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "gpu")
    parser.add_argument(
        "--res", type=int, nargs="+", default=[0, 2, 4, 8], choices=[0, 2, 4, 8]
    )
    parser.add_argument(
        "--iterations", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128]
    )
    args = parser.parse_args()
    report(args.out, sorted(args.res), sorted(args.iterations))
    plot(args.out, sorted(args.res), sorted(args.iterations))

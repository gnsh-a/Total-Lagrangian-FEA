"""Collect raw CUDA trajectories, including the solvers' own iteration logs."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "bazel-bin/lib_bin/beam_sag/test_feat10_resolution"
OUT = ROOT / "output/nedo"
CASES = {
    "newton": [],
    "vbd": [],
    "adamw": [],
    "tight": ["--newton-tol=1e-7"],
    "reference": ["--newton-tol=1e-8"],
}


def run(out, res, steps):
    folder = out.resolve() / f"res{res}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, options in CASES.items():
        solver = "newton" if options else name
        cmd = [
            str(DRIVER),
            f"--res={res}",
            f"--solver={solver}",
            "--svk_mat",
            "--dt=0.001",
            f"--steps={steps}",
            f"--fields={folder / name}.csv",
            *options,
        ]
        print(" ".join(cmd), flush=True)
        with (folder / f"{name}.log").open("w") as log:
            subprocess.run(
                cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--res", type=int, nargs="+", default=[0, 2], choices=[0, 2, 4, 8]
    )
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    for resolution in args.res:
        run(args.out, resolution, args.steps)

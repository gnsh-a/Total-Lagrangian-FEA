#!/usr/bin/env python3
"""Airless tire on ANCF3443 shells: build the mesh, run the GPU Newton demo, print timing and results.

Usage:
    python3 run_airless_tire.py --div 3                # 3 x 3 elements per spoke, full 2 s run
    python3 run_airless_tire.py --div 3 --steps 20     # smoke test
    python3 run_airless_tire.py --div 18 --vtu         # finest mesh, write VTU frames for ParaView

The tire: 40 spokes (100 x 200 x 2.5 mm) between a 0.30 m hub and a 10 mm ring of mid-surface radius
0.25 m. The hub is pressed 10 mm into a flat frictionless ground over 0.2 s, spun up to 45 rpm over
the next 0.5 s and held there to t = 2 s (dt = 1 ms, 2000 steps). --div D splits every spoke, and the
ring between two spokes, into D x D shell elements: 80 D^2 elements in total.

Needs: Python 3 (standard library only), nvidia-smi, and the demo binary built with
    bazel build //lib_bin/mesh_deform:test_ancf3443_mesh_newton
See README.md in this folder.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_BIN = os.path.join(REPO, "bazel-bin", "lib_bin", "mesh_deform", "test_ancf3443_mesh_newton")

# Tire geometry (mesh values; the demo multiplies shell thickness by its default thickness_scale = 0.5,
# so the ring is 10 mm and the spokes 2.5 mm thick).
R_RING, R_HUB, WIDTH, SPOKES = 0.25, 0.15, 0.2, 40
T_RING, T_SPOKE = 0.02, 0.005
DT = 1e-3


# ----------------------------------------------------------------------------------------------------
# Mesh: .ancf3443mesh with ring nodes (family R), spoke nodes (family S), and one weld per spoke tip
# node tying it to the ring node at the same point (spoke gradients = Q * ring gradients).
# ----------------------------------------------------------------------------------------------------
def _inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def _mul3(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3)] for r in range(3)]


def write_mesh(path, div):
    """Angles from +z toward +x: position (R sin th, y, R cos th). Returns (nodes, elements)."""
    n_circ = SPOKES * div
    nw = nl = div + 1
    n_ring = n_circ * nw
    dth = 2 * math.pi / n_circ
    wel = WIDTH / div
    y0 = -0.5 * WIDTH

    nodes = []  # (family, pos, r_u, r_v, r_w)
    for s in range(nw):
        for i in range(n_circ):
            sn, cs = math.sin(i * dth), math.cos(i * dth)
            nodes.append(("R", (R_RING * sn, y0 + s * wel, R_RING * cs), (cs, 0.0, -sn), (0.0, 1.0, 0.0), (sn, 0.0, cs)))
    for sp in range(SPOKES):
        th = sp * div * dth
        sn, cs = math.sin(th), math.cos(th)
        ru, rv = (-sn, 0.0, -cs), (0.0, 1.0, 0.0)
        rw = (ru[1] * rv[2] - ru[2] * rv[1], ru[2] * rv[0] - ru[0] * rv[2], ru[0] * rv[1] - ru[1] * rv[0])
        for s in range(nw):
            for k in range(nl):
                r = R_RING - k * (R_RING - R_HUB) / div
                nodes.append(("S", (r * sn, y0 + s * wel, r * cs), ru, rv, rw))

    elems = []  # (family, L, W, H, n0, n1, n2, n3)
    chord = 2 * R_RING * math.sin(0.5 * dth)
    for s in range(div):
        for i in range(n_circ):
            n0 = i + n_circ * s
            n1 = (i + 1) % n_circ + n_circ * s
            elems.append(("R", chord, wel, T_RING, n0, n1, n1 + n_circ, n0 + n_circ))
    l_sp = (R_RING - R_HUB) / div
    for sp in range(SPOKES):
        base = n_ring + sp * nw * nl
        for s in range(div):
            for k in range(div):
                n0 = base + s * nl + k
                elems.append(("S", l_sp, wel, T_SPOKE, n0, n0 + 1, n0 + 1 + nl, n0 + nl))

    welds = []
    for sp in range(SPOKES):
        for s in range(nw):
            ring, spk = sp * div + n_circ * s, n_ring + sp * nw * nl + s * nl
            ga = [[nodes[ring][2][r], nodes[ring][3][r], nodes[ring][4][r]] for r in range(3)]
            gb = [[nodes[spk][2][r], nodes[spk][3][r], nodes[spk][4][r]] for r in range(3)]
            welds.append((ring, spk, _mul3(gb, _inv3(ga))))

    f = repr
    with open(path, "w") as o:
        o.write("ancf3443_mesh 1\n# airless tire (ANCF3443)\n")
        o.write(f"# diameter={2 * R_RING:g} rim_radius={R_HUB:g} width={WIDTH:g}\n")
        o.write(f"# spokes={SPOKES} div_ring_per_spoke={div} div_spoke_len={div} div_width={div}\n")
        o.write(f"# t_ring={T_RING:g} t_spoke={T_SPOKE:g} t_spoke_ring_end={T_SPOKE:g}\n")
        o.write(f"# nodes={len(nodes)} elements={len(elems)} constraints={len(welds)}\n\n")
        o.write(f"nodes {len(nodes)}\n# id family x0 xu xv xw y0 yu yv yw z0 zu zv zw\n")
        for i, (fam, p, ru, rv, rw) in enumerate(nodes):
            vals = [p[0], ru[0], rv[0], rw[0], p[1], ru[1], rv[1], rw[1], p[2], ru[2], rv[2], rw[2]]
            o.write(f"{i} {fam} " + " ".join(f(v) for v in vals) + "\n")
        o.write(f"\nelements {len(elems)}\n# id family L W H n0 n1 n2 n3\n")
        for i, (fam, L, W, H, n0, n1, n2, n3) in enumerate(elems):
            o.write(f"{i} {fam} {f(L)} {f(W)} {f(H)} {n0} {n1} {n2} {n3}\n")
        o.write(f"\nconstraints {len(welds)}\n")
        for ring, spk, q in welds:
            o.write(f"welded {ring} {spk} " + " ".join(f(q[r][c]) for r in range(3) for c in range(3)) + "\n")
    return len(nodes), len(elems)


# ----------------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------------
class GpuMemory(threading.Thread):
    """Peak memory.used of the whole GPU (MiB), sampled with nvidia-smi every second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, threading.Event()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
        self.cmd = ["nvidia-smi", "-i", dev, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(self.cmd, capture_output=True, text=True, timeout=10).stdout
                self.peak = max([self.peak] + [int(v) for v in out.split() if v.isdigit()])
            except (OSError, subprocess.SubprocessError):
                return
            self.stop.wait(1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--div", type=int, default=3, help="elements per spoke edge, D (default 3)")
    ap.add_argument("--steps", type=int, default=2000, help="time steps of 1 ms (default 2000 = 2 s)")
    ap.add_argument("--vtu", action="store_true", help="write VTU frames every 5 steps to OUT/output/")
    ap.add_argument("--out", default=None, help="output folder (default ./airless_tire_div<D>)")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="demo binary (default: this repo's bazel-bin)")
    a = ap.parse_args()

    D = a.div
    if D < 1:
        sys.exit("--div must be >= 1")
    if not os.path.isfile(a.bin):
        sys.exit(f"demo binary not found: {a.bin}\nbuild it first: bazel build //lib_bin/mesh_deform:test_ancf3443_mesh_newton")
    if D == 12:
        print("note: with --div 12 Newton stalls when the spokes buckle (about t = 0.07 s); use 11 or 13")
    out = os.path.abspath(a.out or f"airless_tire_div{D}")
    os.makedirs(out, exist_ok=True)

    mesh = os.path.join(out, f"tire_div{D}.ancf3443mesh")
    n_nodes, n_elems = write_mesh(mesh, D)
    dofs = 12 * n_nodes
    # Ground spring per ring node scaled with the node's area, so the ground is the same for every D
    # (k = 5e4 N/m per node at D = 3), and the per-node force cap scaled the same way.
    k = 5e4 * (3 / D) ** 2
    fz_max = 2e4 * (3 / D) ** 2
    print(f"mesh: {D} x {D} per spoke, {n_elems:,} shell elements, {n_nodes:,} nodes, {dofs:,} DOFs -> {mesh}")

    cmd = [a.bin, f"--mesh={mesh}", f"--steps={a.steps}", "--stats_every=1",
           f"--load_fz={k!r}", f"--contact_fz_max={fz_max!r}"] + (["--vtu"] if a.vtu else [])
    log = os.path.join(out, "run.log")
    print(f"running {a.steps} steps ({a.steps * DT:g} s simulated), log: {log}")
    mem = GpuMemory()
    mem.start()
    t0 = time.perf_counter()
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=out, stdout=fh, stderr=subprocess.STDOUT).returncode
    wall = time.perf_counter() - t0
    mem.stop.set()
    mem.join()

    txt = open(log, errors="replace").read()
    iters, it = [], 0
    for line in txt.splitlines():
        if "Newton iter" in line:
            it += 1
        elif "kernel time" in line:
            iters.append(it)
            it = 0
    contact = [(float(m.group(1)), float(m.group(2))) for m in
               re.finditer(r"\[contact\] step=\d+ t=([0-9.eE+-]+) .*Fz=([0-9.eE+-]+) N", txt)]
    rolling = [fz for t, fz in contact if 1.0 <= t <= 2.0]
    nan = len(re.findall(r"nan", txt, flags=re.I))
    unconverged = txt.count("did not satisfy")
    sim_time = len(iters) * DT

    print()
    print(f"return code          {rc}")
    print(f"steps done           {len(iters)} of {a.steps}")
    print(f"elements / DOFs      {n_elems:,} / {dofs:,}")
    print(f"wall time            {wall:,.1f} s")
    if sim_time > 0:
        print(f"RTF (wall / sim)     {wall / sim_time:,.1f}")
    if len(iters) > 1:
        print(f"Newton iter / step   {sum(iters[1:]) / len(iters[1:]):.2f}")
    if rolling:
        print(f"ground force, t=1-2s {sum(rolling) / len(rolling):,.0f} N (mean while rolling)")
    elif contact:
        print(f"ground force (last)  {contact[-1][1]:,.0f} N at t = {contact[-1][0]:.3f} s")
    print(f"peak GPU memory      {mem.peak / 1024:.1f} GB (whole card)")
    print(f"NaN in log           {'YES - run failed' if nan else 'no'}")
    print(f"unconverged steps    {unconverged}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

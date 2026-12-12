"""Use the frozen standalone NeDO network without substituting its T4 physics."""

import hashlib
import math
import os
from pathlib import Path
import sys

import torch

from feat10_graph import graph_edges
from feat10_physics import ROOT

UPSTREAM = Path(os.environ.get("NEDO_ROOT", ROOT / "temp/nedo-upstream")).resolve()
REVISION = "50b39c715a5ccbe2599a58eaea6a425e58de780c"
WEIGHTS = UPSTREAM / "checkpoints/2026-12-05.pt"
SHA256 = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"


class Optimizer:
    def __init__(self, beam, device="cpu", *, split_edges=False, scale=None, unit=1.0):
        if not math.isfinite(unit) or unit <= 0:
            raise ValueError("Metres per network unit must be positive")
        self.unit = unit
        self.dtype = torch.float32
        if not WEIGHTS.is_file():
            raise FileNotFoundError(
                f"Set NEDO_ROOT to a checkout of zhojyu/nedo@{REVISION}"
            )
        if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
            raise ValueError("NeDO checkpoint SHA256 mismatch")
        if str(UPSTREAM) not in sys.path:
            sys.path.insert(0, str(UPSTREAM))
        from nedo.nn.network import LearnedOptimizer, MeshGraph

        checkpoint = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
        self.net = LearnedOptimizer(**checkpoint["config"]["network"])
        self.net.load_state_dict(checkpoint["network"])
        self.net.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        if scale is not None:
            self.net.initial_scale = scale
        self.device = device
        self.pinned = torch.as_tensor(beam.fixed, device=device)
        self.edges = graph_edges(beam.tets, split_edges=split_edges)
        self.graph = MeshGraph.build(
            torch.as_tensor(self.edges, device=device), len(beam.X)
        )
        self.reset()

    def reset(self):
        zeros = torch.zeros(
            (1, len(self.pinned), 3), device=self.device, dtype=self.dtype
        )
        self.history = self.net.initial_history(zeros)

    @torch.no_grad()
    def update_tensor(self, gradient):
        """Apply the network on its own device and retain the applied update."""
        g = torch.as_tensor(gradient, device=self.device, dtype=self.dtype)[None]
        dx, self.history = self.net(
            gradient=g, history=self.history, pinned=self.pinned, graph=self.graph
        )
        # The model masks input features. The integrator enforces the pins and
        # carries the displacement actually applied into the following iteration.
        dx = dx.masked_fill(self.pinned[None, :, None], 0)
        self.history.last_update = dx
        return dx[0]

    def update(self, gradient):
        # For network coordinates z=u/unit use G(unit*z)/unit. Its gradient
        # is still a force. History and scale stay in the network's units.
        return self.update_tensor(gradient).cpu().numpy().astype("float64") * self.unit

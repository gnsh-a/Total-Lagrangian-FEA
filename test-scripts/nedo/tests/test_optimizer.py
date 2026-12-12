import numpy as np
import torch

from feat10_physics import Beam
from nedo_optimizer import Optimizer, WEIGHTS
from simulate import rollout


def test_upstream_updates_with_projected_history():
    torch.set_num_threads(1)
    b = Beam(0)
    opt = Optimizer(b)
    from nedo.nn.network import LearnedOptimizer, MeshGraph
    from nedo.state import History

    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net = LearnedOptimizer(**ckpt["config"]["network"]).eval()
    net.load_state_dict(ckpt["network"])
    # Construct independent graph using element incidence.
    incidence = np.zeros((len(b.X), len(b.tets)))
    incidence[b.tets, np.arange(len(b.tets))[:, None]] = 1
    adjacency = incidence @ incidence.T
    np.fill_diagonal(adjacency, 0)
    graph = MeshGraph.build(torch.tensor(np.array(np.nonzero(adjacency))), len(b.X))
    g = -b.load
    pins = torch.tensor(b.fixed)
    hist = net.initial_history(torch.zeros(1, len(b.X), 3))
    with torch.no_grad():
        for _ in range(2):
            raw, state = net(
                gradient=torch.tensor(g[None], dtype=torch.float32),
                history=hist,
                pinned=pins,
                graph=graph,
            )
            raw[:, pins] = 0
            hist = History(state.last_gradient, raw, state.log_scale)
            np.testing.assert_allclose(opt.update(g), raw[0].numpy(), atol=1e-10)
            torch.testing.assert_close(opt.history.log_scale, hist.log_scale)
            g, _ = b.residual(raw[0].double().numpy(), np.zeros_like(g))


def test_fixed_budget_and_reset(tmp_path):
    torch.set_num_threads(1)
    b = Beam(0)
    model = Optimizer(b)
    u, trace = rollout(b, model, 2, 4, tmp_path)
    assert len(trace) == 2 * (4 + 1)
    assert np.all(u[:, b.fixed] == 0)
    assert np.all(np.isfinite(u)) and np.all(trace[:, 4] > 0)
    replay, _ = rollout(b, model, 1, 4, tmp_path / "replay")
    np.testing.assert_array_equal(u[0], replay[0])

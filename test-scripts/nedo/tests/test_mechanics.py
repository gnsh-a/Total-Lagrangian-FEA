import runpy

import numpy as np
import pytest

from feat10_graph import graph_edges
from feat10_physics import Beam, DENSITY, LAM, MU, ROOT


@pytest.mark.parametrize(
    "res,nodes,fixed,edges", [(0, 105, 15, 1830), (2, 466, 45, 9282)]
)
def test_graph_and_load(res, nodes, fixed, edges):
    beam = Beam(res)
    assert len(beam.X) == nodes and beam.fixed.sum() == fixed
    src, dst = graph_edges(beam.tets)
    pairs = set(zip(src, dst))
    assert len(pairs) == len(src) == edges and len(set(src)) == nodes
    assert all(a != b and (b, a) in pairs for a, b in pairs)
    np.testing.assert_allclose(beam.mass.sum(), DENSITY * 6)
    np.testing.assert_allclose(beam.load.sum(0), [5000, 0, 0])
    zero = np.zeros_like(beam.X)
    g, det = beam.residual(zero, zero)
    assert det == 1
    np.testing.assert_allclose(g, -beam.load)
    assert np.linalg.norm(g) == pytest.approx(5000 / np.sqrt(fixed))


def test_independent_t10_assembly():
    ref = runpy.run_path(str(ROOT / "test-scripts/T10-tets/f-form-T10-beam-newton.py"))
    b = Beam(0)
    u = np.random.default_rng(1).normal(size=b.X.shape) * 1e-5
    pre = [ref["tet10_precompute_reference"](X) for X in b.X[b.tets]]
    internal = ref["tet10_internal_force_mesh"](b.X + u, b.tets, pre, LAM, MU)
    mass = ref["tet10_consistent_mass_mesh"](b.X, b.tets, DENSITY)
    np.testing.assert_allclose(b.mass.toarray(), mass[::3, ::3], atol=1e-11)
    g, _ = b.residual(u, u)
    np.testing.assert_allclose(
        g + b.load, internal.reshape(-1, 3), atol=3e-6, rtol=1e-9
    )


def test_von_mises_uniform_stretch():
    beam = Beam(0)
    stretch = 1.01
    u = np.zeros_like(beam.X)
    u[:, 0] = (stretch - 1) * beam.X[:, 0]
    exx = (stretch**2 - 1) / 2
    sigma_xx = stretch * (2 * MU + LAM) * exx
    sigma_yy = LAM * exx / stretch
    np.testing.assert_allclose(beam.von_mises(u), sigma_xx - sigma_yy, rtol=1e-12)


@pytest.mark.parametrize("mid_only", [True, False])
def test_potential_derivative(mid_only):
    beam = Beam(0)
    rng = np.random.default_rng(4)
    u, predictor, direction = rng.normal(size=(3, *beam.X.shape))
    direction[beam.fixed] = 0
    if mid_only:
        direction[beam.tets[:, :4]] = 0
    direction /= np.linalg.norm(direction)
    u *= 1e-4
    predictor *= 1e-4
    eps = 1e-6
    grad, _ = beam.residual(u, predictor)
    fd = (
        beam.potential(u + eps * direction, predictor)
        - beam.potential(u - eps * direction, predictor)
    ) / (2 * eps)
    np.testing.assert_allclose((grad * direction).sum(), fd, rtol=1e-7)

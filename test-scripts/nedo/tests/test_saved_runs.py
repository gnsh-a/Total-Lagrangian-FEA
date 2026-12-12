"""Optional checks using the actual CUDA exports, independent of solver accuracy."""

import numpy as np
import pytest

from baselines import CASES, OUT
from benchmark import read_cuda
from feat10_physics import Beam


@pytest.mark.parametrize("res", [0, 2])
def test_cuda_replay(res):
    folder = OUT / f"res{res}"
    if not (folder / "reference.csv").exists():
        pytest.skip("Run baselines.py to enable CUDA replay")
    beam = Beam(res)
    for name in CASES:
        fields, _, counts, cuda = read_cuda(folder, beam, name)
        assert np.all(counts > 0)
        previous = np.zeros_like(beam.X)
        predictor = previous
        for state, expected in zip(fields, cuda, strict=True):
            actual, _ = beam.residual(state, predictor)
            # Double-precision F evaluated from absolute coordinates in CUDA
            # versus displacement gradients in Python, scaled by 700 MPa.
            np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=1e-9)
            predictor, previous = 2 * state - previous, state

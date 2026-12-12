import numpy as np
import pytest
import torch

from cuda_physics import CudaMechanics, LIBRARY
from feat10_physics import Beam
from nedo_optimizer import Optimizer
from run_gpu import run
from simulate import rollout

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY.is_file(),
    reason="Requires CUDA and the libnedo.so target",
)


@pytest.mark.parametrize("res", [0, 2, 4, 8])
def test_tlfea_gradient(res):
    b = Beam(res)
    rng = np.random.default_rng(9)
    with torch.cuda.stream(torch.cuda.Stream()), CudaMechanics(b) as mech:
        for amplitude in [0.0, 1.0e-5, 0.0]:
            u, predictor = rng.normal(size=(2, *b.X.shape)) * amplitude
            expected, min_det = b.residual(u, predictor)
            actual, det = mech.residual(
                torch.as_tensor(u, device="cuda"),
                torch.as_tensor(predictor, device="cuda"),
            )
            np.testing.assert_allclose(
                actual.cpu().numpy(), expected, atol=5e-6, rtol=1e-9
            )
            assert det.item() == pytest.approx(min_det, abs=1e-12)
        with pytest.raises(ValueError):
            mech.residual(torch.zeros_like(actual, dtype=torch.float32), actual)


def test_first_update_and_stream_ownership():
    b = Beam(0)
    model = Optimizer(b, device="cuda")
    u = torch.zeros(b.X.shape, device="cuda", dtype=torch.float64)
    with CudaMechanics(b) as mech:
        g, _ = mech.residual(u, u)
        dx = model.update_tensor(g)
        assert dx.is_cuda
        assert not dx[model.pinned].any()
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError):
            mech.residual(u, u)
    model.reset()
    torch.testing.assert_close(dx, model.update_tensor(-b.load), rtol=1e-5, atol=1e-9)


def test_gpu_rollout_against_numpy_mechanics(tmp_path):
    beam = Beam(0)
    model = Optimizer(beam, device="cuda")
    expected, _ = rollout(beam, model, 2, 4, tmp_path / "numpy")
    with CudaMechanics(beam) as solver:
        result = run(beam, solver, model, 2, 4, tmp_path)
    assert result["status"] == "complete"
    with np.load(tmp_path / "trajectory.npz") as saved:
        assert np.all(saved["iterations"] == 4)
        assert np.all(saved["u"][:, beam.fixed] == 0)
        # Measure each field as a whole. Individual near-zero components
        # differ by nanometres after repeated FP32 network updates.
        error = np.linalg.norm(saved["u"] - expected, axis=(1, 2))
        assert np.all(error < 1e-4 * np.linalg.norm(expected, axis=(1, 2)))
    trace = np.loadtxt(tmp_path / "residuals.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(trace[:, 1], np.tile(np.arange(5), 2))

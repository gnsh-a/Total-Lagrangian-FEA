"""Double-precision SVK mechanics for the undamped FEAT10 beam driver."""

from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test-scripts/T10-tets"))
from tet_mesh_reader import read_ele, read_node  # noqa: E402 (existing T10 script directory)

EDGES = np.array([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)])
DT = 1e-3
E, NU, DENSITY = 7e8, 0.33, 2700.0
MU = E / (2 * (1 + NU))
LAM = E * NU / ((1 + NU) * (1 - 2 * NU))


def quadrature():
    """Keast rule, shape values and derivatives in canonical edge order."""
    L = np.vstack([np.full(4, 0.25), np.eye(4) / 3 + 1 / 6])
    weights = np.array([-4 / 5] + [9 / 20] * 4) / 6
    dL = np.vstack([-np.ones(3), np.eye(3)])
    i, j = EDGES.T
    N = np.column_stack([L * (2 * L - 1), 4 * L[:, i] * L[:, j]])
    corners = (4 * L[..., None] - 1) * dL
    mids = 4 * (L[:, i, None] * dL[j] + L[:, j, None] * dL[i])
    return weights, N, np.concatenate([corners, mids], axis=1)


class Beam:
    """States are nodal displacements in metres, shape (nodes, 3)."""

    def __init__(self, res):
        path = ROOT / f"data/meshes/T10/resolution/beam_3x2x1_res{res}.1"
        self.X = read_node(str(path) + ".node")
        self.tets = read_ele(str(path) + ".ele")
        x = self.X[self.tets]
        if not np.allclose(x[:, 4:], x[:, EDGES].mean(axis=2), rtol=0, atol=1e-10):
            raise ValueError("Expected straight-sided TetGen T10 beam")
        self.fixed = np.abs(self.X[:, 0]) < 1e-8
        loaded = np.abs(self.X[:, 0] - 3) < 1e-8
        (self.tip,) = np.flatnonzero(np.all(self.X == [3, 2, 1], axis=1))
        self.load = np.zeros_like(self.X)
        self.load[loaded, 0] = 5000 / loaded.sum()
        self.load_norm = np.linalg.norm(self.load)

        w, N, dN = quadrature()
        J = np.einsum("eia,qib->eqab", x, dN)
        det = np.linalg.det(J)
        if np.any(det <= 0):
            raise ValueError("Nonpositive reference Jacobian")
        self.dv = det * w
        self.grad = dN @ np.linalg.inv(J)
        local = DENSITY * np.einsum("eq,qi,qj->eij", self.dv, N, N)
        rows, cols = np.broadcast_arrays(self.tets[:, :, None], self.tets[:, None, :])
        self.mass = coo_matrix(
            (local.ravel(), (rows.ravel(), cols.ravel())),
            shape=(len(self.X), len(self.X)),
        ).tocsr()

    def kinematics(self, u):
        F = np.eye(3) + np.einsum("eia,eqib->eqab", u[self.tets], self.grad)
        strain = 0.5 * (F.swapaxes(-1, -2) @ F - np.eye(3))
        return F, strain

    def potential(self, u, predictor):
        _, strain = self.kinematics(u)
        psi = (
            MU * (strain**2).sum((-1, -2))
            + 0.5 * LAM * np.trace(strain, axis1=-2, axis2=-1) ** 2
        )
        delta = (u - predictor) / DT
        return (
            0.5 * np.sum(delta * (self.mass @ delta))
            + np.sum(psi * self.dv)
            - np.sum(self.load * u)
        )

    def stress(self, u):
        """Deformation gradient and first Piola stress at the five points."""
        F, strain = self.kinematics(u)
        trace = np.trace(strain, axis1=-2, axis2=-1)
        P = F @ (2 * MU * strain + LAM * trace[..., None, None] * np.eye(3))
        return F, P

    def von_mises(self, u):
        """Arithmetic mean per element, as in FEAT10 compute_element_von_mises."""
        F, P = self.stress(u)
        sigma = (P @ F.swapaxes(-1, -2)) / np.linalg.det(F)[..., None, None]
        pressure = np.trace(sigma, axis1=-2, axis2=-1) / 3
        dev = sigma - pressure[..., None, None] * np.eye(3)
        return np.sqrt(1.5 * (dev**2).sum(axis=(-1, -2))).mean(axis=1)

    def residual(self, u, predictor):
        """Full position gradient in newtons, including support reactions."""
        F, P = self.stress(u)
        internal = np.einsum("eqab,eqib,eq->eia", P, self.grad, self.dv)
        g = (self.mass @ (u - predictor)) / DT**2 - self.load
        np.add.at(g, self.tets, internal)
        return g, float(np.linalg.det(F).min())

#pragma once

/*==============================================================
 *==============================================================
 * Project: RoboDyna
 * File:    t10_quadrature.h
 * Brief:   Mass quadrature for 10-node tetrahedra: the symmetric 14-point
 *          rule of degree 5 (Grundmann & Moeller 1978; Witherden & Vincent
 *          2015). All weights are positive, so the element mass is positive
 *          definite whenever det(J) > 0 at the points. It is exact for
 *          straight-sided elements. Force and stiffness keep their own rule
 *          (tet5pt in quadrature_utils.h).
 *==============================================================
 *==============================================================*/

#ifdef __CUDACC__
#define T10_HD __host__ __device__
#else
#define T10_HD
#endif

namespace t10 {

constexpr int kMassPoints = 14;

// Point q in reference coordinates. Weights sum to the reference volume 1/6.
T10_HD inline void MassPoint(int q, double& x, double& y, double& z,
                             double& w) {
  double L[4];
  if (q < 8) {
    // Two groups of 4 points, one near each corner (q >= 4) or face (q < 4).
    const double a = q < 4 ? 0.31088591926330060980 : 0.092735250310891226402;
    w = (q < 4 ? 0.11268792571801585080 : 0.073493043116361949544) / 6.0;
    for (int k = 0; k < 4; ++k) {
      L[k] = k == q % 4 ? 1.0 - 3.0 * a : a;
    }
  } else {
    // 6 points, one near each edge.
    const int edges[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
    const double a        = 0.045503704125649649492;
    w                     = 0.042546020777081466438 / 6.0;
    for (int k = 0; k < 4; ++k) {
      L[k] = k == edges[q - 8][0] || k == edges[q - 8][1] ? 0.5 - a : a;
    }
  }
  x = L[1];
  y = L[2];
  z = L[3];
}

// Shape functions N and their reference gradients G.
T10_HD inline void Shape(double x, double y, double z, double N[10],
                         double G[10][3]) {
  const double L[4]     = {1.0 - x - y - z, x, y, z};
  const double dL[4][3] = {{-1, -1, -1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const int edges[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
  for (int i = 0; i < 4; ++i) {
    N[i] = L[i] * (2.0 * L[i] - 1.0);
    for (int d = 0; d < 3; ++d) {
      G[i][d] = (4.0 * L[i] - 1.0) * dL[i][d];
    }
  }
  for (int e = 0; e < 6; ++e) {
    const int i = edges[e][0];
    const int j = edges[e][1];
    N[4 + e]    = 4.0 * L[i] * L[j];
    for (int d = 0; d < 3; ++d) {
      G[4 + e][d] = 4.0 * (L[i] * dL[j][d] + L[j] * dL[i][d]);
    }
  }
}

T10_HD inline double JacobianDet(const double X[10][3], const double G[10][3]) {
  double J[3][3] = {{0.0}};
  for (int a = 0; a < 10; ++a) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        J[i][j] += X[a][i] * G[a][j];
      }
    }
  }
  return J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
         J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
         J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
}

}  // namespace t10

#undef T10_HD

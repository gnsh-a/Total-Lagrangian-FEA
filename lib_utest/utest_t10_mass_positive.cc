/*==============================================================
 *==============================================================
 * Project: RoboDyna
 * File:    utest_t10_mass_positive.cc
 * Brief:   Checks the FEAT10 consistent mass matrix: exact on a straight
 *          element, positive definite on a curved one, fixed to the initial
 *          configuration, and usable by Newton at a small time step.
 *==============================================================
 *==============================================================*/

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "lib_src/elements/FEAT10Data.cuh"
#include "lib_src/solvers/SyncedNewton.cuh"
#include "lib_utils/cpu_utils.h"
#include "lib_utils/quadrature_utils.h"

namespace {

constexpr double kRho = 1100.0;

// Mid-edge nodes follow the edge order (01, 12, 02, 03, 13, 23).
constexpr int kEdges[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};

Eigen::MatrixXd StraightNodes() {
  Eigen::MatrixXd X(10, 3);
  X.topRows(4) << 0.1, -0.2, 0.3, 1.3, 0.1, 0.2, 0.4, 0.9, 0.5, 0.2, 0.3, 1.4;
  for (int e = 0; e < 6; ++e) {
    X.row(4 + e) = 0.5 * (X.row(kEdges[e][0]) + X.row(kEdges[e][1]));
  }
  return X;
}

Eigen::MatrixXd CurvedNodes() {
  Eigen::MatrixXd X = StraightNodes();
  X(4, 1) -= 0.05;
  X(6, 0) -= 0.06;
  X(9, 2) += 0.05;
  return X;
}

double CornerVolume(const Eigen::MatrixXd& X) {
  Eigen::Matrix3d J;
  for (int i = 0; i < 3; ++i) {
    J.col(i) = (X.row(i + 1) - X.row(0)).transpose();
  }
  return J.determinant() / 6.0;
}

// Exact straight-sided element mass in units of rho * V / 420.
Eigen::MatrixXd ExactMassTable() {
  Eigen::MatrixXd T(10, 10);
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      T(i, j) = i == j ? 6.0 : 1.0;
    }
    for (int e = 0; e < 6; ++e) {
      const bool touches = kEdges[e][0] == i || kEdges[e][1] == i;
      T(i, 4 + e) = T(4 + e, i) = touches ? -4.0 : -6.0;
    }
  }
  for (int e = 0; e < 6; ++e) {
    for (int f = 0; f < 6; ++f) {
      const bool share =
          kEdges[e][0] == kEdges[f][0] || kEdges[e][0] == kEdges[f][1] ||
          kEdges[e][1] == kEdges[f][0] || kEdges[e][1] == kEdges[f][1];
      T(4 + e, 4 + f) = e == f ? 32.0 : (share ? 16.0 : 8.0);
    }
  }
  return T;
}

Eigen::MatrixXd AssembleMass(GPU_FEAT10_Data& data) {
  data.CalcMassMatrix();
  std::vector<int> offsets, columns;
  std::vector<double> values;
  data.RetrieveMassCSRToCPU(offsets, columns, values);
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(10, 10);
  for (int i = 0; i < 10; ++i) {
    for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
      M(i, columns[k]) = values[k];
    }
  }
  return M;
}

class T10Mass : public ::testing::Test {
 protected:
  void SetUpElement(const Eigen::MatrixXd& X) {
    Eigen::MatrixXi connectivity(1, 10);
    connectivity << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9;
    data_.Initialize();
    data_.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y,
                Quadrature::tet5pt_z, Quadrature::tet5pt_weights, X.col(0),
                X.col(1), X.col(2), connectivity);
    data_.ApplyMaterial(SolidMaterialProperties::SVK(1e7, 0.3, kRho, 0.0, 0.0));
    data_.CalcDnDuPre();
  }
  void TearDown() override {
    data_.Destroy();
  }

  GPU_FEAT10_Data data_{1, 10};
};

}  // namespace

// Each entry sums 14 terms of about 20 operations each, so the rounding error
// stays below 14 * 20 * 1.1e-16 = 3e-14 of the largest entry.
TEST_F(T10Mass, StraightElementMatchesExactMatrix) {
  const Eigen::MatrixXd X = StraightNodes();
  SetUpElement(X);
  const Eigen::MatrixXd M = AssembleMass(data_);
  const Eigen::MatrixXd exact =
      kRho * CornerVolume(X) / 420.0 * ExactMassTable();
  EXPECT_LT((M - exact).cwiseAbs().maxCoeff(),
            1e-13 * exact.cwiseAbs().maxCoeff());
}

TEST_F(T10Mass, CurvedElementIsPositiveDefinite) {
  SetUpElement(CurvedNodes());
  const Eigen::MatrixXd M = AssembleMass(data_);
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(M)
                .eigenvalues()
                .minCoeff(),
            0.0);
}

// Demos build gravity loads from these row sums.
TEST_F(T10Mass, RowSumsMatchConsistentBodyLoad) {
  const Eigen::MatrixXd X = StraightNodes();
  SetUpElement(X);
  const Eigen::VectorXd row_sums = AssembleMass(data_).rowwise().sum();
  const double mass              = kRho * CornerVolume(X);
  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(row_sums(i), i < 4 ? -mass / 20.0 : mass / 5.0, 1e-13 * mass);
  }
}

// One element means one write per entry, so reassembly is bitwise identical.
TEST_F(T10Mass, UnchangedAfterNodesMove) {
  const Eigen::MatrixXd X = CurvedNodes();
  SetUpElement(X);
  const Eigen::MatrixXd before = AssembleMass(data_);
  const Eigen::MatrixXd moved  = 2.0 * X;
  data_.UpdatePositions(moved.col(0), moved.col(1), moved.col(2));
  data_.UpdateConstraintTargets(moved.col(0), moved.col(1), moved.col(2));
  EXPECT_EQ((AssembleMass(data_) - before).cwiseAbs().maxCoeff(), 0.0);
}

TEST(T10MassNewton, SmallTimeStepStaysFinite) {
  Eigen::MatrixXd nodes;
  Eigen::MatrixXi elements;
  const int n_nodes = ANCFCPUUtils::FEAT10_read_nodes(
      "data/meshes/T10/resolution/beam_3x2x1_res0.1.node", nodes);
  const int n_elems = ANCFCPUUtils::FEAT10_read_elements(
      "data/meshes/T10/resolution/beam_3x2x1_res0.1.ele", elements);
  ASSERT_GT(n_nodes, 0);
  ASSERT_GT(n_elems, 0);

  std::vector<int> fixed;
  Eigen::VectorXd force = Eigen::VectorXd::Zero(3 * n_nodes);
  for (int i = 0; i < n_nodes; ++i) {
    if (std::abs(nodes(i, 0)) < 1e-8) {
      fixed.push_back(i);
    }
    if (std::abs(nodes(i, 0) - 3.0) < 1e-8) {
      force(3 * i) = 100.0;
    }
  }

  GPU_FEAT10_Data data(n_elems, n_nodes);
  data.Initialize();
  data.SetNodalFixed(Eigen::Map<Eigen::VectorXi>(fixed.data(), fixed.size()));
  data.SetExternalForce(force);
  data.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y, Quadrature::tet5pt_z,
             Quadrature::tet5pt_weights, nodes.col(0), nodes.col(1),
             nodes.col(2), elements);
  data.ApplyMaterial(SolidMaterialProperties::SVK(7e8, 0.33, 2700, 0.0, 0.0));
  data.CalcDnDuPre();
  data.CalcMassMatrix();
  data.CalcConstraintData();
  data.ConvertToCSR_ConstraintJacT();
  data.BuildConstraintJacobianCSR();

  SyncedNewtonParams params = {1e-4, 1e-4, 1e-4, 1e14, 5, 10, 1e-5, false};
  SyncedNewtonSolver solver(&data, data.get_n_constraint());
  solver.Setup();
  solver.SetParameters(&params);
  solver.AnalyzeHessianSparsity();
  solver.Solve();

  Eigen::VectorXd x, y, z;
  data.RetrievePositionToCPU(x, y, z);
  EXPECT_TRUE(x.allFinite() && y.allFinite() && z.allFinite());
  data.Destroy();
}

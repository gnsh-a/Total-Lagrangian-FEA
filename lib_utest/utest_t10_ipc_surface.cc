#include <gtest/gtest.h>

#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/potentials/barrier_potential.hpp>

#include "lib_src/collision/T10IpcSurface.h"
#include "lib_utils/mesh_manager.h"
#include "lib_utils/surface_trimesh_extract.h"

namespace {

class T10IpcSurface : public testing::Test {
 protected:
  void SetUp() override {
    ANCFCPUUtils::MeshManager manager;
    const int id = manager.LoadMesh("data/meshes/T10/cube.1.node",
                                    "data/meshes/T10/cube.1.ele");
    ASSERT_GE(id, 0);
    manager.TranslateMesh(id, 0, 0, .2);
    rest    = manager.GetAllNodes();
    surface = ANCFCPUUtils::ExtractSurfaceTriMesh(
        rest, manager.GetAllElements(), manager.GetMeshInstance(id));
    ASSERT_EQ(rest.rows(), 27);
    ASSERT_EQ(surface.vertices.size(), 26);
    ASSERT_EQ(surface.triangles.size(), 48);
    // A slight tilt makes all three FE coordinate components observable.
    plate << -4, -3, 0, 6, -3, 0, -4, 8, 0;
    plate.col(2) = .012 * plate.col(0) - .007 * plate.col(1);
    mesh = tlfea::contact::MakeT10ContactMesh(surface, rest.rows(), plate);
  }

  Eigen::MatrixXd rest;
  ANCFCPUUtils::SurfaceTriMesh surface;
  Eigen::Matrix3d plate;
  ipc::CollisionMesh mesh;
};

TEST_F(T10IpcSurface, GathersGlobalNodePositionsAndKeepsPlateFixed) {
  Eigen::MatrixXd trial = rest;
  for (int n = 0; n < rest.rows(); ++n) {
    trial.row(n) += (n + 1) * Eigen::RowVector3d(.001, -.003, .002);
  }
  const Eigen::MatrixXd positions = mesh.displace_vertices(trial - rest);
  const int moving                = surface.vertices.size();
  ASSERT_EQ(positions.rows(), moving + 3);
  for (int i = 0; i < moving; ++i) {
    EXPECT_TRUE(positions.row(i).isApprox(trial.row(surface.global_node_ids[i]),
                                          1e-14));
  }
  EXPECT_EQ(positions.bottomRows<3>(), plate);
  EXPECT_FALSE(mesh.can_collide(0, 1));
  EXPECT_TRUE(mesh.can_collide(0, moving));
  EXPECT_FALSE(mesh.can_collide(moving, moving + 1));
}

TEST_F(T10IpcSurface, MapsBarrierGradientAndRawHessianToFEDofs) {
  constexpr double dhat = .1, step = 1e-6;
  const ipc::BarrierPotential barrier(dhat, 100.,
                                      /*use_physical_barrier=*/true);
  auto active_pairs = [&](const Eigen::MatrixXd& positions) {
    ipc::NormalCollisions pairs;
    pairs.set_use_area_weighting(true);
    pairs.set_collision_set_type(
        ipc::NormalCollisions::CollisionSetType::IMPROVED_MAX_APPROX);
    pairs.build(mesh, positions, dhat);
    return pairs;
  };

  Eigen::MatrixXd trial = rest;
  trial.col(2).array() -= .17;
  const auto x     = mesh.displace_vertices(trial - rest);
  const auto pairs = active_pairs(x);
  ASSERT_FALSE(pairs.empty());
  const auto grad = mesh.to_full_dof(barrier.gradient(pairs, mesh, x));
  const Eigen::MatrixXd hessian = mesh.to_full_dof(
      barrier.hessian(pairs, mesh, x, ipc::PSDProjectionMethod::NONE));
  const int ndof = 3 * rest.rows();
  ASSERT_EQ(grad.size(), ndof);
  ASSERT_EQ(hessian.rows(), ndof);
  ASSERT_EQ(hessian.cols(), ndof);

  // Zero-based cube IDs: 0 is a bottom corner, 9 a bottom midside node,
  // and 15 the interior node at the center of the cube.
  EXPECT_LT(grad[3 * 0 + 2], 0.);
  EXPECT_LT(grad[3 * 9 + 2], 0.);
  EXPECT_GT(hessian.col(3 * 9 + 2).norm(), 0.);
  EXPECT_TRUE(grad.segment<3>(3 * 15).isZero(0.));
  EXPECT_TRUE(hessian.middleRows<3>(3 * 15).isZero(0.));
  EXPECT_TRUE(hessian.middleCols<3>(3 * 15).isZero(0.));

  Eigen::VectorXd fd_grad(ndof);
  Eigen::MatrixXd fd_hessian(ndof, ndof);
  for (int j = 0; j < ndof; ++j) {
    Eigen::MatrixXd plus = trial, minus = trial;
    plus(j / 3, j % 3) += step;
    minus(j / 3, j % 3) -= step;
    const auto xp = mesh.displace_vertices(plus - rest);
    const auto xm = mesh.displace_vertices(minus - rest);
    const auto cp = active_pairs(xp);
    const auto cm = active_pairs(xm);
    fd_grad[j] = (barrier(cp, mesh, xp) - barrier(cm, mesh, xm)) / (2 * step);
    fd_hessian.col(j) = (mesh.to_full_dof(barrier.gradient(cp, mesh, xp)) -
                         mesh.to_full_dof(barrier.gradient(cm, mesh, xm))) /
                        (2 * step);
  }
  const double grad_error    = (fd_grad - grad).norm() / grad.norm();
  const double hessian_error = (fd_hessian - hessian).norm() / hessian.norm();
  EXPECT_LT(grad_error, 1e-7);
  EXPECT_LT(hessian_error, 1e-7);
  RecordProperty("gradient_relative_error",
                 (testing::Message() << grad_error).GetString());
  RecordProperty("hessian_relative_error",
                 (testing::Message() << hessian_error).GetString());
}

}  // namespace

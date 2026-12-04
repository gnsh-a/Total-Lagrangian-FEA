#include <gtest/gtest.h>

#include <Eigen/Geometry>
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

class TwoT10Surfaces : public testing::Test {
 protected:
  void SetUp() override {
    ANCFCPUUtils::MeshManager manager;
    const char* nodes    = "data/meshes/T10/cube.1.node";
    const char* elements = "data/meshes/T10/cube.1.ele";
    const int a          = manager.LoadMesh(nodes, elements);
    const int b          = manager.LoadMesh(nodes, elements);
    ASSERT_GE(a, 0);
    ASSERT_GE(b, 0);
    // One lower corner of B approaches the interior of a top triangle of A.
    // The closest feature stays the same through the derivative probes.
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(-.52, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(.47, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
    pose.topRightCorner<3, 1>() << .31, .07, 1.16;
    manager.TransformMesh(b, pose);
    rest        = manager.GetAllNodes();
    lower_nodes = manager.GetMeshInstance(a).num_nodes;
    upper_nodes = manager.GetMeshInstance(b).num_nodes;
    lower = ANCFCPUUtils::ExtractSurfaceTriMesh(rest, manager.GetAllElements(),
                                                manager.GetMeshInstance(a));
    upper = ANCFCPUUtils::ExtractSurfaceTriMesh(rest, manager.GetAllElements(),
                                                manager.GetMeshInstance(b));
  }

  ANCFCPUUtils::SurfaceTriMesh lower, upper;
  Eigen::MatrixXd rest;
  int lower_nodes, upper_nodes;
  static constexpr double dhat = .05, stiffness = 100.;
};

TEST_F(TwoT10Surfaces, GathersBothSurfacesInGlobalNodeOrder) {
  const auto mesh =
      tlfea::contact::MakeT10ContactMesh(lower, rest.rows(), upper);
  Eigen::MatrixXd trial = rest;
  for (int n = 0; n < trial.rows(); ++n)
    trial.row(n) += (n + 1) * Eigen::RowVector3d(.001, -.003, .002);
  const Eigen::MatrixXd x = mesh.displace_vertices(trial - rest);
  ASSERT_EQ(static_cast<size_t>(x.rows()),
            lower.vertices.size() + upper.vertices.size());
  int row = 0;
  for (const auto* body : {&lower, &upper}) {
    for (int node : body->global_node_ids) {
      EXPECT_TRUE(x.row(row).isApprox(trial.row(node), 1e-14));
      ++row;
    }
  }
  const int split = lower.vertices.size();
  EXPECT_TRUE(mesh.can_collide(0, split));
  EXPECT_FALSE(mesh.can_collide(0, 1));
  EXPECT_FALSE(mesh.can_collide(split, split + 1));
  EXPECT_THROW(tlfea::contact::MakeT10ContactMesh(lower, rest.rows(), lower),
               std::invalid_argument);
}

TEST_F(TwoT10Surfaces, BalancesForcesAndMatchesCrossBodyHessian) {
  tlfea::contact::T10IpcContact contact(lower, rest, upper, dhat, stiffness);
  ASSERT_TRUE(contact.Evaluate(rest, nullptr).isZero(0.));
  Eigen::MatrixXd trial = rest;
  trial.col(2).head(lower_nodes).array() += .045;
  trial.col(2).tail(upper_nodes).array() -= .090;
  ASSERT_TRUE(contact.CollisionFree(rest, trial));
  std::vector<tlfea::contact::ContactEntry> entries;
  const Eigen::VectorXd g = contact.Evaluate(trial, &entries);
  const int na = 3 * lower_nodes, nb = 3 * upper_nodes;
  ASSERT_EQ(g.size(), na + nb);
  const Eigen::Map<const Eigen::Matrix3Xd> grad(g.data(), 3, rest.rows());
  const Eigen::Vector3d force_a = -grad.leftCols(lower_nodes).rowwise().sum();
  const Eigen::Vector3d force_b = -grad.rightCols(upper_nodes).rowwise().sum();
  ASSERT_LT(force_a.z(), 0.);
  ASSERT_GT(force_b.z(), 0.);
  const double imbalance = (force_a + force_b).norm() / force_a.norm();
  EXPECT_LT(imbalance, 1e-10);

  Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(g.size(), g.size());
  for (const auto& e : entries) {
    ASSERT_GE(e.row, 0);
    ASSERT_LT(e.row, g.size());
    ASSERT_GE(e.col, 0);
    ASSERT_LT(e.col, g.size());
    hessian(e.row, e.col) += e.value;
  }
  const auto cross = hessian.topRightCorner(na, nb);
  ASSERT_GT(cross.norm(), 0.);
  EXPECT_TRUE(
      cross.isApprox(hessian.bottomLeftCorner(nb, na).transpose(), 1e-12));

  constexpr double eps = 1e-6;
  Eigen::MatrixXd fd(na, nb);
  for (int j = 0; j < nb; ++j) {
    Eigen::MatrixXd plus = trial, minus = trial;
    plus(lower_nodes + j / 3, j % 3) += eps;
    minus(lower_nodes + j / 3, j % 3) -= eps;
    fd.col(j) = (contact.Evaluate(plus, nullptr).head(na) -
                 contact.Evaluate(minus, nullptr).head(na)) /
                (2 * eps);
  }
  const double error = (cross - fd).norm() / cross.norm();
  EXPECT_LT(error, 1e-6);
  RecordProperty("upper_z_force_N",
                 (testing::Message() << force_b.z()).GetString());
  RecordProperty("relative_force_imbalance",
                 (testing::Message() << imbalance).GetString());
  RecordProperty("cross_hessian_relative_error",
                 (testing::Message() << error).GetString());
}

TEST_F(TwoT10Surfaces, CombinedMotionCanCrossWhenEachMotionAloneIsClear) {
  tlfea::contact::T10IpcContact contact(lower, rest, upper, dhat, stiffness);
  Eigen::MatrixXd lower_only = rest, upper_only = rest;
  lower_only.col(2).head(lower_nodes).array() += .10;
  upper_only.col(2).tail(upper_nodes).array() -= .10;
  ASSERT_TRUE(contact.CollisionFree(rest, lower_only));
  ASSERT_TRUE(contact.CollisionFree(rest, upper_only));
  Eigen::MatrixXd both         = lower_only;
  both.bottomRows(upper_nodes) = upper_only.bottomRows(upper_nodes);
  EXPECT_FALSE(contact.CollisionFree(rest, both));
  const double bound = contact.MaxStep(rest, both);
  ASSERT_GT(bound, 0.);
  EXPECT_LE(bound, .16 / .20 + 1e-12);
  EXPECT_TRUE(contact.CollisionFree(rest, rest + .9 * bound * (both - rest)));
  RecordProperty("two_body_ccd_bound",
                 (testing::Message() << bound).GetString());
}

}  // namespace

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/ipc.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <set>
#include <string>
#include <utility>

namespace {

// Vertices of the two surfaces occupy consecutive, equally sized ranges.
ipc::CollisionMesh MakeMesh(const Eigen::MatrixXd& vertices,
                            const Eigen::MatrixXi& faces) {
  std::set<std::pair<int, int>> unique_edges;
  for (int f = 0; f < faces.rows(); ++f) {
    for (int e = 0; e < 3; ++e) {
      unique_edges.insert(std::minmax(faces(f, e), faces(f, (e + 1) % 3)));
    }
  }
  Eigen::MatrixXi edges(unique_edges.size(), 2);
  int row = 0;
  for (const auto& [a, b] : unique_edges) {
    edges.row(row++) << a, b;
  }
  ipc::CollisionMesh mesh(vertices, edges, faces);
  const std::size_t split = vertices.rows() / 2;
  mesh.can_collide        = [split](std::size_t a, std::size_t b) {
    return (a < split) != (b < split);
  };
  return mesh;
}

ipc::CollisionMesh TwoTriangles() {
  Eigen::MatrixXd vertices(6, 3);
  vertices << -1, -1, 0, 1, -1, 0, 0, 1, 0, 0, -.25, .2, .25, -.25, .2, 0, .25,
      .2;
  Eigen::MatrixXi faces(2, 3);
  faces << 0, 1, 2, 3, 4, 5;
  return MakeMesh(vertices, faces);
}

ipc::NormalCollisions ActivePairs(const ipc::CollisionMesh& mesh,
                                  const Eigen::MatrixXd& x, double dhat) {
  ipc::NormalCollisions pairs;
  pairs.set_use_area_weighting(true);
  pairs.set_collision_set_type(
      ipc::NormalCollisions::CollisionSetType::IMPROVED_MAX_APPROX);
  pairs.build(mesh, x, dhat);
  return pairs;
}

TEST(IpcToolkit, SeparatedAndActiveNormalContact) {
  const auto mesh   = TwoTriangles();
  Eigen::MatrixXd x = mesh.rest_positions();
  const double dhat = .1;
  const ipc::BarrierPotential barrier(dhat, 100.0,
                                      /*use_physical_barrier=*/true);
  const auto separated = ActivePairs(mesh, x, dhat);
  EXPECT_TRUE(separated.empty());
  EXPECT_DOUBLE_EQ(barrier(separated, mesh, x), 0.0);
  EXPECT_TRUE(barrier.gradient(separated, mesh, x).isZero(0));

  x.bottomRows(3).col(2).setConstant(.03);
  const auto active = ActivePairs(mesh, x, dhat);
  ASSERT_FALSE(active.empty());
  const double energy = barrier(active, mesh, x);
  EXPECT_GT(energy, 0.0);
  const Eigen::VectorXd force = -barrier.gradient(active, mesh, x);
  Eigen::Vector3d lower       = Eigen::Vector3d::Zero(),
                  upper       = Eigen::Vector3d::Zero();
  for (int i = 0; i < 3; ++i) {
    lower += force.segment<3>(3 * i);
    upper += force.segment<3>(3 * (i + 3));
  }
  EXPECT_GT(upper.z(), 0.0);
  EXPECT_LT(lower.z(), 0.0);
  EXPECT_LT((lower + upper).norm(), 1e-11 * upper.norm());
  EXPECT_LT(upper.head<2>().norm(), 1e-11 * upper.norm());
  RecordProperty("upper_force_z", std::to_string(upper.z()));
  RecordProperty("lower_force_z", std::to_string(lower.z()));
  RecordProperty("active_energy", std::to_string(energy));
}

TEST(IpcToolkit, SweptCrossingAndClearMotion) {
  const auto mesh     = TwoTriangles();
  const auto& start   = mesh.rest_positions();
  Eigen::MatrixXd end = start;
  end.bottomRows(3).col(2).setConstant(-.2);
  const double crossing_step =
      ipc::compute_collision_free_stepsize(mesh, start, end);
  EXPECT_FALSE(ipc::is_step_collision_free(mesh, start, end));
  EXPECT_GT(crossing_step, 0.0);
  EXPECT_LT(crossing_step, .5);  // The moving triangle reaches z = 0 halfway.

  end.bottomRows(3).col(2).setConstant(.15);
  const double clear_step =
      ipc::compute_collision_free_stepsize(mesh, start, end);
  EXPECT_TRUE(ipc::is_step_collision_free(mesh, start, end));
  EXPECT_DOUBLE_EQ(clear_step, 1.0);
  RecordProperty("crossing_step", std::to_string(crossing_step));
  RecordProperty("clear_step", std::to_string(clear_step));
}

TEST(IpcToolkit, NearlyParallelPatchesAreRepeatable) {
  // Same geometry as the edge-order regression on gnsh/ipc-implementation.
  constexpr int n = 4, vertices_per_patch = n * n;
  Eigen::MatrixXd x(2 * vertices_per_patch, 3);
  Eigen::MatrixXi faces(4 * (n - 1) * (n - 1), 3);
  int face = 0;
  for (int patch = 0; patch < 2; ++patch) {
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const int v = patch * vertices_per_patch + i * n + j;
        x.row(v) << .1 * i + patch * .013, .1 * j + patch * .021,
            patch * (.001 + 1e-6 * i * j);
        if (i + 1 < n && j + 1 < n) {
          faces.row(face++) << v, v + 1, v + n;
          faces.row(face++) << v + 1, v + n + 1, v + n;
        }
      }
    }
  }
  const auto mesh   = MakeMesh(x, faces);
  const double dhat = .003;
  const ipc::BarrierPotential barrier(dhat, 100.0,
                                      /*use_physical_barrier=*/true);
  const auto reference = ActivePairs(mesh, x, dhat);
  ASSERT_FALSE(reference.empty());
  const double energy        = barrier(reference, mesh, x);
  const Eigen::VectorXd grad = barrier.gradient(reference, mesh, x);
  for (int repeat = 0; repeat < 40; ++repeat) {
    const auto pairs = ActivePairs(mesh, x, dhat);
    EXPECT_EQ(pairs.size(), reference.size());
    EXPECT_NEAR(barrier(pairs, mesh, x), energy, 1e-12 * energy);
    EXPECT_LT((barrier.gradient(pairs, mesh, x) - grad).norm(),
              1e-11 * grad.norm());
  }
  RecordProperty("active_stencils", std::to_string(reference.size()));

  const int probe      = vertices_per_patch + n + 1;
  const double eps     = 1e-8;
  Eigen::MatrixXd plus = x, minus = x;
  plus(probe, 2) += eps;
  minus(probe, 2) -= eps;
  const double ep = barrier(ActivePairs(mesh, plus, dhat), mesh, plus);
  const double em = barrier(ActivePairs(mesh, minus, dhat), mesh, minus);
  EXPECT_NEAR((ep - em) / (2 * eps), grad[3 * probe + 2], 1e-6 * grad.norm());
}

}  // namespace

#include "T10IpcSurface.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/ipc.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tlfea::contact {

ipc::CollisionMesh MakeT10ContactMesh(
    const ANCFCPUUtils::SurfaceTriMesh& surface, int num_fe_nodes,
    const Eigen::Matrix3d& fixed_triangle) {
  static_assert(ipc::VERTEX_DERIVATIVE_LAYOUT == Eigen::RowMajor,
                "TL-FEA stores the three DOFs of each node consecutively");
  if (surface.vertices.empty() || surface.triangles.empty() ||
      !surface.ancf_node_ids.empty() ||
      surface.global_node_ids.size() != surface.vertices.size()) {
    throw std::invalid_argument("Expected a T10 surface with global node IDs");
  }
  if (num_fe_nodes <= 0 || num_fe_nodes > INT_MAX / 3 ||
      surface.vertices.size() > INT_MAX / 3 - 3 ||
      surface.triangles.size() > INT_MAX / 3 - 1) {
    throw std::invalid_argument("Invalid T10 contact mesh size");
  }
  const int moving = static_cast<int>(surface.vertices.size());
  Eigen::MatrixXd rest(moving + 3, 3);
  Eigen::SparseMatrix<double> map(moving + 3, num_fe_nodes);
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(moving);
  for (int i = 0; i < moving; ++i) {
    const int id = surface.global_node_ids[i];
    if (id < 0 || id >= num_fe_nodes) {
      throw std::invalid_argument("T10 surface node ID outside the FE mesh");
    }
    rest.row(i) = surface.vertices[i].transpose();
    entries.emplace_back(i, id, 1.0);
  }
  rest.bottomRows<3>() = fixed_triangle;
  map.setFromTriplets(entries.begin(), entries.end());  // Plate rows stay zero.

  Eigen::MatrixXi faces(surface.triangles.size() + 1, 3);
  for (int f = 0; f < faces.rows() - 1; ++f) {
    const auto& tri = surface.triangles[f];
    if (tri.minCoeff() < 0 || tri.maxCoeff() >= moving) {
      throw std::invalid_argument("T10 triangle references a missing vertex");
    }
    faces.row(f) = tri.transpose();
  }
  faces.bottomRows<1>() << moving, moving + 1, moving + 2;

  std::set<std::pair<int, int>> unique_edges;
  for (int f = 0; f < faces.rows(); ++f) {
    const Eigen::Vector3d ab  = rest.row(faces(f, 1)) - rest.row(faces(f, 0));
    const Eigen::Vector3d ac  = rest.row(faces(f, 2)) - rest.row(faces(f, 0));
    const double area_squared = ab.cross(ac).squaredNorm();
    if (!std::isfinite(area_squared) || area_squared == 0.0) {
      throw std::invalid_argument(
          "Expected finite nondegenerate contact triangles");
    }
    for (int k = 0; k < 3; ++k) {
      unique_edges.insert(std::minmax(faces(f, k), faces(f, (k + 1) % 3)));
    }
  }
  Eigen::MatrixXi edges(unique_edges.size(), 2);
  int row = 0;
  for (const auto& [a, b] : unique_edges) {
    edges.row(row++) << a, b;
  }
  ipc::CollisionMesh mesh(rest, edges, faces, map);
  mesh.can_collide = [moving](ipc::index_t a, ipc::index_t b) {
    return (a < moving) != (b < moving);
  };
  return mesh;
}

T10IpcContact::T10IpcContact(const ANCFCPUUtils::SurfaceTriMesh& surface,
                             const Eigen::MatrixXd& rest,
                             const Eigen::Matrix3d& plate,
                             double activation_distance, double stiffness)
    : rest_(rest),
      mesh_(MakeT10ContactMesh(surface, rest.rows(), plate)),
      dhat_(activation_distance),
      stiffness_(stiffness) {
  if (rest.cols() != 3 || !rest.allFinite() || !std::isfinite(dhat_) ||
      dhat_ <= 0 || !std::isfinite(stiffness_) || stiffness_ <= 0) {
    throw std::invalid_argument(
        "Invalid T10 IPC reference positions or barrier parameters");
  }
}

Eigen::MatrixXd T10IpcContact::Vertices(
    const Eigen::MatrixXd& positions) const {
  if (positions.rows() != rest_.rows() || positions.cols() != 3 ||
      !positions.allFinite()) {
    throw std::invalid_argument("Invalid trial positions for T10 IPC contact");
  }
  return mesh_.displace_vertices(positions - rest_);
}

bool T10IpcContact::IntersectionFree(const Eigen::MatrixXd& positions) const {
  return !ipc::has_intersections(mesh_, Vertices(positions));
}

double T10IpcContact::MaxStep(const Eigen::MatrixXd& from,
                              const Eigen::MatrixXd& to) const {
  const double alpha =
      ipc::compute_collision_free_stepsize(mesh_, Vertices(from), Vertices(to));
  if (!(alpha >= 0. && alpha <= 1.))
    throw std::runtime_error("Invalid T10 IPC CCD bound");
  return alpha;
}

bool T10IpcContact::CollisionFree(const Eigen::MatrixXd& from,
                                  const Eigen::MatrixXd& to) const {
  return ipc::is_step_collision_free(mesh_, Vertices(from), Vertices(to));
}

Eigen::VectorXd T10IpcContact::Evaluate(const Eigen::MatrixXd& positions,
                                        std::vector<ContactEntry>* hessian,
                                        double* energy) const {
  const auto x = Vertices(positions);
  ipc::NormalCollisions pairs;
  pairs.set_use_area_weighting(true);
  pairs.set_collision_set_type(
      ipc::NormalCollisions::CollisionSetType::IMPROVED_MAX_APPROX);
  pairs.build(mesh_, x, dhat_);
  const ipc::BarrierPotential barrier(dhat_, stiffness_,
                                      /*use_physical_barrier=*/true);
  if (energy)
    *energy = barrier(pairs, mesh_, x);
  if (hessian) {
    hessian->clear();
    const auto H = mesh_.to_full_dof(
        barrier.hessian(pairs, mesh_, x, ipc::PSDProjectionMethod::NONE));
    hessian->reserve(H.nonZeros());
    for (int k = 0; k < H.outerSize(); ++k) {
      for (Eigen::SparseMatrix<double>::InnerIterator it(H, k); it; ++it) {
        if (it.value() != 0.) {
          hessian->push_back({static_cast<int>(it.row()),
                              static_cast<int>(it.col()), it.value()});
        }
      }
    }
  }
  return mesh_.to_full_dof(barrier.gradient(pairs, mesh_, x));
}

}  // namespace tlfea::contact

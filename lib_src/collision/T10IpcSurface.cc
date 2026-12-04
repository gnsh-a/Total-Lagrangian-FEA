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

namespace {
using ANCFCPUUtils::SurfaceTriMesh;

ipc::CollisionMesh BuildContactMesh(const SurfaceTriMesh& first,
                                    const SurfaceTriMesh& second,
                                    int num_fe_nodes, bool fixed_second) {
  static_assert(ipc::VERTEX_DERIVATIVE_LAYOUT == Eigen::RowMajor,
                "TL-FEA stores the three DOFs of each node consecutively");
  const auto num_vertices = first.vertices.size() + second.vertices.size();
  const auto num_faces    = first.triangles.size() + second.triangles.size();
  if (num_fe_nodes <= 0 || num_fe_nodes > INT_MAX / 3 ||
      num_vertices > INT_MAX / 3 || num_faces > INT_MAX / 3) {
    throw std::invalid_argument("Invalid T10 contact mesh size");
  }
  Eigen::MatrixXd rest(num_vertices, 3);
  Eigen::MatrixXi faces(num_faces, 3);
  Eigen::SparseMatrix<double> map(num_vertices, num_fe_nodes);
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(num_vertices);
  std::set<int> mapped_ids;
  auto append = [&](const SurfaceTriMesh& surface, int vertex_offset,
                    int face_offset, bool fixed) {
    const int n = static_cast<int>(surface.vertices.size());
    if (n == 0 || surface.triangles.empty() || !surface.ancf_node_ids.empty() ||
        (!fixed && surface.global_node_ids.size() != surface.vertices.size())) {
      throw std::invalid_argument(
          "Expected a T10 surface with global node IDs");
    }
    for (int i = 0; i < n; ++i) {
      rest.row(vertex_offset + i) = surface.vertices[i].transpose();
      if (fixed)
        continue;  // Keep the fixed triangle's displacement rows zero.
      const int id = surface.global_node_ids[i];
      if (id < 0 || id >= num_fe_nodes)
        throw std::invalid_argument("T10 surface node ID outside the FE mesh");
      if (!fixed_second && !mapped_ids.insert(id).second)
        throw std::invalid_argument(
            "Two T10 bodies require distinct global surface node IDs");
      entries.emplace_back(vertex_offset + i, id, 1.);
    }
    for (size_t f = 0; f < surface.triangles.size(); ++f) {
      const auto& tri = surface.triangles[f];
      if (tri.minCoeff() < 0 || tri.maxCoeff() >= n)
        throw std::invalid_argument("T10 triangle references a missing vertex");
      faces.row(face_offset + f) =
          (tri.array() + vertex_offset).matrix().transpose();
    }
  };
  const int first_vertices = static_cast<int>(first.vertices.size());
  append(first, 0, 0, false);
  append(second, first_vertices, first.triangles.size(), fixed_second);
  map.setFromTriplets(entries.begin(), entries.end());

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
  mesh.can_collide = [first_vertices](ipc::index_t a, ipc::index_t b) {
    return (a < first_vertices) != (b < first_vertices);
  };
  return mesh;
}

}  // namespace

ipc::CollisionMesh MakeT10ContactMesh(const SurfaceTriMesh& surface,
                                      int num_fe_nodes,
                                      const Eigen::Matrix3d& fixed_triangle) {
  SurfaceTriMesh plate;
  for (int i = 0; i < 3; ++i)
    plate.vertices.push_back(fixed_triangle.row(i).transpose());
  plate.triangles.emplace_back(0, 1, 2);
  return BuildContactMesh(surface, plate, num_fe_nodes, true);
}

ipc::CollisionMesh MakeT10ContactMesh(const SurfaceTriMesh& first,
                                      int num_fe_nodes,
                                      const SurfaceTriMesh& second) {
  return BuildContactMesh(first, second, num_fe_nodes, false);
}

T10IpcContact::T10IpcContact(const ANCFCPUUtils::SurfaceTriMesh& surface,
                             const Eigen::MatrixXd& rest,
                             const Eigen::Matrix3d& plate,
                             double activation_distance, double stiffness)
    : rest_(rest),
      mesh_(MakeT10ContactMesh(surface, rest.rows(), plate)),
      dhat_(activation_distance),
      stiffness_(stiffness) {
  ValidateParameters();
}

T10IpcContact::T10IpcContact(const SurfaceTriMesh& first,
                             const Eigen::MatrixXd& rest,
                             const SurfaceTriMesh& second,
                             double activation_distance, double stiffness)
    : rest_(rest),
      mesh_(MakeT10ContactMesh(first, rest.rows(), second)),
      dhat_(activation_distance),
      stiffness_(stiffness) {
  ValidateParameters();
}

void T10IpcContact::ValidateParameters() const {
  if (rest_.cols() != 3 || !rest_.allFinite() || !std::isfinite(dhat_) ||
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

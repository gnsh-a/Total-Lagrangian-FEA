#include "T10IpcSurface.h"

#include <algorithm>
#include <climits>
#include <cmath>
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

}  // namespace tlfea::contact

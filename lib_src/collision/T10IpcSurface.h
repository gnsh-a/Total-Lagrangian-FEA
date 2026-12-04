#pragma once

#include <ipc/collision_mesh.hpp>

#include "T10NewtonContact.h"
#include "lib_utils/surface_trimesh.h"

namespace tlfea::contact {

// Build inter-body contact between one extracted T10 boundary and one fixed
// triangle (one xyz position per row). The surface vertices are at FE rest.
// mesh.displace_vertices(x - x_rest) gathers trial collision positions.
// mesh.to_full_dof(g) and mesh.to_full_dof(H) return derivatives over exactly
// 3 * num_fe_nodes unknowns ordered as [x0, y0, z0, x1, ...].
ipc::CollisionMesh MakeT10ContactMesh(
    const ANCFCPUUtils::SurfaceTriMesh& surface, int num_fe_nodes,
    const Eigen::Matrix3d& fixed_triangle);

class T10IpcContact final : public T10NewtonContact {
 public:
  T10IpcContact(const ANCFCPUUtils::SurfaceTriMesh& surface,
                const Eigen::MatrixXd& rest, const Eigen::Matrix3d& plate,
                double activation_distance, double stiffness);
  bool IntersectionFree(const Eigen::MatrixXd& positions) const override;
  double MaxStep(const Eigen::MatrixXd& from,
                 const Eigen::MatrixXd& to) const override;
  bool CollisionFree(const Eigen::MatrixXd& from,
                     const Eigen::MatrixXd& to) const override;
  Eigen::VectorXd Evaluate(const Eigen::MatrixXd& positions,
                           std::vector<ContactEntry>* hessian,
                           double* energy = nullptr) const override;

 private:
  Eigen::MatrixXd Vertices(const Eigen::MatrixXd& positions) const;
  Eigen::MatrixXd rest_;
  ipc::CollisionMesh mesh_;
  double dhat_, stiffness_;
};

}  // namespace tlfea::contact

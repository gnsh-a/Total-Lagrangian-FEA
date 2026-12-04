#pragma once

#include <ipc/collision_mesh.hpp>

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

}  // namespace tlfea::contact

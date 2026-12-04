#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <stdexcept>
#include <vector>

#include "lib_src/collision/T10IpcSurface.h"
#include "lib_src/solvers/SyncedNewton.cuh"
#include "lib_utils/surface_trimesh_extract.h"

namespace {
constexpr double initial_gap = .06, activation_distance = .05, time_step = .01;
constexpr int required_separating_steps = 5;

void Simulate(const ANCFCPUUtils::MeshManager& meshes, int lower, int upper,
              GPU_FEAT10_Data& data) {
  const auto& rest       = meshes.GetAllNodes();
  const auto& elements   = meshes.GetAllElements();
  const auto& lower_cube = meshes.GetMeshInstance(lower);
  const auto& upper_cube = meshes.GetMeshInstance(upper);
  const int n            = rest.rows();

  // Both surfaces carry global FE node IDs, including the T10 midside nodes.
  const auto lower_surface =
      ANCFCPUUtils::ExtractSurfaceTriMesh(rest, elements, lower_cube);
  const auto upper_surface =
      ANCFCPUUtils::ExtractSurfaceTriMesh(rest, elements, upper_cube);
  tlfea::contact::T10IpcContact contact(lower_surface, rest, upper_surface,
                                        activation_distance, 100.);

  data.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y, Quadrature::tet5pt_z,
             Quadrature::tet5pt_weights, rest.col(0), rest.col(1), rest.col(2),
             elements);
  data.ApplyMaterial(SolidMaterialProperties::SVK(2e4, .3, 1000., 0., 0.));
  data.SetExternalForce(Eigen::VectorXd::Zero(3 * n));
  data.CalcDnDuPre();
  data.CalcMassMatrix();

  Eigen::Matrix3Xd velocity = Eigen::Matrix3Xd::Zero(3, n);
  velocity.row(0).setConstant(.01);
  velocity.row(2).head(lower_cube.num_nodes).setConstant(.025);
  velocity.row(2).tail(upper_cube.num_nodes).setConstant(-.025);

  SyncedNewtonSolver solver(&data, 0);
  SyncedNewtonParams params{1e-5, 0., 1e-8, 1., 1, 30, time_step, true};
  solver.Setup();
  solver.SetParameters(&params);
  solver.SetFixedSparsityPattern(true);
  solver.SetInitialVelocity(
      Eigen::Map<const Eigen::VectorXd>(velocity.data(), velocity.size()));
  solver.SetT10Contact(&contact);

  // With consistent mass M, the momentum of each body is (1_body^T M) v.
  std::vector<int> offsets, columns;
  std::vector<double> mass;
  data.RetrieveMassCSRToCPU(offsets, columns, mass);
  Eigen::MatrixXd weights = Eigen::MatrixXd::Zero(n, 2);
  for (int r = 0; r < n; ++r) {
    for (int k = offsets[r]; k < offsets[r + 1]; ++k)
      weights(columns[k], r < upper_cube.node_offset ? 0 : 1) += mass[k];
  }
  const Eigen::Matrix<double, 3, 2> initial_momenta = velocity * weights;
  const double momentum_scale = initial_momenta.colwise().norm().sum();

  // A wider query band also measures the gap during force-free separation.
  const auto mesh =
      tlfea::contact::MakeT10ContactMesh(lower_surface, n, upper_surface);
  auto gap_at = [&](const Eigen::MatrixXd& positions) {
    const auto vertices = mesh.displace_vertices(positions - rest);
    ipc::NormalCollisions near;
    near.build(mesh, vertices, 2. * initial_gap);
    return std::sqrt(near.compute_minimum_distance(mesh, vertices));
  };

  double previous_gap = gap_at(rest), min_gap = previous_gap, peak_force = 0.,
         max_drift  = 0.;
  int first_contact = 0, last_contact = 0, separating_steps = 0, steps = 0;
  Eigen::MatrixXd positions(n, 3);
  Eigen::VectorXd x, y, z;
  while (steps < 600 && separating_steps < required_separating_steps) {
    // Solve assembles the contact tangent and uses CCD to limit each Newton step.
    solver.Solve();
    ++steps;
    data.RetrievePositionToCPU(x, y, z);
    positions.col(0) = x;
    positions.col(1) = y;
    positions.col(2) = z;
    const double gap = gap_at(positions);
    // The negative barrier gradient gives the contact force at each node.
    const Eigen::VectorXd gradient = contact.Evaluate(positions, nullptr);
    const Eigen::Map<const Eigen::Matrix3Xd> nodal_gradient(gradient.data(), 3,
                                                            n);
    const Eigen::Vector3d upper_force =
        -nodal_gradient.rightCols(upper_cube.num_nodes).rowwise().sum();
    HANDLE_ERROR(cudaMemcpy(velocity.data(), solver.GetVelocityGuessDevicePtr(),
                            velocity.size() * sizeof(double),
                            cudaMemcpyDeviceToHost));
    const double drift =
        (velocity * weights - initial_momenta).rowwise().sum().norm() /
        momentum_scale;
    if (!(gap > 0.) || !std::isfinite(gap) || !gradient.allFinite() ||
        !std::isfinite(drift))
      throw std::runtime_error(
          "Invalid gap, contact force, or momentum after a timestep");
    min_gap    = std::min(min_gap, gap);
    peak_force = std::max(peak_force, upper_force.norm());
    max_drift  = std::max(max_drift, drift);
    if (!gradient.isZero(0.)) {
      if (first_contact == 0)
        first_contact = steps;
      last_contact     = steps;
      separating_steps = 0;
    } else if (last_contact > 0 && gap >= activation_distance &&
               gap > previous_gap) {
      ++separating_steps;
    } else {
      separating_steps = 0;
    }
    previous_gap = gap;
  }
  std::cout << std::defaultfloat << std::setprecision(9)
            << "\nAccepted steps: " << steps
            << "\nFirst and last contact steps: " << first_contact << " and "
            << last_contact
            << "\nForce-free separating steps: " << separating_steps
            << "\nMinimum endpoint gap (m): " << min_gap
            << "\nPeak upper-cube contact force (N): " << peak_force
            << "\nMaximum relative momentum drift: " << max_drift << '\n';
  if (separating_steps < required_separating_steps || max_drift > 1e-7)
    throw std::runtime_error("Two-cube separation or momentum check failed");
}
}  // namespace

int main() {
  ANCFCPUUtils::MeshManager meshes;
  const char* nodes = "data/meshes/T10/cube.1.node";
  const char* tets  = "data/meshes/T10/cube.1.ele";
  const int lower   = meshes.LoadMesh(nodes, tets);
  const int upper   = meshes.LoadMesh(nodes, tets);
  if (lower < 0 || upper < 0) {
    std::cerr << "Could not load the T10 cube mesh\n";
    return 1;
  }
  meshes.TranslateMesh(lower, 0., 0., .03);
  const double top = meshes.GetAllNodes()
                         .col(2)
                         .head(meshes.GetMeshInstance(lower).num_nodes)
                         .maxCoeff();
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  pose.topLeftCorner<3, 3>() =
      (Eigen::AngleAxisd(-.52, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(.47, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  pose.topRightCorner<3, 1>() << .31, .07, top + initial_gap;
  meshes.TransformMesh(upper, pose);

  GPU_FEAT10_Data data(meshes.GetAllElements().rows(),
                       meshes.GetAllNodes().rows());
  data.Initialize();
  int status = 0;
  try {
    Simulate(meshes, lower, upper, data);
  } catch (const std::exception& error) {
    std::cerr << "IPC two-cube demo failed: " << error.what() << '\n';
    status = 1;
  }
  data.Destroy();
  return status;
}

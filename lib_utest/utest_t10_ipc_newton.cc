#include <gtest/gtest.h>

#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/potentials/barrier_potential.hpp>

#include "lib_src/collision/T10IpcSurface.h"
#include "lib_src/solvers/SyncedNewton.cuh"
#include "lib_utils/surface_trimesh_extract.h"

struct NewtonResult {
  Eigen::VectorXd residual, velocity;
  Eigen::MatrixXd matrix, positions;
  double final_residual_norm;
};

struct TrialSample {
  double potential;
  Eigen::VectorXd residual;
};

// Inspect the actual cuDSS right-hand side and upper-triangle CSR storage.
// The assembly tests force one Newton iteration so the linearization point is
// known.
struct SyncedNewtonAssemblyTestAccess {
  static void SetMultiplier(SyncedNewtonSolver& solver,
                            const Eigen::Vector3d& lambda) {
    HANDLE_ERROR(cudaMemcpy(solver.d_lambda_guess_, lambda.data(),
                            3 * sizeof(double), cudaMemcpyHostToDevice));
  }

  static TrialSample ReadTrial(const SyncedNewtonSolver& solver) {
    Eigen::VectorXd residual(3 * solver.n_coef_);
    HANDLE_ERROR(cudaMemcpy(residual.data(), solver.d_g_,
                            residual.size() * sizeof(double),
                            cudaMemcpyDeviceToHost));
    return {solver.LastT10TrialPotential(), residual};
  }

  static void CheckUphill(const SyncedNewtonSolver& solver) {
    // The assembled g itself is an uphill direction when g != 0.
    EXPECT_THROW(solver.RequireDescentSlope(solver.d_g_), std::runtime_error);
  }

  static NewtonResult Read(const SyncedNewtonSolver& solver) {
    const int n = 3 * solver.n_coef_, nnz = solver.h_nnz_;
    Eigen::VectorXi rows(n + 1), cols(nnz);
    Eigen::VectorXd values(nnz), rhs(n), velocity(n), gradient(n);
    auto download = [](auto& host, const auto* device) {
      HANDLE_ERROR(cudaMemcpy(host.data(), device,
                              host.size() * sizeof(*device),
                              cudaMemcpyDeviceToHost));
    };
    download(rows, solver.d_csr_row_offsets_);
    download(cols, solver.d_csr_col_indices_);
    download(values, solver.d_csr_values_);
    download(rhs, solver.d_r_);
    download(velocity, solver.d_v_guess_);
    download(gradient, solver.d_g_);
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(n, n);
    for (int r = 0; r < n; ++r) {
      for (int k = rows[r]; k < rows[r + 1]; ++k) {
        if (cols[k] >= r)
          matrix(r, cols[k]) = matrix(cols[k], r) = values[k];
      }
    }
    return {-rhs, velocity, matrix, {}, gradient.norm()};
  }
};

namespace {
using tlfea::contact::T10IpcContact;
using tlfea::contact::T10NewtonContact;

class IpcNewton : public testing::Test {
 protected:
  void SetUp() override {
    const int id = manager.LoadMesh("data/meshes/T10/cube.1.node",
                                    "data/meshes/T10/cube.1.ele");
    ASSERT_GE(id, 0);
    manager.TranslateMesh(id, 0, 0, .03);
    rest    = manager.GetAllNodes();
    surface = ANCFCPUUtils::ExtractSurfaceTriMesh(
        rest, manager.GetAllElements(), manager.GetMeshInstance(id));
    plate << -4, -3, 0, 6, -3, 0, -4, 8, 0;
    plate.col(2) = .012 * plate.col(0) - .007 * plate.col(1);
    far_plate    = plate;
    far_plate.col(2).array() -= 1.;
    zero = Eigen::VectorXd::Zero(3 * rest.rows());
  }

  void Initialize(GPU_FEAT10_Data& data, bool fixed = false) {
    const auto& elements = manager.GetAllElements();
    data.Initialize();
    if (fixed)
      data.SetNodalFixed(Eigen::VectorXi::Constant(1, 9));
    Eigen::VectorXd load = zero;
    load[2]              = -1.;
    data.SetExternalForce(load);
    data.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y, Quadrature::tet5pt_z,
               Quadrature::tet5pt_weights, rest.col(0), rest.col(1),
               rest.col(2), elements);
    data.ApplyMaterial(SolidMaterialProperties::SVK(2e4, .3, 1000., 0., 0.));
    data.CalcDnDuPre();
    data.CalcMassMatrix();
  }

  NewtonResult Run(const T10NewtonContact* contact, double h,
                   const Eigen::VectorXd& velocity, int iterations = 1,
                   bool line_search = false) {
    GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
    Initialize(data);
    SyncedNewtonSolver solver(&data, 0);
    SyncedNewtonParams p{1e-8, 0., 1e-8, 1., 1, iterations, h, line_search};
    solver.Setup();
    solver.SetParameters(&p);
    solver.SetInitialVelocity(velocity);
    solver.SetT10Contact(contact);
    solver.Solve();
    auto result = SyncedNewtonAssemblyTestAccess::Read(solver);
    Eigen::VectorXd x, y, z;
    data.RetrievePositionToCPU(x, y, z);
    result.positions.resize(rest.rows(), 3);
    result.positions << x, y, z;
    data.Destroy();
    return result;
  }

  TrialSample Sample(const T10NewtonContact& contact, double h,
                     const Eigen::VectorXd& previous,
                     const Eigen::VectorXd& trial, bool fixed,
                     bool check_uphill = false) {
    GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
    Initialize(data, fixed);
    SyncedNewtonSolver solver(&data, data.get_n_constraint());
    // Exit at the first evaluated state, before a Newton step changes the
    // trial.
    SyncedNewtonParams p{1e30, 0., 1e-8, penalty, 1, 1, h, true};
    solver.Setup();
    solver.SetParameters(&p);
    solver.SetInitialVelocity(previous);
    HANDLE_ERROR(cudaMemcpy(solver.GetVelocityGuessDevicePtr(), trial.data(),
                            trial.size() * sizeof(double),
                            cudaMemcpyHostToDevice));
    if (fixed)
      SyncedNewtonAssemblyTestAccess::SetMultiplier(solver, multiplier);
    solver.SetT10Contact(&contact);
    solver.Solve();
    auto sample = SyncedNewtonAssemblyTestAccess::ReadTrial(solver);
    if (check_uphill) {
      EXPECT_GT(sample.residual.norm(), 0.);
      SyncedNewtonAssemblyTestAccess::CheckUphill(solver);
      Eigen::VectorXd unchanged(trial.size());
      HANDLE_ERROR(
          cudaMemcpy(unchanged.data(), solver.GetVelocityGuessDevicePtr(),
                     trial.size() * sizeof(double), cudaMemcpyDeviceToHost));
      EXPECT_EQ(unchanged, trial);
    }
    data.Destroy();
    return sample;
  }

  const Eigen::Vector3d multiplier{17., -31., 65.};
  static constexpr double penalty = 2e5;
  ANCFCPUUtils::MeshManager manager;
  ANCFCPUUtils::SurfaceTriMesh surface;
  Eigen::MatrixXd rest;
  Eigen::Matrix3d plate, far_plate;
  Eigen::VectorXd zero;
  static constexpr double dhat = .1, stiffness = 100.;
};

TEST_F(IpcNewton, AssembledResidualAndTangentAtTwoTimesteps) {
  T10IpcContact active(surface, rest, plate, dhat, stiffness);
  T10IpcContact inactive(surface, rest, far_plate, dhat, stiffness);
  const auto mesh =
      tlfea::contact::MakeT10ContactMesh(surface, rest.rows(), plate);
  const auto& x = mesh.rest_positions();
  ipc::NormalCollisions pairs;
  pairs.set_use_area_weighting(true);
  pairs.set_collision_set_type(
      ipc::NormalCollisions::CollisionSetType::IMPROVED_MAX_APPROX);
  pairs.build(mesh, x, dhat);
  ASSERT_FALSE(pairs.empty());
  const ipc::BarrierPotential B(dhat, stiffness, true);
  const auto g            = mesh.to_full_dof(B.gradient(pairs, mesh, x));
  const Eigen::MatrixXd H = mesh.to_full_dof(
      B.hessian(pairs, mesh, x, ipc::PSDProjectionMethod::NONE));
  Eigen::VectorXd d = Eigen::VectorXd::LinSpaced(zero.size(), -.7, 1.);
  d[3 * 9 + 2]      = -1.;  // Move the active midside node independently.
  ASSERT_GT((H * d).norm(), 1.);
  for (double h : {.002, .005}) {
    SCOPED_TRACE(h);
    auto on = Run(&active, h, zero), off = Run(nullptr, h, zero);
    const Eigen::VectorXd actual_g = on.residual - off.residual;
    const Eigen::MatrixXd actual_H = on.matrix - off.matrix;
    const double g_error           = (actual_g - g).norm() / g.norm();
    const double H_error           = (actual_H - h * H).norm() / (h * H.norm());
    EXPECT_LT(g_error, 1e-9);
    EXPECT_LT(H_error, 1e-9);
    // Both evaluations use the same x_n + h*v, including the FE contribution.
    auto contact_residual = [&](double eps) -> Eigen::VectorXd {
      return Run(&active, h, eps * d).residual -
             Run(&inactive, h, eps * d).residual;
    };
    const double eps = 1e-5;
    const Eigen::VectorXd fd =
        (contact_residual(eps) - contact_residual(-eps)) / (2 * eps);
    const double fd_error = (fd - actual_H * d).norm() / (actual_H * d).norm();
    EXPECT_LT(fd_error, 1e-7);
    const std::string tag = h == .002 ? "h002" : "h005";
    RecordProperty(tag + "_gradient_relative_error",
                   (testing::Message() << g_error).GetString());
    RecordProperty(tag + "_matrix_relative_error",
                   (testing::Message() << H_error).GetString());
    RecordProperty(tag + "_tangent_fd_relative_error",
                   (testing::Message() << fd_error).GetString());
  }
}

TEST_F(IpcNewton, InactiveContactRecoversLoadedStep) {
  T10IpcContact inactive(surface, rest, far_plate, dhat, stiffness);
  auto on  = Run(&inactive, .005, zero, 12, true),
       off = Run(nullptr, .005, zero, 12, true);
  EXPECT_LT(on.final_residual_norm, 1e-8);
  EXPECT_LT(off.final_residual_norm, 1e-8);
  EXPECT_GT(off.velocity.norm(), 1e-6);
  EXPECT_LT((on.velocity - off.velocity).norm(), 1e-10);
  EXPECT_LT((on.positions - off.positions).norm(), 1e-10);
  RecordProperty("position_difference",
                 (testing::Message() << (on.positions - off.positions).norm())
                     .GetString());
  RecordProperty(
      "velocity_difference",
      (testing::Message() << (on.velocity - off.velocity).norm()).GetString());
}

TEST_F(IpcNewton, ActiveContactConvergesWithLineSearch) {
  T10IpcContact active(surface, rest, plate, dhat, stiffness);
  auto result = Run(&active, .005, zero, 12, true);
  EXPECT_LT(result.final_residual_norm, 1e-8);
  EXPECT_GT(result.positions(9, 2), rest(9, 2));
  RecordProperty(
      "final_residual_norm",
      (testing::Message() << result.final_residual_norm).GetString());
}
TEST_F(IpcNewton, IncrementalPotentialHasAssembledVelocityGradient) {
  T10IpcContact active(surface, rest, plate, dhat, stiffness);
  T10IpcContact inactive(surface, rest, far_plate, dhat, stiffness);
  const Eigen::VectorXd v  = Eigen::VectorXd::LinSpaced(zero.size(), -.4, .5);
  Eigen::VectorXd previous = v;
  previous.array() += .004;
  Eigen::VectorXd d = Eigen::VectorXd::LinSpaced(zero.size(), .3, -.7);
  d[2]              = 1.;  // perturb the coordinate carrying the external load
  d[3 * 9 + 2]      = -.8;
  Eigen::VectorXd midside = zero;
  midside[3 * 9 + 2]      = 1.;
  const double eps        = 1e-5;
  for (double h : {.002, .005}) {
    double worst = 0.;
    for (const auto* contact : {&inactive, &active}) {
      const auto free         = Sample(*contact, h, previous, v, false);
      const auto fixed        = Sample(*contact, h, previous, v, true);
      const Eigen::Vector3d c = h * v.segment<3>(3 * 9);
      EXPECT_NEAR(fixed.potential - free.potential,
                  multiplier.dot(c) + .5 * penalty * c.squaredNorm(), 1e-9);
      for (bool constrained : {false, true}) {
        const auto& base = constrained ? fixed : free;
        for (const auto* direction : {&d, &midside}) {
          SCOPED_TRACE(testing::Message()
                       << "h=" << h << " active=" << (contact == &active)
                       << " constrained=" << constrained
                       << " midside=" << (direction == &midside));
          const double plus =
              Sample(*contact, h, previous, v + eps * *direction, constrained)
                  .potential;
          const double minus =
              Sample(*contact, h, previous, v - eps * *direction, constrained)
                  .potential;
          const double fd    = (plus - minus) / (2 * eps);
          const double slope = base.residual.dot(*direction);
          const double error =
              std::abs(fd - slope) / std::max(1., std::abs(slope));
          EXPECT_LT(error, 1e-7);
          worst = std::max(worst, error);
        }
      }
    }
    RecordProperty(h == .002 ? "h002_max_slope_error" : "h005_max_slope_error",
                   (testing::Message() << worst).GetString());
  }
}

TEST_F(IpcNewton, RejectsUphillDirectionBeforeVelocityUpdate) {
  T10IpcContact active(surface, rest, plate, dhat, stiffness);
  Sample(active, .005, zero, zero, false, true);
}

}  // namespace

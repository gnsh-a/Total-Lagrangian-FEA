#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <limits>

#include "lib_src/collision/T10IpcSurface.h"
#include "lib_src/solvers/SyncedNewton.cuh"
#include "lib_utils/surface_trimesh_extract.h"

struct NewtonResult {
  Eigen::VectorXd residual, velocity;
  Eigen::MatrixXd matrix, positions;
  double final_residual_norm;
};

struct StepState {
  Eigen::MatrixXd positions;
  Eigen::VectorXd guess, previous, multipliers;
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

  static StepState State(const SyncedNewtonSolver& solver) {
    auto download = [](const double* device, int count) {
      Eigen::VectorXd values(count);
      if (count) {
        HANDLE_ERROR(cudaMemcpy(values.data(), device, count * sizeof(double),
                                cudaMemcpyDeviceToHost));
      }
      return values;
    };
    int n = 3 * solver.n_coef_;
    return {solver.T10Positions(), download(solver.d_v_guess_, n),
            download(solver.d_v_prev_, n),
            download(solver.d_lambda_guess_, solver.n_constraints_)};
  }

  static void CheckPhysical(SyncedNewtonSolver& solver, GPU_FEAT10_Data& data,
                            const Eigen::MatrixXd& start,
                            const Eigen::MatrixXd& end) {
    double* old[] = {solver.d_x12_prev, solver.d_y12_prev, solver.d_z12_prev};
    for (int axis = 0; axis < 3; ++axis) {
      HANDLE_ERROR(cudaMemcpy(old[axis], start.col(axis).data(),
                              start.rows() * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    data.UpdatePositions(end.col(0), end.col(1), end.col(2));
    solver.CheckT10PhysicalStep(start);
  }

  static void CheckAcceptedSweep(const SyncedNewtonSolver& solver,
                                 const Eigen::MatrixXd& start) {
    solver.CheckT10PhysicalStep(start);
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

  static unsigned Analyses(const SyncedNewtonSolver& solver) {
    return solver.symbolic_analyses_;
  }

  static Eigen::VectorXd Direction(const SyncedNewtonSolver& solver) {
    Eigen::VectorXd dv(3 * solver.n_coef_);
    HANDLE_ERROR(cudaMemcpy(dv.data(), solver.d_delta_v_,
                            dv.size() * sizeof(double),
                            cudaMemcpyDeviceToHost));
    return dv;
  }

  static NewtonResult Read(const SyncedNewtonSolver& solver,
                           std::vector<std::vector<int>>* pattern = nullptr) {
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
    if (pattern)
      pattern->resize(n);
    for (int r = 0; r < n; ++r) {
      if (pattern)
        (*pattern)[r].assign(cols.data() + rows[r], cols.data() + rows[r + 1]);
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

  void AddTiltedUpperCube(double gap, ANCFCPUUtils::SurfaceTriMesh& upper) {
    const int upper_id = manager.LoadMesh("data/meshes/T10/cube.1.node",
                                          "data/meshes/T10/cube.1.ele");
    ASSERT_GE(upper_id, 0);
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(-.52, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(.47, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
    pose.topRightCorner<3, 1>() << .31, .07, rest.col(2).maxCoeff() + gap;
    manager.TransformMesh(upper_id, pose);
    rest  = manager.GetAllNodes();
    zero  = Eigen::VectorXd::Zero(3 * rest.rows());
    upper = ANCFCPUUtils::ExtractSurfaceTriMesh(
        rest, manager.GetAllElements(), manager.GetMeshInstance(upper_id));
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
    try {
      solver.Solve();
    } catch (const std::runtime_error& e) {
      // The one-iteration assembly probe reads the first cuDSS system even
      // when solving the full timestep needs more iterations.
      if (!contact || iterations != 1 ||
          std::string(e.what()) != "T10 contact Newton iteration limit reached")
        throw;
    }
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
    SyncedNewtonParams p{1e30, 0., 1e30, penalty, 1, 1, h, true};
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

  void CheckFreeCubeTrajectory(double newton_atol);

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

TEST_F(IpcNewton, CapsCrossingPredictorAndKeepsClearPredictor) {
  plate.col(2).setZero();
  T10IpcContact contact(surface, rest, plate, dhat, stiffness);
  const double h = .005;
  for (double speed : {-12., 1.}) {
    GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
    Initialize(data);
    SyncedNewtonSolver solver(&data, 0);
    // Admit the first feasible predictor so we can observe it directly.
    SyncedNewtonParams p{1e30, 0., 1e-8, 1., 1, 1, h, false};
    Eigen::VectorXd v = zero;
    for (int n = 0; n < rest.rows(); ++n)
      v[3 * n + 2] = speed;
    solver.Setup();
    solver.SetParameters(&p);
    solver.SetInitialVelocity(v);
    solver.SetT10Contact(&contact);
    solver.Solve();
    const auto state       = SyncedNewtonAssemblyTestAccess::State(solver);
    Eigen::MatrixXd target = rest;
    target.col(2).array() += h * speed;
    const double cap = contact.MaxStep(rest, target);
    EXPECT_NEAR(state.guess.dot(v) / v.squaredNorm(),
                speed < 0. ? .9 * cap : 1., 1e-10);
    EXPECT_EQ(cap < 1., speed < 0.);
    EXPECT_TRUE(contact.CollisionFree(rest, state.positions));
    EXPECT_GT(state.positions.col(2).minCoeff(), 0.);
    data.Destroy();
  }
}

TEST_F(IpcNewton, CapsCrossingNewtonDirectionAndAcceptsFullClearMotion) {
  plate.col(2).setConstant(-.08);
  T10IpcContact contact(surface, rest, plate, dhat, 10.);
  const double h = .02;
  for (double speed : {-7., 1.}) {
    GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
    Initialize(data);
    std::vector<int> rows, cols;
    std::vector<double> values;
    data.RetrieveMassCSRToCPU(rows, cols, values);
    ASSERT_FALSE(values.empty());
    // f = M v_target / h gives a known first Newton direction (rigid
    // translation).
    Eigen::VectorXd v = zero, load = zero;
    for (int n = 0; n < rest.rows(); ++n) {
      v[3 * n + 2] = speed;
      for (int k = rows[n]; k < rows[n + 1]; ++k)
        load[3 * n + 2] += values[k] * speed / h;
    }
    data.SetExternalForce(load);
    SyncedNewtonSolver solver(&data, 0);
    SyncedNewtonParams p{1e-8, .95, 1e-8, 1., 1, 1, h, false};
    solver.Setup();
    solver.SetParameters(&p);
    solver.SetInitialVelocity(zero);
    solver.SetT10Contact(&contact);
    solver.Solve();
    const auto state       = SyncedNewtonAssemblyTestAccess::State(solver);
    Eigen::MatrixXd target = rest;
    target.col(2).array() += h * speed;
    const double cap   = contact.MaxStep(rest, target);
    const double alpha = state.guess.dot(v) / v.squaredNorm();
    EXPECT_LT((state.guess - alpha * v).norm(), 1e-9);
    EXPECT_GT(alpha, 0.);
    EXPECT_LE(alpha, cap + 1e-10);
    if (speed < 0.) {
      EXPECT_LT(cap, 1.);
      RecordProperty("crossing_newton_step_fraction",
                     (testing::Message() << alpha).GetString());
      RecordProperty("crossing_newton_ccd_bound",
                     (testing::Message() << cap).GetString());
    } else {
      EXPECT_NEAR(alpha, 1., 1e-10);
    }
    EXPECT_TRUE(contact.CollisionFree(rest, state.positions));
    EXPECT_GT(state.positions.col(2).minCoeff() - plate(0, 2), 0.);
    EXPECT_LE(solver.LastT10TrialPotential(), -1e-4 * alpha * load.dot(v));
    data.Destroy();
  }
}

// With the barrier just outside activation at the starting point, stiffness
// does not affect the first Newton direction. An intentionally extreme value
// makes even the smallest backtracked trial cost more than the initial state.
TEST_F(IpcNewton, ExhaustedEnergySearchRollsBack) {
  plate.col(2).setConstant(-.0700000001);
  T10IpcContact contact(surface, rest, plate, dhat, 1e32);
  ASSERT_TRUE(contact.Evaluate(rest, nullptr).isZero(0.));
  GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
  Initialize(data);
  data.SetExternalForce(zero);
  SyncedNewtonSolver solver(&data, 0);
  solver.Setup();
  SyncedNewtonParams p{1e-8, 0., 1e-8, 1., 1, 10, .02, false};
  solver.SetParameters(&p);
  Eigen::VectorXd incoming = zero;
  for (int n = 0; n < rest.rows(); ++n)
    incoming[3 * n + 2] = -7.;
  solver.SetInitialVelocity(incoming);
  HANDLE_ERROR(cudaMemcpy(solver.GetVelocityGuessDevicePtr(), zero.data(),
                          zero.size() * sizeof(double),
                          cudaMemcpyHostToDevice));
  solver.SetT10Contact(&contact);
  try {
    solver.Solve();
    FAIL() << "Expected the energy search to exhaust its trials";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "T10 contact line search exhausted");
  }
  const auto restored = SyncedNewtonAssemblyTestAccess::State(solver);
  EXPECT_EQ(restored.positions, rest);
  EXPECT_EQ(restored.previous, incoming);
  EXPECT_EQ(restored.guess, zero);
  data.Destroy();
}

TEST_F(IpcNewton, FinalSweepRejectsCrossingAndIntermediateMaterialInversion) {
  plate.col(2).setZero();
  T10IpcContact contact(surface, rest, plate, dhat, stiffness);
  GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
  Initialize(data);
  SyncedNewtonSolver solver(&data, 0);
  solver.Setup();
  solver.SetT10Contact(&contact);
  auto check = [&](const Eigen::MatrixXd& end) {
    SyncedNewtonAssemblyTestAccess::CheckPhysical(solver, data, rest, end);
  };
  Eigen::MatrixXd end = rest;
  end.col(2).array() += 1.;
  EXPECT_NO_THROW(check(end));
  end.col(2).array() -= 3.;
  ASSERT_TRUE(contact.IntersectionFree(end));
  EXPECT_THROW(check(end), std::runtime_error);
  // det F(1) = 1 in both cases. The first motion inverts inside the step,
  // and the second touches a singular configuration at t = 1/2.
  for (double scale : {-2., -1.}) {
    end = rest;
    end.col(0) *= scale;
    end.col(1) /= scale;
    ASSERT_TRUE(contact.CollisionFree(rest, end));
    EXPECT_THROW(check(end), std::runtime_error);
  }
  end = rest;
  end.col(2).array() -= .15;
  ASSERT_FALSE(contact.IntersectionFree(end));
  data.UpdatePositions(end.col(0), end.col(1), end.col(2));
  SyncedNewtonParams p{1e-8, 0., 1e-8, 1., 1, 12, .005, false};
  solver.SetParameters(&p);
  EXPECT_THROW(solver.Solve(), std::runtime_error);
  EXPECT_EQ(SyncedNewtonAssemblyTestAccess::State(solver).positions, end);
  data.Destroy();
}

TEST_F(IpcNewton, FailedConstrainedStepRestoresStateAndCanBeRetried) {
  T10IpcContact contact(surface, rest, plate, dhat, stiffness);
  auto solve = [&](bool fail_first) {
    GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
    Initialize(data, true);
    SyncedNewtonSolver solver(&data, data.get_n_constraint());
    SyncedNewtonParams p{1e-7, 0., 1e-10, 1e9, 40, 20, .005, false};
    solver.Setup();
    solver.SetInitialVelocity(Eigen::VectorXd::Constant(zero.size(), -.01));
    const Eigen::VectorXd guess = Eigen::VectorXd::Constant(zero.size(), -.006);
    HANDLE_ERROR(cudaMemcpy(solver.GetVelocityGuessDevicePtr(), guess.data(),
                            guess.size() * sizeof(double),
                            cudaMemcpyHostToDevice));
    SyncedNewtonAssemblyTestAccess::SetMultiplier(solver, multiplier);
    solver.SetT10Contact(&contact);
    if (fail_first) {
      const auto before   = SyncedNewtonAssemblyTestAccess::State(solver);
      auto exhausted      = p;
      exhausted.max_outer = 1;
      solver.SetParameters(&exhausted);
      try {
        solver.Solve();
        ADD_FAILURE() << "Expected to exhaust the multiplier iterations";
      } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "T10 contact outer iteration limit reached");
      }
      const auto after = SyncedNewtonAssemblyTestAccess::State(solver);
      EXPECT_EQ(after.positions, before.positions);
      EXPECT_EQ(after.guess, before.guess);
      EXPECT_EQ(after.previous, before.previous);
      EXPECT_EQ(after.multipliers, before.multipliers);
      EXPECT_TRUE(std::isnan(solver.LastT10TrialPotential()));
    }
    solver.SetParameters(&p);
    solver.Solve();
    auto result = SyncedNewtonAssemblyTestAccess::State(solver);
    data.Destroy();
    return result;
  };
  const auto retried = solve(true);
  const auto fresh   = solve(false);
  EXPECT_LT((retried.positions - fresh.positions).norm(), 1e-10);
  EXPECT_LT((retried.guess - fresh.guess).norm(), 1e-8);
  EXPECT_LT((retried.multipliers - fresh.multipliers).norm(), 1e-4);
  EXPECT_EQ(retried.previous, retried.guess);
  EXPECT_GT((retried.multipliers - multiplier).norm(), 1.);
  RecordProperty(
      "retry_position_difference",
      (testing::Message() << (retried.positions - fresh.positions).norm())
          .GetString());
}

TEST_F(IpcNewton, LoadedBlockSettlesOnFixedPlate) {
  constexpr double initial_gap = .12, weight = 100., h = .25;
  constexpr int max_steps = 200, required_settled_steps = 10;
  plate.col(2).setConstant(rest.col(2).minCoeff() - initial_gap);
  T10IpcContact contact(surface, rest, plate, dhat, stiffness);
  ASSERT_TRUE(contact.Evaluate(rest, nullptr).isZero(0.));

  GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
  Initialize(data);
  std::vector<int> rows, columns;
  std::vector<double> mass;
  data.RetrieveMassCSRToCPU(rows, columns, mass);
  // Apply a uniform -0.1 m/s² body acceleration to the 1000 kg cube.
  Eigen::VectorXd load = zero;
  for (int node = 0; node < rest.rows(); ++node) {
    for (int k = rows[node]; k < rows[node + 1]; ++k)
      load[3 * node + 2] -= .1 * mass[k];
  }
  ASSERT_NEAR(load.sum(), -weight, 1e-10);
  data.SetExternalForce(load);

  SyncedNewtonSolver solver(&data, 0);
  SyncedNewtonParams p{1e-7, 0., 1e-8, 1., 1, 30, h, true};
  solver.Setup();
  solver.SetParameters(&p);
  solver.SetInitialVelocity(zero);
  solver.SetT10Contact(&contact);

  Eigen::MatrixXd previous = rest;
  double min_gap = initial_gap, min_det_F = 1.;
  double reaction = 0., speed = 0., window_max_speed = 0.,
         window_max_error = 0.;
  int first_active = 0, settled_steps = 0, steps = 0;
  while (steps < max_steps && settled_steps < required_settled_steps) {
    ++steps;
    SCOPED_TRACE(testing::Message() << "timestep " << steps);
    ASSERT_NO_THROW(solver.Solve());
    const auto state = SyncedNewtonAssemblyTestAccess::State(solver);
    ASSERT_TRUE(contact.CollisionFree(previous, state.positions));
    previous = state.positions;

    double gap = std::numeric_limits<double>::infinity();
    for (int node : surface.global_node_ids)
      gap = std::min(gap, state.positions(node, 2) - plate(0, 2));
    ASSERT_GT(gap, 0.);
    min_gap = std::min(min_gap, gap);

    // Solve checks the entire sweep. Also inspect the final F at every
    // material quadrature point independently of the solver's cubic check.
    std::vector<std::vector<Eigen::MatrixXd>> gradients;
    data.RetrieveDeformationGradientToCPU(gradients);
    ASSERT_EQ(gradients.size(), 6u);
    for (const auto& element : gradients) {
      ASSERT_EQ(element.size(), static_cast<size_t>(Quadrature::N_QP_T10_5));
      for (const auto& F : element) {
        const double det = F.determinant();
        ASSERT_GT(det, 0.);
        min_det_F = std::min(min_det_F, det);
      }
    }

    const Eigen::VectorXd gradient = contact.Evaluate(state.positions, nullptr);
    reaction =
        -Eigen::Map<const Eigen::Matrix3Xd>(gradient.data(), 3, rest.rows())
             .row(2)
             .sum();
    speed = Eigen::Map<const Eigen::Matrix3Xd>(state.previous.data(), 3,
                                               rest.rows())
                .colwise()
                .norm()
                .maxCoeff();
    if (steps == 1) {
      EXPECT_NEAR(gap, initial_gap - .1 * h * h, 1e-10);
      EXPECT_DOUBLE_EQ(reaction, 0.);
    }
    if (first_active == 0 && reaction > 0.) {
      first_active = steps;
      EXPECT_LT(gap, dhat);
    }
    const double error = std::abs(reaction - weight) / weight;
    if (error <= .01 && speed < 1e-4) {
      ++settled_steps;
      window_max_error = std::max(window_max_error, error);
      window_max_speed = std::max(window_max_speed, speed);
    } else {
      settled_steps    = 0;
      window_max_error = window_max_speed = 0.;
    }
  }
  data.Destroy();
  EXPECT_GT(first_active, 1);
  EXPECT_EQ(settled_steps, required_settled_steps)
      << "after " << steps << " steps, reaction = " << reaction
      << " N, max speed = " << speed << " m/s";
  RecordProperty("first_active_step", first_active);
  RecordProperty("final_step", steps);
  auto record = [](const char* name, double value) {
    RecordProperty(name, (testing::Message() << value).GetString());
  };
  record("minimum_signed_gap_m", min_gap);
  record("minimum_endpoint_det_F", min_det_F);
  record("final_reaction_N", reaction);
  record("final_max_nodal_speed_m_s", speed);
  record("settled_window_max_relative_force_error", window_max_error);
  record("settled_window_max_nodal_speed_m_s", window_max_speed);
}

TEST_F(IpcNewton, TwoBodyContactGrowsAndReusesNewtonPattern) {
  const int lower_nodes = rest.rows();
  ANCFCPUUtils::SurfaceTriMesh upper;
  ASSERT_NO_FATAL_FAILURE(AddTiltedUpperCube(.16, upper));
  const int upper_nodes = rest.rows() - lower_nodes;
  T10IpcContact contact(surface, rest, upper, .05, stiffness);
  Eigen::MatrixXd active = rest;
  active.col(2).head(lower_nodes).array() += .045;
  active.col(2).tail(upper_nodes).array() -= .090;
  std::vector<tlfea::contact::ContactEntry> entries;
  contact.Evaluate(active, &entries);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(zero.size(), zero.size());
  for (const auto& entry : entries)
    H(entry.row, entry.col) += entry.value;
  const int na = 3 * lower_nodes, nb = 3 * upper_nodes;
  const auto cross = H.topRightCorner(na, nb);
  ASSERT_GT(cross.norm(), 0.);

  GPU_FEAT10_Data data(manager.GetAllElements().rows(), rest.rows());
  Initialize(data);
  SyncedNewtonSolver solver(&data, 0);
  solver.Setup();
  solver.SetFixedSparsityPattern(true);  // Exercise numerical refactorization.
  solver.SetT10Contact(&contact);
  double worst_linear_error = 0.;
  using Pattern             = std::vector<std::vector<int>>;
  auto probe = [&](const Eigen::MatrixXd& x, double h, Pattern& pattern) {
    // Set the linearization point explicitly and perform one real cuDSS solve.
    data.UpdatePositions(x.col(0), x.col(1), x.col(2));
    solver.SetInitialVelocity(zero);
    SyncedNewtonParams p{1e-9, .1, 1e-8, 1., 1, 1, h, true};
    solver.SetParameters(&p);
    solver.Solve();
    auto system   = SyncedNewtonAssemblyTestAccess::Read(solver, &pattern);
    const auto dv = SyncedNewtonAssemblyTestAccess::Direction(solver);
    const double error =
        (system.matrix * dv + system.residual).norm() / system.residual.norm();
    EXPECT_LT(error, 1e-8);
    worst_linear_error = std::max(worst_linear_error, error);
    return system.matrix;
  };

  Pattern base_pattern, active_pattern, cleared_pattern;
  for (double h : {.002, .005}) {
    SCOPED_TRACE(h);
    const Eigen::MatrixXd base = probe(rest, h, base_pattern);
    EXPECT_TRUE(base.topRightCorner(na, nb).isZero(0.));
    EXPECT_EQ(SyncedNewtonAssemblyTestAccess::Analyses(solver),
              h == .002 ? 1u : 2u);
    const Eigen::MatrixXd K = probe(active, h, active_pattern);
    const double error =
        (K.topRightCorner(na, nb) - h * cross).norm() / (h * cross.norm());
    EXPECT_LT(error, 1e-7);
    // The two states differ by rigid translations. Subtraction also checks
    // all the on-body entries for lost FE values or duplicated contact terms.
    EXPECT_LT((K - base - h * H).norm() / (h * H.norm()), 1e-7);
    ASSERT_EQ(base_pattern.size(), active_pattern.size());
    int before_nnz = 0, after_nnz = 0;
    for (int r = 0; r < H.rows(); ++r) {
      // Compare the exact sorted union, including both symmetric entries.
      auto expected = base_pattern[r];
      for (int c = 0; c < H.cols(); ++c) {
        if (H(r, c) != 0. || H(c, r) != 0.)
          expected.push_back(c);
      }
      std::sort(expected.begin(), expected.end());
      expected.erase(std::unique(expected.begin(), expected.end()),
                     expected.end());
      EXPECT_EQ(active_pattern[r], expected);
      before_nnz += base_pattern[r].size();
      after_nnz += active_pattern[r].size();
    }
    EXPECT_EQ(SyncedNewtonAssemblyTestAccess::Analyses(solver), 2u);
    if (h == .002) {
      EXPECT_GT(after_nnz, before_nnz);
      RecordProperty("base_stored_entries", before_nnz);
      RecordProperty("active_stored_entries", after_nnz);
    }
    const Eigen::MatrixXd cleared = probe(rest, h, cleared_pattern);
    EXPECT_EQ(cleared_pattern, active_pattern);
    EXPECT_EQ(SyncedNewtonAssemblyTestAccess::Analyses(solver), 2u);
    EXPECT_TRUE(cleared.topRightCorner(na, nb).isZero(0.));
    EXPECT_LT((cleared - base).norm() / base.norm(), 1e-12);
    RecordProperty(h == .002 ? "h002_cross_error" : "h005_cross_error",
                   (testing::Message() << error).GetString());
  }

  // Start outside activation over a different triangle. The first iteration
  // binds the existing matrix; the incoming velocity activates new slots
  // during the same Solve(), while that descriptor is still live.
  Eigen::MatrixXd approach = rest;
  approach.col(0).tail(upper_nodes).array() += .5;
  approach.col(2).tail(upper_nodes).array() -= .109;
  ASSERT_TRUE(contact.Evaluate(approach, nullptr).isZero(0.));
  data.UpdatePositions(approach.col(0), approach.col(1), approach.col(2));
  Eigen::VectorXd incoming = zero;
  for (int n = lower_nodes; n < rest.rows(); ++n)
    incoming[3 * n + 2] = -.4;
  solver.SetInitialVelocity(incoming);
  HANDLE_ERROR(cudaMemcpy(solver.GetVelocityGuessDevicePtr(), zero.data(),
                          zero.size() * sizeof(double),
                          cudaMemcpyHostToDevice));
  SyncedNewtonParams p{1e-7, 0., 1e-8, 1., 1, 16, .005, true};
  solver.SetParameters(&p);
  solver.Solve();
  const auto end = SyncedNewtonAssemblyTestAccess::State(solver);
  EXPECT_GT(contact.Evaluate(end.positions, nullptr).norm(), 0.);
  EXPECT_GT(SyncedNewtonAssemblyTestAccess::Analyses(solver), 2u);
  RecordProperty(
      "analyses_after_new_triangle",
      static_cast<int>(SyncedNewtonAssemblyTestAccess::Analyses(solver)));
  RecordProperty("worst_relative_linear_residual",
                 (testing::Message() << worst_linear_error).GetString());
  data.Destroy();
}

void IpcNewton::CheckFreeCubeTrajectory(double newton_atol) {
  constexpr double initial_gap = .06, activation = .05, h = .01;
  constexpr int max_steps = 600, required_clear_steps = 5;
  const int lower_nodes = rest.rows();
  ANCFCPUUtils::SurfaceTriMesh upper;
  ASSERT_NO_FATAL_FAILURE(AddTiltedUpperCube(initial_gap, upper));
  const int n = rest.rows(), upper_nodes = n - lower_nodes;
  T10IpcContact contact(surface, rest, upper, activation, stiffness);
  const auto mesh  = tlfea::contact::MakeT10ContactMesh(surface, n, upper);
  auto surface_gap = [&](const Eigen::MatrixXd& positions) {
    const auto x = mesh.displace_vertices(positions - rest);
    ipc::NormalCollisions near;
    // Include separated configurations on either side of the active interval.
    near.build(mesh, x, 2. * initial_gap);
    return std::sqrt(
        near.compute_minimum_distance(mesh, x));  // Toolkit returns d².
  };
  double previous_gap = surface_gap(rest);
  ASSERT_NEAR(previous_gap, initial_gap, 1e-12);
  ASSERT_TRUE(contact.Evaluate(rest, nullptr).isZero(0.));

  GPU_FEAT10_Data data(manager.GetAllElements().rows(), n);
  Initialize(data);
  data.SetExternalForce(zero);
  ASSERT_EQ(data.get_n_constraint(), 0);
  std::vector<int> rows, cols;
  std::vector<double> values;
  data.RetrieveMassCSRToCPU(rows, cols, values);
  // Column b represents 1_b^T M, summed over the mass rows of body b.
  Eigen::MatrixXd mass_weights = Eigen::MatrixXd::Zero(n, 2);
  for (int r = 0; r < n; ++r) {
    for (int k = rows[r]; k < rows[r + 1]; ++k)
      mass_weights(cols[k], r < lower_nodes ? 0 : 1) += values[k];
  }
  using BodyMomenta = Eigen::Matrix<double, 3, 2>;
  auto momenta      = [&](const Eigen::VectorXd& v) -> BodyMomenta {
    return Eigen::Map<const Eigen::Matrix3Xd>(v.data(), 3, n) * mass_weights;
  };
  Eigen::VectorXd velocity = zero;
  Eigen::Map<Eigen::Matrix3Xd> v0(velocity.data(), 3, n);
  v0.row(0).setConstant(.01);
  v0.row(2).head(lower_nodes).setConstant(.025);
  v0.row(2).tail(upper_nodes).setConstant(-.025);
  const BodyMomenta p0 = momenta(velocity);
  ASSERT_LT((p0.col(0) - Eigen::Vector3d(10, 0, 25)).norm(), 1e-10);
  ASSERT_LT((p0.col(1) - Eigen::Vector3d(10, 0, -25)).norm(), 1e-10);
  const double momentum_scale = p0.colwise().norm().sum();

  SyncedNewtonSolver solver(&data, 0);
  SyncedNewtonParams params{newton_atol, 0., 1e-8, 1., 1, 30, h, true};
  solver.Setup();
  solver.SetParameters(&params);
  solver.SetFixedSparsityPattern(true);
  solver.SetInitialVelocity(velocity);
  solver.SetT10Contact(&contact);
  Eigen::MatrixXd previous              = rest;
  Eigen::Vector3d upper_impulse         = Eigen::Vector3d::Zero();
  Eigen::Vector3d upper_momentum_change = Eigen::Vector3d::Zero();
  std::string failure;
  double min_gap = initial_gap, peak_force = 0., max_imbalance = 0.,
         max_drift  = 0.;
  int first_contact = 0, last_contact = 0, clear_steps = 0, accepted_steps = 0;
  for (int step = 1; step <= max_steps && clear_steps < required_clear_steps;
       ++step) {
    SCOPED_TRACE(testing::Message() << "timestep " << step);
    try {
      solver.Solve();
    } catch (const std::runtime_error& error) {
      const auto restored = SyncedNewtonAssemblyTestAccess::State(solver);
      EXPECT_EQ(restored.positions, previous);
      failure = error.what();
      break;
    }
    accepted_steps   = step;
    const auto state = SyncedNewtonAssemblyTestAccess::State(solver);
    ASSERT_NO_THROW(
        SyncedNewtonAssemblyTestAccess::CheckAcceptedSweep(solver, previous));
    previous         = state.positions;
    const double gap = surface_gap(state.positions);
    ASSERT_TRUE(std::isfinite(gap));
    ASSERT_GT(gap, 0.);
    min_gap = std::min(min_gap, gap);

    const BodyMomenta p   = momenta(state.previous);
    upper_momentum_change = p.col(1) - p0.col(1);
    const double drift    = (p - p0).rowwise().sum().norm() / momentum_scale;
    ASSERT_LE(drift, 1e-7);
    max_drift = std::max(max_drift, drift);

    const Eigen::VectorXd gradient = contact.Evaluate(state.positions, nullptr);
    if (!gradient.isZero(0.)) {
      const Eigen::Map<const Eigen::Matrix3Xd> g(gradient.data(), 3, n);
      const Eigen::Vector3d lower_force =
          -g.leftCols(lower_nodes).rowwise().sum();
      const Eigen::Vector3d upper_force =
          -g.rightCols(upper_nodes).rowwise().sum();
      ASSERT_GT(upper_force.z(), 0.);
      upper_impulse += h * upper_force;
      const double imbalance =
          (lower_force + upper_force).norm() / upper_force.norm();
      ASSERT_LE(imbalance, 1e-10);
      max_imbalance = std::max(max_imbalance, imbalance);
      peak_force    = std::max(peak_force, upper_force.norm());
      if (first_contact == 0)
        first_contact = step;
      last_contact = step;
      clear_steps  = 0;
    } else if (last_contact > 0 && gap >= activation && gap > previous_gap) {
      ++clear_steps;
    } else {
      clear_steps = 0;
    }
    previous_gap = gap;
  }
  data.Destroy();
  RecordProperty("first_contact_step", first_contact);
  RecordProperty("last_contact_step", last_contact);
  RecordProperty("accepted_steps", accepted_steps);
  auto record = [](const char* name, double value) {
    RecordProperty(name, (testing::Message() << value).GetString());
  };
  record("newton_absolute_tolerance", newton_atol);
  record("minimum_endpoint_gap_m", min_gap);
  record("final_gap_m", previous_gap);
  record("peak_contact_force_N", peak_force);
  record("maximum_relative_force_imbalance", max_imbalance);
  record("maximum_relative_momentum_drift", max_drift);
  record("upper_vertical_impulse_N_s", upper_impulse.z());
  record("upper_vertical_momentum_change_kg_m_s", upper_momentum_change.z());
  ASSERT_TRUE(failure.empty())
      << failure << " at timestep " << accepted_steps + 1;
  EXPECT_GT(upper_momentum_change.z(), 0.);
  EXPECT_LT((upper_impulse - upper_momentum_change).norm() / momentum_scale,
            1e-7);
  EXPECT_GT(first_contact, 1);
  EXPECT_GT(peak_force, 0.);
  EXPECT_LT(min_gap, activation);
  EXPECT_EQ(clear_steps, required_clear_steps) << "final gap " << previous_gap;
}

TEST_F(IpcNewton, FreeCubesExchangeMomentumAndSeparate) {
  CheckFreeCubeTrajectory(1e-5);
}

TEST_F(IpcNewton, FreeCubesExchangeMomentumAndSeparateAtTightTolerance) {
  CheckFreeCubeTrajectory(1e-7);
}

}  // namespace

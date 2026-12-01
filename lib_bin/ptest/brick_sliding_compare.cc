// Matched scene; deliberately distinct DEME/SyncedNewton and IPC/Newton paths.
#include <cuda_runtime.h>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

#include "brick_sliding_scene.h"
#include "lib_src/collision/DemeMeshCollisionSystem.h"
#include "lib_src/solvers/FEAT10ConstraintManager.h"
#include "lib_src/solvers/IpcNewton.h"
#include "lib_src/solvers/SyncedNewton.cuh"
#include "lib_utils/cli_utils.h"
#include "lib_utils/surface_trimesh_extract.h"
#include "lib_utils/visualization_utils.h"

using namespace tlfea;
namespace {
using Clock     = std::chrono::steady_clock;
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
double Seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
Eigen::VectorXd Flatten(const Eigen::MatrixXd& x) {
  RowMatrix r = x;
  return Eigen::Map<const Eigen::VectorXd>(r.data(), r.size());
}
void Cuda(cudaError_t code) {
  if (code != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(code));
}
struct DeviceNodes {
  double* ptr = nullptr;
  explicit DeviceNodes(int n) {
    Cuda(cudaMalloc(&ptr, 3 * n * sizeof(double)));
  }
  ~DeviceNodes() {
    cudaFree(ptr);
  }
  void Update(GPU_FEAT10_Data& data, int n) {
    Cuda(cudaMemcpy(ptr, data.GetX12DevicePtr(), n * sizeof(double),
                    cudaMemcpyDeviceToDevice));
    Cuda(cudaMemcpy(ptr + n, data.GetY12DevicePtr(), n * sizeof(double),
                    cudaMemcpyDeviceToDevice));
    Cuda(cudaMemcpy(ptr + 2 * n, data.GetZ12DevicePtr(), n * sizeof(double),
                    cudaMemcpyDeviceToDevice));
  }
};
struct DataOwner {
  GPU_FEAT10_Data data;
  DataOwner(int ne, int nn) : data(ne, nn) {
    data.Initialize();
  }
  ~DataOwner() {
    data.Destroy();
  }
};
void Status(const std::string& out, bool complete, int steps, double time,
            const std::string& reason) {
  std::ofstream f(out + "/status.json");
  f << std::setprecision(17)
    << "{\"complete\":" << (complete ? "true" : "false")
    << ",\"completed_steps\":" << steps << ",\"time\":" << time
    << ",\"reason\":" << std::quoted(reason) << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  std::string out;
  bool owns_output      = false;
  int completed         = 0;
  double time           = 0;
  double completed_time = 0;
  try {
    ANCFCPUUtils::Cli cli(argv[0]);
    cli.SetDescription(
        "Existing brick/slope meshes with matched DEME or IPC solver inputs; "
        "BE, SVK, zero material damping.");
    cli.AddString("contact", "ipc", "deme | ipc");
    cli.AddString("slope", "04",
                  "01 | 02 | 03 | 03p1 | 03p2 | 03p3 | 03p4 | 04");
    cli.AddInt("constraint_type", 0,
               "0: all slope nodes fixed; 1: bottom fixed");
    cli.AddInt("steps", 600, "output intervals (0 writes initial state only)");
    cli.AddDouble("dt", 5e-4, "output interval, seconds");
    cli.AddDouble("gap", 2e-6, "shared initial clearance, metres");
    cli.AddDouble("E", 1e7, "Young modulus, Pa");
    cli.AddDouble("gravity", 9.81, "downward acceleration on brick only");
    cli.AddDouble("initial_speed", 0, "initial downhill brick speed, m/s");
    cli.AddDouble("mu_s", .2, "static friction");
    cli.AddDouble("mu_k", .2, "kinetic friction");
    cli.AddDouble("cor", 1, "DEME restitution; IPC has no matching parameter");
    cli.AddDouble("deme_stiffness", 1e8, "DEME contact E");
    cli.AddDouble("dhat", 1e-4, "IPC activation distance");
    cli.AddDouble("ipc_stiffness", 25, "IPC physical barrier stiffness");
    cli.AddDouble("eps_velocity", 1e-3, "IPC friction smoothing speed");
    cli.AddInt("max_newton", 80, "Newton iteration limit per outer iteration");
    cli.AddInt("max_outer", 20, "outer iteration limit");
    cli.AddInt("max_retries", 0,
               "IPC adaptive retries (0 for strict matched dt)");
    cli.AddDouble("atol", 1e-6, "absolute force residual tolerance");
    cli.AddDouble("rtol", 1e-12, "IPC relative force residual tolerance");
    cli.AddDouble("friction_tol", 1e-5,
                  "IPC lagged-friction convergence tolerance");
    cli.AddDouble("constraint_tol", 1e-8, "constraint tolerance");
    cli.AddBool("verbose", false,
                "IPC convergence log; DEME solver always logs");
    cli.AddInt("export_interval", 0, "VTU interval; 0 disables");
    cli.AddString("out", "output/logs/brick_sliding/results",
                  "output directory");
    std::string error;
    if (!cli.Parse(argc, argv, &error))
      throw std::invalid_argument(error);
    if (cli.HelpRequested()) {
      cli.PrintUsage(std::cout);
      return 0;
    }
    const std::string backend = cli.GetString("contact");
    const int steps           = cli.GetInt("steps"),
              ctype           = cli.GetInt("constraint_type");
    const int exports         = cli.GetInt("export_interval");
    const double dt = cli.GetDouble("dt"), E = cli.GetDouble("E");
    const double gap = cli.GetDouble("gap"), gravity = cli.GetDouble("gravity");
    const double mus = cli.GetDouble("mu_s"), muk = cli.GetDouble("mu_k");
    for (const auto* name :
         {"dt", "E", "gap", "deme_stiffness", "dhat", "ipc_stiffness",
          "eps_velocity", "atol", "rtol", "friction_tol", "constraint_tol"})
      if (!(cli.GetDouble(name) > 0) || !std::isfinite(cli.GetDouble(name)))
        throw std::invalid_argument(
            std::string("Invalid positive parameter: ") + name);
    if ((backend != "deme" && backend != "ipc") || steps < 0 || exports < 0 ||
        !std::isfinite(mus) || !std::isfinite(muk) || muk < 0 || mus < muk ||
        !std::isfinite(gravity) ||
        !std::isfinite(cli.GetDouble("initial_speed")) ||
        !std::isfinite(cli.GetDouble("cor")) || cli.GetDouble("cor") < 0 ||
        cli.GetDouble("cor") > 1 || cli.GetInt("max_newton") < 1 ||
        cli.GetInt("max_outer") < 1 || cli.GetInt("max_retries") < 0)
      throw std::invalid_argument(
          "Invalid backend, steps, iteration limit or physical parameters");
    out = cli.GetString("out");
    if (out.empty())
      throw std::invalid_argument("Empty output directory");
    std::filesystem::create_directories(out);
    if (std::filesystem::exists(out + "/steps.csv"))
      throw std::invalid_argument(
          "Output already contains steps.csv; choose a fresh --out");
    owns_output = true;
    Status(out, false, 0, 0, "initializing");
    std::ofstream config(out + "/config.txt");
    config << std::setprecision(17) << "contact=" << backend
           << "\nslope=" << cli.GetString("slope") << '\n';
    for (auto name :
         {"dt", "gap", "E", "gravity", "initial_speed", "mu_s", "mu_k", "cor",
          "deme_stiffness", "dhat", "ipc_stiffness", "eps_velocity", "atol",
          "rtol", "friction_tol", "constraint_tol"})
      config << name << '=' << cli.GetDouble(name) << '\n';
    for (auto name : {"steps", "constraint_type", "max_newton", "max_outer",
                      "max_retries", "export_interval"})
      config << name << '=' << cli.GetInt(name) << '\n';
    config << "integrator=BE\nmaterial=SVK\nmaterial_damping=0\nnu=0.3\nbrick_"
              "mass=1\nslope_density=1500\n"
              "mass_quadrature=125\nelastic_quadrature="
           << (backend == "ipc" ? 125 : 5)
           << "\nenergy_diagnostic_quadrature=125\nreference_plane_gap_is_not_"
              "deformed_mesh_distance=true\n"
              "contact_force_time="
           << (backend == "ipc" ? "end_of_step" : "start_of_step") << '\n';
    // DEME accepts environment overrides; record these in addition to CLI
    // values.
    for (const auto* key :
         {"DEME_CONTACT_E", "DEME_CONTACT_NU", "DEME_CONTACT_COR",
          "DEME_PATCH_ANGLE_DEG", "DEME_ITEM_PATCH_ANGLE_DEG",
          "DEME_FORCE_DISTRIB_K", "DEME_FORCE_SCALE", "DEME_FORCE_CLAMP"})
      if (const char* value = std::getenv(key))
        config << key << '=' << value << '\n';
    config.flush();

    const auto scene =
        ANCFPtest::MakeBrickSlidingScene(cli.GetString("slope"), ctype, gap);
    const auto& X = scene.nodes;
    const auto& T = scene.elements;
    const int n = X.rows(), b0 = scene.brick.node_offset,
              nb = scene.brick.num_nodes;
    const Eigen::Vector3d normal(-std::sin(scene.alpha), 0,
                                 std::cos(scene.alpha));
    const Eigen::Vector3d downhill(-std::cos(scene.alpha), 0,
                                   -std::sin(scene.alpha));
    const double plane =
        (X.middleRows(scene.slope.node_offset, scene.slope.num_nodes) * normal)
            .maxCoeff();
    std::cout << "Preparing " << backend << ": nodes=" << n
              << " elements=" << T.rows() << std::endl;
    DataOwner owner(T.rows(), n);
    auto& data = owner.data;
    FEAT10ConstraintManager constraints(&data);
    constraints.AddNodesToWorldCD(Eigen::Map<const Eigen::VectorXi>(
        scene.fixed_nodes.data(), scene.fixed_nodes.size()));
    constraints.Finalize();
    data.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y, Quadrature::tet5pt_z,
               Quadrature::tet5pt_weights, X.col(0), X.col(1), X.col(2), T);
    data.ApplyMaterial(SolidMaterialProperties::SVK(E, .3, 1500, 0, 0));
    data.SetDensityForElementRange(scene.brick.element_offset,
                                   scene.brick.num_elements,
                                   1.0 / scene.brick_volume);
    IpcT10Model diagnostic(
        data);  // Shared consistent mass and energy measurement.
    data.CalcConstraintData();
    data.ConvertToCSR_ConstraintJacT();
    data.BuildConstraintJacobianCSR();
    const auto& M      = diagnostic.mass();
    Eigen::VectorXd a  = Eigen::VectorXd::Zero(3 * n);
    Eigen::MatrixXd V0 = Eigen::MatrixXd::Zero(n, 3);
    for (int i = b0; i < b0 + nb; ++i) {
      a[3 * i + 2] = -gravity;
      V0.row(i)    = cli.GetDouble("initial_speed") * downhill.transpose();
    }
    const Eigen::VectorXd fgravity = M * a;
    data.SetExternalForce(fgravity);
    std::vector<Eigen::Triplet<double>> entries;
    for (int k = 0; k < M.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(M, k); it; ++it)
        if (it.row() % 3 == 0 && it.col() % 3 == 0 && it.row() / 3 >= b0 &&
            it.col() / 3 >= b0)
          entries.emplace_back(it.row() / 3 - b0, it.col() / 3 - b0,
                               it.value());
    Eigen::SparseMatrix<double> Mb(nb, nb);
    Mb.setFromTriplets(entries.begin(), entries.end());
    const Eigen::VectorXd weights = Mb * Eigen::VectorXd::Ones(nb);
    const double mass             = weights.sum();
    const Eigen::Vector3d com0 =
        X.middleRows(b0, nb).transpose() * weights / mass;
    const Eigen::MatrixXd centered0 =
        X.middleRows(b0, nb).rowwise() - com0.transpose();
    const Eigen::VectorXd all_weights = M * Eigen::VectorXd::Ones(3 * n);
    std::vector<bool> fixed(n, false);
    for (int i : scene.fixed_nodes)
      fixed[i] = true;
    std::ofstream initial(out + "/initial_state.csv");
    initial << "node,x,y,z,vx,vy,vz,mass_row_sum,fx,fy,fz,fixed\n"
            << std::setprecision(17);
    for (int i = 0; i < n; ++i)
      initial << i << ',' << X(i, 0) << ',' << X(i, 1) << ',' << X(i, 2) << ','
              << V0(i, 0) << ',' << V0(i, 1) << ',' << V0(i, 2) << ','
              << all_weights[3 * i] << ',' << fgravity[3 * i] << ','
              << fgravity[3 * i + 1] << ',' << fgravity[3 * i + 2] << ','
              << fixed[i] << '\n';
    initial.close();
    std::ofstream connectivity(out + "/elements.csv");
    for (int e = 0; e < T.rows(); ++e) {
      for (int j = 0; j < 10; ++j)
        connectivity << (j ? "," : "") << T(e, j);
      connectivity << '\n';
    }
    connectivity.close();
    config << "nodes=" << n << "\nelements=" << T.rows()
           << "\nmeasured_brick_mass=" << mass << "\nalpha=" << scene.alpha
           << '\n';
    config.close();
    const auto slope_surface =
        ANCFCPUUtils::ExtractSurfaceTriMesh(X, T, scene.slope);
    const auto brick_surface =
        ANCFCPUUtils::ExtractSurfaceTriMesh(X, T, scene.brick);
    std::unique_ptr<IpcNewtonSolver> ipc;
    std::unique_ptr<SyncedNewtonSolver> newton;
    std::unique_ptr<DemeMeshCollisionSystem> deme;
    std::unique_ptr<DeviceNodes> nodes;
    if (steps > 0 && backend == "ipc") {
      contact::Config c;
      c.dhat         = cli.GetDouble("dhat");
      c.stiffness    = cli.GetDouble("ipc_stiffness");
      c.mu_static    = mus;
      c.mu_kinetic   = muk;
      c.eps_velocity = cli.GetDouble("eps_velocity");
      auto contact   = std::make_unique<contact::IpcContact>(
          contact::Surface::FromMeshes(X, {slope_surface, brick_surface}), c);
      IpcNewtonParams p;
      p.time_step            = dt;
      p.min_time_step        = dt / 1024;
      p.max_newton           = cli.GetInt("max_newton");
      p.max_outer            = cli.GetInt("max_outer");
      p.max_retries          = cli.GetInt("max_retries");
      p.gradient_atol        = cli.GetDouble("atol");
      p.gradient_rtol        = cli.GetDouble("rtol");
      p.friction_tolerance   = cli.GetDouble("friction_tol");
      p.constraint_tolerance = cli.GetDouble("constraint_tol");
      p.verbose              = cli.GetBool("verbose");
      ipc = std::make_unique<IpcNewtonSolver>(data, std::move(contact), p);
      ipc->SetInitialVelocity(Flatten(V0));
    } else if (steps > 0) {
      newton =
          std::make_unique<SyncedNewtonSolver>(&data, data.get_n_constraint());
      newton->Setup();
      newton->SetFixedSparsityPattern(true);
      SyncedNewtonParams p = {cli.GetDouble("atol"),
                              0,
                              cli.GetDouble("constraint_tol"),
                              1e12,
                              cli.GetInt("max_outer"),
                              cli.GetInt("max_newton"),
                              dt,
                              false};
      newton->SetParameters(&p);
      newton->AnalyzeHessianSparsity();
      newton->SetInitialVelocity(Flatten(V0));
      DemeMeshCollisionBody slope, brick;
      slope.surface                  = slope_surface;
      slope.family                   = 0;
      slope.mass                     = 1500 * scene.slope_volume;
      slope.skip_self_contact_forces = (ctype == 0);
      brick.surface                  = brick_surface;
      brick.family                   = 1;
      brick.mass                     = 1;
      brick.split_into_patches       = true;
      deme = std::make_unique<DemeMeshCollisionSystem>(
          std::vector<DemeMeshCollisionBody>{slope, brick}, mus, muk,
          cli.GetDouble("deme_stiffness"), cli.GetDouble("cor"), false, dt);
      nodes = std::make_unique<DeviceNodes>(n);
      nodes->Update(data, n);
      deme->BindNodesDevicePtr(nodes->ptr, n);
    }
    std::ofstream csv(out + "/steps.csv");
    std::ofstream phases;
    if (ipc) {
      phases.open(out + "/phases.csv");
      phases
          << "step,time,accepted,total_seconds,elastic_seconds,contact_seconds,"
             "ccd_seconds,linear_seconds,assembly_seconds,other_seconds,"
             "symbolic_analyses,matrix_nonzeros,min_alpha\n"
          << std::setprecision(17);
    }
    csv << "step,time,accepted,com_x,com_y,com_z,displacement_down,"
           "displacement_normal,velocity_down,velocity_normal,omega_x,omega_y,"
           "omega_z,rotation_angle,contact_normal,contact_down,reference_plane_"
           "gap,active_min_distance,kinetic,elastic,gravity_potential,"
           "mechanical_energy,min_J,newton,outer,retries,residual,constraint_"
           "error,contacts,solve_seconds,diagnostic_seconds\n"
        << std::setprecision(17);
    auto record = [&](int step, bool accepted, const Eigen::VectorXd& v,
                      const Eigen::VectorXd& fc, int nit, int outer,
                      int retries, double residual, double constraint,
                      size_t contacts, double active_gap, double elapsed) {
      const auto start        = Clock::now();
      const Eigen::MatrixXd x = diagnostic.Positions();
      if (!x.allFinite() || !v.allFinite())
        throw std::runtime_error("Nonfinite FE state after solve");
      const Eigen::MatrixXd xb = x.middleRows(b0, nb);
      const Eigen::MatrixXd vb =
          Eigen::Map<const RowMatrix>(v.data(), n, 3).middleRows(b0, nb);
      const Eigen::Vector3d com      = xb.transpose() * weights / mass,
                            vel      = vb.transpose() * weights / mass;
      const Eigen::MatrixXd centered = xb.rowwise() - com.transpose();
      const Eigen::MatrixXd momentum = Mb * (vb.rowwise() - vel.transpose());
      Eigen::Vector3d angular        = Eigen::Vector3d::Zero();
      for (int i = 0; i < nb; ++i)
        angular += Eigen::Vector3d(centered.row(i))
                       .cross(Eigen::Vector3d(momentum.row(i)));
      const Eigen::Matrix3d C = centered.transpose() * Mb * centered;
      const Eigen::Vector3d omega =
          (C.trace() * Eigen::Matrix3d::Identity() - C).ldlt().solve(angular);
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(
          centered0.transpose() * Mb * centered,
          Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
      D(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant();
      const Eigen::Matrix3d R = svd.matrixV() * D * svd.matrixU().transpose();
      const double angle =
          std::acos(std::clamp((R.trace() - 1) / 2, -1.0, 1.0));
      const Eigen::Vector3d force = Eigen::Map<const RowMatrix>(fc.data(), n, 3)
                                        .middleRows(b0, nb)
                                        .colwise()
                                        .sum();
      const auto elastic     = diagnostic.Evaluate(x, false, false);
      const double ke        = .5 * v.dot(M * v),
                   pe        = -fgravity.dot(Flatten(x) - Flatten(X));
      const double plane_gap = (xb * normal).minCoeff() - plane;
      const bool valid = x.allFinite() && v.allFinite() && elastic.valid &&
                         elastic.min_jacobian > 0;
      accepted = accepted && valid;
      csv << step << ',' << time << ',' << accepted << ',' << com.x() << ','
          << com.y() << ',' << com.z() << ',' << (com - com0).dot(downhill)
          << ',' << (com - com0).dot(normal) << ',' << vel.dot(downhill) << ','
          << vel.dot(normal) << ',' << omega.x() << ',' << omega.y() << ','
          << omega.z() << ',' << angle << ',' << force.dot(normal) << ','
          << force.dot(downhill) << ',' << plane_gap << ',' << active_gap << ','
          << ke << ',' << elastic.energy << ',' << pe << ','
          << ke + elastic.energy + pe << ',' << elastic.min_jacobian << ','
          << nit << ',' << outer << ',' << retries << ',' << residual << ','
          << constraint << ',' << contacts << ',' << elapsed << ','
          << Seconds(start) << '\n';
      csv.flush();
      if (exports > 0 && (step == 0 || step % exports == 0))
        ANCFCPUUtils::VisualizationUtils::ExportMeshWithDisplacement(
            x, T, Flatten(x - X),
            out + "/mesh_" + std::to_string(step) + ".vtu");
      return valid;
    };
    const double inf = std::numeric_limits<double>::infinity();
    record(0, true, Flatten(V0), Eigen::VectorXd::Zero(3 * n), 0, 0, 0, 0, 0, 0,
           inf, 0);
    for (int step = 1; step <= steps; ++step) {
      const auto start      = Clock::now();
      Eigen::VectorXd force = Eigen::VectorXd::Zero(3 * n), v;
      int nit = 0, outer = 0, retries = 0;
      size_t contacts = 0;
      double residual = 0, constraint = 0, active_gap = inf;
      bool accepted = true;
      std::string reason;
      if (ipc) {
        const auto r = ipc->Advance(dt);
        accepted     = r.accepted;
        reason       = r.reason;
        v            = ipc->Velocity();
        if (r.contact_force.size() == 3 * n)
          force = r.contact_force;
        nit                    = r.newton_iterations;
        outer                  = r.outer_iterations;
        retries                = r.retries;
        residual               = r.residual;
        constraint             = r.constraint_error;
        contacts               = r.contacts;
        active_gap             = r.active_min_distance;
        time                   = ipc->time();
        const double accounted = r.elastic_seconds + r.contact_seconds +
                                 r.ccd_seconds + r.linear_seconds +
                                 r.assembly_seconds;
        phases << step << ',' << time << ',' << accepted << ','
               << r.elapsed_seconds << ',' << r.elastic_seconds << ','
               << r.contact_seconds << ',' << r.ccd_seconds << ','
               << r.linear_seconds << ',' << r.assembly_seconds << ','
               << std::max(0., r.elapsed_seconds - accounted) << ','
               << r.symbolic_analyses << ',' << r.matrix_nonzeros << ','
               << r.min_alpha << '\n';
        phases.flush();
        std::ofstream attempts(out + "/attempts.log", std::ios::app);
        for (const auto& why : r.failed_attempts)
          attempts << "step=" << step << ' ' << why << '\n';
      } else {
        nodes->Update(data, n);
        CollisionSystemInput in;
        in.d_nodes_xyz = nodes->ptr;
        in.n_nodes     = n;
        in.d_vel_xyz   = newton->GetVelocityGuessDevicePtr();
        in.dt          = dt;
        CollisionSystemParams p;
        p.friction  = muk;
        p.damping   = 0;
        p.stiffness = cli.GetDouble("deme_stiffness");
        deme->Step(in, p);
        contacts = deme->GetNumContacts();
        Cuda(cudaMemcpy(force.data(), deme->GetExternalForcesDevicePtr(),
                        3 * n * sizeof(double), cudaMemcpyDeviceToHost));
        data.SetExternalForce(fgravity + force);
        newton->Solve();
        const auto& r = newton->last_result();
        accepted      = r.converged;
        nit           = r.newton_iterations;
        outer         = r.outer_iterations;
        residual      = r.residual;
        constraint    = r.constraint_error;
        reason        = r.line_search_failed
                            ? "DEME FE line search failed"
                            : "DEME FE nonlinear solve did not converge";
        v.resize(3 * n);
        Cuda(cudaMemcpy(v.data(), newton->GetVelocityGuessDevicePtr(),
                        3 * n * sizeof(double), cudaMemcpyDeviceToHost));
        time = step * dt;  // Legacy solver advances even on failure; report it,
                           // then stop.
      }
      Cuda(cudaDeviceSynchronize());
      const double elapsed = Seconds(start);
      const bool valid =
          record(step, accepted, v, force, nit, outer, retries, residual,
                 constraint, contacts, active_gap, elapsed);
      if (!valid) {
        accepted = false;
        reason   = "Nonfinite or inverted FE state";
      }
      std::cout << "step=" << step << " time=" << time
                << " accepted=" << accepted << " contacts=" << contacts
                << " newton=" << nit << " retries=" << retries
                << " seconds=" << elapsed << std::endl;
      if (!accepted) {
        Status(out, false, completed, completed * dt, reason);
        std::cerr << "FAILED: " << reason << '\n';
        return 2;
      }
      completed      = step;
      completed_time = time;
      Status(out, false, completed, time, "running");
    }
    Status(out, true, completed, time, "completed");
    return 0;
  } catch (const std::exception& e) {
    if (owns_output)
      Status(out, false, completed, completed_time, e.what());
    std::cerr << "FAILED: " << e.what() << '\n';
    return 2;
  }
}

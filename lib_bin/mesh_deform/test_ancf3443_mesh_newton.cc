/**
 * ANCF3443 Airless Tire Demo (Newton)
 *
 * Loads a `.ancf3443mesh` shell mesh, uploads its linear constraints, and
 * drives the inner spoke nodes (hub) with a prescribed motion: the hub is
 * first lowered by --press_depth over --press_time, pressing the ring into a
 * frictionless ground plane (explicit penalty on ring nodes), then spun up to
 * 45 rpm about +Y over --ramp_time.
 *
 * Example (from the repo root):
 *   bazel run //lib_bin/mesh_deform:test_ancf3443_mesh_newton -- \
 *     --mesh=$PWD/data/meshes/ANCF3443/airless_tire.ancf3443mesh \
 *     --steps=2000 --vtu
 */

#include <cuda_runtime.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../../lib_src/elements/ANCF3443Data.cuh"
#include "../../lib_src/solvers/SyncedNewton.cuh"
#include "../../lib_utils/cli_utils.h"
#include "../../lib_utils/mesh_utils.h"
#include "../../lib_utils/quadrature_utils.h"
#include "../../lib_utils/visualization_utils.h"

namespace {

constexpr double kE    = 1e8;
constexpr double kNu   = 0.33;
constexpr double kRho0 = 2000;

// Kelvin-Voigt damping coefficients used in `compute_p()` for viscous stress.
// Empirical demo values; increase for more numerical stabilization.
constexpr double kEtaDamp    = 5e4;
constexpr double kLambdaDamp = 5e4;

constexpr int kVtuEvery          = 5;
constexpr const char* kVtuPrefix = "ancf3443_mesh";

struct Options {
  std::string mesh_path;
  int steps      = 10;
  double dt      = 1e-3;
  bool write_vtu = false;

  // Frictionless ground contact (penalty) on ring nodes only, evaluated at
  // the start of each step (explicit):
  //   fz = min(k * (ground_z - z), fz_max)   when z < ground_z
  // Being explicit, it chatters step to step if k is too high for the node
  // mass (e.g. k = 5e4 at thickness_scale = 0.25).
  bool apply_load_below_z = true;
  double load_below_z     = -0.25;  // ground plane z (ring bottom at rest)
  double load_fz          = 5e4;    // contact stiffness k (N/m) per node
  double contact_fz_max = 2e4;  // clamp per-node force (N), <=0 disables clamp

  // Hub motion: lower by press_depth over press_time, then spin up.
  double press_depth     = 0.01;  // m
  double press_time      = 0.2;   // s
  double ramp_time       = 0.5;   // hub spin-up time (s), starts at press_time
  double thickness_scale = 0.5;   // multiplies mesh shell thickness
  double eta_damp        = kEtaDamp;
  double lambda_damp     = kLambdaDamp;
  int stats_every        = 50;  // print contact stats every N steps
  // Kelvin-Voigt position tangent in the Newton matrix: 0 = left out,
  // 1 = exact (non-symmetric, LU), 2 = symmetric part (Cholesky).
  int visc_tangent = 0;
  std::string fd_check_steps;  // debug: steps for the Newton-matrix FD check

  // Legacy flags kept for compatibility (ignored for ground-contact mode).
  bool load_per_node = true;
  double load_fx     = 0.0;
  double load_fy     = 0.0;
};

double RadiusXZ(const ANCFCPUUtils::ANCF3443Mesh& mesh, int node_id) {
  const double x = mesh.x12(4 * node_id + 0);
  const double z = mesh.z12(4 * node_id + 0);
  return std::hypot(x, z);
}

double Smoothstep01(double s) {
  const double x = std::clamp(s, 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}

void RotateAboutY(double theta, double& x, double& y, double& z) {
  const double c  = std::cos(theta);
  const double sn = std::sin(theta);
  const double x0 = x;
  const double z0 = z;
  x               = c * x0 + sn * z0;
  // y unchanged
  z = -sn * x0 + c * z0;
}

struct ContactStats {
  int nodes        = 0;
  double total_fz  = 0.0;
  double max_pen   = 0.0;
};

ContactStats ApplyGroundContactRing(Eigen::VectorXd& f_ext,
                                    const ANCFCPUUtils::ANCF3443Mesh& mesh,
                                    const Eigen::VectorXd& z12, double ground_z,
                                    double k, double fz_max) {
  ContactStats stats;
  if (static_cast<int>(mesh.node_family.size()) != mesh.n_nodes) {
    return stats;
  }
  for (int nid = 0; nid < mesh.n_nodes; ++nid) {
    if (mesh.node_family[static_cast<size_t>(nid)] != "R") {
      continue;
    }
    const int coef = nid * 4;  // position coefficient
    const double z = z12(coef);
    if (z >= ground_z) {
      continue;
    }
    const double pen = ground_z - z;
    double fz        = k * pen;
    if (fz_max > 0.0) {
      fz = std::min(fz, fz_max);
    }
    f_ext(coef * 3 + 2) += fz;
    stats.nodes += 1;
    stats.total_fz += fz;
    stats.max_pen = std::max(stats.max_pen, pen);
  }
  return stats;
}

std::vector<int> FindInnerSpokeNodes(const ANCFCPUUtils::ANCF3443Mesh& mesh) {
  if (static_cast<int>(mesh.node_family.size()) != mesh.n_nodes) {
    return {};
  }

  double r_min = std::numeric_limits<double>::infinity();
  for (int nid = 0; nid < mesh.n_nodes; ++nid) {
    if (mesh.node_family[static_cast<size_t>(nid)] != "S") {
      continue;
    }
    r_min = std::min(r_min, RadiusXZ(mesh, nid));
  }
  if (!std::isfinite(r_min)) {
    return {};
  }

  const double tol = std::max(1e-12, 1e-8 * std::max(1.0, r_min));
  std::vector<int> nodes;
  nodes.reserve(static_cast<size_t>(mesh.n_nodes));
  for (int nid = 0; nid < mesh.n_nodes; ++nid) {
    if (mesh.node_family[static_cast<size_t>(nid)] != "S") {
      continue;
    }
    const double r = RadiusXZ(mesh, nid);
    if ((r - r_min) > tol) {
      continue;
    }
    nodes.push_back(nid);
  }

  std::cout << "Hub nodes (inner spoke nodes): r_min=" << r_min
            << " tol=" << tol << " nodes=" << nodes.size() << std::endl;
  return nodes;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  ANCFCPUUtils::Cli cli(argv[0]);
  cli.SetDescription(
      "ANCF3443 airless tire demo: hub rotation (prescribed) + optional ground "
      "contact on ring nodes.");
  cli.AddString("mesh", "", "path to .ancf3443mesh (required)");
  cli.AddInt("steps", opt.steps, "number of Solve() calls");
  cli.AddDouble("dt", opt.dt, "time step");
  cli.AddBool("vtu", opt.write_vtu,
              "write VTU meshes to output/ancf3443_mesh/ (every 5 steps)");

  cli.AddBool("apply_load_below_z", opt.apply_load_below_z,
              "enable ground contact on ring nodes");
  cli.AddDouble("load_below_z", opt.load_below_z, "ground plane z");
  cli.AddDouble("load_fz", opt.load_fz,
                "contact stiffness K (N/m) per ring node");
  cli.AddDouble("contact_fz_max", opt.contact_fz_max,
                "clamp per-node contact force (N); <=0 disables clamp");
  cli.AddDouble("press_depth", opt.press_depth,
                "hub lowering (m) that presses the tire into the ground");
  cli.AddDouble("press_time", opt.press_time,
                "time (s) to lower the hub; spin-up starts afterwards");
  cli.AddInt("stats_every", opt.stats_every,
             "print contact stats every N steps (<=0 disables)");
  cli.AddDouble("ramp_time", opt.ramp_time,
                "hub spin-up time (s) to the target angular speed");
  cli.AddDouble("thickness_scale", opt.thickness_scale,
                "multiplier on the mesh shell thickness");
  cli.AddDouble("eta_damp", opt.eta_damp, "Kelvin-Voigt damping eta (Pa*s)");
  cli.AddDouble("lambda_damp", opt.lambda_damp,
                "Kelvin-Voigt damping lambda (Pa*s)");
  cli.AddInt("visc_tangent", opt.visc_tangent,
             "Kelvin-Voigt position tangent: 0 = off, 1 = exact (LU), "
             "2 = symmetric part (Cholesky)");
  cli.AddString("fd_check_steps", opt.fd_check_steps,
                "debug: comma-separated steps for a finite-difference check "
                "of the Newton matrix");

  // Legacy options (kept for backwards compatibility; ignored).
  cli.AddBool("load_per_node", opt.load_per_node,
              "(legacy; ignored) previously selected force interpretation");
  cli.AddDouble("load_fx", opt.load_fx, "(legacy; ignored)");
  cli.AddDouble("load_fy", opt.load_fy, "(legacy; ignored)");

  std::string cli_err;
  if (!cli.Parse(argc, argv, &cli_err) || cli.HelpRequested()) {
    if (!cli_err.empty()) {
      std::cerr << cli_err << "\n\n";
    }
    cli.PrintUsage(std::cout);
    return cli.HelpRequested() ? 0 : 1;
  }

  opt.mesh_path          = cli.GetString("mesh");
  opt.steps              = cli.GetInt("steps");
  opt.dt                 = cli.GetDouble("dt");
  opt.write_vtu          = cli.GetBool("vtu");
  opt.apply_load_below_z = cli.GetBool("apply_load_below_z");
  opt.load_below_z       = cli.GetDouble("load_below_z");
  opt.load_fz            = cli.GetDouble("load_fz");
  opt.contact_fz_max     = cli.GetDouble("contact_fz_max");
  opt.press_depth        = cli.GetDouble("press_depth");
  opt.press_time         = cli.GetDouble("press_time");
  opt.stats_every        = cli.GetInt("stats_every");
  opt.ramp_time          = cli.GetDouble("ramp_time");
  opt.thickness_scale    = cli.GetDouble("thickness_scale");
  opt.eta_damp           = cli.GetDouble("eta_damp");
  opt.lambda_damp        = cli.GetDouble("lambda_damp");
  opt.visc_tangent       = cli.GetInt("visc_tangent");
  opt.fd_check_steps     = cli.GetString("fd_check_steps");

  opt.load_per_node = cli.GetBool("load_per_node");
  opt.load_fx       = cli.GetDouble("load_fx");
  opt.load_fy       = cli.GetDouble("load_fy");

  if (opt.mesh_path.empty()) {
    std::cerr << "--mesh is required\n";
    return 2;
  }
  if (!std::filesystem::exists(opt.mesh_path)) {
    std::cerr << "Mesh file not found: " << opt.mesh_path << "\n";
    return 2;
  }
  if (opt.steps <= 0) {
    std::cerr << "Invalid --steps (must be > 0): " << opt.steps << "\n";
    return 2;
  }
  if (!(opt.dt > 0.0)) {
    std::cerr << "Invalid --dt (must be > 0): " << opt.dt << "\n";
    return 2;
  }
  if (opt.visc_tangent < 0 || opt.visc_tangent > 2) {
    std::cerr << "Invalid --visc_tangent (must be 0, 1 or 2)\n";
    return 2;
  }
  std::vector<int> fd_steps;
  {
    std::stringstream ss(opt.fd_check_steps);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) {
        fd_steps.push_back(std::stoi(tok));
      }
    }
  }
  if (!(opt.ramp_time > 0.0) || !(opt.thickness_scale > 0.0) ||
      !(opt.press_time > 0.0)) {
    std::cerr << "--ramp_time, --press_time and --thickness_scale must be > 0\n";
    return 2;
  }

  ANCFCPUUtils::ANCF3443Mesh mesh;
  std::string err;
  if (!ANCFCPUUtils::ReadANCF3443MeshFromFile(opt.mesh_path, mesh, &err)) {
    std::cerr << err << "\n";
    return 2;
  }

  if (opt.write_vtu) {
    std::filesystem::create_directories("output/ancf3443_mesh");
  }

  std::cout << "ANCF3443 mesh: mesh=" << opt.mesh_path
            << " nodes=" << mesh.n_nodes << " elements=" << mesh.n_elements
            << " coef=" << (4 * mesh.n_nodes)
            << " constraints(from mesh)=" << mesh.constraints.NumRows()
            << " steps=" << opt.steps << " dt=" << opt.dt
            << " contact=" << opt.apply_load_below_z
            << " ground_z=" << opt.load_below_z << " k=" << opt.load_fz
            << " press_depth=" << opt.press_depth
            << " press_time=" << opt.press_time
            << " ramp_time=" << opt.ramp_time
            << " thickness_scale=" << opt.thickness_scale
            << " eta_damp=" << opt.eta_damp
            << " lambda_damp=" << opt.lambda_damp
            << " visc_tangent=" << opt.visc_tangent << std::endl;

  Eigen::VectorXd element_H_scaled = mesh.element_H;
  if (element_H_scaled.size() > 0) {
    element_H_scaled *= opt.thickness_scale;
  }

  GPU_ANCF3443_Data data(mesh.n_nodes, mesh.n_elements);
  data.Initialize();

  data.Setup(mesh.element_L, mesh.element_W, element_H_scaled,
             Quadrature::gauss_xi_m_7, Quadrature::gauss_eta_m_7,
             Quadrature::gauss_zeta_m_3, Quadrature::gauss_xi_4,
             Quadrature::gauss_eta_4, Quadrature::gauss_zeta_3,
             Quadrature::weight_xi_m_7, Quadrature::weight_eta_m_7,
             Quadrature::weight_zeta_m_3, Quadrature::weight_xi_4,
             Quadrature::weight_eta_4, Quadrature::weight_zeta_3, mesh.x12,
             mesh.y12, mesh.z12, mesh.element_connectivity);

  data.SetDensity(kRho0);
  data.SetDamping(opt.eta_damp, opt.lambda_damp);
  data.SetViscTangentMode(opt.visc_tangent);
  data.SetSVK(kE, kNu);

  const int n_coef = 4 * mesh.n_nodes;
  const int n_dofs = n_coef * 3;

  std::unique_ptr<ANCFCPUUtils::LinearConstraintBuilder> builder;
  if (mesh.constraints.Empty()) {
    builder = std::make_unique<ANCFCPUUtils::LinearConstraintBuilder>(n_dofs);
  } else {
    builder = std::make_unique<ANCFCPUUtils::LinearConstraintBuilder>(
        n_dofs, mesh.constraints);
  }

  const std::vector<int> hub_nodes = FindInnerSpokeNodes(mesh);
  const int hub_row0               = builder->num_rows();
  std::vector<int> hub_coef_indices;
  hub_coef_indices.reserve(static_cast<size_t>(hub_nodes.size()) * 4);
  for (int nid : hub_nodes) {
    for (int slot = 0; slot < 4; ++slot) {
      const int coef = 4 * nid + slot;
      hub_coef_indices.push_back(coef);
      ANCFCPUUtils::AppendANCF3243FixedCoefficient(*builder, coef, mesh.x12,
                                                   mesh.y12, mesh.z12);
    }
  }
  std::cout << "Hub prescribed rotation: coef_fixed=" << hub_coef_indices.size()
            << " rows=" << (3 * hub_coef_indices.size()) << std::endl;
  const ANCFCPUUtils::LinearConstraintCSR all_constraints = builder->ToCSR();
  data.SetLinearConstraintsCSR(all_constraints.offsets, all_constraints.columns,
                               all_constraints.values, all_constraints.rhs);

  data.CalcDsDuPre();
  data.CalcMassMatrix();
  data.CalcConstraintData();
  {
    Eigen::VectorXd c;
    data.RetrieveConstraintDataToCPU(c);
    double linf = 0.0;
    for (int i = 0; i < c.size(); ++i) {
      linf = std::max(linf, std::abs(c(i)));
    }
    std::cout << "Constraint residual: rows=" << c.size()
              << " ||c||_2=" << c.norm() << " ||c||_inf=" << linf << std::endl;
  }
  data.CalcP();
  data.CalcInternalForce();

  auto want_vtu = [&](int step) {
    return opt.write_vtu && (step % kVtuEvery) == 0;
  };

  auto write_vtu = [&](int step, const Eigen::VectorXd& x12,
                       const Eigen::VectorXd& y12, const Eigen::VectorXd& z12) {
    std::ostringstream oss;
    oss << "output/ancf3443_mesh/" << kVtuPrefix << "_" << std::setw(6)
        << std::setfill('0') << step << ".vtu";
    double thickness = 0.0;
    if (element_H_scaled.size() > 0) {
      thickness = element_H_scaled.maxCoeff();
    }
    if (!(thickness > 0.0)) {
      thickness = 1e-3;
    }
    data.ComputeVonMises();
    Eigen::VectorXd vm;
    data.RetrieveVonMisesToCPU(vm);
    ANCFCPUUtils::VisualizationUtils::ExportANCF3443ToVTU(
        x12, y12, z12, mesh.element_connectivity, thickness, oss.str(), &vm);
  };

  // Note: very large rho can make the KKT/Hessian ill-conditioned and trigger
  // NaNs/overflow. Start moderate and increase only if needed.
  SyncedNewtonParams params = {1e-4, 0.0, 1e-6, 1e12, 10, 10, opt.dt, false};
  SyncedNewtonSolver solver(&data, data.get_n_constraint());
  solver.Setup();
  solver.SetParameters(&params);

  Eigen::VectorXd rhs_base = all_constraints.rhs;
  Eigen::VectorXd rhs      = rhs_base;

  constexpr double kOmegaTarget = 1.5 * 3.14159265358979323846;  // 45 rpm
  double theta                  = 0.0;

  if (opt.write_vtu) {
    Eigen::VectorXd x12, y12, z12;
    data.RetrievePositionToCPU(x12, y12, z12);
    write_vtu(0, x12, y12, z12);
  }

  for (int step = 0; step < opt.steps; ++step) {
    Eigen::VectorXd x12, y12, z12;
    data.RetrievePositionToCPU(x12, y12, z12);

    Eigen::VectorXd h_f_ext(4 * mesh.n_nodes * 3);
    h_f_ext.setZero();
    if (opt.apply_load_below_z) {
      const ContactStats cs =
          ApplyGroundContactRing(h_f_ext, mesh, z12, opt.load_below_z,
                                 opt.load_fz, opt.contact_fz_max);
      if (opt.stats_every > 0 && step % opt.stats_every == 0) {
        std::cout << "[contact] step=" << step << " t=" << step * opt.dt
                  << " nodes=" << cs.nodes << " Fz=" << cs.total_fz
                  << " N max_pen=" << cs.max_pen * 1e3 << " mm" << std::endl;
      }
    }
    data.SetExternalForce(h_f_ext);

    // Prescribed hub motion: lower the hub by press_depth over press_time,
    // then spin up about +Y over ramp_time.
    const double t_mid  = (static_cast<double>(step) + 0.5) * opt.dt;
    const double t_end  = (static_cast<double>(step) + 1.0) * opt.dt;
    const double omega  = kOmegaTarget * Smoothstep01((t_mid - opt.press_time) /
                                                      opt.ramp_time);
    const double z_hub  = -opt.press_depth * Smoothstep01(t_end / opt.press_time);
    theta += omega * opt.dt;
    if (!hub_coef_indices.empty()) {
      rhs = rhs_base;
      for (size_t i = 0; i < hub_coef_indices.size(); ++i) {
        const int coef = hub_coef_indices[i];
        double x       = mesh.x12(coef);
        double y       = mesh.y12(coef);
        double z       = mesh.z12(coef);
        RotateAboutY(theta, x, y, z);
        const int row0 = hub_row0 + static_cast<int>(3 * i);
        rhs(row0 + 0)  = x;
        rhs(row0 + 1)  = y;
        // Translation moves the position coefficient only, not the gradients.
        rhs(row0 + 2) = (coef % 4 == 0) ? z + z_hub : z;
      }
      data.UpdateLinearConstraintRHS(rhs);
    }

    const bool fd_check =
        std::find(fd_steps.begin(), fd_steps.end(), step) != fd_steps.end();
    solver.SetFDCheck(fd_check);
    solver.Solve();
    const int out_step = step + 1;
    if (want_vtu(out_step)) {
      data.RetrievePositionToCPU(x12, y12, z12);
      write_vtu(out_step, x12, y12, z12);
    }
  }

  data.Destroy();
  return 0;
}

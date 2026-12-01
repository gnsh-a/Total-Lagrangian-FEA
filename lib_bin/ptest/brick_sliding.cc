// use only constraint type 0 for now:
// ./bazel-bin/lib_bin/ptest/brick_sliding --slope=04 --constraint_type=0 --E=5e6

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>
#include <string_view>

#include "brick_sliding_scene.h"
#include "rigid_equivalent_utils.h"

#include "../../lib_src/collision/DemeMeshCollisionSystem.h"
#include "../../lib_src/solvers/FEAT10ConstraintManager.h"
#include "../../lib_src/elements/FEAT10Data.cuh"
#include "../../lib_src/solvers/SyncedNewton.cuh"
#include "../../lib_utils/cpu_utils.h"
#include "../../lib_utils/cli_utils.h"
#include "../../lib_utils/mesh_manager.h"
#include "../../lib_utils/quadrature_utils.h"
#include "../../lib_utils/surface_trimesh_extract.h"
#include "../../lib_utils/visualization_utils.h"

using ANCFCPUUtils::VisualizationUtils;

static void CheckCublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "cuBLAS error (" << what << "): status=" << int(status)
              << "\n";
    std::exit(1);
  }
}

static int RunBrickSliding(int argc, char** argv) {
  std::cout << "========================================" << std::endl;
  std::cout << "Brick Sliding Simulation" << std::endl;
  std::cout << "========================================" << std::endl;

  const double gravity = -9.81;
  const double dt      = 5e-4;

  const double contact_cor_default      = 0.0;
  const double contact_mu_s_default     = 0.25;
  const double contact_mu_k_default     = 0.2;
  const double contact_stiffness        = 1e8;
  const bool enable_self_collision      = false;
  const double init_clearance           = 2e-6;
  const double brick_mass_kg            = 1.0;
  const double slope_rho0               = 1500.0;

  std::string slope_key        = "02";
  int constraint_type          = 0;
  double young_E               = 1e7;
  double material_damping      = 2e4;
  bool strict_convergence      = false;
  double contact_cor          = contact_cor_default;
  double contact_mu_s         = contact_mu_s_default;
  double contact_mu_k         = contact_mu_k_default;
  int max_steps               = 600;
  int export_interval         = 10;
  std::string out_suffix;
  std::string rigid_equiv_csv;
  int rigid_equiv_interval = 1;
  bool rigid_equiv_enabled = false;

  const bool has_flag_args =
      (argc > 1 && argv[1] &&
       (std::string_view(argv[1]) == "--help" ||
        std::string_view(argv[1]) == "-h" ||
        std::string_view(argv[1]).rfind("--", 0) == 0));
  if (has_flag_args) {
    ANCFCPUUtils::Cli cli(argv[0] ? argv[0] : "brick_sliding");
    cli.SetDescription("Brick sliding on a fixed slope (DEME mesh-mesh contact coupled to FE)."
                       );
    cli.AddString("slope", "02",
                  "slope selection: 1|2|3|4|01|02|03|04|03p1|03p2|03p3|03p4");
    cli.AddInt("constraint_type", constraint_type,
               "0: fix all slope nodes, 1: fix bottom face nodes only");
    cli.AddDouble("E", young_E, "Young's modulus (Pa)");
    cli.AddDouble("material_damping", material_damping,
                  "both Kelvin-Voigt damping coefficients (DEME only)");
    cli.AddBool("strict_convergence", false,
                "record solve status and stop on unconverged/nonfinite steps");
    cli.AddDouble("cor", contact_cor_default,
                  "contact restitution (CoR), range [0, 1]");
    cli.AddDouble("mu_s", contact_mu_s_default, "contact static friction mu_s");
    cli.AddDouble("mu_k", contact_mu_k_default, "contact kinetic friction mu_k");
    cli.AddInt("steps", max_steps, "max simulation steps");
    cli.AddInt("export_interval", export_interval,
               "VTK export interval (0 disables)");
    cli.AddString("out_suffix", "", "suffix appended to output folder name");
    cli.AddOptionalString(
        "rigid_equiv_csv", "",
        "Write rigid-equivalent motion (CoM, v_com, omega) to CSV under output_dir "
        "(optional value is filename; default rigid_equiv.csv)");
    cli.AddInt("rigid_equiv_interval", rigid_equiv_interval,
               "Steps between rigid-equivalent CSV rows (>= 1)");

    std::string err;
    if (!cli.Parse(argc, argv, &err) || cli.HelpRequested()) {
      if (!err.empty()) std::cerr << "Error: " << err << "\n\n";
      cli.PrintUsage(std::cerr);
      return cli.HelpRequested() ? 0 : 1;
    }

    slope_key       = cli.GetString("slope");
    constraint_type = cli.GetInt("constraint_type");
    young_E         = cli.GetDouble("E");
    material_damping = cli.GetDouble("material_damping");
    strict_convergence = cli.GetBool("strict_convergence");
    contact_cor     = cli.GetDouble("cor");
    contact_mu_s    = cli.GetDouble("mu_s");
    contact_mu_k    = cli.GetDouble("mu_k");
    max_steps       = cli.GetInt("steps");
    export_interval = cli.GetInt("export_interval");
    out_suffix      = cli.GetString("out_suffix");
    rigid_equiv_enabled = cli.IsSet("rigid_equiv_csv");
    rigid_equiv_csv = cli.GetString("rigid_equiv_csv");
    rigid_equiv_interval = cli.GetInt("rigid_equiv_interval");
  }

  if (contact_cor < 0.0 || contact_cor > 1.0) {
    std::cerr << "Invalid --cor: " << contact_cor << " (expected in [0,1])"
              << std::endl;
    return 1;
  }
  if (contact_mu_s < 0.0 || contact_mu_k < 0.0) {
    std::cerr << "Invalid friction: mu_s=" << contact_mu_s
              << ", mu_k=" << contact_mu_k << " (expected >= 0)"
              << std::endl;
    return 1;
  }
  if (out_suffix.find('/') != std::string::npos ||
      out_suffix.find('\\') != std::string::npos) {
    std::cerr << "Invalid --out_suffix: " << out_suffix
              << " (must not contain path separators)" << std::endl;
    return 1;
  }
  if (rigid_equiv_interval < 1) {
    std::cerr << "Invalid --rigid_equiv_interval: " << rigid_equiv_interval
              << " (expected >= 1)" << std::endl;
    return 1;
  }

  if (constraint_type != 0 && constraint_type != 1) {
    std::cerr << "Invalid --constraint_type: " << constraint_type
              << " (expected 0 or 1)" << std::endl;
    return 1;
  }
  if (!std::isfinite(material_damping) || material_damping < 0)
    throw std::invalid_argument("Invalid material damping");
  if (young_E <= 0.0) {
    std::cerr << "Invalid --E: " << young_E << " (expected > 0)" << std::endl;
    return 1;
  }

  const double alpha = ANCFPtest::BrickSlopeAngle(slope_key);

  std::string output_dir = "output/brick_sliding";
  if (!out_suffix.empty()) {
    output_dir += "_" + out_suffix;
  }
  output_dir += "_s" + slope_key;
  output_dir += "_ctype" + std::to_string(constraint_type);
  {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(0) << young_E;
    std::string tag = oss.str();
    const size_t pos_e = tag.find('e');
    if (pos_e != std::string::npos && pos_e + 1 < tag.size()) {
      if (tag[pos_e + 1] == '+') {
        tag.erase(pos_e + 1, 1);
      }
      size_t exp_pos = pos_e + 1;
      if (tag[exp_pos] == '-') {
        exp_pos++;
      }
      while (exp_pos + 1 < tag.size() && tag[exp_pos] == '0') {
        tag.erase(exp_pos, 1);
      }
    }
    output_dir += "_E" + tag;
  }
  std::filesystem::create_directories(output_dir);

  std::unique_ptr<ANCFPtest::RigidEquivalentCsvLogger> rigid_logger;
  if (rigid_equiv_enabled) {
    std::string csv_name =
        rigid_equiv_csv.empty() ? "rigid_equiv.csv" : rigid_equiv_csv;
    if (csv_name.find('/') != std::string::npos ||
        csv_name.find('\\') != std::string::npos) {
      std::cerr << "Invalid --rigid_equiv_csv: " << csv_name
                << " (must not contain path separators)" << std::endl;
      return 1;
    }
    rigid_logger = std::make_unique<ANCFPtest::RigidEquivalentCsvLogger>(
        output_dir + "/" + csv_name);
    if (!rigid_logger->ok()) {
      rigid_logger.reset();
    }
  }

  const auto scene = ANCFPtest::MakeBrickSlidingScene(
      slope_key, constraint_type, init_clearance);
  const auto& inst_slope = scene.slope;
  const auto& inst_brick = scene.brick;
  const auto& initial_nodes = scene.nodes;
  const auto& elements = scene.elements;
  const double brick_rho0 = brick_mass_kg / scene.brick_volume;
  const double slope_mass_kg = slope_rho0 * scene.slope_volume;
  const int n_nodes = initial_nodes.rows();
  const int n_elems = elements.rows();
  std::cout << "Loaded meshes:" << std::endl;
  std::cout << "  Slope: " << inst_slope.num_nodes << " nodes, "
            << inst_slope.num_elements << " elements" << std::endl;
  std::cout << "  Brick: " << inst_brick.num_nodes << " nodes, "
            << inst_brick.num_elements << " elements" << std::endl;
  std::cout << "Slope: " << slope_key << std::endl;
  std::cout << "Slope alpha (rad): " << alpha << std::endl;
  std::cout << "Contact CoR: " << contact_cor << std::endl;
  std::cout << "Contact mu_s: " << contact_mu_s << std::endl;
  std::cout << "Contact mu_k: " << contact_mu_k << std::endl;
  std::cout << "Max steps: " << max_steps << std::endl;
  std::cout << "Export interval: " << export_interval << std::endl;
  std::cout << "Brick volume: " << std::setprecision(15) << scene.brick_volume
            << " m^3" << std::endl;
  std::cout << "Brick rho0: " << brick_rho0 << " kg/m^3" << std::endl;
  std::cout << "Material damping: " << material_damping << std::endl;

  GPU_FEAT10_Data gpu_t10_data(n_elems, n_nodes);
  gpu_t10_data.Initialize();

  Eigen::VectorXd h_x12(n_nodes), h_y12(n_nodes), h_z12(n_nodes);
  for (int i = 0; i < n_nodes; i++) {
    h_x12(i) = initial_nodes(i, 0);
    h_y12(i) = initial_nodes(i, 1);
    h_z12(i) = initial_nodes(i, 2);
  }

  const auto& fixed_node_indices = scene.fixed_nodes;
  Eigen::VectorXi h_fixed_nodes(fixed_node_indices.size());
  for (size_t i = 0; i < fixed_node_indices.size(); ++i) {
    h_fixed_nodes(i) = fixed_node_indices[i];
  }
  FEAT10ConstraintManager constraint_manager(&gpu_t10_data);
  constraint_manager.AddNodesToWorldCD(h_fixed_nodes);
  constraint_manager.Finalize();

  const Eigen::VectorXd& tet5pt_x       = Quadrature::tet5pt_x;
  const Eigen::VectorXd& tet5pt_y       = Quadrature::tet5pt_y;
  const Eigen::VectorXd& tet5pt_z       = Quadrature::tet5pt_z;
  const Eigen::VectorXd& tet5pt_weights = Quadrature::tet5pt_weights;

  gpu_t10_data.Setup(tet5pt_x, tet5pt_y, tet5pt_z, tet5pt_weights, h_x12, h_y12,
                     h_z12, elements);

  const SolidMaterialProperties mat_default =
      SolidMaterialProperties::SVK(young_E, 0.3, slope_rho0,
                                   material_damping, material_damping);
  gpu_t10_data.ApplyMaterial(mat_default);

  gpu_t10_data.SetDensityForElementRange(inst_slope.element_offset,
                                        inst_slope.num_elements, slope_rho0);
  gpu_t10_data.SetDensityForElementRange(inst_brick.element_offset,
                                        inst_brick.num_elements, brick_rho0);

  gpu_t10_data.CalcDnDuPre();
  gpu_t10_data.CalcMassMatrix();
  gpu_t10_data.CalcConstraintData();
  gpu_t10_data.ConvertToCSR_ConstraintJacT();
  gpu_t10_data.BuildConstraintJacobianCSR();

  Eigen::VectorXd lumped_mass(n_nodes);
  lumped_mass.setZero();
  {
    std::vector<int> offsets;
    std::vector<int> columns;
    std::vector<double> values;
    gpu_t10_data.RetrieveMassCSRToCPU(offsets, columns, values);
    if (static_cast<int>(offsets.size()) == n_nodes + 1) {
      for (int i = 0; i < n_nodes; ++i) {
        double sum = 0.0;
        for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
          sum += values[k];
        }
        lumped_mass(i) = sum;
      }
    } else {
      lumped_mass.setOnes();
    }
  }

  SyncedNewtonParams params = {1e-6, 0.0, 1e-6, 1e12, 3, 10, dt, false};
  SyncedNewtonSolver solver(&gpu_t10_data, gpu_t10_data.get_n_constraint());
  solver.Setup();
  // The global Hessian CSR structure does not change across time steps here
  // (penalty contact is applied as external force), so reuse CuDSS analysis and
  // prefer refactorization for faster solves.
  solver.SetFixedSparsityPattern(true);
  solver.SetParameters(&params);
  solver.AnalyzeHessianSparsity();

  double* d_vel_guess = solver.GetVelocityGuessDevicePtr();
  HANDLE_ERROR(cudaMemset(d_vel_guess, 0, n_nodes * 3 * sizeof(double)));

  ANCFCPUUtils::SurfaceTriMesh slope_surface =
      ANCFCPUUtils::ExtractSurfaceTriMesh(initial_nodes, elements, inst_slope);
  ANCFCPUUtils::SurfaceTriMesh brick_surface =
      ANCFCPUUtils::ExtractSurfaceTriMesh(initial_nodes, elements, inst_brick);

  std::vector<DemeMeshCollisionBody> bodies;
  {
    DemeMeshCollisionBody body;
    body.surface                 = std::move(slope_surface);
    body.family                  = 0;
    body.split_into_patches      = false;
    body.skip_self_contact_forces = true;
    body.mass                    = static_cast<float>(slope_mass_kg);
    bodies.push_back(std::move(body));
  }
  {
    DemeMeshCollisionBody body;
    body.surface            = std::move(brick_surface);
    body.family             = 1;
    body.split_into_patches = true;
    body.mass               = static_cast<float>(brick_mass_kg);
    bodies.push_back(std::move(body));
  }

  auto collision_system = std::make_unique<DemeMeshCollisionSystem>(
      std::move(bodies), contact_mu_s, contact_mu_k, contact_stiffness,
      contact_cor, enable_self_collision, dt);

  double* d_nodes_collision = nullptr;
  HANDLE_ERROR(cudaMalloc(&d_nodes_collision, n_nodes * 3 * sizeof(double)));
  HANDLE_ERROR(cudaMemcpy(d_nodes_collision, gpu_t10_data.GetX12DevicePtr(),
                          n_nodes * sizeof(double), cudaMemcpyDeviceToDevice));
  HANDLE_ERROR(cudaMemcpy(d_nodes_collision + n_nodes,
                          gpu_t10_data.GetY12DevicePtr(),
                          n_nodes * sizeof(double), cudaMemcpyDeviceToDevice));
  HANDLE_ERROR(cudaMemcpy(d_nodes_collision + 2 * n_nodes,
                          gpu_t10_data.GetZ12DevicePtr(),
                          n_nodes * sizeof(double), cudaMemcpyDeviceToDevice));

  collision_system->BindNodesDevicePtr(d_nodes_collision, n_nodes);

  Eigen::VectorXd h_f_gravity = Eigen::VectorXd::Zero(n_nodes * 3);
  for (int i = 0; i < inst_brick.num_nodes; ++i) {
    const int idx = inst_brick.node_offset + i;
    h_f_gravity(3 * idx + 2) += lumped_mass(idx) * gravity;
  }

  double* d_f_gravity = nullptr;
  HANDLE_ERROR(cudaMalloc(&d_f_gravity, n_nodes * 3 * sizeof(double)));
  HANDLE_ERROR(cudaMemcpy(d_f_gravity, h_f_gravity.data(),
                          n_nodes * 3 * sizeof(double),
                          cudaMemcpyHostToDevice));

  cublasHandle_t cublas_handle = nullptr;
  CheckCublas(cublasCreate(&cublas_handle), "cublasCreate");

  Eigen::VectorXd displacement(n_nodes * 3);
  displacement.setZero();

  Eigen::VectorXd x12_current, y12_current, z12_current;
  Eigen::VectorXd v_xyz_current;
  std::ofstream solver_status;
  if (strict_convergence) {
    solver_status.open(output_dir + "/solver_status.csv");
    solver_status << "step,time,converged,residual,constraint_error,newton,outer\n"
                  << std::setprecision(17);
    if (rigid_logger) {
      rigid_logger->WriteRow(0, -1, inst_brick.name,
          ANCFPtest::ComputeRigidEquivalentForInstance(
              h_x12, h_y12, h_z12, Eigen::VectorXd::Zero(3 * n_nodes),
              lumped_mass, inst_brick));
    }
  }

  for (int step = 0; step < max_steps; ++step) {
    HANDLE_ERROR(cudaMemcpy(d_nodes_collision, gpu_t10_data.GetX12DevicePtr(),
                            n_nodes * sizeof(double),
                            cudaMemcpyDeviceToDevice));
    HANDLE_ERROR(cudaMemcpy(d_nodes_collision + n_nodes,
                            gpu_t10_data.GetY12DevicePtr(),
                            n_nodes * sizeof(double),
                            cudaMemcpyDeviceToDevice));
    HANDLE_ERROR(cudaMemcpy(d_nodes_collision + 2 * n_nodes,
                            gpu_t10_data.GetZ12DevicePtr(),
                            n_nodes * sizeof(double),
                            cudaMemcpyDeviceToDevice));

    CollisionSystemInput coll_in;
    coll_in.d_nodes_xyz = d_nodes_collision;
    coll_in.n_nodes     = n_nodes;
    coll_in.d_vel_xyz   = d_vel_guess;
    coll_in.dt          = dt;

    CollisionSystemParams coll_params;
    coll_params.damping  = 0.4;
    coll_params.friction = contact_mu_k;

    collision_system->Step(coll_in, coll_params);
    const int num_contacts = collision_system->GetNumContacts();

    HANDLE_ERROR(cudaMemcpy(gpu_t10_data.GetExternalForceDevicePtr(),
                            d_f_gravity, n_nodes * 3 * sizeof(double),
                            cudaMemcpyDeviceToDevice));

    if (num_contacts > 0) {
      const double alpha_axpy = 1.0;
      CheckCublas(cublasDaxpy(cublas_handle, n_nodes * 3, &alpha_axpy,
                              collision_system->GetExternalForcesDevicePtr(), 1,
                              gpu_t10_data.GetExternalForceDevicePtr(), 1),
                  "cublasDaxpy(contact + gravity)");
    }

    solver.Solve();
    if (strict_convergence) {
      const auto& r = solver.last_result();
      solver_status << step + 1 << ',' << (step + 1) * dt << ',' << r.converged
                    << ',' << r.residual << ',' << r.constraint_error << ','
                    << r.newton_iterations << ',' << r.outer_iterations << '\n';
      solver_status.flush();
      if (!r.converged || !std::isfinite(r.residual))
        throw std::runtime_error("Unconverged DEME step " + std::to_string(step + 1));
    }

    const bool do_log = (rigid_logger && (step % rigid_equiv_interval == 0));
    const bool do_export =
        (export_interval > 0 && (step % export_interval == 0));

    if (do_log || do_export || strict_convergence) {
      gpu_t10_data.RetrievePositionToCPU(x12_current, y12_current, z12_current);
      if (strict_convergence && (!x12_current.allFinite() ||
          !y12_current.allFinite() || !z12_current.allFinite()))
        throw std::runtime_error("Nonfinite DEME state at step " + std::to_string(step + 1));
    }

    if (do_log) {
      v_xyz_current.resize(n_nodes * 3);
      HANDLE_ERROR(cudaMemcpy(v_xyz_current.data(), d_vel_guess,
                              static_cast<size_t>(n_nodes) * 3 * sizeof(double),
                              cudaMemcpyDeviceToHost));
      const double time = (step + 1) * dt;
      const std::string body_name =
          inst_brick.name.empty() ? "brick" : inst_brick.name;
      rigid_logger->WriteRow(
          time, step, body_name,
          ANCFPtest::ComputeRigidEquivalentForInstance(
              x12_current, y12_current, z12_current, v_xyz_current, lumped_mass,
              inst_brick));
    }

    if (do_export) {
      Eigen::MatrixXd current_nodes(n_nodes, 3);
      for (int i = 0; i < n_nodes; ++i) {
        current_nodes(i, 0)     = x12_current(i);
        current_nodes(i, 1)     = y12_current(i);
        current_nodes(i, 2)     = z12_current(i);
        displacement(3 * i)     = x12_current(i) - initial_nodes(i, 0);
        displacement(3 * i + 1) = y12_current(i) - initial_nodes(i, 1);
        displacement(3 * i + 2) = z12_current(i) - initial_nodes(i, 2);
      }

      std::ostringstream filename;
      filename << output_dir << "/mesh_" << std::setfill('0') << std::setw(4)
               << step << ".vtu";
      VisualizationUtils::ExportMeshWithDisplacement(current_nodes, elements,
                                                     displacement,
                                                     filename.str());
    }

    if (step % 50 == 0) {
      std::cout << "Step " << std::setw(4) << step
                << ": contacts=" << std::setw(5) << num_contacts << std::endl;
    }
  }

  cublasDestroy(cublas_handle);
  HANDLE_ERROR(cudaFree(d_nodes_collision));
  HANDLE_ERROR(cudaFree(d_f_gravity));
  gpu_t10_data.Destroy();

  std::cout << "Output files in: " << output_dir << "/" << std::endl;
  return 0;
}

int main(int argc, char** argv) {
  try {
    return RunBrickSliding(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

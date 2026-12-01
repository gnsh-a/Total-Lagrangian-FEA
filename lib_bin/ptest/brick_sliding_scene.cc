#include "brick_sliding_scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "lib_utils/cpu_utils.h"

namespace ANCFPtest {
namespace {
static double TetVolume(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1,
                        const Eigen::Vector3d& p2, const Eigen::Vector3d& p3) {
  const Eigen::Vector3d a = p1 - p0;
  const Eigen::Vector3d b = p2 - p0;
  const Eigen::Vector3d c = p3 - p0;
  return std::abs(a.dot(b.cross(c))) / 6.0;
}

static double ComputeTetMeshVolume_T10_UsingCorners(
    const Eigen::MatrixXd& nodes, const Eigen::MatrixXi& elements,
    int elem_offset, int num_elems) {
  double V = 0.0;
  for (int e = 0; e < num_elems; ++e) {
    const int idx            = elem_offset + e;
    const int n0             = elements(idx, 0);
    const int n1             = elements(idx, 1);
    const int n2             = elements(idx, 2);
    const int n3             = elements(idx, 3);
    const Eigen::Vector3d p0 = nodes.row(n0);
    const Eigen::Vector3d p1 = nodes.row(n1);
    const Eigen::Vector3d p2 = nodes.row(n2);
    const Eigen::Vector3d p3 = nodes.row(n3);
    V += TetVolume(p0, p1, p2, p3);
  }
  return V;
}

}  // namespace

double BrickSlopeAngle(std::string& slope_key) {
  if (slope_key == "1") {
    slope_key = "01";
  } else if (slope_key == "2") {
    slope_key = "02";
  } else if (slope_key == "3") {
    slope_key = "03";
  } else if (slope_key == "4") {
    slope_key = "04";
  }

  double alpha = 0.0;
  if (slope_key == "01") {
    alpha = 0.18;
  } else if (slope_key == "02") {
    alpha = 0.197395560;
  } else if (slope_key == "03") {
    alpha = 0.244978663;
  } else if (slope_key == "03p1") {
    alpha = 0.2440372654;
  } else if (slope_key == "03p2") {
    alpha = 0.2459196179;
  } else if (slope_key == "03p3") {
    alpha = std::atan(0.247);
  } else if (slope_key == "03p4") {
    alpha = std::atan(0.248);
  } else if (slope_key == "04") {
    alpha = 0.25;
  } else {
    throw std::invalid_argument("Invalid slope: " + slope_key);
  }

  return alpha;
}

BrickSlidingScene MakeBrickSlidingScene(std::string slope_key,
                                        int constraint_type,
                                        double init_clearance) {
  if ((constraint_type != 0 && constraint_type != 1) ||
      !std::isfinite(init_clearance) || init_clearance <= 0)
    throw std::invalid_argument("Invalid constraint type or clearance");
  const double alpha = BrickSlopeAngle(slope_key);
  ANCFCPUUtils::MeshManager mesh_manager;

  const std::string brick_node = "data/meshes/ptest/brick/brick_medium.1.node";
  const std::string brick_ele  = "data/meshes/ptest/brick/brick_medium.1.ele";

  const std::string slope_prefix =
      std::string("data/meshes/ptest/slope/slope_") + slope_key + ".1";
  const std::string slope_node = slope_prefix + ".node";
  const std::string slope_ele  = slope_prefix + ".ele";

  const int mesh_slope = mesh_manager.LoadMesh(slope_node, slope_ele, "slope");
  const int mesh_brick = mesh_manager.LoadMesh(brick_node, brick_ele, "brick");

  if (mesh_slope < 0 || mesh_brick < 0) {
    throw std::runtime_error("Failed to load brick/slope meshes");
  }

  const auto& inst_slope = mesh_manager.GetMeshInstance(mesh_slope);
  const auto& inst_brick = mesh_manager.GetMeshInstance(mesh_brick);

  {
    mesh_manager.TransformMesh(mesh_brick, ANCFCPUUtils::rotationY(-alpha));

    const double x_target = 0.8;
    const double y_target = 0.0;

    mesh_manager.TranslateMesh(mesh_brick, x_target, y_target, 0.0);

    const Eigen::MatrixXd& nodes1 = mesh_manager.GetAllNodes();

    const Eigen::Vector3d n_raw(-std::tan(alpha), 0.0, 1.0);
    const Eigen::Vector3d n = n_raw.normalized();

    double brick_x_min = 1e100;
    double brick_x_max = -1e100;
    double brick_y_min = 1e100;
    double brick_y_max = -1e100;
    for (int i = 0; i < inst_brick.num_nodes; ++i) {
      const int idx = inst_brick.node_offset + i;
      brick_x_min   = std::min(brick_x_min, nodes1(idx, 0));
      brick_x_max   = std::max(brick_x_max, nodes1(idx, 0));
      brick_y_min   = std::min(brick_y_min, nodes1(idx, 1));
      brick_y_max   = std::max(brick_y_max, nodes1(idx, 1));
    }

    const double margin_xy = 0.02;
    const double x0        = brick_x_min - margin_xy;
    const double x1        = brick_x_max + margin_xy;
    const double y0        = brick_y_min - margin_xy;
    const double y1        = brick_y_max + margin_xy;

    double slope_b  = -1e100;
    int slope_count = 0;
    for (int i = 0; i < inst_slope.num_nodes; ++i) {
      const int idx  = inst_slope.node_offset + i;
      const double x = nodes1(idx, 0);
      const double y = nodes1(idx, 1);
      if (x < x0 || x > x1 || y < y0 || y > y1) {
        continue;
      }
      const Eigen::Vector3d p = nodes1.row(idx);
      slope_b                 = std::max(slope_b, n.dot(p));
      slope_count++;
    }
    if (slope_count == 0) {
      slope_b = -1e100;
      for (int i = 0; i < inst_slope.num_nodes; ++i) {
        const int idx           = inst_slope.node_offset + i;
        const Eigen::Vector3d p = nodes1.row(idx);
        slope_b                 = std::max(slope_b, n.dot(p));
      }
    }

    double brick_min = 1e100;
    for (int i = 0; i < inst_brick.num_nodes; ++i) {
      const int idx           = inst_brick.node_offset + i;
      const Eigen::Vector3d p = nodes1.row(idx);
      brick_min               = std::min(brick_min, n.dot(p));
    }

    const double shift = (slope_b + init_clearance) - brick_min;
    if (shift > 0.0) {
      const Eigen::Vector3d t = shift * n;
      mesh_manager.TranslateMesh(mesh_brick, t.x(), t.y(), t.z());
    }

    const double neighbor_r2 = 0.03 * 0.03;
    double lift_z_needed     = 0.0;
    {
      const Eigen::MatrixXd& nodes2 = mesh_manager.GetAllNodes();

      const auto PlaneZ = [&](double x, double y) {
        return (slope_b - n.x() * x - n.y() * y) / n.z();
      };

      double bx0 = 1e100, bx1 = -1e100, by0 = 1e100, by1 = -1e100;
      for (int i = 0; i < inst_brick.num_nodes; ++i) {
        const int idx = inst_brick.node_offset + i;
        bx0           = std::min(bx0, nodes2(idx, 0));
        bx1           = std::max(bx1, nodes2(idx, 0));
        by0           = std::min(by0, nodes2(idx, 1));
        by1           = std::max(by1, nodes2(idx, 1));
      }

      const double margin_xy2 = 0.05;
      bx0 -= margin_xy2;
      bx1 += margin_xy2;
      by0 -= margin_xy2;
      by1 += margin_xy2;

      std::vector<int> slope_candidates;
      slope_candidates.reserve(static_cast<size_t>(inst_slope.num_nodes));
      for (int i = 0; i < inst_slope.num_nodes; ++i) {
        const int idx  = inst_slope.node_offset + i;
        const double x = nodes2(idx, 0);
        const double y = nodes2(idx, 1);
        if (x < bx0 || x > bx1 || y < by0 || y > by1) {
          continue;
        }
        slope_candidates.push_back(idx);
      }
      if (slope_candidates.empty()) {
        slope_candidates.reserve(static_cast<size_t>(inst_slope.num_nodes));
        for (int i = 0; i < inst_slope.num_nodes; ++i) {
          slope_candidates.push_back(inst_slope.node_offset + i);
        }
      }

      for (int i = 0; i < inst_brick.num_nodes; ++i) {
        const int bidx  = inst_brick.node_offset + i;
        const double bx = nodes2(bidx, 0);
        const double by = nodes2(bidx, 1);
        const double bz = nodes2(bidx, 2);

        const double z_plane_b = PlaneZ(bx, by);
        double res_support     = -1e100;
        double nearest_d2      = 1e100;
        double nearest_res     = -1e100;
        for (const int sidx : slope_candidates) {
          const double dx        = nodes2(sidx, 0) - bx;
          const double dy        = nodes2(sidx, 1) - by;
          const double d2        = dx * dx + dy * dy;
          const double z_plane_s = PlaneZ(nodes2(sidx, 0), nodes2(sidx, 1));
          const double res       = nodes2(sidx, 2) - z_plane_s;
          if (d2 < nearest_d2) {
            nearest_d2  = d2;
            nearest_res = res;
          }
          if (d2 <= neighbor_r2) {
            res_support = std::max(res_support, res);
          }
        }
        if (res_support < -1e50) {
          res_support = nearest_res;
        }

        const double z_support = z_plane_b + res_support;
        lift_z_needed =
            std::max(lift_z_needed, (z_support + init_clearance) - bz);
      }
    }

    if (lift_z_needed > 0.0) {
      mesh_manager.TranslateMesh(mesh_brick, 0.0, 0.0, lift_z_needed);
    }
  }

  const auto& initial_nodes = mesh_manager.GetAllNodes();
  const auto& elements      = mesh_manager.GetAllElements();
  std::vector<int> fixed_node_indices;
  if (constraint_type == 0) {
    fixed_node_indices.reserve(static_cast<size_t>(inst_slope.num_nodes));
    for (int i = 0; i < inst_slope.num_nodes; ++i) {
      fixed_node_indices.push_back(inst_slope.node_offset + i);
    }
  } else {
    const Eigen::Vector3d n_raw(-std::tan(alpha), 0.0, 1.0);
    const Eigen::Vector3d n = n_raw.normalized();

    double proj_min = 1e100;
    double proj_max = -1e100;
    for (int i = 0; i < inst_slope.num_nodes; ++i) {
      const int idx           = inst_slope.node_offset + i;
      const Eigen::Vector3d p = initial_nodes.row(idx);
      const double proj       = n.dot(p);
      proj_min                = std::min(proj_min, proj);
      proj_max                = std::max(proj_max, proj);
    }

    const double span = proj_max - proj_min;
    const double eps  = std::max(1e-9, 1e-6 * span);

    fixed_node_indices.reserve(static_cast<size_t>(inst_slope.num_nodes));
    for (int i = 0; i < inst_slope.num_nodes; ++i) {
      const int idx           = inst_slope.node_offset + i;
      const Eigen::Vector3d p = initial_nodes.row(idx);
      const double proj       = n.dot(p);
      if (proj <= proj_min + eps) {
        fixed_node_indices.push_back(idx);
      }
    }

    if (fixed_node_indices.empty()) {
      fixed_node_indices.reserve(static_cast<size_t>(inst_slope.num_nodes));
      for (int i = 0; i < inst_slope.num_nodes; ++i) {
        fixed_node_indices.push_back(inst_slope.node_offset + i);
      }
    }
  }
  BrickSlidingScene scene;
  scene.nodes        = initial_nodes;
  scene.elements     = elements;
  scene.slope        = inst_slope;
  scene.brick        = inst_brick;
  scene.fixed_nodes  = std::move(fixed_node_indices);
  scene.alpha        = alpha;
  scene.brick_volume = ComputeTetMeshVolume_T10_UsingCorners(
      initial_nodes, elements, inst_brick.element_offset,
      inst_brick.num_elements);
  scene.slope_volume = ComputeTetMeshVolume_T10_UsingCorners(
      initial_nodes, elements, inst_slope.element_offset,
      inst_slope.num_elements);
  if (!(scene.brick_volume > 0 && scene.slope_volume > 0))
    throw std::runtime_error("Invalid brick/slope volume");
  return scene;
}
}  // namespace ANCFPtest

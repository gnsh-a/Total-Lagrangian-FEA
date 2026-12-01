#pragma once
#include <Eigen/Core>
#include <string>
#include <vector>

#include "lib_utils/mesh_manager.h"

namespace ANCFPtest {
// The original ptest meshes, placement and constraint selection, shared by
// the legacy DEME demo and the optional DEME/IPC comparison executable.
struct BrickSlidingScene {
  Eigen::MatrixXd nodes;
  Eigen::MatrixXi elements;
  ANCFCPUUtils::MeshInstance slope, brick;
  std::vector<int> fixed_nodes;
  double alpha = 0, brick_volume = 0, slope_volume = 0;
};
double BrickSlopeAngle(std::string& slope_key);
BrickSlidingScene MakeBrickSlidingScene(std::string slope_key,
                                        int constraint_type, double clearance);
}  // namespace ANCFPtest

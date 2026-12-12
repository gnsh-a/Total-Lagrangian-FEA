#pragma once

#include "lib_src/elements/FEAT10Data.cuh"

// CUDA mechanics for the undamped FEAT10 NeDO driver. The caller owns the
// interleaved (node, xyz) state, masks, history and neural network.
class SyncedNeDO {
 public:
  SyncedNeDO(const Eigen::MatrixXd& reference, const Eigen::MatrixXi& tets,
             const Eigen::VectorXd& load,
             const SolidMaterialProperties& material);
  ~SyncedNeDO();
  SyncedNeDO(const SyncedNeDO&)            = delete;
  SyncedNeDO& operator=(const SyncedNeDO&) = delete;

  // The predictor and u are displacements relative to the same rest mesh.
  // All pointers are device pointers. det_f has five entries per element.
  cudaError_t ComputeGradient(const double* u, const double* predictor,
                              double dt, double* gradient, double* det_f,
                              cudaStream_t stream);

 private:
  GPU_FEAT10_Data data_;
};

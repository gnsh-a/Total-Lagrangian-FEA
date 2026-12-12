#include <cmath>

#include "lib_src/solvers/SyncedNeDO.cuh"

// Small C ABI for ctypes. Setup consumes host arrays once. During iteration
// the caller supplies PyTorch-owned CUDA buffers and its current stream.
extern "C" SyncedNeDO* nedo_create(int nodes, int elements, const double* rest,
                                   const int* tets, const double* load,
                                   double young, double nu, double density) {
  if (!rest || !tets || !load || nodes <= 0 || elements <= 0)
    return nullptr;
  try {
    using Coordinates =
        Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    using Connectivity =
        Eigen::Matrix<int, Eigen::Dynamic, 10, Eigen::RowMajor>;
    Eigen::Map<const Connectivity> cells(tets, elements, 10);
    if (cells.minCoeff() < 0 || cells.maxCoeff() >= nodes)
      return nullptr;
    return new SyncedNeDO(Eigen::Map<const Coordinates>(rest, nodes, 3), cells,
                          Eigen::Map<const Eigen::VectorXd>(load, 3 * nodes),
                          SolidMaterialProperties::SVK(young, nu, density));
  } catch (...) {
    return nullptr;
  }
}

extern "C" const char* nedo_gradient(SyncedNeDO* solver, const double* u,
                                     const double* predictor, double dt,
                                     double* gradient, double* det_f,
                                     cudaStream_t stream) {
  if (!solver || !u || !predictor || !gradient || !det_f ||
      !std::isfinite(dt) || dt <= 0)
    return "Invalid input to nedo_gradient";
  const auto status =
      solver->ComputeGradient(u, predictor, dt, gradient, det_f, stream);
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" void nedo_destroy(SyncedNeDO* solver) {
  delete solver;
}

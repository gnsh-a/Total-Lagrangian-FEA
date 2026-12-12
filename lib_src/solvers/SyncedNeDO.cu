#include "SyncedNeDO.cuh"
#include "lib_src/elements/FEAT10DataFunc.cuh"

namespace {
constexpr int kThreads = 128;
constexpr int kQP      = Quadrature::N_QP_T10_5;
constexpr int kNodes   = Quadrature::N_NODE_T10_10;

int Blocks(int n) {
  return (n + kThreads - 1) / kThreads;
}

__global__ void SetPositions(GPU_FEAT10_Data* data, const double* u) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= data->gpu_n_coef())
    return;
  // Setup stores the rest coordinates in the fixed-node targets. They are
  // constant in this driver, which enforces the pins in the network adapter.
  data->x12()(i) = data->x12_jac()(i) + u[3 * i];
  data->y12()(i) = data->y12_jac()(i) + u[3 * i + 1];
  data->z12()(i) = data->z12_jac()(i) + u[3 * i + 2];
}

__global__ void Stress(GPU_FEAT10_Data* data, double dt, double* determinants) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= data->gpu_n_elem() * kQP)
    return;
  const int e = i / kQP;
  const int q = i % kQP;
  compute_p(e, q, data, nullptr, dt);
  const auto f    = data->F(e, q);
  determinants[i] = f(0, 0) * (f(1, 1) * f(2, 2) - f(1, 2) * f(2, 1)) -
                    f(0, 1) * (f(1, 0) * f(2, 2) - f(1, 2) * f(2, 0)) +
                    f(0, 2) * (f(1, 0) * f(2, 1) - f(1, 1) * f(2, 0));
}

__global__ void Clear(GPU_FEAT10_Data* data) {
  clear_internal_force(data);
}

__global__ void InternalForce(GPU_FEAT10_Data* data) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < data->gpu_n_elem() * kNodes)
    compute_internal_force(i / kNodes, i % kNodes, data);
}

__global__ void Gradient(GPU_FEAT10_Data* data, const double* u,
                         const double* predictor, double dt, double* gradient) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * data->gpu_n_coef())
    return;
  const int node = i / 3;
  double inertia = 0;
  for (int p = data->csr_offsets()[node]; p < data->csr_offsets()[node + 1];
       ++p) {
    const int j = 3 * data->csr_columns()[p] + i % 3;
    inertia += data->csr_values()[p] * (u[j] - predictor[j]);
  }
  gradient[i] = inertia / (dt * dt) + data->f_int()(i) - data->f_ext()(i);
}
}  // namespace

SyncedNeDO::SyncedNeDO(const Eigen::MatrixXd& reference,
                       const Eigen::MatrixXi& tets, const Eigen::VectorXd& load,
                       const SolidMaterialProperties& material)
    : data_(tets.rows(), reference.rows()) {
  data_.Initialize();
  data_.Setup(Quadrature::tet5pt_x, Quadrature::tet5pt_y, Quadrature::tet5pt_z,
              Quadrature::tet5pt_weights, reference.col(0), reference.col(1),
              reference.col(2), tets);
  data_.ApplyMaterial(material);
  data_.SetExternalForce(load);
  data_.CalcDnDuPre();
  data_.CalcMassMatrix();
}

SyncedNeDO::~SyncedNeDO() {
  data_.Destroy();
}

cudaError_t SyncedNeDO::ComputeGradient(const double* u,
                                        const double* predictor, double dt,
                                        double* gradient, double* det_f,
                                        cudaStream_t stream) {
  auto* d      = data_.d_data;
  const int n  = data_.get_n_coef();
  const int ne = data_.get_n_elem();
  SetPositions<<<Blocks(n), kThreads, 0, stream>>>(d, u);
  Stress<<<Blocks(ne * kQP), kThreads, 0, stream>>>(d, dt, det_f);
  Clear<<<Blocks(3 * n), kThreads, 0, stream>>>(d);
  InternalForce<<<Blocks(ne * kNodes), kThreads, 0, stream>>>(d);
  Gradient<<<Blocks(3 * n), kThreads, 0, stream>>>(d, u, predictor, dt,
                                                   gradient);
  return cudaGetLastError();
}

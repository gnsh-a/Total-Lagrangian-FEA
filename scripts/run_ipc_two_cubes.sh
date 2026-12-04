#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
log_dir=output/logs/ipc_two_cubes
mkdir -p "$log_dir"
bazel build -c opt --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  //lib_bin/collision_system:ipc_two_cubes 2>&1 | tee "$log_dir/build.log"
./bazel-bin/lib_bin/collision_system/ipc_two_cubes 2>&1 | tee "$log_dir/run.log"

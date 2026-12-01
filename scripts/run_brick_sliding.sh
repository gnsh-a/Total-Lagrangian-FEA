#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda-12.8}"
# Foreign-CC installs contain symlinks into Bazel's ephemeral external tree.
# Use the pinned checkout for runtime JIT input even after unrelated builds.
export DEME_DATA_PATH="${DEME_DATA_PATH:-$REPO_ROOT/third_party/DEM-Engine/src}"
export DEME_INCLUDE_PATH="${DEME_INCLUDE_PATH:-$REPO_ROOT/third_party/DEM-Engine/src}"
OUTPUT_DIR="${BRICK_LOG_DIR:-output/logs/brick_sliding}"
mkdir -p "$OUTPUT_DIR"
bazel build -c opt //lib_bin/ptest:brick_sliding_compare //lib_bin/ptest:brick_sliding --jobs="${JOBS:-6}" 2>&1 | tee "$OUTPUT_DIR/build.log"
./bazel-bin/lib_bin/ptest/brick_sliding_compare --out="$OUTPUT_DIR/results" "$@" 2>&1 | tee "$OUTPUT_DIR/run.log"

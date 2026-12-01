#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda-12.8}"
OUTPUT_DIR="${BRICK_ACCURACY_OUT:-output/logs/brick_accuracy}"
mkdir -p "$OUTPUT_DIR"
bazel build -c opt //lib_bin/ptest:brick_sliding_compare //lib_bin/ptest:brick_sliding --jobs="${JOBS:-6}" 2>&1 | tee "$OUTPUT_DIR/build.log"
python3 -u scripts/brick_accuracy.py --out="$OUTPUT_DIR" "$@" 2>&1 | tee "$OUTPUT_DIR/run.log"

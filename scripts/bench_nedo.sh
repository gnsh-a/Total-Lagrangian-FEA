#!/usr/bin/env bash
# Time the beam driver and the frozen NeDO path in separate processes.
set -euo pipefail
cd "$(dirname "$0")/.."

out=output/logs/feat10_nedo
mkdir -p "$out"
out=$(mktemp -d "$out/bench.XXXXXX")
echo "Writing benchmark to $out"

bazel build //lib_bin/beam_sag:test_feat10_resolution //lib_src/bindings:libnedo.so \
    --repo_env=CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}" \
    --cuda_archs="${CUDA_ARCHS:-compute_86:sm_86}" --lockfile_mode=off --jobs=6 \
    2>&1 | tee "$out/build.log"

run_native() {
    for res in "${resolutions[@]}"; do
        folder="$trial/baselines/res$res"
        mkdir -p "$folder"
        for solver in "${solvers[@]}"; do
            echo "Trial $i, resolution $res, $solver"
            ./bazel-bin/lib_bin/beam_sag/test_feat10_resolution \
                --solver="$solver" --res="$res" --svk_mat --dt=0.001 --steps=50 \
                --fields="$folder/$solver.csv" 2>&1 | tee "$folder/$solver.log"
        done
    done
}

run_nedo() {
    "${PYTHON_BIN:-python3}" test-scripts/nedo/run_gpu.py --out "$trial" \
        --res "${resolutions[@]}" --steps 50 --iterations "${budgets[@]}"
}

# Alternate order across repetitions. Each independent solve starts from rest.
for ((i=1; i<=${REPEATS:-2}; ++i)); do
    trial="$out/trial$i"
    if (( i % 2 )); then
        resolutions=(8 4 2 0)
        budgets=(128 64 32 16 8 4)
        solvers=(adamw vbd newton)
        run_nedo
        run_native
    else
        resolutions=(0 2 4 8)
        budgets=(4 8 16 32 64 128)
        solvers=(newton vbd adamw)
        run_native
        run_nedo
    fi
done 2>&1 | tee "$out/run.log"
echo "Completed benchmark in $out"

#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
torch_prefix="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake -S . -B .build/cmake -G Ninja \
  -DCMAKE_PREFIX_PATH="$torch_prefix" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${MINI_KV_CUDA_ARCHITECTURES:-120}"
cmake --build .build/cmake --parallel "${MAX_JOBS:-4}"

python - <<'PY'
from pathlib import Path
import torch

library = Path(".build/cmake/mini_kv_candidates.so").resolve()
torch.ops.load_library(str(library))
registered = (
    torch.ops.mini_kv.vector_add_v0.default,
    torch.ops.mini_kv.fused_bias_relu_v0.default,
    torch.ops.mini_kv.rmsnorm_v0_naive.default,
    torch.ops.mini_kv.rmsnorm_v1_block_reduce.default,
)
print(f"[PASS] loaded {library}")
for operator in registered:
    print(f"[PASS] registered {operator}")
PY

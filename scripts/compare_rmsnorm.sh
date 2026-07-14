#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"

python -m mini_kv compare-candidates \
  --task tasks/rmsnorm.yaml \
  --before candidates/rmsnorm/v0_naive \
  --after candidates/rmsnorm/v1_block_reduce \
  --case-id bench_1024x4096_fp16

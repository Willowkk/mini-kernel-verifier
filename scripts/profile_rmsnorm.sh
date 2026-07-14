#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"

candidate="${1:-candidates/rmsnorm/v1_block_reduce}"
python -m mini_kv profile \
  --task tasks/rmsnorm.yaml \
  --candidate "$candidate" \
  --case-id bench_1024x4096_fp16

#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"

python -m mini_kv doctor
for task in tasks/vector_add.yaml tasks/fused_bias_relu.yaml tasks/rmsnorm.yaml; do
  python -m mini_kv validate-task --task "$task"
  python -m mini_kv verify --task "$task"
done

python -m mini_kv rebuild-index
python -m mini_kv leaderboard

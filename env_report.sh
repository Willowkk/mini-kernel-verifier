#!/usr/bin/env bash
# 必须在已 direnv allow 的 mini_kernel_verifier 目录里、venv 激活状态下运行
set -uo pipefail
exec > >(tee env_report.txt) 2>&1

echo "===== env report @ $(date -Is) ====="

echo; echo "## [1] nvcc / Toolkit"
echo "CUDA_HOME = ${CUDA_HOME:-<unset>}"
which nvcc && nvcc --version | tail -n2

echo; echo "## [2] 编译工具"
g++ --version | head -n1
ninja --version

echo; echo "## [3] PyTorch"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("is_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("compute capability:", torch.cuda.get_device_capability(0), "(5070 应为 (12,0))")
    print("torch 支持架构:", torch.cuda.get_arch_list())
PY

echo; echo "## [4] .cu 真实编译 + 运行（全链路 + Blackwell 运行检测）"
python - <<'PY'
import torch
from torch.utils.cpp_extension import load_inline
cuda_src = r'''
#include <torch/extension.h>
__global__ void addone(float* x,int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)x[i]+=1;}
torch::Tensor add_one(torch::Tensor x){auto y=x.clone().cuda(); int n=y.numel();
  addone<<<(n+255)/256,256>>>(y.data_ptr<float>(),n);
  cudaError_t e=cudaDeviceSynchronize();
  TORCH_CHECK(e==cudaSuccess, "CUDA run error: ", cudaGetErrorString(e));
  return y;}
'''
cpp_src = "torch::Tensor add_one(torch::Tensor x);"
try:
    m = load_inline(name="smoke", cpp_sources=cpp_src, cuda_sources=cuda_src,
                    functions=["add_one"], verbose=False)
    out = m.add_one(torch.zeros(4)).tolist()
    print("COMPILE+RUN OK ->", out, "(应为 [1,1,1,1])")
except Exception as e:
    print("FAILED:", repr(e))
PY

echo; echo "===== done ====="

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <cmath>

namespace {

constexpr int kThreads = 256;

bool is_supported_dtype(const at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kHalf;
}

void check_rmsnorm_cuda_inputs(
    const at::Tensor& x,
    const at::Tensor& weight,
    const double eps) {
  TORCH_CHECK(
      x.is_cuda() && weight.is_cuda(),
      "rmsnorm_v1_block_reduce: both inputs must be CUDA tensors");
  TORCH_CHECK(
      x.device() == weight.device(),
      "rmsnorm_v1_block_reduce: x and weight must be on the same CUDA device, got ",
      x.device(),
      " and ",
      weight.device());
  TORCH_CHECK(
      x.dim() >= 1,
      "rmsnorm_v1_block_reduce: x must have at least one dimension");
  TORCH_CHECK(
      x.size(-1) > 0,
      "rmsnorm_v1_block_reduce: x.size(-1) must be greater than zero");
  TORCH_CHECK(
      weight.dim() == 1,
      "rmsnorm_v1_block_reduce: weight must be 1D, got ",
      weight.dim(),
      " dimensions");
  TORCH_CHECK(
      weight.size(0) == x.size(-1),
      "rmsnorm_v1_block_reduce: weight length must equal x.size(-1), got ",
      weight.size(0),
      " and ",
      x.size(-1));
  TORCH_CHECK(
      x.scalar_type() == weight.scalar_type(),
      "rmsnorm_v1_block_reduce: x and weight must have the same dtype, got ",
      x.scalar_type(),
      " and ",
      weight.scalar_type());
  TORCH_CHECK(
      is_supported_dtype(x.scalar_type()),
      "rmsnorm_v1_block_reduce: only float32 and float16 are supported, got ",
      x.scalar_type());
  TORCH_CHECK(
      x.is_contiguous() && weight.is_contiguous(),
      "rmsnorm_v1_block_reduce: x and weight must be contiguous");
  TORCH_CHECK(
      eps > 0.0 && std::isfinite(eps),
      "rmsnorm_v1_block_reduce: eps must be finite and greater than zero, got ",
      eps);
}

template <typename scalar_t>
__global__ void rmsnorm_block_reduce_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    const int64_t rows,
    const int64_t hidden_size,
    const float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }

  const int64_t row_offset = row * hidden_size;
  float thread_sum = 0.0F;
  for (int64_t column = threadIdx.x; column < hidden_size;
       column += blockDim.x) {
    const float value = static_cast<float>(x[row_offset + column]);
    thread_sum += value * value;
  }

  __shared__ float partial_sums[kThreads];
  partial_sums[threadIdx.x] = thread_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float inv_rms = rsqrtf(
      partial_sums[0] / static_cast<float>(hidden_size) + eps);
  for (int64_t column = threadIdx.x; column < hidden_size;
       column += blockDim.x) {
    const int64_t index = row_offset + column;
    const float normalized = static_cast<float>(x[index]) * inv_rms;
    output[index] = static_cast<scalar_t>(
        normalized * static_cast<float>(weight[column]));
  }
}

at::Tensor rmsnorm_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const double eps) {
  check_rmsnorm_cuda_inputs(x, weight, eps);
  at::Tensor output = at::empty_like(x);
  const int64_t hidden_size = x.size(-1);
  const int64_t rows = x.numel() / hidden_size;
  if (rows == 0) {
    return output;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(x.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      x.scalar_type(), "mini_kv_rmsnorm_v1_block_reduce_cuda", [&] {
        rmsnorm_block_reduce_kernel<scalar_t>
            <<<rows, kThreads, 0, stream.stream()>>>(
                x.const_data_ptr<scalar_t>(),
                weight.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                rows,
                hidden_size,
                static_cast<float>(eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

} // namespace

TORCH_LIBRARY_IMPL(mini_kv, CUDA, m) {
  m.impl("rmsnorm_v1_block_reduce", TORCH_FN(rmsnorm_cuda));
}

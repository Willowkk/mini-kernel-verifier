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
constexpr const char* kOperatorName =
    "fused_residual_rmsnorm_v0_naive";

bool is_supported_dtype(const at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kHalf;
}

void check_cuda_inputs(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const double eps) {
  TORCH_CHECK(
      x.is_cuda() &&
          residual.is_cuda() &&
          weight.is_cuda(),
      kOperatorName,
      ": all inputs must be CUDA tensors");

  TORCH_CHECK(
      x.device() == residual.device() &&
          x.device() == weight.device(),
      kOperatorName,
      ": x, residual, and weight must be on the same CUDA device");

  TORCH_CHECK(
      x.dim() >= 1,
      kOperatorName,
      ": x must have at least one dimension");

  TORCH_CHECK(
      x.size(-1) > 0,
      kOperatorName,
      ": x.size(-1) must be greater than zero");

  TORCH_CHECK(
      residual.sizes() == x.sizes(),
      kOperatorName,
      ": residual shape must equal x shape, got ",
      residual.sizes(),
      " and ",
      x.sizes());

  TORCH_CHECK(
      weight.dim() == 1,
      kOperatorName,
      ": weight must be 1D, got ",
      weight.dim(),
      " dimensions");

  TORCH_CHECK(
      weight.size(0) == x.size(-1),
      kOperatorName,
      ": weight length must equal x.size(-1), got ",
      weight.size(0),
      " and ",
      x.size(-1));

  TORCH_CHECK(
      x.scalar_type() == residual.scalar_type() &&
          x.scalar_type() == weight.scalar_type(),
      kOperatorName,
      ": x, residual, and weight must have the same dtype");

  TORCH_CHECK(
      is_supported_dtype(x.scalar_type()),
      kOperatorName,
      ": only float32 and float16 are supported");

  TORCH_CHECK(
      x.is_contiguous() &&
          residual.is_contiguous() &&
          weight.is_contiguous(),
      kOperatorName,
      ": x, residual, and weight must be contiguous");

  TORCH_CHECK(
      eps > 0.0 && std::isfinite(eps),
      kOperatorName,
      ": eps must be finite and greater than zero, got ",
      eps);
}

template <typename scalar_t>
__global__ void fused_residual_rmsnorm_naive_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    const int64_t rows,
    const int64_t hidden_size,
    const float eps) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;

  if (row >= rows) {
    return;
  }

  const int64_t row_offset = row * hidden_size;

  float sum_squares = 0.0F;

  // 第一遍：一个线程串行遍历整行，计算 RMS。
  for (int64_t column = 0;
       column < hidden_size;
       ++column) {
    const int64_t index = row_offset + column;

    const float value =
        static_cast<float>(x[index]) +
        static_cast<float>(residual[index]);

    sum_squares += value * value;
  }

  const float inv_rms = rsqrtf(
      sum_squares / static_cast<float>(hidden_size) +
      eps);

  // 第二遍：重新读取 x 与 residual，完成归一化和缩放。
  for (int64_t column = 0;
       column < hidden_size;
       ++column) {
    const int64_t index = row_offset + column;

    const float value =
        static_cast<float>(x[index]) +
        static_cast<float>(residual[index]);

    const float result =
        value *
        inv_rms *
        static_cast<float>(weight[column]);

    output[index] = static_cast<scalar_t>(result);
  }
}

at::Tensor fused_residual_rmsnorm_cuda(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const double eps) {
  check_cuda_inputs(x, residual, weight, eps);

  at::Tensor output = at::empty_like(x);

  const int64_t hidden_size = x.size(-1);
  const int64_t rows = x.numel() / hidden_size;

  if (rows == 0) {
    return output;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());

  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(
          x.get_device());

  const int64_t blocks =
      (rows + kThreads - 1) / kThreads;

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      x.scalar_type(),
      "mini_kv_fused_residual_rmsnorm_v0_naive_cuda",
      [&] {
        fused_residual_rmsnorm_naive_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream.stream()>>>(
                x.const_data_ptr<scalar_t>(),
                residual.const_data_ptr<scalar_t>(),
                weight.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                rows,
                hidden_size,
                static_cast<float>(eps));
      });

  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}

}  // namespace

TORCH_LIBRARY_IMPL(mini_kv, CUDA, m) {
  m.impl(
      "fused_residual_rmsnorm_v0_naive",
      TORCH_FN(fused_residual_rmsnorm_cuda));
}

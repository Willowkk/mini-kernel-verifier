#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

bool is_supported_dtype(const at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kHalf;
}

void check_fused_bias_relu_cuda_inputs(
    const at::Tensor& x,
    const at::Tensor& bias) {
  TORCH_CHECK(
      x.is_cuda() && bias.is_cuda(),
      "fused_bias_relu_v0: both inputs must be CUDA tensors");
  TORCH_CHECK(
      x.device() == bias.device(),
      "fused_bias_relu_v0: x and bias must be on the same CUDA device, got ",
      x.device(),
      " and ",
      bias.device());
  TORCH_CHECK(
      x.dim() >= 1,
      "fused_bias_relu_v0: x must have at least one dimension");
  TORCH_CHECK(
      bias.dim() == 1,
      "fused_bias_relu_v0: bias must be 1D, got ",
      bias.dim(),
      " dimensions");
  TORCH_CHECK(
      x.size(-1) == bias.size(0),
      "fused_bias_relu_v0: bias length must equal x.size(-1), got ",
      bias.size(0),
      " and ",
      x.size(-1));
  TORCH_CHECK(
      x.scalar_type() == bias.scalar_type(),
      "fused_bias_relu_v0: x and bias must have the same dtype, got ",
      x.scalar_type(),
      " and ",
      bias.scalar_type());
  TORCH_CHECK(
      is_supported_dtype(x.scalar_type()),
      "fused_bias_relu_v0: only float32 and float16 are supported, got ",
      x.scalar_type());
  TORCH_CHECK(
      x.is_contiguous() && bias.is_contiguous(),
      "fused_bias_relu_v0: x and bias must be contiguous");
}

template <typename scalar_t>
__global__ void fused_bias_relu_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ output,
    const int64_t numel,
    const int64_t hidden_size) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < numel) {
    const float value = static_cast<float>(x[index]) +
        static_cast<float>(bias[index % hidden_size]);
    output[index] = static_cast<scalar_t>(value > 0.0F ? value : 0.0F);
  }
}

at::Tensor fused_bias_relu_cuda(
    const at::Tensor& x,
    const at::Tensor& bias) {
  check_fused_bias_relu_cuda_inputs(x, bias);
  at::Tensor output = at::empty_like(x);
  const int64_t numel = x.numel();
  if (numel == 0) {
    return output;
  }

  const c10::cuda::CUDAGuard device_guard(x.device());
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(x.get_device());
  const int64_t blocks = (numel + kThreads - 1) / kThreads;
  const int64_t hidden_size = x.size(-1);

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      x.scalar_type(), "mini_kv_fused_bias_relu_v0_cuda", [&] {
        fused_bias_relu_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream.stream()>>>(
                x.const_data_ptr<scalar_t>(),
                bias.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                numel,
                hidden_size);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

} // namespace

TORCH_LIBRARY_IMPL(mini_kv, CUDA, m) {
  m.impl("fused_bias_relu_v0", TORCH_FN(fused_bias_relu_cuda));
}

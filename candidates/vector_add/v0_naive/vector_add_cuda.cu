#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/core/DeviceType.h>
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

void check_vector_add_cuda_inputs(
    const at::Tensor& a,
    const at::Tensor& b) {
  TORCH_CHECK(
      a.is_cuda() && b.is_cuda(),
      "vector_add_v0: both inputs must be CUDA tensors");
  TORCH_CHECK(
      a.device() == b.device(),
      "vector_add_v0: inputs must be on the same CUDA device, got ",
      a.device(),
      " and ",
      b.device());
  TORCH_CHECK(
      a.sizes() == b.sizes(),
      "vector_add_v0: inputs must have identical shapes, got ",
      a.sizes(),
      " and ",
      b.sizes());
  TORCH_CHECK(
      a.scalar_type() == b.scalar_type(),
      "vector_add_v0: inputs must have the same dtype, got ",
      a.scalar_type(),
      " and ",
      b.scalar_type());
  TORCH_CHECK(
      is_supported_dtype(a.scalar_type()),
      "vector_add_v0: only float32 and float16 are supported, got ",
      a.scalar_type());
  TORCH_CHECK(
      a.is_contiguous() && b.is_contiguous(),
      "vector_add_v0: inputs must be contiguous");
}

template <typename scalar_t>
__global__ void vector_add_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ output,
    const int64_t numel) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < numel) {
    output[index] = a[index] + b[index];
  }
}

at::Tensor vector_add_cuda(const at::Tensor& a, const at::Tensor& b) {
  check_vector_add_cuda_inputs(a, b);
  at::Tensor output = at::empty_like(a);
  const int64_t numel = a.numel();
  if (numel == 0) {
    return output;
  }

  const c10::cuda::CUDAGuard device_guard(a.device());
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(a.get_device());
  const int64_t blocks = (numel + kThreads - 1) / kThreads;

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      a.scalar_type(), "mini_kv_vector_add_v0_cuda", [&] {
        vector_add_kernel<scalar_t><<<blocks, kThreads, 0, stream.stream()>>>(
            a.const_data_ptr<scalar_t>(),
            b.const_data_ptr<scalar_t>(),
            output.mutable_data_ptr<scalar_t>(),
            numel);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

} // namespace

TORCH_LIBRARY_IMPL(mini_kv, CUDA, m) {
  m.impl("vector_add_v0", TORCH_FN(vector_add_cuda));
}

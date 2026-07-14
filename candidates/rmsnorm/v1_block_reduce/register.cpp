#include <ATen/ATen.h>
#include <c10/core/DeviceType.h>
#include <torch/library.h>

#include <cmath>
#include <vector>

namespace {

bool is_supported_dtype(
    const at::ScalarType dtype,
    const c10::DeviceType expected_device) {
  return dtype == at::kFloat || dtype == at::kHalf ||
      (expected_device == c10::DeviceType::CPU && dtype == at::kDouble);
}

void check_rmsnorm_inputs(
    const at::Tensor& x,
    const at::Tensor& weight,
    const double eps,
    const c10::DeviceType expected_device) {
  TORCH_CHECK(
      x.device().type() == expected_device &&
          weight.device().type() == expected_device,
      "rmsnorm_v1_block_reduce: both inputs must be on the selected backend");
  TORCH_CHECK(
      x.device() == weight.device(),
      "rmsnorm_v1_block_reduce: x and weight must be on the same device, got ",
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
      is_supported_dtype(x.scalar_type(), expected_device),
      "rmsnorm_v1_block_reduce: only float32/float16 (plus CPU float64 for gradcheck) are supported, got ",
      x.scalar_type());
  TORCH_CHECK(
      x.is_contiguous() && weight.is_contiguous(),
      "rmsnorm_v1_block_reduce: x and weight must be contiguous");
  TORCH_CHECK(
      eps > 0.0 && std::isfinite(eps),
      "rmsnorm_v1_block_reduce: eps must be finite and greater than zero, got ",
      eps);
}

at::Tensor rmsnorm_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const double eps) {
  check_rmsnorm_inputs(x, weight, eps, c10::DeviceType::CPU);
  const at::ScalarType compute_dtype =
      x.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
  const at::Tensor x_float = x.to(compute_dtype);
  const at::Tensor weight_float = weight.to(compute_dtype);
  const std::vector<int64_t> reduction_dims{-1};
  const at::Tensor variance =
      at::mean(at::mul(x_float, x_float), reduction_dims, true);
  const at::Tensor inv_rms = at::rsqrt(at::add(variance, eps));
  return at::mul(at::mul(x_float, inv_rms), weight_float)
      .to(x.scalar_type());
}

at::Tensor rmsnorm_meta(
    const at::Tensor& x,
    const at::Tensor& weight,
    const double eps) {
  check_rmsnorm_inputs(x, weight, eps, c10::DeviceType::Meta);
  return at::empty_like(x);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(mini_kv, m) {
  m.def(
      "rmsnorm_v1_block_reduce(Tensor x, Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_kv, CPU, m) {
  m.impl("rmsnorm_v1_block_reduce", TORCH_FN(rmsnorm_cpu));
}

TORCH_LIBRARY_IMPL(mini_kv, Meta, m) {
  m.impl("rmsnorm_v1_block_reduce", TORCH_FN(rmsnorm_meta));
}

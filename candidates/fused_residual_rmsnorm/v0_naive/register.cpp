#include <ATen/ATen.h>

#include <c10/core/DeviceType.h>
#include <torch/library.h>

#include <cmath>
#include <vector>

namespace {

constexpr const char* kOperatorName =
    "fused_residual_rmsnorm_v0_naive";

bool is_supported_dtype(
    const at::ScalarType dtype,
    const c10::DeviceType expected_device) {
  return dtype == at::kFloat ||
         dtype == at::kHalf ||
         (expected_device == c10::DeviceType::CPU &&
          dtype == at::kDouble);
}

void check_inputs(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const double eps,
    const c10::DeviceType expected_device) {
  TORCH_CHECK(
      x.device().type() == expected_device &&
          residual.device().type() == expected_device &&
          weight.device().type() == expected_device,
      kOperatorName,
      ": all inputs must be on the selected backend");

  TORCH_CHECK(
      x.device() == residual.device() &&
          x.device() == weight.device(),
      kOperatorName,
      ": x, residual, and weight must be on the same device");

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
      is_supported_dtype(x.scalar_type(), expected_device),
      kOperatorName,
      ": only float32/float16 "
      "(plus CPU float64 for gradcheck) are supported");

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

at::Tensor fused_residual_rmsnorm_cpu(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const double eps) {
  check_inputs(
      x,
      residual,
      weight,
      eps,
      c10::DeviceType::CPU);

  const at::ScalarType compute_dtype =
      x.scalar_type() == at::kDouble
          ? at::kDouble
          : at::kFloat;

  const at::Tensor x_compute = x.to(compute_dtype);
  const at::Tensor residual_compute =
      residual.to(compute_dtype);
  const at::Tensor weight_compute =
      weight.to(compute_dtype);

  const at::Tensor u =
      at::add(x_compute, residual_compute);

  const std::vector<int64_t> reduction_dims{-1};

  const at::Tensor mean_square = at::mean(
      at::mul(u, u),
      reduction_dims,
      true);

  const at::Tensor inv_rms =
      at::rsqrt(at::add(mean_square, eps));

  return at::mul(
             at::mul(u, inv_rms),
             weight_compute)
      .to(x.scalar_type());
}

at::Tensor fused_residual_rmsnorm_meta(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const double eps) {
  check_inputs(
      x,
      residual,
      weight,
      eps,
      c10::DeviceType::Meta);

  return at::empty_like(x);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(mini_kv, m) {
  m.def(
      "fused_residual_rmsnorm_v0_naive("
      "Tensor x, "
      "Tensor residual, "
      "Tensor weight, "
      "float eps"
      ") -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_kv, CPU, m) {
  m.impl(
      "fused_residual_rmsnorm_v0_naive",
      TORCH_FN(fused_residual_rmsnorm_cpu));
}

TORCH_LIBRARY_IMPL(mini_kv, Meta, m) {
  m.impl(
      "fused_residual_rmsnorm_v0_naive",
      TORCH_FN(fused_residual_rmsnorm_meta));
}

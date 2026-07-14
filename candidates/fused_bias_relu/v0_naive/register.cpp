#include <ATen/ATen.h>
#include <c10/core/DeviceType.h>
#include <torch/library.h>

namespace {

bool is_supported_dtype(
    const at::ScalarType dtype,
    const c10::DeviceType expected_device) {
  return dtype == at::kFloat || dtype == at::kHalf ||
      (expected_device == c10::DeviceType::CPU && dtype == at::kDouble);
}

void check_fused_bias_relu_inputs(
    const at::Tensor& x,
    const at::Tensor& bias,
    const c10::DeviceType expected_device) {
  TORCH_CHECK(
      x.device().type() == expected_device &&
          bias.device().type() == expected_device,
      "fused_bias_relu_v0: both inputs must be on the selected backend");
  TORCH_CHECK(
      x.device() == bias.device(),
      "fused_bias_relu_v0: x and bias must be on the same device, got ",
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
      is_supported_dtype(x.scalar_type(), expected_device),
      "fused_bias_relu_v0: only float32/float16 (plus CPU float64 for gradcheck) are supported, got ",
      x.scalar_type());
  TORCH_CHECK(
      x.is_contiguous() && bias.is_contiguous(),
      "fused_bias_relu_v0: x and bias must be contiguous");
}

at::Tensor fused_bias_relu_cpu(
    const at::Tensor& x,
    const at::Tensor& bias) {
  check_fused_bias_relu_inputs(x, bias, c10::DeviceType::CPU);
  return at::relu(at::add(x, bias));
}

at::Tensor fused_bias_relu_meta(
    const at::Tensor& x,
    const at::Tensor& bias) {
  check_fused_bias_relu_inputs(x, bias, c10::DeviceType::Meta);
  return at::empty_like(x);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(mini_kv, m) {
  m.def("fused_bias_relu_v0(Tensor x, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_kv, CPU, m) {
  m.impl("fused_bias_relu_v0", TORCH_FN(fused_bias_relu_cpu));
}

TORCH_LIBRARY_IMPL(mini_kv, Meta, m) {
  m.impl("fused_bias_relu_v0", TORCH_FN(fused_bias_relu_meta));
}

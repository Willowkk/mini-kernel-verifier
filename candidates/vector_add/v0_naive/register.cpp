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

void check_vector_add_inputs(
    const at::Tensor& a,
    const at::Tensor& b,
    const c10::DeviceType expected_device) {
  TORCH_CHECK(
      a.device().type() == expected_device &&
          b.device().type() == expected_device,
      "vector_add_v0: both inputs must be on the selected backend");
  TORCH_CHECK(
      a.device() == b.device(),
      "vector_add_v0: inputs must be on the same device, got ",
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
      is_supported_dtype(a.scalar_type(), expected_device),
      "vector_add_v0: only float32/float16 (plus CPU float64 for gradcheck) are supported, got ",
      a.scalar_type());
  TORCH_CHECK(
      a.is_contiguous() && b.is_contiguous(),
      "vector_add_v0: inputs must be contiguous");
}

at::Tensor vector_add_cpu(const at::Tensor& a, const at::Tensor& b) {
  check_vector_add_inputs(a, b, c10::DeviceType::CPU);
  return at::add(a, b);
}

at::Tensor vector_add_meta(const at::Tensor& a, const at::Tensor& b) {
  check_vector_add_inputs(a, b, c10::DeviceType::Meta);
  return at::empty_like(a);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(mini_kv, m) {
  m.def("vector_add_v0(Tensor a, Tensor b) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_kv, CPU, m) {
  m.impl("vector_add_v0", TORCH_FN(vector_add_cpu));
}

TORCH_LIBRARY_IMPL(mini_kv, Meta, m) {
  m.impl("vector_add_v0", TORCH_FN(vector_add_meta));
}

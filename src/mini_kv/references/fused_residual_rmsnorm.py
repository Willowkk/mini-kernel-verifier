from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .common import dtype_from, noncontiguous_last_dim, randn, shape_from

_LOW_PRECISION_DTYPES = {
    torch.float16,
    torch.bfloat16,
}


def _to_accumulation_dtype(tensor: torch.Tensor) -> torch.Tensor:
    """Use FP32 accumulation for low-precision inputs.""" #当输入是低精度张量时，转换为 FP32（单精度浮点数）再用于累加计算
    if tensor.dtype in _LOW_PRECISION_DTYPES:
        return tensor.float()
    return tensor


def reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference implementation of fused residual RMSNorm."""
    x_acc = _to_accumulation_dtype(x)
    residual_acc = _to_accumulation_dtype(residual)
    weight_acc = _to_accumulation_dtype(weight)

    # Keep residual addition and RMS reduction in the accumulation dtype.
    u = x_acc + residual_acc
    inv_rms = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)

    return (u * inv_rms * weight_acc).to(x.dtype)


""" 测试输入生成函数"""
def make_inputs(
    params: Mapping[str, Any], #一个配置字典，里面装着测试用例的各项参数，比如张量形状、数据类型、测试场景类型、eps 数值、随机数缩放系数等。
    *,
    device: str, # 张量存放的设备，比如 "cuda"、"cpu"
    seed: int,  #随机种子，保证每次生成的输入完全一致、结果可复现
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    #输出一个固定格式的二元组，第一个元素：(x, residual, weight, eps) 四元组，刚好可以直接解包之前的 reference 函数当入参
    #第二个元素：空字典 {}，没有额外的关键字参数

    """Create deterministic inputs from a Task Card case."""
    shape = shape_from(params)
    dtype = dtype_from(params)
    variant = str(params.get("variant", "valid"))
    eps = float(params.get("eps", 1.0e-5))

    hidden_size = shape[-1] if shape else 0
    scale = float(params.get("scale", 1.0))

    if variant == "noncontiguous":
        x = noncontiguous_last_dim(
            shape,
            dtype=dtype,
            device=device,
            seed=seed,
        )
    else:
        x = randn(
            shape,
            dtype=dtype,
            device=device,
            seed=seed,
            scale=scale,
        )

    residual = randn(
        shape,
        dtype=dtype,
        device=device,
        seed=seed + 1,
        scale=scale,
    )

    weight = randn(
        (hidden_size,),
        dtype=dtype,
        device=device,
        seed=seed + 2,
    )

    if variant == "zeros":
        x.zero_()
        residual.zero_()
        weight.fill_(1)

    elif variant == "residual_shape_mismatch":
        residual_shape = shape_from(params, "residual_shape")
        residual = randn(
            residual_shape,
            dtype=dtype,
            device=device,
            seed=seed + 1,
        )

    elif variant == "weight_shape_mismatch":
        weight_shape = shape_from(params, "weight_shape")
        weight = randn(
            weight_shape,
            dtype=dtype,
            device=device,
            seed=seed + 2,
        )

    elif variant == "weight_rank":
        weight = weight.reshape(1, hidden_size)

    elif variant == "dtype_mismatch":
        other_dtype = torch.float16 if dtype != torch.float16 else torch.float32
        residual = randn(
            shape,
            dtype=other_dtype,
            device=device,
            seed=seed + 1,
        )

    elif variant == "device_mismatch":
        other_device = "cpu" if str(device).startswith("cuda") else "cuda"
        residual = randn(
            shape,
            dtype=dtype,
            device=other_device,
            seed=seed + 1,
        )

    elif variant not in {
        "valid",
        "noncontiguous",
        "zeros",
    }:
        raise ValueError(
            f"unknown fused residual RMSNorm input variant: {variant}"
        )

    return (x, residual, weight, eps), {}

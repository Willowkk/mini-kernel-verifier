from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .common import dtype_from, noncontiguous_last_dim, randn, shape_from


def reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_float = x.float() if x.dtype in {torch.float16, torch.bfloat16} else x
    weight_float = weight.float() if weight.dtype in {torch.float16, torch.bfloat16} else weight
    inv_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + eps)
    return (x_float * inv_rms * weight_float).to(x.dtype)


def make_inputs(
    params: Mapping[str, Any], *, device: str, seed: int
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    shape = shape_from(params)
    dtype = dtype_from(params)
    variant = str(params.get("variant", "valid"))
    eps = float(params.get("eps", 1.0e-5))
    hidden = shape[-1] if shape else 0

    if variant == "noncontiguous":
        x = noncontiguous_last_dim(shape, dtype=dtype, device=device, seed=seed)
    else:
        scale = float(params.get("scale", 1.0))
        x = randn(shape, dtype=dtype, device=device, seed=seed, scale=scale)
    weight = randn((hidden,), dtype=dtype, device=device, seed=seed + 1)

    if variant == "zeros":
        x.zero_()
        weight.fill_(1)
    elif variant == "weight_shape_mismatch":
        weight_shape = shape_from(params, "weight_shape")
        weight = randn(weight_shape, dtype=dtype, device=device, seed=seed + 1)
    elif variant == "weight_rank":
        weight = weight.reshape(1, hidden)
    elif variant == "dtype_mismatch":
        other = torch.float16 if dtype != torch.float16 else torch.float32
        weight = randn((hidden,), dtype=other, device=device, seed=seed + 1)
    elif variant == "device_mismatch":
        other_device = "cpu" if str(device).startswith("cuda") else "cuda"
        weight = randn((hidden,), dtype=dtype, device=other_device, seed=seed + 1)
    elif variant not in {"valid", "noncontiguous", "zeros"}:
        raise ValueError(f"unknown rmsnorm input variant: {variant}")
    return (x, weight, eps), {}

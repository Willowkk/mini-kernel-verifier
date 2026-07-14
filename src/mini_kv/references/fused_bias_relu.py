from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .common import dtype_from, noncontiguous_last_dim, randn, shape_from


def reference(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.relu(x + bias)


def make_inputs(
    params: Mapping[str, Any], *, device: str, seed: int
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    shape = shape_from(params)
    dtype = dtype_from(params)
    variant = str(params.get("variant", "valid"))
    hidden = shape[-1] if shape else 0

    if variant == "noncontiguous":
        x = noncontiguous_last_dim(shape, dtype=dtype, device=device, seed=seed)
    else:
        x = randn(shape, dtype=dtype, device=device, seed=seed)
    bias = randn((hidden,), dtype=dtype, device=device, seed=seed + 1)

    if variant == "relu_edges":
        values = torch.tensor([-1.0, 0.0, 1.0], dtype=dtype, device=device)
        x = values.repeat((hidden + 2) // 3)[:hidden].reshape(1, hidden)
        bias.zero_()
    elif variant == "bias_shape_mismatch":
        bias_shape = shape_from(params, "bias_shape")
        bias = randn(bias_shape, dtype=dtype, device=device, seed=seed + 1)
    elif variant == "bias_rank":
        bias = bias.reshape(1, hidden)
    elif variant == "dtype_mismatch":
        other = torch.float16 if dtype != torch.float16 else torch.float32
        bias = randn((hidden,), dtype=other, device=device, seed=seed + 1)
    elif variant == "device_mismatch":
        other_device = "cpu" if str(device).startswith("cuda") else "cuda"
        bias = randn((hidden,), dtype=dtype, device=other_device, seed=seed + 1)
    elif variant not in {"valid", "noncontiguous", "relu_edges"}:
        raise ValueError(f"unknown fused_bias_relu input variant: {variant}")
    return (x, bias), {}

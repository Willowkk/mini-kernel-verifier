from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .common import dtype_from, noncontiguous_last_dim, randn, shape_from


def reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.add(a, b)


def make_inputs(
    params: Mapping[str, Any], *, device: str, seed: int
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    shape = shape_from(params)
    dtype = dtype_from(params)
    variant = str(params.get("variant", "valid"))

    if variant == "noncontiguous":
        a = noncontiguous_last_dim(shape, dtype=dtype, device=device, seed=seed)
    else:
        a = randn(shape, dtype=dtype, device=device, seed=seed)
    b = randn(shape, dtype=dtype, device=device, seed=seed + 1)

    if variant == "zeros":
        a.zero_()
        b.zero_()
    elif variant == "shape_mismatch":
        b_shape = shape_from(params, "b_shape")
        b = randn(b_shape, dtype=dtype, device=device, seed=seed + 1)
    elif variant == "dtype_mismatch":
        other = torch.float16 if dtype != torch.float16 else torch.float32
        b = randn(shape, dtype=other, device=device, seed=seed + 1)
    elif variant == "device_mismatch":
        other_device = "cpu" if str(device).startswith("cuda") else "cuda"
        b = randn(shape, dtype=dtype, device=other_device, seed=seed + 1)
    elif variant not in {"valid", "noncontiguous", "zeros"}:
        raise ValueError(f"unknown vector_add input variant: {variant}")
    return (a, b), {}

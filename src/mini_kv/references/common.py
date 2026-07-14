from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
}


def shape_from(params: Mapping[str, Any], key: str = "shape") -> tuple[int, ...]:
    value = params.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{key} must be a sequence of dimensions")
    shape = tuple(int(dimension) for dimension in value)
    if any(dimension < 0 for dimension in shape):
        raise ValueError(f"{key} dimensions must be >= 0")
    return shape


def dtype_from(params: Mapping[str, Any]) -> torch.dtype:
    name = str(params.get("dtype", "float32"))
    try:
        return DTYPES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype name: {name}") from exc


def make_generator(device: str | torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=torch.device(device)).manual_seed(seed)


def randn(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    seed: int,
    scale: float = 1.0,
) -> torch.Tensor:
    if not (dtype.is_floating_point or dtype.is_complex):
        return torch.randint(
            -3,
            4,
            shape,
            dtype=dtype,
            device=device,
            generator=make_generator(device, seed),
        )
    result = torch.randn(
        shape,
        dtype=dtype,
        device=device,
        generator=make_generator(device, seed),
    )
    return result.mul_(scale)


def noncontiguous_last_dim(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    seed: int,
) -> torch.Tensor:
    if not shape or shape[-1] == 0:
        raise ValueError("noncontiguous test requires a non-empty last dimension")
    base_shape = (*shape[:-1], shape[-1] * 2)
    return randn(base_shape, dtype=dtype, device=device, seed=seed)[..., ::2]


def metadata(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "device": str(tensor.device),
        "contiguous": tensor.is_contiguous(),
        "stride": list(tensor.stride()),
        "requires_grad": tensor.requires_grad,
    }

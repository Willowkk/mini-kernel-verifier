"""Resolve dispatcher operators and install explicit autograd formulas."""

from __future__ import annotations

from typing import Any

import torch

_AUTOGRAD_REGISTERED: set[str] = set()


def implements_task_operator(task_operator: str, qualname: str) -> bool:
    """Return whether a dispatcher name is a version of the logical Task Card operator."""
    try:
        _, registered_name = qualname.split("::", 1)
    except ValueError:
        return False
    return registered_name == task_operator or registered_name.startswith(f"{task_operator}_")


def resolve_operator(qualname: str) -> torch._ops.OpOverload:
    try:
        namespace, name = qualname.split("::", 1)
        packet = getattr(getattr(torch.ops, namespace), name)
        return packet.default
    except (AttributeError, ValueError) as exc:
        raise LookupError(f"dispatcher operator is not registered: {qualname}") from exc


def _register_vector_add(qualname: str) -> None:
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del ctx, inputs, output

    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del ctx
        return grad_output, grad_output

    torch.library.register_autograd(qualname, backward, setup_context=setup_context)


def _register_fused_bias_relu(qualname: str) -> None:
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        x, bias = inputs
        ctx.save_for_backward(x, bias)

    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, bias = ctx.saved_tensors
        grad = grad_output * ((x + bias) > 0).to(grad_output.dtype)
        reduction_dims = tuple(range(grad.ndim - 1))
        grad_bias = grad.sum(dim=reduction_dims) if reduction_dims else grad
        return grad, grad_bias

    torch.library.register_autograd(qualname, backward, setup_context=setup_context)

def _register_fused_residual_rmsnorm(
    qualname: str,
) -> None:
    def setup_context(
        ctx: Any,
        inputs: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        del output

        x, residual, weight, eps = inputs
        ctx.save_for_backward(x, residual, weight)
        ctx.eps = float(eps)

    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        None,
    ]:
        x, residual, weight = ctx.saved_tensors

        compute_dtype = (
            torch.float32
            if x.dtype == torch.float16
            else x.dtype
        )

        u = (
            x.to(compute_dtype)
            + residual.to(compute_dtype)
        )
        weight_compute = weight.to(compute_dtype)
        grad_compute = grad_output.to(compute_dtype)

        inv_rms = torch.rsqrt(
            u.square().mean(
                dim=-1,
                keepdim=True,
            )
            + ctx.eps
        )

        weighted_grad = (
            grad_compute * weight_compute
        )

        projection = (
            weighted_grad * u
        ).mean(
            dim=-1,
            keepdim=True,
        )

        grad_u = (
            inv_rms * weighted_grad
            - u * inv_rms.pow(3) * projection
        )

        reduction_dims = tuple(
            range(u.ndim - 1)
        )

        grad_weight_term = (
            grad_compute * u * inv_rms
        )

        grad_weight = (
            grad_weight_term.sum(
                dim=reduction_dims
            )
            if reduction_dims
            else grad_weight_term
        )

        grad_u = grad_u.to(x.dtype)

        return (
            grad_u,
            grad_u.to(residual.dtype),
            grad_weight.to(weight.dtype),
            None,
        )

    torch.library.register_autograd(
        qualname,
        backward,
        setup_context=setup_context,
    )

def _register_rmsnorm(qualname: str) -> None:
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        x, weight, eps = inputs
        ctx.save_for_backward(x, weight)
        ctx.eps = float(eps)

    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, weight = ctx.saved_tensors
        compute_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
        x_compute = x.to(compute_dtype)
        weight_compute = weight.to(compute_dtype)
        grad_compute = grad_output.to(compute_dtype)
        inv_rms = torch.rsqrt(x_compute.square().mean(dim=-1, keepdim=True) + ctx.eps)
        weighted_grad = grad_compute * weight_compute
        projection = (weighted_grad * x_compute).mean(dim=-1, keepdim=True)
        grad_x = inv_rms * weighted_grad - x_compute * inv_rms.pow(3) * projection
        reduction_dims = tuple(range(x.ndim - 1))
        grad_weight_term = grad_compute * x_compute * inv_rms
        grad_weight = (
            grad_weight_term.sum(dim=reduction_dims) if reduction_dims else grad_weight_term
        )
        return grad_x.to(x.dtype), grad_weight.to(weight.dtype), None

    torch.library.register_autograd(qualname, backward, setup_context=setup_context)


def register_autograd(qualname: str) -> bool:
    if qualname in _AUTOGRAD_REGISTERED:
        return False
    name = qualname.split("::", 1)[-1]
    if name.startswith("vector_add"):
        _register_vector_add(qualname)
    elif name.startswith("fused_bias_relu"):
        _register_fused_bias_relu(qualname)
    elif name.startswith("fused_residual_rmsnorm"):
        _register_fused_residual_rmsnorm(qualname)
    elif name.startswith("rmsnorm"):
        _register_rmsnorm(qualname)
    else:
        return False
    _AUTOGRAD_REGISTERED.add(qualname)
    return True

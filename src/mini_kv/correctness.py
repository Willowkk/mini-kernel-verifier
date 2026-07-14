"""Numerical, contract, opcheck, and gradcheck validation."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .models import CaseSpec, TaskCard
from .references.common import metadata
from .util import import_symbol, safe_float, stable_seed, utc_now


def _clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        clone = value.detach().clone(memory_format=torch.preserve_format)
        clone.requires_grad_(value.requires_grad)
        return clone
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def _tensor_inputs(args: Sequence[Any], kwargs: Mapping[str, Any]) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []

    def visit(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)

    visit(args)
    visit(kwargs)
    return tensors


def _synchronize_if_needed(args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    if any(tensor.is_cuda for tensor in _tensor_inputs(args, kwargs)):
        torch.cuda.synchronize()


def _compare_tensor(
    actual: torch.Tensor, expected: torch.Tensor, *, rtol: float, atol: float
) -> tuple[bool, dict[str, Any], str | None]:
    if actual.shape != expected.shape:
        return (
            False,
            {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            (f"shape mismatch: actual={list(actual.shape)} expected={list(expected.shape)}"),
        )
    if actual.dtype != expected.dtype:
        return (
            False,
            {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            (f"dtype mismatch: actual={actual.dtype} expected={expected.dtype}"),
        )
    if actual.device != expected.device:
        return (
            False,
            {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            (f"device mismatch: actual={actual.device} expected={expected.device}"),
        )
    if actual.numel() == 0:
        return True, {"max_abs_error": 0.0, "max_rel_error": 0.0, "mismatch_count": 0}, None

    actual_float = actual.detach().to(torch.float64)
    expected_float = expected.detach().to(torch.float64)
    finite = torch.isfinite(actual_float) & torch.isfinite(expected_float)
    same_nonfinite = (
        (torch.isnan(actual_float) & torch.isnan(expected_float))
        | (torch.isposinf(actual_float) & torch.isposinf(expected_float))
        | (torch.isneginf(actual_float) & torch.isneginf(expected_float))
    )
    absolute = torch.abs(actual_float - expected_float)
    safe_absolute = torch.where(finite, absolute, torch.zeros_like(absolute))
    denominator = torch.clamp(torch.abs(expected_float), min=torch.finfo(torch.float64).tiny)
    relative = safe_absolute / denominator
    close = torch.isclose(actual_float, expected_float, rtol=rtol, atol=atol, equal_nan=False)
    close = close | same_nonfinite
    mismatch_count = int((~close).sum().item())
    has_nonfinite_mismatch = bool(((~finite) & (~same_nonfinite)).any().item())
    metrics = {
        "max_abs_error": None if has_nonfinite_mismatch else safe_float(safe_absolute.max().item()),
        "max_rel_error": None if has_nonfinite_mismatch else safe_float(relative.max().item()),
        "mismatch_count": mismatch_count,
    }
    return (
        mismatch_count == 0,
        metrics,
        None if mismatch_count == 0 else f"{mismatch_count} values differ",
    )


def _exception(exc: BaseException, stage: str) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc), "stage": stage}


def _case_seed(card: TaskCard, case: CaseSpec) -> int:
    return stable_seed(card.task_id, case.case_id, base=card.seed)


def _input_metadata(args: Sequence[Any], kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [metadata(tensor) for tensor in _tensor_inputs(args, kwargs)]


def _tensor_unchanged(after: torch.Tensor, before: torch.Tensor) -> bool:
    if after.dtype.is_floating_point or after.dtype.is_complex:
        return bool(torch.allclose(after, before, rtol=0.0, atol=0.0, equal_nan=True))
    return torch.equal(after, before)


def _run_case(
    card: TaskCard,
    case: CaseSpec,
    operator: Any,
    reference: Any,
    input_factory: Any,
) -> dict[str, Any]:
    seed = _case_seed(card, case)
    started = time.perf_counter()
    base = {
        "case_id": case.case_id,
        "kind": case.kind,
        "seed": seed,
        "input_spec": case.params,
        "expected_outcome": "error" if case.kind == "negative" else "match_reference",
    }
    try:
        args, kwargs = input_factory(case.params, device=card.device, seed=seed)
    except Exception as exc:
        return {
            **base,
            "inputs": [],
            "passed": False,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            "message": "input factory failed",
            "exception": _exception(exc, "input_factory"),
        }
    base["inputs"] = _input_metadata(args, kwargs)

    if case.kind == "negative":
        try:
            operator(*args, **kwargs)
            _synchronize_if_needed(args, kwargs)
        except Exception as exc:
            matched = (
                re.search(case.expected_error or ".*", str(exc), flags=re.IGNORECASE) is not None
            )
            return {
                **base,
                "passed": matched,
                "duration_ms": (time.perf_counter() - started) * 1000.0,
                "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
                "message": "expected error matched" if matched else "error did not match pattern",
                "exception": _exception(exc, "candidate"),
            }
        return {
            **base,
            "passed": False,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            "message": "candidate accepted an invalid input",
            "exception": None,
        }

    reference_args, reference_kwargs = _clone(args), _clone(kwargs)
    candidate_args, candidate_kwargs = _clone(args), _clone(kwargs)
    snapshots = _clone((candidate_args, candidate_kwargs))
    try:
        with torch.inference_mode():
            expected = reference(*reference_args, **reference_kwargs)
            _synchronize_if_needed(reference_args, reference_kwargs)
    except Exception as exc:
        return {
            **base,
            "passed": False,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            "message": "reference failed",
            "exception": _exception(exc, "reference"),
        }
    try:
        with torch.inference_mode():
            actual = operator(*candidate_args, **candidate_kwargs)
            _synchronize_if_needed(candidate_args, candidate_kwargs)
    except Exception as exc:
        return {
            **base,
            "passed": False,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            "message": "candidate failed",
            "exception": _exception(exc, "candidate"),
        }

    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return {
            **base,
            "passed": False,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
            "metrics": {"max_abs_error": None, "max_rel_error": None, "mismatch_count": None},
            "message": "this verifier version requires a Tensor output",
            "exception": None,
        }

    before_args, before_kwargs = snapshots
    mutated = any(
        not _tensor_unchanged(after, before)
        for after, before in zip(
            _tensor_inputs(candidate_args, candidate_kwargs),
            _tensor_inputs(before_args, before_kwargs),
            strict=True,
        )
    )
    tolerance = card.tolerances[case.dtype]
    close, metrics, message = _compare_tensor(
        actual, expected, rtol=tolerance.rtol, atol=tolerance.atol
    )
    if mutated:
        close = False
        message = "candidate mutated an input declared immutable"
    return {
        **base,
        "passed": close,
        "duration_ms": (time.perf_counter() - started) * 1000.0,
        "metrics": metrics,
        "output": metadata(actual),
        "message": message,
        "exception": None,
        "input_mutated": mutated,
    }


def _run_opcheck(card: TaskCard, operator: Any, input_factory: Any) -> dict[str, Any]:
    if not card.opcheck.enabled:
        return {"enabled": False, "passed": None, "cases": []}
    results: list[dict[str, Any]] = []
    for case_id in card.opcheck.case_ids:
        case = card.case_by_id(case_id)
        seed = _case_seed(card, case)
        try:
            args, kwargs = input_factory(case.params, device=card.device, seed=seed)
            tolerance = card.tolerances[case.dtype]
            outcome = torch.library.opcheck(
                operator,
                args,
                kwargs,
                test_utils=card.opcheck.test_utils,
                raise_exception=False,
                atol=tolerance.atol,
                rtol=tolerance.rtol,
            )
            normalized = {key: str(value) for key, value in outcome.items()}
            passed = all(value == "SUCCESS" for value in normalized.values())
            results.append(
                {"case_id": case_id, "passed": passed, "results": normalized, "exception": None}
            )
        except Exception as exc:
            results.append(
                {
                    "case_id": case_id,
                    "passed": False,
                    "results": {},
                    "exception": _exception(exc, "opcheck"),
                }
            )
    return {
        "enabled": True,
        "passed": bool(results) and all(item["passed"] for item in results),
        "test_utils": list(card.opcheck.test_utils),
        "cases": results,
    }


def _run_gradcheck(card: TaskCard, operator: Any, input_factory: Any) -> dict[str, Any]:
    config = card.gradcheck
    if not config.enabled:
        return {"enabled": False, "passed": None, "exception": None}
    seed = stable_seed(card.task_id, "gradcheck", base=card.seed)
    try:
        args, kwargs = input_factory(config.params, device=config.device, seed=seed)

        def require_grad(value: Any) -> Any:
            if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
                return value.detach().requires_grad_(True)
            return value

        args = tuple(require_grad(value) for value in args)

        def function(*function_args: Any) -> Any:
            return operator(*function_args, **kwargs)

        passed = bool(
            torch.autograd.gradcheck(
                function,
                args,
                eps=config.eps,
                atol=config.atol,
                rtol=config.rtol,
                raise_exception=True,
                fast_mode=False,
            )
        )
        return {
            "enabled": True,
            "passed": passed,
            "device": config.device,
            "params": config.params,
            "exception": None,
        }
    except Exception as exc:
        return {
            "enabled": True,
            "passed": False,
            "device": config.device,
            "params": config.params,
            "exception": _exception(exc, "gradcheck"),
        }


def run_correctness(card: TaskCard, operator: Any) -> dict[str, Any]:
    reference = import_symbol(card.reference)
    input_factory = import_symbol(card.input_factory)
    cases = [
        _run_case(card, case, operator, reference, input_factory) for case in card.correctness_cases
    ]
    opcheck = _run_opcheck(card, operator, input_factory)
    gradcheck = _run_gradcheck(card, operator, input_factory)
    passed_cases = sum(bool(case["passed"]) for case in cases)
    core = [case for case in cases if case["kind"] == "positive"]
    overall = (
        passed_cases == len(cases)
        and (opcheck["passed"] is not False)
        and (gradcheck["passed"] is not False)
    )
    return {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": card.task_id,
        "operator": card.operator,
        "tolerances": {
            dtype: {"rtol": tolerance.rtol, "atol": tolerance.atol}
            for dtype, tolerance in card.tolerances.items()
        },
        "counts": {
            "total": len(cases),
            "passed": passed_cases,
            "failed": len(cases) - passed_cases,
            "core_total": len(core),
            "core_passed": sum(bool(case["passed"]) for case in core),
        },
        "all_passed": overall,
        "opcheck": opcheck,
        "gradcheck": gradcheck,
        "cases": cases,
    }

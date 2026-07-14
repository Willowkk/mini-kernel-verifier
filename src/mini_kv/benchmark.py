"""Reproducible CUDA Event benchmarking and quality gates."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .models import CaseSpec, TaskCard
from .util import canonical_json, import_symbol, safe_float, sha256_text, stable_seed, utc_now

BENCHMARK_PROTOCOL_VERSION = "cuda_event_v2"


def benchmark_suite_definition(card: TaskCard) -> dict[str, Any]:
    """Return the normalized semantics that make two benchmark suites comparable."""

    cases = []
    for case_id in card.benchmark.case_ids:
        case = card.case_by_id(case_id)
        tolerance = card.tolerances[case.dtype]
        cases.append(
            {
                "case_id": case.case_id,
                "kind": case.kind,
                "params": case.params,
                "derived_seed": stable_seed(
                    card.task_id,
                    case.case_id,
                    "benchmark",
                    base=card.seed,
                ),
                "tolerance": {"rtol": tolerance.rtol, "atol": tolerance.atol},
            }
        )
    return {
        "schema_version": card.schema_version,
        "task_id": card.task_id,
        "operator": card.operator,
        "operator_version": card.operator_version,
        "reference": card.reference,
        "input_factory": card.input_factory,
        "device": card.device,
        "seed": card.seed,
        "benchmark": {
            "enabled": card.benchmark.enabled,
            "case_ids": list(card.benchmark.case_ids),
            "primary_case_id": card.benchmark.primary_case_id,
            "warmup": card.benchmark.warmup,
            "iterations": card.benchmark.iterations,
            "repeats": card.benchmark.repeats,
            "max_cv": card.benchmark.max_cv,
            "max_p95_cv": card.benchmark.max_p95_cv,
            "timer": "cuda_event",
            "protocol_version": BENCHMARK_PROTOCOL_VERSION,
        },
        "cases": cases,
    }


def benchmark_suite_sha256(card: TaskCard) -> str:
    return sha256_text(canonical_json(benchmark_suite_definition(card)))


def _percentile(samples: list[float], value: float) -> float:
    return float(np.percentile(np.asarray(samples, dtype=np.float64), value, method="linear"))


def _repeat_robust_stats(values: list[float]) -> tuple[float, float, float]:
    if not values:
        raise ValueError("repeat summary list cannot be empty")
    center = statistics.median(values)
    mad = statistics.median(abs(value - center) for value in values)
    robust_cv = (1.4826 * mad / center) if center > 0 else math.inf
    return center, mad, robust_cv


def latency_stats(
    samples: list[float],
    repeat_medians: list[float],
    repeat_p95s: list[float],
) -> dict[str, Any]:
    if not samples:
        raise ValueError("latency sample list cannot be empty")
    mean = statistics.fmean(samples)
    standard_deviation = statistics.pstdev(samples)
    _, median_mad, median_robust_cv = _repeat_robust_stats(repeat_medians)
    _, p95_mad, p95_robust_cv = _repeat_robust_stats(repeat_p95s)
    return {
        "count": len(samples),
        "min_us": safe_float(min(samples)),
        "mean_us": safe_float(mean),
        "p50_us": safe_float(_percentile(samples, 50)),
        "p95_us": safe_float(_percentile(samples, 95)),
        "std_us": safe_float(standard_deviation),
        "cv": safe_float(standard_deviation / mean if mean > 0 else math.inf),
        "repeat_medians_us": [safe_float(value) for value in repeat_medians],
        "repeat_median_mad_us": safe_float(median_mad),
        "repeat_median_robust_cv": safe_float(median_robust_cv),
        "repeat_p95s_us": [safe_float(value) for value in repeat_p95s],
        "repeat_p95_mad_us": safe_float(p95_mad),
        "repeat_p95_robust_cv": safe_float(p95_robust_cv),
    }


def _measure_repeat(function: Callable[[], Any], iterations: int) -> list[float]:
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    with torch.inference_mode():
        for start, end in zip(starts, ends, strict=True):
            start.record()
            function()
            end.record()
    ends[-1].synchronize()
    return [
        float(start.elapsed_time(end) * 1000.0) for start, end in zip(starts, ends, strict=True)
    ]


def _warmup(functions: tuple[Callable[[], Any], Callable[[], Any]], count: int) -> None:
    with torch.inference_mode():
        for _ in range(count):
            functions[0]()
            functions[1]()
    torch.cuda.synchronize()


def _benchmark_case(
    card: TaskCard,
    case: CaseSpec,
    operator: Any,
    reference: Any,
    input_factory: Any,
) -> dict[str, Any]:
    config = card.benchmark
    seed = stable_seed(card.task_id, case.case_id, "benchmark", base=card.seed)
    args, kwargs = input_factory(case.params, device=card.device, seed=seed)
    if not any(isinstance(arg, torch.Tensor) and arg.is_cuda for arg in args):
        raise RuntimeError("CUDA Event benchmark requires CUDA tensor inputs")

    def candidate_call() -> Any:
        return operator(*args, **kwargs)

    def reference_call() -> Any:
        return reference(*args, **kwargs)

    tolerance = card.tolerances[case.dtype]
    with torch.inference_mode():
        candidate_output = candidate_call()
        reference_output = reference_call()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        candidate_output,
        reference_output,
        rtol=tolerance.rtol,
        atol=tolerance.atol,
        equal_nan=False,
    )

    _warmup((candidate_call, reference_call), config.warmup)
    candidate_samples: list[float] = []
    reference_samples: list[float] = []
    candidate_repeat_medians: list[float] = []
    reference_repeat_medians: list[float] = []
    candidate_repeat_p95s: list[float] = []
    reference_repeat_p95s: list[float] = []
    order: list[str] = []
    for repeat in range(config.repeats):
        if repeat % 2 == 0:
            first_name, first, second_name, second = (
                "candidate",
                candidate_call,
                "reference",
                reference_call,
            )
        else:
            first_name, first, second_name, second = (
                "reference",
                reference_call,
                "candidate",
                candidate_call,
            )
        first_samples = _measure_repeat(first, config.iterations)
        second_samples = _measure_repeat(second, config.iterations)
        order.append(f"{first_name}_then_{second_name}")
        for name, values in ((first_name, first_samples), (second_name, second_samples)):
            if name == "candidate":
                candidate_samples.extend(values)
                candidate_repeat_medians.append(statistics.median(values))
                candidate_repeat_p95s.append(_percentile(values, 95))
            else:
                reference_samples.extend(values)
                reference_repeat_medians.append(statistics.median(values))
                reference_repeat_p95s.append(_percentile(values, 95))

    candidate_stats = latency_stats(
        candidate_samples,
        candidate_repeat_medians,
        candidate_repeat_p95s,
    )
    reference_stats = latency_stats(
        reference_samples,
        reference_repeat_medians,
        reference_repeat_p95s,
    )
    candidate_p50 = float(candidate_stats["p50_us"])
    reference_p50 = float(reference_stats["p50_us"])
    speedup = reference_p50 / candidate_p50 if candidate_p50 > 0 else math.inf
    work_items = int(candidate_output.numel())
    throughput = work_items * 1.0e6 / candidate_p50 if candidate_p50 > 0 else math.inf
    valid_samples = all(
        value > 0 and math.isfinite(value) for value in candidate_samples + reference_samples
    )
    candidate_cv = candidate_stats["repeat_median_robust_cv"]
    reference_cv = reference_stats["repeat_median_robust_cv"]
    candidate_p95_cv = candidate_stats["repeat_p95_robust_cv"]
    stable = (
        candidate_cv is not None
        and reference_cv is not None
        and candidate_p95_cv is not None
        and candidate_cv <= config.max_cv
        and reference_cv <= config.max_cv
        and candidate_p95_cv <= config.max_p95_cv
    )
    quality = "valid" if valid_samples and stable else "unstable"
    return {
        "case_id": case.case_id,
        "input_spec": case.params,
        "seed": seed,
        "order": order,
        "work_items": work_items,
        "candidate": {"raw_samples_us": candidate_samples, "stats": candidate_stats},
        "reference": {"raw_samples_us": reference_samples, "stats": reference_stats},
        "speedup": safe_float(speedup),
        "throughput": {
            "value": safe_float(throughput),
            "unit": "output_elements_per_second",
            "formula": "output_numel * 1e6 / candidate_p50_us",
        },
        "quality": quality,
        "quality_reasons": []
        if quality == "valid"
        else [
            reason
            for condition, reason in (
                (not valid_samples, "non-positive or non-finite timing sample"),
                (
                    not stable,
                    "candidate/reference P50 repeat-level robust CV exceeds "
                    f"{config.max_cv:.1%}, or candidate P95 exceeds "
                    f"{config.max_p95_cv:.1%}",
                ),
            )
            if condition
        ],
    }


def run_benchmark(card: TaskCard, operator: Any) -> dict[str, Any]:
    if not card.benchmark.enabled:
        return {
            "schema_version": "1.0.0",
            "created_at": utc_now(),
            "task_id": card.task_id,
            "enabled": False,
            "quality": "not_requested",
            "cases": [],
        }
    if card.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("benchmark requested but CUDA is unavailable")
    reference = import_symbol(card.reference)
    input_factory = import_symbol(card.input_factory)
    cases = [
        _benchmark_case(card, card.case_by_id(case_id), operator, reference, input_factory)
        for case_id in card.benchmark.case_ids
    ]
    valid_speedups = [float(case["speedup"]) for case in cases if case["quality"] == "valid"]
    geomean = (
        math.exp(statistics.fmean(math.log(value) for value in valid_speedups))
        if valid_speedups and len(valid_speedups) == len(cases)
        else None
    )
    quality = "valid" if cases and all(case["quality"] == "valid" for case in cases) else "unstable"
    return {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": card.task_id,
        "enabled": True,
        "timer": "cuda_event",
        "unit": "us",
        "warmup": card.benchmark.warmup,
        "iterations": card.benchmark.iterations,
        "repeats": card.benchmark.repeats,
        "sample_count_per_implementation": card.benchmark.iterations * card.benchmark.repeats,
        "primary_case_id": card.benchmark.primary_case_id,
        "suite_sha256": benchmark_suite_sha256(card),
        "quality": quality,
        "geomean_speedup": safe_float(geomean),
        "cases": cases,
    }

from __future__ import annotations

import math
import statistics
from dataclasses import replace
from typing import Any

import pytest

from mini_kv.benchmark import (
    benchmark_suite_definition,
    benchmark_suite_sha256,
    latency_stats,
    run_benchmark,
)
from mini_kv.models import CaseSpec, Tolerance


def test_latency_stats_uses_linear_percentiles_and_population_std() -> None:
    samples = [1.0, 2.0, 3.0, 4.0]

    stats = latency_stats(
        samples,
        repeat_medians=[1.0, 3.0],
        repeat_p95s=[1.9, 3.9],
    )

    assert stats["count"] == 4
    assert stats["min_us"] == pytest.approx(1.0)
    assert stats["mean_us"] == pytest.approx(2.5)
    assert stats["p50_us"] == pytest.approx(2.5)
    assert stats["p95_us"] == pytest.approx(3.85)
    assert stats["std_us"] == pytest.approx(statistics.pstdev(samples))
    assert stats["cv"] == pytest.approx(statistics.pstdev(samples) / 2.5)
    assert stats["repeat_median_mad_us"] == pytest.approx(1.0)
    assert stats["repeat_median_robust_cv"] == pytest.approx(1.4826 / 2.0)
    assert stats["repeat_p95_mad_us"] == pytest.approx(1.0)
    assert stats["repeat_p95_robust_cv"] == pytest.approx(1.4826 / 2.9)


def test_latency_stats_reports_zero_jitter() -> None:
    stats = latency_stats(
        [8.0, 8.0, 8.0],
        repeat_medians=[8.0, 8.0, 8.0],
        repeat_p95s=[8.0, 8.0, 8.0],
    )

    assert stats["std_us"] == 0.0
    assert stats["cv"] == 0.0
    assert stats["repeat_median_mad_us"] == 0.0
    assert stats["repeat_median_robust_cv"] == 0.0
    assert stats["repeat_p95_robust_cv"] == 0.0


def test_latency_stats_never_exposes_non_finite_cv() -> None:
    stats = latency_stats(
        [0.0, 0.0],
        repeat_medians=[0.0, 0.0],
        repeat_p95s=[0.0, 0.0],
    )

    assert stats["cv"] is None
    assert stats["repeat_median_robust_cv"] is None
    assert stats["repeat_p95_robust_cv"] is None
    assert not any(
        isinstance(value, float) and not math.isfinite(value) for value in stats.values()
    )


def test_latency_stats_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        latency_stats([], repeat_medians=[], repeat_p95s=[])


def test_disabled_benchmark_is_cpu_safe(task_card_factory: Any) -> None:
    card = task_card_factory(benchmark_enabled=False, device="cpu")

    result = run_benchmark(card, operator=lambda value: value)

    assert result["enabled"] is False
    assert result["quality"] == "not_requested"
    assert result["cases"] == []


def test_enabled_benchmark_rejects_cpu_execution(task_card_factory: Any) -> None:
    card = task_card_factory(benchmark_enabled=True, device="cpu")

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        run_benchmark(card, operator=lambda value: value)


def test_suite_hash_binds_seed_and_normalized_input_measurement_semantics(
    task_card_factory: Any,
) -> None:
    card = task_card_factory()
    definition = benchmark_suite_definition(card)

    assert definition["seed"] == card.seed
    assert definition["input_factory"] == card.input_factory
    assert definition["reference"] == card.reference
    assert definition["device"] == card.device
    assert definition["benchmark"] == {
        "enabled": True,
        "case_ids": ["primary"],
        "primary_case_id": "primary",
        "warmup": 0,
        "iterations": 1,
        "repeats": 1,
        "max_cv": 0.05,
        "max_p95_cv": 0.15,
        "timer": "cuda_event",
        "protocol_version": "cuda_event_v2",
    }
    assert definition["cases"] == [
        {
            "case_id": "primary",
            "kind": "benchmark",
            "params": {"shape": [1024], "dtype": "float32"},
            "derived_seed": definition["cases"][0]["derived_seed"],
            "tolerance": {"rtol": 1.0e-5, "atol": 1.0e-6},
        }
    ]

    changed_case = CaseSpec(
        case_id="primary",
        kind="benchmark",
        params={"shape": [2048], "dtype": "float32"},
    )
    variants = [
        replace(card, seed=card.seed + 1),
        replace(card, operator="different_operator"),
        replace(card, operator_version="v1"),
        replace(card, reference="mini_kv.references.vector_add:other_reference"),
        replace(card, input_factory="mini_kv.references.vector_add:other_factory"),
        replace(card, device="cuda"),
        replace(card, cases=(changed_case,)),
        replace(card, tolerances={"float32": Tolerance(rtol=2.0e-5, atol=1.0e-6)}),
        replace(card, benchmark=replace(card.benchmark, warmup=1)),
        replace(card, benchmark=replace(card.benchmark, iterations=2)),
        replace(card, benchmark=replace(card.benchmark, repeats=2)),
        replace(card, benchmark=replace(card.benchmark, max_cv=0.10)),
        replace(card, benchmark=replace(card.benchmark, primary_case_id=None)),
    ]
    base_hash = benchmark_suite_sha256(card)

    assert all(benchmark_suite_sha256(variant) != base_hash for variant in variants)


def test_suite_hash_is_deterministic(task_card_factory: Any) -> None:
    card = task_card_factory()

    assert benchmark_suite_sha256(card) == benchmark_suite_sha256(card)

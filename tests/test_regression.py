from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mini_kv.regression import run_regression


def benchmark_result(
    p50_us: float,
    p95_us: float,
    *,
    suite_sha256: str = "suite-v1",
    quality: str = "valid",
) -> dict[str, Any]:
    return {
        "suite_sha256": suite_sha256,
        "quality": quality,
        "cases": [
            {
                "case_id": "primary",
                "candidate": {"stats": {"p50_us": p50_us, "p95_us": p95_us}},
            }
        ],
    }


def write_baseline(
    path: Path,
    benchmark: dict[str, Any],
    *,
    task_id: str = "vector_add_regression",
    operator_version: str = "v0",
    environment_key: str = "env-v1",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "operator_version": operator_version,
                "suite_sha256": benchmark["suite_sha256"],
                "environment_key": environment_key,
                "attempt_id": "baseline-attempt",
                "benchmark": benchmark,
            }
        ),
        encoding="utf-8",
    )


def test_exactly_five_percent_regression_is_within_threshold(
    task_card_factory: Any,
) -> None:
    card = task_card_factory()
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(105.0, 110.0),
        environment_key="env-v1",
    )

    assert result["status"] == "PASS"
    assert result["cases"][0]["initial_breach"] is False
    assert result["cases"][0]["p50_delta"] == pytest.approx(0.05)


def test_p50_breach_requires_confirmation_batch(task_card_factory: Any) -> None:
    card = task_card_factory(confirm_breaches=True)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
    )

    assert result["status"] == "NEEDS_CONFIRMATION"
    assert result["cases"][0]["status"] == "NEEDS_CONFIRMATION"
    assert result["cases"][0]["initial_breach"] is True


def test_repeated_p50_breach_fails_after_confirmation(task_card_factory: Any) -> None:
    card = task_card_factory(confirm_breaches=True)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
        confirmation=benchmark_result(107.0, 111.0),
    )

    assert result["status"] == "FAIL"
    assert result["cases"][0]["status"] == "FAIL"
    assert result["cases"][0]["confirmation_delta"] == pytest.approx(0.07)


def test_unrepeated_breach_is_classified_as_noise(task_card_factory: Any) -> None:
    card = task_card_factory(confirm_breaches=True)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
        confirmation=benchmark_result(104.0, 111.0),
    )

    assert result["status"] == "WARN_NOISY"
    assert result["cases"][0]["status"] == "WARN_NOISY"


def test_unstable_confirmation_cannot_confirm_regression(task_card_factory: Any) -> None:
    card = task_card_factory(confirm_breaches=True)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
        confirmation=benchmark_result(200.0, 210.0, quality="unstable"),
    )

    assert result["status"] == "WARN_NOISY"
    assert result["cases"][0]["status"] == "WARN_NOISY"
    assert result["cases"][0]["confirmation_delta"] is None
    assert "stability quality gate" in result["cases"][0]["warnings"][0]


def test_disabling_confirmation_makes_initial_breach_fail_immediately(
    task_card_factory: Any,
) -> None:
    card = task_card_factory(confirm_breaches=False)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
    )

    assert result["status"] == "FAIL"
    assert result["cases"][0]["initial_breach"] is True


def test_confirmation_exactly_at_threshold_does_not_confirm_regression(
    task_card_factory: Any,
) -> None:
    card = task_card_factory(confirm_breaches=True)
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(106.0, 110.0),
        environment_key="env-v1",
        confirmation=benchmark_result(105.0, 111.0),
    )

    assert result["status"] == "WARN_NOISY"
    assert result["cases"][0]["status"] == "WARN_NOISY"
    assert result["cases"][0]["confirmation_delta"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("current_environment", "suite_sha256", "mismatch_field"),
    [
        ("env-v2", "suite-v1", "environment_key"),
        ("env-v1", "suite-v2", "suite_sha256"),
    ],
)
def test_incomparable_runs_do_not_report_regression(
    task_card_factory: Any,
    current_environment: str,
    suite_sha256: str,
    mismatch_field: str,
) -> None:
    card = task_card_factory()
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(150.0, 160.0, suite_sha256=suite_sha256),
        environment_key=current_environment,
    )

    assert result["status"] == "INCOMPARABLE"
    assert result["comparability"]["matched"] is False
    assert mismatch_field in {
        mismatch["field"] for mismatch in result["comparability"]["mismatches"]
    }
    assert result["cases"] == []


def test_unstable_current_benchmark_is_not_compared(task_card_factory: Any) -> None:
    card = task_card_factory()
    write_baseline(card.regression.baseline, benchmark_result(100.0, 110.0))

    result = run_regression(
        card,
        benchmark_result(150.0, 160.0, quality="unstable"),
        environment_key="env-v1",
    )

    assert result["status"] == "WARN_NOISY"
    assert result["cases"] == []


def test_missing_baseline_is_reported_without_comparison(task_card_factory: Any) -> None:
    card = task_card_factory()

    result = run_regression(
        card,
        benchmark_result(100.0, 110.0),
        environment_key="env-v1",
    )

    assert result["status"] == "NO_BASELINE"
    assert result["cases"] == []


def test_invalid_baseline_is_reported_without_crashing(task_card_factory: Any) -> None:
    card = task_card_factory()
    card.regression.baseline.parent.mkdir(parents=True)
    card.regression.baseline.write_text("{not-json\n", encoding="utf-8")

    result = run_regression(
        card,
        benchmark_result(100.0, 110.0),
        environment_key="env-v1",
    )

    assert result["status"] == "INVALID_BASELINE"
    assert result["comparability"]["matched"] is False
    assert result["cases"] == []

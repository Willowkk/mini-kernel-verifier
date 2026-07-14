"""Pinned-baseline promotion and noise-aware performance regression checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from .artifacts import atomic_write_json
from .models import TaskCard
from .util import utc_now


def _case_map(benchmark: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {case["case_id"]: case for case in benchmark.get("cases", [])}


def _stats(case: dict[str, Any], implementation: str) -> dict[str, Any]:
    return case[implementation]["stats"]


def _load_baseline(card: TaskCard, path: Path) -> dict[str, Any]:
    baseline = json.loads(path.read_text(encoding="utf-8"))
    schema_root = card.path.resolve().parent.parent / "schemas"
    baseline_schema_path = schema_root / "baseline.schema.json"
    benchmark_schema_path = schema_root / "benchmark.schema.json"
    if baseline_schema_path.exists():
        schema = json.loads(baseline_schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(baseline)
    if benchmark_schema_path.exists():
        schema = json.loads(benchmark_schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(baseline["benchmark"])
    return baseline


def run_regression(
    card: TaskCard,
    benchmark: dict[str, Any],
    environment_key: str,
    *,
    confirmation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    created = utc_now()
    baseline_path = card.regression.baseline
    base = {
        "schema_version": "1.0.0",
        "created_at": created,
        "task_id": card.task_id,
        "thresholds": {
            "max_p50_regression": card.regression.max_p50_regression,
            "max_p95_regression": card.regression.max_p95_regression,
            "confirmation_required": card.regression.confirm_breaches,
        },
    }
    if not card.regression.enabled:
        return {
            **base,
            "status": "NOT_REQUESTED",
            "reason": "regression checking disabled by Task Card",
            "baseline": None,
            "comparability": {"matched": False, "mismatches": []},
            "cases": [],
        }
    if baseline_path is None or not baseline_path.exists():
        return {
            **base,
            "status": "NO_BASELINE",
            "reason": "no pinned baseline exists",
            "baseline": str(baseline_path) if baseline_path else None,
            "comparability": {"matched": False, "mismatches": []},
            "cases": [],
        }
    try:
        baseline = _load_baseline(card, baseline_path)
    except (json.JSONDecodeError, KeyError, OSError, jsonschema.ValidationError) as exc:
        return {
            **base,
            "status": "INVALID_BASELINE",
            "reason": f"pinned baseline is invalid: {exc}",
            "baseline": {"path": str(baseline_path), "attempt_id": None},
            "comparability": {"matched": False, "mismatches": []},
            "cases": [],
        }
    mismatches = []
    for field, current in (
        ("task_id", card.task_id),
        ("operator_version", card.operator_version),
        ("suite_sha256", benchmark.get("suite_sha256")),
        ("environment_key", environment_key),
    ):
        if baseline.get(field) != current:
            mismatches.append({"field": field, "baseline": baseline.get(field), "current": current})
    if mismatches:
        return {
            **base,
            "status": "INCOMPARABLE",
            "reason": "baseline and current attempt use different comparison keys",
            "baseline": {"path": str(baseline_path), "attempt_id": baseline.get("attempt_id")},
            "comparability": {"matched": False, "mismatches": mismatches},
            "cases": [],
        }
    if benchmark.get("quality") != "valid":
        return {
            **base,
            "status": "WARN_NOISY",
            "reason": "current benchmark failed its stability quality gate",
            "baseline": {"path": str(baseline_path), "attempt_id": baseline.get("attempt_id")},
            "comparability": {"matched": True, "mismatches": []},
            "cases": [],
        }

    baseline_cases = _case_map(baseline["benchmark"])
    current_cases = _case_map(benchmark)
    confirmation_cases = _case_map(confirmation) if confirmation else {}
    results = []
    for case_id in card.benchmark.case_ids:
        if case_id not in baseline_cases or case_id not in current_cases:
            results.append(
                {"case_id": case_id, "status": "FAIL", "reason": "required case is missing"}
            )
            continue
        baseline_p50 = float(_stats(baseline_cases[case_id], "candidate")["p50_us"])
        baseline_p95 = float(_stats(baseline_cases[case_id], "candidate")["p95_us"])
        current_p50 = float(_stats(current_cases[case_id], "candidate")["p50_us"])
        current_p95 = float(_stats(current_cases[case_id], "candidate")["p95_us"])
        delta_p50 = current_p50 / baseline_p50 - 1.0
        delta_p95 = current_p95 / baseline_p95 - 1.0
        p50_limit = baseline_p50 * (1.0 + card.regression.max_p50_regression)
        initial_breach = current_p50 > p50_limit
        confirmation_delta = None
        warnings = []
        if initial_breach and card.regression.confirm_breaches:
            confirmation_case = confirmation_cases.get(case_id)
            if confirmation_case is not None:
                if confirmation is not None and confirmation.get("quality") != "valid":
                    status = "WARN_NOISY"
                    warnings.append("confirmation benchmark failed its stability quality gate")
                else:
                    confirmed_p50 = float(_stats(confirmation_case, "candidate")["p50_us"])
                    confirmation_delta = confirmed_p50 / baseline_p50 - 1.0
                    status = "FAIL" if confirmed_p50 > p50_limit else "WARN_NOISY"
            else:
                status = "NEEDS_CONFIRMATION"
        elif initial_breach:
            status = "FAIL"
        else:
            status = "PASS"
        if delta_p95 > card.regression.max_p95_regression:
            warnings.append("P95 regression exceeds warning threshold")
        results.append(
            {
                "case_id": case_id,
                "baseline_p50_us": baseline_p50,
                "current_p50_us": current_p50,
                "p50_delta": delta_p50,
                "baseline_p95_us": baseline_p95,
                "current_p95_us": current_p95,
                "p95_delta": delta_p95,
                "initial_breach": initial_breach,
                "confirmation_delta": confirmation_delta,
                "status": status,
                "warnings": warnings,
            }
        )
    statuses = {case["status"] for case in results}
    if "FAIL" in statuses:
        overall, reason = "FAIL", "confirmed P50 performance regression"
    elif "NEEDS_CONFIRMATION" in statuses:
        overall, reason = "NEEDS_CONFIRMATION", "P50 breach requires a confirmation batch"
    elif "WARN_NOISY" in statuses:
        overall, reason = (
            "WARN_NOISY",
            "regression was not confirmed by a stable confirmation batch",
        )
    else:
        overall, reason = "PASS", "all required cases are within the pinned threshold"
    return {
        **base,
        "status": overall,
        "reason": reason,
        "baseline": {"path": str(baseline_path), "attempt_id": baseline.get("attempt_id")},
        "comparability": {"matched": True, "mismatches": []},
        "cases": results,
    }


def promote_baseline(
    project_root: str | Path,
    attempt_path: str | Path,
    destination: str | Path,
    *,
    allow_dirty: bool = False,
) -> Path:
    root = Path(project_root).resolve()
    attempt_dir = Path(attempt_path).resolve()
    if attempt_dir.is_file():
        attempt_dir = attempt_dir.parent
    attempt = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
    correctness = json.loads((attempt_dir / "correctness.json").read_text(encoding="utf-8"))
    benchmark = json.loads((attempt_dir / "benchmark.json").read_text(encoding="utf-8"))
    environment = json.loads((attempt_dir / "environment.json").read_text(encoding="utf-8"))
    if attempt["overall_status"] != "passed":
        raise ValueError("only passed attempts can be promoted")
    if not correctness["all_passed"] or benchmark["quality"] != "valid":
        raise ValueError("baseline requires full correctness/opcheck and a stable benchmark")
    if environment["git"]["dirty"] and not allow_dirty:
        raise ValueError("dirty working-tree attempts require --allow-dirty")
    value = {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": attempt["task"]["id"],
        "operator_version": attempt["task"]["operator_version"],
        "attempt_id": attempt["attempt_id"],
        "attempt_path": attempt_dir.relative_to(root).as_posix(),
        "suite_sha256": benchmark["suite_sha256"],
        "environment_key": environment["environment_key"],
        "source_sha256": attempt["candidate"]["source_sha256"],
        "benchmark": benchmark,
    }
    destination_path = Path(destination)
    if not destination_path.is_absolute():
        destination_path = root / destination_path
    destination_path = destination_path.resolve()
    if not destination_path.is_relative_to(root):
        raise ValueError("baseline destination must stay inside the project")
    schema_path = root / "schemas" / "baseline.schema.json"
    benchmark_schema_path = root / "schemas" / "benchmark.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    benchmark_schema = json.loads(benchmark_schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(benchmark_schema).validate(benchmark)
    atomic_write_json(destination_path, value, schema=schema)
    return destination_path

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mini_kv.models import (  # noqa: E402
    BenchmarkConfig,
    CaseSpec,
    GradcheckConfig,
    OpcheckConfig,
    RegressionConfig,
    TaskCard,
    Tolerance,
)


@pytest.fixture
def task_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "tasks").mkdir(parents=True)
    (root / "candidates" / "vector_add" / "v0_naive").mkdir(parents=True)
    return root


@pytest.fixture
def task_data() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "task_id": "vector_add_cpu_test",
        "operator": "vector_add",
        "operator_version": "v0",
        "reference": "mini_kv.references.vector_add:reference",
        "input_factory": "mini_kv.references.vector_add:make_inputs",
        "candidate": "candidates/vector_add/v0_naive",
        "device": "cpu",
        "seed": 1234,
        "cases": [
            {
                "id": "shape_33_fp32",
                "kind": "positive",
                "params": {"shape": [33], "dtype": "float32"},
            }
        ],
        "tolerances": {"float32": {"rtol": 1.0e-5, "atol": 1.0e-6}},
        "opcheck": {"enabled": False, "case_ids": []},
        "gradcheck": {"enabled": False},
        "benchmark": {
            "enabled": False,
            "case_ids": [],
            "warmup": 0,
            "iterations": 1,
            "repeats": 1,
            "max_cv": 0.05,
            "primary_case_id": None,
        },
        "regression": {"enabled": False},
    }


@pytest.fixture
def write_task_card(
    task_project: Path,
) -> Callable[[dict[str, Any], str], Path]:
    def write(data: dict[str, Any], name: str = "task.yaml") -> Path:
        path = task_project / "tasks" / name
        path.write_text(
            yaml.safe_dump(copy.deepcopy(data), sort_keys=False),
            encoding="utf-8",
        )
        return path

    return write


@pytest.fixture
def task_card_factory(
    tmp_path: Path,
) -> Callable[..., TaskCard]:
    root = tmp_path / "regression_project"
    candidate = root / "candidates" / "candidate"
    candidate.mkdir(parents=True)
    card_path = root / "tasks" / "task.yaml"
    card_path.parent.mkdir(parents=True)

    def make(
        *,
        baseline: Path | None = None,
        regression_enabled: bool = True,
        confirm_breaches: bool = True,
        max_p50_regression: float = 0.05,
        max_p95_regression: float = 0.10,
        benchmark_enabled: bool = True,
        device: str = "cpu",
    ) -> TaskCard:
        baseline_path = baseline if baseline is not None else root / "baselines" / "base.json"
        return TaskCard(
            schema_version="1.0.0",
            task_id="vector_add_regression",
            operator="vector_add",
            operator_version="v0",
            reference="mini_kv.references.vector_add:reference",
            input_factory="mini_kv.references.vector_add:make_inputs",
            default_candidate=candidate,
            device=device,
            seed=1234,
            cases=(
                CaseSpec(
                    case_id="primary",
                    kind="benchmark",
                    params={"shape": [1024], "dtype": "float32"},
                ),
            ),
            tolerances={"float32": Tolerance(rtol=1.0e-5, atol=1.0e-6)},
            opcheck=OpcheckConfig(enabled=False),
            gradcheck=GradcheckConfig(enabled=False),
            benchmark=BenchmarkConfig(
                enabled=benchmark_enabled,
                case_ids=("primary",),
                warmup=0,
                iterations=1,
                repeats=1,
                max_cv=0.05,
                max_p95_cv=0.15,
                primary_case_id="primary",
            ),
            regression=RegressionConfig(
                enabled=regression_enabled,
                baseline=baseline_path,
                max_p50_regression=max_p50_regression,
                max_p95_regression=max_p95_regression,
                confirm_breaches=confirm_breaches,
            ),
            path=card_path,
            raw={},
        )

    return make

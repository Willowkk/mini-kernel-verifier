"""Typed configuration models used by the verifier.

The YAML loader is intentionally strict and produces these immutable values.
Runtime result models live beside the stage that creates them so importing the
package never imports CUDA or triggers extension compilation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_DTYPES = frozenset({"float16", "float32", "float64"})


@dataclass(frozen=True, slots=True)
class CaseSpec:
    case_id: str
    kind: str
    params: dict[str, Any]
    expected_error: str | None = None

    @property
    def dtype(self) -> str:
        return str(self.params.get("dtype", "float32"))


@dataclass(frozen=True, slots=True)
class Tolerance:
    rtol: float
    atol: float


@dataclass(frozen=True, slots=True)
class OpcheckConfig:
    enabled: bool = True
    case_ids: tuple[str, ...] = ()
    test_utils: tuple[str, ...] = (
        "test_schema",
        "test_autograd_registration",
        "test_faketensor",
        "test_aot_dispatch_dynamic",
    )


@dataclass(frozen=True, slots=True)
class GradcheckConfig:
    enabled: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    device: str = "cpu"
    eps: float = 1.0e-6
    atol: float = 1.0e-4
    rtol: float = 1.0e-3


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    enabled: bool = True
    case_ids: tuple[str, ...] = ()
    warmup: int = 20
    iterations: int = 100
    repeats: int = 5
    max_cv: float = 0.03
    max_p95_cv: float = 0.15
    primary_case_id: str | None = None


@dataclass(frozen=True, slots=True)
class RegressionConfig:
    enabled: bool = True
    baseline: Path | None = None
    max_p50_regression: float = 0.05
    max_p95_regression: float = 0.10
    confirm_breaches: bool = True


@dataclass(frozen=True, slots=True)
class TaskCard:
    schema_version: str
    task_id: str
    operator: str
    operator_version: str
    reference: str
    input_factory: str
    default_candidate: Path
    device: str
    seed: int
    cases: tuple[CaseSpec, ...]
    tolerances: dict[str, Tolerance]
    opcheck: OpcheckConfig
    gradcheck: GradcheckConfig
    benchmark: BenchmarkConfig
    regression: RegressionConfig
    path: Path
    raw: dict[str, Any]

    def case_by_id(self, case_id: str) -> CaseSpec:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"unknown case_id: {case_id}")

    @property
    def positive_cases(self) -> tuple[CaseSpec, ...]:
        return tuple(case for case in self.cases if case.kind == "positive")

    @property
    def correctness_cases(self) -> tuple[CaseSpec, ...]:
        return tuple(case for case in self.cases if case.kind != "benchmark")


@dataclass(frozen=True, slots=True)
class CandidateBuild:
    cxx_standard: int = 17
    cxx_flags: tuple[str, ...] = ("-O3",)
    cuda_flags: tuple[str, ...] = ("-O3",)


@dataclass(frozen=True, slots=True)
class CandidateManifest:
    schema_version: str
    candidate_id: str
    operator: str
    sources: tuple[Path, ...]
    build: CandidateBuild
    path: Path
    raw: dict[str, Any]

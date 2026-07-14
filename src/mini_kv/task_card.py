"""Strict YAML Task Card and candidate-manifest loading."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .models import (
    SUPPORTED_DTYPES,
    BenchmarkConfig,
    CandidateBuild,
    CandidateManifest,
    CaseSpec,
    GradcheckConfig,
    OpcheckConfig,
    RegressionConfig,
    TaskCard,
    Tolerance,
)
from .util import ensure_within


class TaskCardError(ValueError):
    """Raised when a Task Card or candidate manifest violates its contract."""


SUPPORTED_SCHEMA_VERSION = "1.0.0"
_SCHEMA_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUALIFIED_OPERATOR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*$")
_IMPORT_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
_OPCHECK_TEST_UTILS = frozenset(
    {
        "test_schema",
        "test_autograd_registration",
        "test_faketensor",
        "test_aot_dispatch_dynamic",
    }
)


_TASK_KEYS = {
    "schema_version",
    "task_id",
    "operator",
    "operator_version",
    "reference",
    "input_factory",
    "candidate",
    "device",
    "seed",
    "cases",
    "tolerances",
    "opcheck",
    "gradcheck",
    "benchmark",
    "regression",
}
_CASE_KEYS = {"id", "kind", "params", "expected_error"}
_OPCHECK_KEYS = {"enabled", "case_ids", "test_utils"}
_GRADCHECK_KEYS = {"enabled", "params", "device", "eps", "atol", "rtol"}
_BENCHMARK_KEYS = {
    "enabled",
    "case_ids",
    "warmup",
    "iterations",
    "repeats",
    "max_cv",
    "max_p95_cv",
    "primary_case_id",
}
_REGRESSION_KEYS = {
    "enabled",
    "baseline",
    "max_p50_regression",
    "max_p95_regression",
    "confirm_breaches",
}


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TaskCardError(f"{label} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TaskCardError(f"{label} keys must be strings")
    return value


def _reject_unknown(data: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise TaskCardError(f"{label} contains unknown fields: {', '.join(unknown)}")


def _required_str(data: dict[str, Any], key: str, label: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TaskCardError(f"{label}.{key} must be a non-empty string")
    return value


def _schema_version(data: dict[str, Any], label: str) -> str:
    value = _required_str(data, "schema_version", label)
    if _SCHEMA_VERSION_RE.fullmatch(value) is None:
        raise TaskCardError(f"{label}.schema_version must be a semantic version")
    if value != SUPPORTED_SCHEMA_VERSION:
        raise TaskCardError(
            f"{label}.schema_version {value!r} is unsupported; "
            f"expected {SUPPORTED_SCHEMA_VERSION!r}"
        )
    return value


def _identifier_value(value: Any, label: str, *, max_length: int = 128) -> str:
    if not isinstance(value, str) or not value:
        raise TaskCardError(f"{label} must be a non-empty identifier")
    if len(value) > max_length or _IDENTIFIER_RE.fullmatch(value) is None:
        raise TaskCardError(
            f"{label} must match {_IDENTIFIER_RE.pattern!r} and be at most {max_length} characters"
        )
    return value


def _identifier(data: dict[str, Any], key: str, label: str, *, max_length: int = 128) -> str:
    return _identifier_value(data.get(key), f"{label}.{key}", max_length=max_length)


def _bounded_string(data: dict[str, Any], key: str, label: str, *, max_length: int) -> str:
    value = _required_str(data, key, label)
    if value != value.strip() or len(value) > max_length:
        raise TaskCardError(
            f"{label}.{key} must not have surrounding whitespace and must be at most "
            f"{max_length} characters"
        )
    return value


def _qualified_operator(data: dict[str, Any], key: str, label: str) -> str:
    value = _required_str(data, key, label)
    if _QUALIFIED_OPERATOR_RE.fullmatch(value) is None:
        raise TaskCardError(
            f"{label}.{key} must be a qualified operator such as mini_kv::vector_add"
        )
    return value


def _import_path(data: dict[str, Any], key: str, label: str) -> str:
    value = _required_str(data, key, label)
    if _IMPORT_PATH_RE.fullmatch(value) is None:
        raise TaskCardError(f"{label}.{key} must use a module.path:symbol import path")
    return value


def _positive_int(value: Any, label: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TaskCardError(f"{label} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise TaskCardError(f"{label} must be >= {minimum}")
    return value


def _nonnegative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskCardError(f"{label} must be numeric")
    result = float(value)
    if result < 0 or result != result or result == float("inf"):
        raise TaskCardError(f"{label} must be finite and >= 0")
    return result


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise TaskCardError(f"{label} must be a boolean")
    return value


def _string_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise TaskCardError(f"{label} must be a list of non-empty strings")
    return tuple(value)


def _identifier_tuple(value: Any, label: str) -> tuple[str, ...]:
    values = _string_tuple(value, label)
    if len(values) != len(set(values)):
        raise TaskCardError(f"{label} must not contain duplicates")
    return tuple(_identifier_value(item, f"{label}[]") for item in values)


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TaskCardError(f"cannot read YAML {path}: {exc}") from exc
    return _mapping(loaded, str(path))


def load_task_card(path: str | Path, *, project_root: str | Path | None = None) -> TaskCard:
    card_path = Path(path).resolve()
    data = _load_yaml(card_path)
    _reject_unknown(data, _TASK_KEYS, "task card")
    for required in (
        "schema_version",
        "task_id",
        "operator",
        "operator_version",
        "reference",
        "input_factory",
        "candidate",
        "cases",
        "tolerances",
    ):
        if required not in data:
            raise TaskCardError(f"task card is missing required field: {required}")

    schema_version = _schema_version(data, "task card")
    task_id = _identifier(data, "task_id", "task card")
    operator = _identifier(data, "operator", "task card")
    operator_version = _bounded_string(data, "operator_version", "task card", max_length=64)
    reference = _import_path(data, "reference", "task card")
    input_factory = _import_path(data, "input_factory", "task card")

    root = Path(project_root).resolve() if project_root else card_path.parent.parent.resolve()
    candidate_value = _required_str(data, "candidate", "task card")
    candidate = ensure_within(root / candidate_value, root, label="candidate path")
    if not candidate.exists() or not candidate.is_dir():
        raise TaskCardError(f"candidate directory does not exist: {candidate}")

    raw_cases = data["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise TaskCardError("task card.cases must be a non-empty list")
    cases: list[CaseSpec] = []
    seen: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        case = _mapping(raw_case, f"cases[{index}]")
        _reject_unknown(case, _CASE_KEYS, f"cases[{index}]")
        case_id = _identifier(case, "id", f"cases[{index}]")
        if case_id in seen:
            raise TaskCardError(f"duplicate case id: {case_id}")
        seen.add(case_id)
        kind = case.get("kind", "positive")
        if kind not in {"positive", "edge", "negative", "benchmark"}:
            raise TaskCardError(
                f"case {case_id}: kind must be positive, edge, negative, or benchmark"
            )
        params = _mapping(case.get("params"), f"case {case_id}.params")
        dtype = params.get("dtype")
        if dtype is not None and dtype not in SUPPORTED_DTYPES | {"int32"}:
            raise TaskCardError(f"case {case_id}: unsupported dtype name {dtype!r}")
        expected_error = case.get("expected_error")
        if kind == "negative" and (not isinstance(expected_error, str) or not expected_error):
            raise TaskCardError(f"case {case_id}: negative case requires expected_error")
        if kind != "negative" and expected_error is not None:
            raise TaskCardError(f"case {case_id}: only negative cases can set expected_error")
        cases.append(CaseSpec(case_id, kind, dict(params), expected_error))

    tolerance_data = _mapping(data["tolerances"], "tolerances")
    tolerances: dict[str, Tolerance] = {}
    for dtype, raw_tolerance in tolerance_data.items():
        if dtype not in SUPPORTED_DTYPES:
            raise TaskCardError(f"unknown tolerance dtype: {dtype}")
        item = _mapping(raw_tolerance, f"tolerances.{dtype}")
        _reject_unknown(item, {"rtol", "atol"}, f"tolerances.{dtype}")
        if set(item) != {"rtol", "atol"}:
            raise TaskCardError(f"tolerances.{dtype} requires rtol and atol")
        tolerances[dtype] = Tolerance(
            _nonnegative_float(item["rtol"], f"tolerances.{dtype}.rtol"),
            _nonnegative_float(item["atol"], f"tolerances.{dtype}.atol"),
        )
    missing_tolerances = {case.dtype for case in cases if case.kind != "negative"} - set(tolerances)
    if missing_tolerances:
        raise TaskCardError(f"missing tolerances for: {', '.join(sorted(missing_tolerances))}")

    op_raw = _mapping(data.get("opcheck", {}), "opcheck")
    _reject_unknown(op_raw, _OPCHECK_KEYS, "opcheck")
    opcheck = OpcheckConfig(
        enabled=_boolean(op_raw.get("enabled", True), "opcheck.enabled"),
        case_ids=_identifier_tuple(op_raw.get("case_ids", []), "opcheck.case_ids"),
        test_utils=_string_tuple(
            op_raw.get(
                "test_utils",
                [
                    "test_schema",
                    "test_autograd_registration",
                    "test_faketensor",
                    "test_aot_dispatch_dynamic",
                ],
            ),
            "opcheck.test_utils",
        ),
    )
    if len(opcheck.test_utils) != len(set(opcheck.test_utils)):
        raise TaskCardError("opcheck.test_utils must not contain duplicates")
    unknown_test_utils = set(opcheck.test_utils) - _OPCHECK_TEST_UTILS
    if unknown_test_utils:
        raise TaskCardError(
            f"opcheck.test_utils contains unsupported values: {sorted(unknown_test_utils)}"
        )

    grad_raw = _mapping(data.get("gradcheck", {}), "gradcheck")
    _reject_unknown(grad_raw, _GRADCHECK_KEYS, "gradcheck")
    gradcheck_device = grad_raw.get("device", "cpu")
    if gradcheck_device not in {"cpu", "cuda"}:
        raise TaskCardError("gradcheck.device must be cpu or cuda")
    gradcheck = GradcheckConfig(
        enabled=_boolean(grad_raw.get("enabled", False), "gradcheck.enabled"),
        params=dict(_mapping(grad_raw.get("params", {}), "gradcheck.params")),
        device=gradcheck_device,
        eps=_nonnegative_float(grad_raw.get("eps", 1.0e-6), "gradcheck.eps"),
        atol=_nonnegative_float(grad_raw.get("atol", 1.0e-4), "gradcheck.atol"),
        rtol=_nonnegative_float(grad_raw.get("rtol", 1.0e-3), "gradcheck.rtol"),
    )

    bench_raw = _mapping(data.get("benchmark", {}), "benchmark")
    _reject_unknown(bench_raw, _BENCHMARK_KEYS, "benchmark")
    primary_case_id = bench_raw.get("primary_case_id")
    if primary_case_id is not None:
        primary_case_id = _identifier_value(primary_case_id, "benchmark.primary_case_id")
    benchmark = BenchmarkConfig(
        enabled=_boolean(bench_raw.get("enabled", True), "benchmark.enabled"),
        case_ids=_identifier_tuple(bench_raw.get("case_ids", []), "benchmark.case_ids"),
        warmup=_positive_int(bench_raw.get("warmup", 20), "benchmark.warmup", allow_zero=True),
        iterations=_positive_int(bench_raw.get("iterations", 100), "benchmark.iterations"),
        repeats=_positive_int(bench_raw.get("repeats", 5), "benchmark.repeats"),
        max_cv=_nonnegative_float(bench_raw.get("max_cv", 0.03), "benchmark.max_cv"),
        max_p95_cv=_nonnegative_float(bench_raw.get("max_p95_cv", 0.15), "benchmark.max_p95_cv"),
        primary_case_id=primary_case_id,
    )

    regression_raw = _mapping(data.get("regression", {}), "regression")
    _reject_unknown(regression_raw, _REGRESSION_KEYS, "regression")
    baseline_value = regression_raw.get("baseline")
    baseline = None
    if baseline_value is not None:
        if not isinstance(baseline_value, str) or not baseline_value:
            raise TaskCardError("regression.baseline must be a non-empty path string")
        baseline = ensure_within(root / baseline_value, root, label="baseline path")
    regression = RegressionConfig(
        enabled=_boolean(regression_raw.get("enabled", True), "regression.enabled"),
        baseline=baseline,
        max_p50_regression=_nonnegative_float(
            regression_raw.get("max_p50_regression", 0.05),
            "regression.max_p50_regression",
        ),
        max_p95_regression=_nonnegative_float(
            regression_raw.get("max_p95_regression", 0.10),
            "regression.max_p95_regression",
        ),
        confirm_breaches=_boolean(
            regression_raw.get("confirm_breaches", True), "regression.confirm_breaches"
        ),
    )

    referenced_cases = set(opcheck.case_ids) | set(benchmark.case_ids)
    unknown_cases = referenced_cases - seen
    if unknown_cases:
        raise TaskCardError(f"configuration references unknown cases: {sorted(unknown_cases)}")
    if opcheck.enabled and not opcheck.case_ids:
        raise TaskCardError("opcheck.enabled requires at least one opcheck.case_ids entry")
    if benchmark.enabled and not benchmark.case_ids:
        raise TaskCardError("benchmark.enabled requires at least one benchmark.case_ids entry")
    if benchmark.enabled and benchmark.primary_case_id is None:
        raise TaskCardError("benchmark.enabled requires benchmark.primary_case_id")
    if benchmark.enabled and benchmark.repeats < 3:
        raise TaskCardError("benchmark.enabled requires at least 3 repeats for stability gating")
    if benchmark.primary_case_id and benchmark.primary_case_id not in benchmark.case_ids:
        raise TaskCardError("benchmark.primary_case_id must be listed in benchmark.case_ids")
    for case_id in benchmark.case_ids:
        if next(case for case in cases if case.case_id == case_id).kind not in {
            "positive",
            "benchmark",
        }:
            raise TaskCardError(f"negative case cannot be benchmarked: {case_id}")

    device = str(data.get("device", "cuda"))
    if device not in {"cuda", "cpu"}:
        raise TaskCardError("task card.device must be cuda or cpu")

    return TaskCard(
        schema_version=schema_version,
        task_id=task_id,
        operator=operator,
        operator_version=operator_version,
        reference=reference,
        input_factory=input_factory,
        default_candidate=candidate,
        device=device,
        seed=_positive_int(data.get("seed", 1337), "task card.seed", allow_zero=True),
        cases=tuple(cases),
        tolerances=tolerances,
        opcheck=opcheck,
        gradcheck=gradcheck,
        benchmark=benchmark,
        regression=regression,
        path=card_path,
        raw=data,
    )


def load_candidate_manifest(candidate_dir: str | Path) -> CandidateManifest:
    directory = Path(candidate_dir).resolve()
    path = directory / "candidate.yaml"
    data = _load_yaml(path)
    allowed = {"schema_version", "candidate_id", "operator", "sources", "build"}
    _reject_unknown(data, allowed, "candidate manifest")
    for required in ("schema_version", "candidate_id", "operator", "sources"):
        if required not in data:
            raise TaskCardError(f"candidate manifest is missing required field: {required}")
    schema_version = _schema_version(data, "candidate manifest")
    candidate_id = _identifier(data, "candidate_id", "candidate manifest")
    operator = _qualified_operator(data, "operator", "candidate manifest")
    source_values = data["sources"]
    if not isinstance(source_values, list) or not source_values:
        raise TaskCardError("candidate sources must be a non-empty list")
    if len(source_values) != len(set(source_values)):
        raise TaskCardError("candidate sources must not contain duplicates")
    sources: list[Path] = []
    for value in source_values:
        if not isinstance(value, str) or not value:
            raise TaskCardError("candidate source entries must be non-empty strings")
        source = ensure_within(directory / value, directory, label="candidate source")
        if not source.is_file() or source.suffix not in {".cpp", ".cc", ".cu", ".cuh", ".h"}:
            raise TaskCardError(f"candidate source is missing or unsupported: {source}")
        sources.append(source)

    build_raw = _mapping(data.get("build", {}), "candidate.build")
    _reject_unknown(build_raw, {"cxx_standard", "cxx_flags", "cuda_flags"}, "candidate.build")
    standard = _positive_int(build_raw.get("cxx_standard", 17), "build.cxx_standard")
    if standard != 17:
        raise TaskCardError("only C++17 candidates are supported")
    build = CandidateBuild(
        cxx_standard=standard,
        cxx_flags=_string_tuple(build_raw.get("cxx_flags", ["-O3"]), "build.cxx_flags"),
        cuda_flags=_string_tuple(build_raw.get("cuda_flags", ["-O3"]), "build.cuda_flags"),
    )
    return CandidateManifest(
        schema_version=schema_version,
        candidate_id=candidate_id,
        operator=operator,
        sources=tuple(sources),
        build=build,
        path=path,
        raw=data,
    )

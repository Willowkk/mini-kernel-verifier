from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from mini_kv.task_card import TaskCardError, load_candidate_manifest, load_task_card


def test_load_task_card_resolves_paths_and_defaults(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    path = write_task_card(task_data)

    card = load_task_card(path, project_root=task_project)

    assert card.task_id == "vector_add_cpu_test"
    assert (
        card.default_candidate
        == (task_project / "candidates" / "vector_add" / "v0_naive").resolve()
    )
    assert card.case_by_id("shape_33_fp32").params["shape"] == [33]
    assert card.tolerances["float32"].atol == pytest.approx(1.0e-6)
    assert not card.benchmark.enabled


@pytest.mark.parametrize(
    ("location", "field"),
    [
        ("task", "unexpected"),
        ("case", "typo"),
        ("benchmark", "samples"),
        ("tolerance", "relative"),
    ],
)
def test_unknown_yaml_fields_are_rejected(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
    location: str,
    field: str,
) -> None:
    if location == "task":
        task_data[field] = True
    elif location == "case":
        task_data["cases"][0][field] = True
    elif location == "benchmark":
        task_data["benchmark"][field] = 10
    else:
        task_data["tolerances"]["float32"][field] = 0.0

    with pytest.raises(TaskCardError, match="unknown fields"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_malformed_yaml_is_rejected(task_project: Path) -> None:
    path = task_project / "tasks" / "malformed.yaml"
    path.write_text("cases: [\n", encoding="utf-8")

    with pytest.raises(TaskCardError, match="cannot read YAML"):
        load_task_card(path, project_root=task_project)


def test_duplicate_case_ids_are_rejected(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["cases"].append(copy.deepcopy(task_data["cases"][0]))

    with pytest.raises(TaskCardError, match="duplicate case id: shape_33_fp32"):
        load_task_card(write_task_card(task_data), project_root=task_project)


@pytest.mark.parametrize("candidate", ["../escape", "/tmp/escape"])
def test_candidate_path_traversal_is_rejected(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
    candidate: str,
) -> None:
    task_data["candidate"] = candidate

    with pytest.raises(ValueError, match="candidate path escapes allowed directory"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_candidate_symlink_escape_is_rejected(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    outside = task_project.parent / "outside_candidate"
    outside.mkdir()
    link = task_project / "candidates" / "linked"
    link.symlink_to(outside, target_is_directory=True)
    task_data["candidate"] = "candidates/linked"

    with pytest.raises(ValueError, match="candidate path escapes allowed directory"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_baseline_path_traversal_is_rejected(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["regression"] = {"enabled": True, "baseline": "../baseline.json"}

    with pytest.raises(ValueError, match="baseline path escapes allowed directory"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_candidate_source_path_traversal_is_rejected(task_project: Path) -> None:
    candidate = task_project / "candidates" / "manifest_escape"
    candidate.mkdir()
    escaped_source = candidate.parent / "escape.cpp"
    escaped_source.write_text("// outside candidate directory\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0.0",
        "candidate_id": "escape",
        "operator": "mini_kv::escape",
        "sources": ["../escape.cpp"],
    }
    (candidate / "candidate.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="candidate source escapes allowed directory"):
        load_candidate_manifest(candidate)


def test_boolean_configuration_requires_yaml_boolean(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["benchmark"]["enabled"] = "false"

    with pytest.raises(TaskCardError, match="benchmark.enabled must be a boolean"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_positive_case_requires_matching_tolerance(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["tolerances"] = {"float16": {"rtol": 1.0e-3, "atol": 1.0e-3}}

    with pytest.raises(TaskCardError, match="missing tolerances for: float32"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_enabled_benchmark_requires_three_repeats_for_stability(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["benchmark"].update(
        {
            "enabled": True,
            "case_ids": ["shape_33_fp32"],
            "primary_case_id": "shape_33_fp32",
            "repeats": 1,
        }
    )

    with pytest.raises(TaskCardError, match="at least 3 repeats"):
        load_task_card(write_task_card(task_data), project_root=task_project)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("task_id", "../../escaped", "task card.task_id must match"),
        ("task_id", "task/child", "task card.task_id must match"),
        ("operator", "vector add", "task card.operator must match"),
        ("operator_version", "x" * 65, "at most 64 characters"),
        ("operator_version", " 1.0.0", "surrounding whitespace"),
        ("schema_version", "1.0", "semantic version"),
        ("schema_version", "2.0.0", "is unsupported"),
        ("reference", "mini_kv.references.vector_add.reference", "module.path:symbol"),
        ("input_factory", "mini_kv.references.vector_add:", "module.path:symbol"),
    ],
)
def test_runtime_loader_rejects_invalid_schema_strings(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
    field: str,
    value: str,
    message: str,
) -> None:
    task_data[field] = value

    with pytest.raises(TaskCardError, match=message):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_runtime_loader_rejects_unsafe_case_id(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data["cases"][0]["id"] = "../case"

    with pytest.raises(TaskCardError, match=r"cases\[0\]\.id must match"):
        load_task_card(write_task_card(task_data), project_root=task_project)


def test_enabled_benchmark_requires_cases_and_primary_case(
    task_project: Path,
    task_data: dict[str, Any],
    write_task_card: Any,
) -> None:
    task_data.pop("benchmark")

    with pytest.raises(TaskCardError, match="benchmark.enabled requires at least one"):
        load_task_card(write_task_card(task_data), project_root=task_project)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("candidate_id", "../escaped", "candidate manifest.candidate_id must match"),
        ("operator", "mini_kv::vector_add::extra", "qualified operator"),
        ("operator", "mini-kv::vector_add", "qualified operator"),
        ("schema_version", "not-a-version", "semantic version"),
        ("schema_version", "2.0.0", "is unsupported"),
    ],
)
def test_candidate_manifest_rejects_invalid_identifiers_and_qualnames(
    task_project: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    candidate = task_project / "candidates" / "vector_add" / "v0_naive"
    (candidate / "register.cpp").write_text("// test source\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0.0",
        "candidate_id": "vector_add_v0",
        "operator": "mini_kv::vector_add_v0",
        "sources": ["register.cpp"],
    }
    manifest[field] = value
    (candidate / "candidate.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(TaskCardError, match=message):
        load_candidate_manifest(candidate)

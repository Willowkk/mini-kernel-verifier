from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import mini_kv.artifacts as artifact_module
from mini_kv.artifacts import ArtifactStore, atomic_write_json, rebuild_artifact_index


def attempt_value(attempt_id: str, *, started_at: str) -> dict[str, Any]:
    return {
        "attempt_id": attempt_id,
        "task": {
            "id": "vector_add",
            "card_sha256": "a" * 64,
            "suite_sha256": "b" * 64,
        },
        "candidate": {"id": "v0_naive", "source_sha256": "c" * 64},
        "overall_status": "passed",
        "started_at": started_at,
        "environment_key": "env-v1",
    }


def install_permissive_attempt_schema(root: Path) -> None:
    schemas = root / "schemas"
    schemas.mkdir(parents=True)
    (schemas / "attempt.schema.json").write_text("{}\n", encoding="utf-8")


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
def test_atomic_json_rejects_non_finite_numbers_without_touching_destination(
    tmp_path: Path,
    non_finite: float,
) -> None:
    path = tmp_path / "result.json"
    path.write_text('{"state": "original"}\n', encoding="utf-8")

    with pytest.raises(ValueError):
        atomic_write_json(path, {"latency_us": non_finite})

    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "original"}
    assert list(tmp_path.glob(".result.json.*")) == []


def test_schema_failure_does_not_replace_existing_json(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_text('{"count": 1}\n', encoding="utf-8")
    schema = {
        "type": "object",
        "required": ["count"],
        "properties": {"count": {"type": "integer"}},
        "additionalProperties": False,
    }

    with pytest.raises(jsonschema.ValidationError):
        atomic_write_json(path, {"count": "not-an-integer"}, schema=schema)

    assert json.loads(path.read_text(encoding="utf-8")) == {"count": 1}


@pytest.mark.parametrize("task_id", ["../escape", "nested/task", "", ".hidden"])
def test_artifact_store_rejects_unsafe_task_ids(tmp_path: Path, task_id: str) -> None:
    install_permissive_attempt_schema(tmp_path)

    with pytest.raises(ValueError, match="unsafe task_id"):
        ArtifactStore(tmp_path, task_id, "safe-attempt")


def test_atomic_replace_failure_preserves_destination_and_cleans_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "result.json"
    path.write_text('{"state": "original"}\n', encoding="utf-8")

    def fail_replace(_source: str, _destination: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(artifact_module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_json(path, {"state": "replacement"})

    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "original"}
    assert list(tmp_path.glob(".result.json.*")) == []


def test_artifact_store_finalizes_attempt_and_builds_index(tmp_path: Path) -> None:
    root = tmp_path / "project"
    install_permissive_attempt_schema(root)
    first = ArtifactStore(root, "vector_add", "attempt-b")
    first.write_text("compile_stdout.log", "compiled\n")
    first.write_json("metrics.json", {"p50_us": 8.0})
    first_path = first.finalize(attempt_value("attempt-b", started_at="2026-07-13T12:00:01.000Z"))

    second = ArtifactStore(root, "vector_add", "attempt-a")
    second.write_text("compile_stdout.log", "compiled again\n")
    second_path = second.finalize(attempt_value("attempt-a", started_at="2026-07-13T12:00:00.000Z"))

    assert first_path.is_dir() and second_path.is_dir()
    assert not (root / "artifacts" / "vector_add" / "attempt-b.partial").exists()
    saved_attempt = json.loads((first_path / "attempt.json").read_text(encoding="utf-8"))
    assert {item["path"] for item in saved_attempt["files"]} == {
        "compile_stdout.log",
        "metrics.json",
    }
    assert all(len(item["sha256"]) == 64 for item in saved_attempt["files"])

    index = json.loads((root / "artifacts" / "artifact_index.json").read_text(encoding="utf-8"))
    assert [entry["attempt_id"] for entry in index["entries"]] == [
        "attempt-a",
        "attempt-b",
    ]
    assert index["entries"][1]["path"] == "artifacts/vector_add/attempt-b"
    assert list((root / "artifacts").glob(".artifact_index.json.*")) == []


def test_index_refresh_failure_does_not_undo_committed_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "project"
    install_permissive_attempt_schema(root)
    store = ArtifactStore(root, "vector_add", "committed-attempt")
    store.write_text("compile_stdout.log", "compiled\n")

    def fail_rebuild(_root: Path) -> Path:
        raise RuntimeError("simulated corrupt historical index")

    monkeypatch.setattr(artifact_module, "rebuild_artifact_index", fail_rebuild)

    final_path = store.finalize(
        attempt_value("committed-attempt", started_at="2026-07-13T12:00:00.000Z")
    )

    assert final_path.is_dir()
    assert (final_path / "attempt.json").is_file()
    assert not store.partial_path.exists()


def test_index_skips_partial_and_malformed_attempts(tmp_path: Path) -> None:
    root = tmp_path / "project"
    install_permissive_attempt_schema(root)
    valid = ArtifactStore(root, "vector_add", "valid-attempt")
    valid.finalize(attempt_value("valid-attempt", started_at="2026-07-13T12:00:00.000Z"))

    partial = root / "artifacts" / "vector_add" / "unfinished.partial"
    partial.mkdir()
    (partial / "attempt.json").write_text(
        json.dumps(attempt_value("unfinished", started_at="2026-07-13T12:00:01.000Z")),
        encoding="utf-8",
    )
    malformed = root / "artifacts" / "vector_add" / "malformed"
    malformed.mkdir()
    (malformed / "attempt.json").write_text("{not-json", encoding="utf-8")

    index_path = rebuild_artifact_index(root)
    index = json.loads(index_path.read_text(encoding="utf-8"))

    assert [entry["attempt_id"] for entry in index["entries"]] == ["valid-attempt"]


def test_index_skips_parseable_but_structurally_corrupt_attempt(tmp_path: Path) -> None:
    root = tmp_path / "project"
    install_permissive_attempt_schema(root)
    valid = ArtifactStore(root, "vector_add", "valid-attempt")
    valid.finalize(attempt_value("valid-attempt", started_at="2026-07-13T12:00:00.000Z"))

    corrupt = root / "artifacts" / "vector_add" / "corrupt-attempt"
    corrupt.mkdir()
    value = attempt_value("corrupt-attempt", started_at="2026-07-13T12:00:01.000Z")
    value["started_at"] = ["not", "a", "timestamp"]
    (corrupt / "attempt.json").write_text(json.dumps(value), encoding="utf-8")

    index = json.loads(rebuild_artifact_index(root).read_text(encoding="utf-8"))

    assert [entry["attempt_id"] for entry in index["entries"]] == ["valid-attempt"]


def test_artifact_names_cannot_escape_attempt_directory(tmp_path: Path) -> None:
    root = tmp_path / "project"
    store = ArtifactStore(root, "vector_add", "attempt")

    with pytest.raises(ValueError, match="artifact name must be relative"):
        store.write_json("../outside.json", {})
    with pytest.raises(ValueError, match="artifact name must be relative"):
        store.write_text(str((tmp_path / "absolute.log").resolve()), "nope")

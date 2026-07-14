"""Append-only attempt directories, atomic JSON writes, and derived indexes."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

from .util import sha256_file, utc_now

SCHEMA_BY_RESULT = {
    "attempt.json": "attempt.schema.json",
    "compile.json": "compile.schema.json",
    "correctness.json": "correctness.schema.json",
    "benchmark.json": "benchmark.schema.json",
    "benchmark_confirmation.json": "benchmark.schema.json",
    "environment.json": "environment.schema.json",
    "regression.json": "regression.schema.json",
}

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def atomic_write_json(path: Path, value: Any, *, schema: dict[str, Any] | None = None) -> None:
    if schema is not None:
        jsonschema.Draft202012Validator(schema).validate(value)
    payload = (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise


class ArtifactStore:
    def __init__(self, project_root: str | Path, task_id: str, attempt_id: str) -> None:
        self.project_root = Path(project_root).resolve()
        for label, value, maximum in (
            ("task_id", task_id, 128),
            ("attempt_id", attempt_id, 160),
        ):
            if len(value) > maximum or _SAFE_IDENTIFIER.fullmatch(value) is None:
                raise ValueError(f"unsafe {label}: {value!r}")
        self.artifacts_root = self.project_root / "artifacts"
        self.task_id = task_id
        self.attempt_id = attempt_id
        self.task_root = self.artifacts_root / task_id
        self.partial_path = self.task_root / f"{attempt_id}.partial"
        self.final_path = self.task_root / attempt_id
        if self.partial_path.exists() or self.final_path.exists():
            raise FileExistsError(f"attempt already exists: {attempt_id}")
        self.partial_path.mkdir(parents=True)

    def _schema(self, schema_name: str | None) -> dict[str, Any] | None:
        if schema_name is None:
            return None
        path = self.project_root / "schemas" / schema_name
        if not path.exists():
            raise FileNotFoundError(f"result schema is missing: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def write_json(self, name: str, value: Any, *, schema_name: str | None = None) -> Path:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"artifact name must be relative: {name}")
        schema_name = schema_name if schema_name is not None else SCHEMA_BY_RESULT.get(name)
        path = self.partial_path / name
        atomic_write_json(path, value, schema=self._schema(schema_name))
        return path

    def write_text(self, name: str, value: str) -> Path:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"artifact name must be relative: {name}")
        path = self.partial_path / name
        atomic_write_text(path, value)
        return path

    def archive_sources(self, sources: tuple[Path, ...], candidate_root: Path) -> None:
        destination = self.partial_path / "sources"
        destination.mkdir(parents=True, exist_ok=True)
        for source in sources:
            relative = source.resolve().relative_to(candidate_root.resolve())
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    def inventory(self) -> list[dict[str, Any]]:
        files = []
        for path in sorted(self.partial_path.rglob("*")):
            if path.is_file() and path.name != "attempt.json":
                files.append(
                    {
                        "kind": path.name,
                        "path": path.relative_to(self.partial_path).as_posix(),
                        "sha256": sha256_file(path),
                        "size_bytes": path.stat().st_size,
                    }
                )
        return files

    def finalize(self, attempt: dict[str, Any]) -> Path:
        attempt["files"] = self.inventory()
        self.write_json("attempt.json", attempt)
        self.partial_path.rename(self.final_path)
        # The directory rename is the commit point. Derived views are recoverable
        # caches and must never turn a committed Attempt into a failed finalize.
        with contextlib.suppress(Exception):
            rebuild_artifact_index(self.project_root)
        return self.final_path


def make_attempt_id(source_hash: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")[:-3]
    return f"{timestamp}_{source_hash[:8]}"


def rebuild_artifact_index(project_root: str | Path) -> Path:
    root = Path(project_root).resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    lock_path = artifacts / ".index.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            generated_at = utc_now()
            index_path = artifacts / "artifact_index.json"
            schema_path = root / "schemas" / "artifact-index.schema.json"
            schema = (
                json.loads(schema_path.read_text(encoding="utf-8"))
                if schema_path.exists()
                else None
            )
            validator = jsonschema.Draft202012Validator(schema) if schema is not None else None
            entries: list[dict[str, Any]] = []
            for attempt_path in sorted(artifacts.glob("*/*/attempt.json")):
                if attempt_path.parent.name.endswith(".partial"):
                    continue
                try:
                    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                    entry = {
                        "attempt_id": attempt["attempt_id"],
                        "task_id": attempt["task"]["id"],
                        "candidate_id": attempt["candidate"]["id"],
                        "status": attempt["overall_status"],
                        "created_at": attempt["started_at"],
                        "path": attempt_path.parent.relative_to(root).as_posix(),
                        "card_sha256": attempt["task"]["card_sha256"],
                        "suite_sha256": attempt["task"].get("suite_sha256"),
                        "source_sha256": attempt["candidate"]["source_sha256"],
                        "environment_key": attempt["environment_key"],
                    }
                    string_fields = (
                        "attempt_id",
                        "task_id",
                        "candidate_id",
                        "status",
                        "created_at",
                        "path",
                        "card_sha256",
                        "source_sha256",
                        "environment_key",
                    )
                    if not all(isinstance(entry[field], str) for field in string_fields):
                        raise TypeError("artifact-index entry fields must be strings")
                    if entry["suite_sha256"] is not None and not isinstance(
                        entry["suite_sha256"], str
                    ):
                        raise TypeError("suite_sha256 must be a string or null")
                    if validator is not None:
                        validator.validate(
                            {
                                "schema_version": "1.0.0",
                                "generated_at": generated_at,
                                "entries": [entry],
                            }
                        )
                    entries.append(entry)
                except Exception:
                    # One truncated or hand-edited historical Attempt must not
                    # make the complete append-only store unrebuildable.
                    continue
            entries.sort(key=lambda item: (item["created_at"], item["attempt_id"]))
            value = {
                "schema_version": "1.0.0",
                "generated_at": generated_at,
                "entries": entries,
            }
            atomic_write_json(index_path, value, schema=schema)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return index_path

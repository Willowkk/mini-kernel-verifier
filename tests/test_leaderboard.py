from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import mini_kv.leaderboard as leaderboard_module
from mini_kv.leaderboard import rebuild_leaderboard


def _write_attempt(
    root: Path,
    attempt_id: str,
    *,
    candidate_id: str,
    created_at: str,
    partial: bool = False,
    geomean_speedup: Any = 1.5,
) -> Path:
    directory_name = f"{attempt_id}.partial" if partial else attempt_id
    directory = root / "artifacts" / "vector_add" / directory_name
    directory.mkdir(parents=True)
    suite = "a" * 64
    environment = "b" * 64
    attempt = {
        "attempt_id": attempt_id,
        "overall_status": "passed",
        "started_at": created_at,
        "environment_key": environment,
        "task": {"id": "vector_add", "suite_sha256": suite},
        "candidate": {
            "id": candidate_id,
            "git_commit": None,
            "git_dirty": False,
            "source_sha256": "c" * 64,
        },
    }
    correctness = {
        "task_id": "vector_add",
        "all_passed": True,
        "counts": {"passed": 3, "total": 3},
    }
    benchmark = {
        "task_id": "vector_add",
        "quality": "valid",
        "suite_sha256": suite,
        "primary_case_id": "primary",
        "geomean_speedup": geomean_speedup,
        "cases": [
            {
                "case_id": "primary",
                "candidate": {"stats": {"p50_us": 8.0, "p95_us": 9.0}},
            }
        ],
    }
    for name, value in (
        ("attempt.json", attempt),
        ("correctness.json", correctness),
        ("benchmark.json", benchmark),
    ):
        (directory / name).write_text(json.dumps(value), encoding="utf-8")
    return directory


def test_leaderboard_skips_partial_attempts(tmp_path: Path) -> None:
    _write_attempt(
        tmp_path,
        "complete",
        candidate_id="candidate_complete",
        created_at="2026-07-13T12:00:00.000Z",
    )
    _write_attempt(
        tmp_path,
        "unfinished",
        candidate_id="candidate_partial",
        created_at="2026-07-13T12:00:01.000Z",
        partial=True,
    )

    result = json.loads(rebuild_leaderboard(tmp_path).read_text(encoding="utf-8"))

    entries = result["boards"][0]["entries"]
    assert [entry["candidate_id"] for entry in entries] == ["candidate_complete"]
    assert not entries[0]["path"].endswith(".partial")


def test_leaderboard_skips_parseable_corrupt_history(tmp_path: Path) -> None:
    _write_attempt(
        tmp_path,
        "valid",
        candidate_id="candidate_valid",
        created_at="2026-07-13T12:00:00.000Z",
    )
    _write_attempt(
        tmp_path,
        "corrupt",
        candidate_id="candidate_corrupt",
        created_at="2026-07-13T12:00:01.000Z",
        geomean_speedup=None,
    )

    result = json.loads(rebuild_leaderboard(tmp_path).read_text(encoding="utf-8"))

    entries = result["boards"][0]["entries"]
    assert [entry["candidate_id"] for entry in entries] == ["candidate_valid"]


def test_leaderboard_rebuild_holds_exclusive_file_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operations: list[int] = []
    monkeypatch.setattr(
        leaderboard_module.fcntl,
        "flock",
        lambda _descriptor, operation: operations.append(operation),
    )

    rebuild_leaderboard(tmp_path)

    assert operations == [
        leaderboard_module.fcntl.LOCK_EX,
        leaderboard_module.fcntl.LOCK_UN,
    ]

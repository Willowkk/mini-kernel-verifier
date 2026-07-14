"""Rebuild deterministic per-environment leaderboards from valid attempts."""

from __future__ import annotations

import fcntl
import json
import math
from pathlib import Path
from typing import Any

import jsonschema

from .artifacts import atomic_write_json
from .util import utc_now


def rebuild_leaderboard(project_root: str | Path) -> Path:
    root = Path(project_root).resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    path = artifacts / "leaderboard.json"
    lock_path = artifacts / ".leaderboard.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            generated_at = utc_now()
            schema_path = root / "schemas" / "leaderboard.schema.json"
            schema = (
                json.loads(schema_path.read_text(encoding="utf-8"))
                if schema_path.exists()
                else None
            )
            validator = jsonschema.Draft202012Validator(schema) if schema is not None else None
            latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
            for attempt_file in sorted(artifacts.glob("*/*/attempt.json")):
                attempt_dir = attempt_file.parent
                if attempt_dir.name.endswith(".partial"):
                    continue
                try:
                    attempt = json.loads(attempt_file.read_text(encoding="utf-8"))
                    if attempt["overall_status"] != "passed":
                        continue
                    correctness = json.loads(
                        (attempt_dir / "correctness.json").read_text(encoding="utf-8")
                    )
                    benchmark = json.loads(
                        (attempt_dir / "benchmark.json").read_text(encoding="utf-8")
                    )
                    if correctness["all_passed"] is not True or benchmark["quality"] != "valid":
                        continue
                    task_id = attempt["task"]["id"]
                    suite = benchmark["suite_sha256"]
                    environment = attempt["environment_key"]
                    candidate_id = attempt["candidate"]["id"]
                    if attempt["task"].get("suite_sha256") != suite:
                        raise ValueError("attempt and benchmark suite hashes disagree")
                    if correctness.get("task_id", task_id) != task_id:
                        raise ValueError("attempt and correctness task ids disagree")
                    if benchmark.get("task_id", task_id) != task_id:
                        raise ValueError("attempt and benchmark task ids disagree")
                    primary_id = benchmark["primary_case_id"]
                    primary = next(
                        case for case in benchmark["cases"] if case["case_id"] == primary_id
                    )
                    entry = {
                        "candidate_id": candidate_id,
                        "attempt_id": attempt["attempt_id"],
                        "git_commit": attempt["candidate"].get("git_commit"),
                        "git_dirty": attempt["candidate"].get("git_dirty"),
                        "source_sha256": attempt["candidate"]["source_sha256"],
                        "primary_case_id": primary_id,
                        "candidate_p50_us": primary["candidate"]["stats"]["p50_us"],
                        "candidate_p95_us": primary["candidate"]["stats"]["p95_us"],
                        "geomean_speedup": benchmark["geomean_speedup"],
                        "correctness_passed": correctness["counts"]["passed"],
                        "correctness_total": correctness["counts"]["total"],
                        "created_at": attempt["started_at"],
                        "path": attempt_dir.relative_to(root).as_posix(),
                    }
                    for field in (
                        "candidate_p50_us",
                        "candidate_p95_us",
                        "geomean_speedup",
                    ):
                        numeric = float(entry[field])
                        if numeric < 0 or not math.isfinite(numeric):
                            raise ValueError(f"invalid leaderboard metric: {field}")
                    group_value = {
                        "task_id": task_id,
                        "suite_sha256": suite,
                        "environment_key": environment,
                    }
                    if validator is not None:
                        validator.validate(
                            {
                                "schema_version": "1.0.0",
                                "generated_at": generated_at,
                                "boards": [
                                    {
                                        "group": group_value,
                                        "ranking_metric": "geomean_speedup",
                                        "entries": [{**entry, "rank": 1}],
                                    }
                                ],
                            }
                        )
                    group = (task_id, suite, environment, candidate_id)
                    previous = latest.get(group)
                    if previous is None or entry["created_at"] > previous["created_at"]:
                        latest[group] = entry
                except Exception:
                    # Ignore a corrupt historical record and retain every other
                    # independently valid Attempt.
                    continue

            grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for (task_id, suite, environment, _candidate), entry in latest.items():
                grouped.setdefault((task_id, suite, environment), []).append(entry)
            boards = []
            for (task_id, suite, environment), entries in sorted(grouped.items()):
                entries.sort(
                    key=lambda item: (
                        -float(item["geomean_speedup"]),
                        item["candidate_id"],
                    )
                )
                for rank, entry in enumerate(entries, start=1):
                    entry["rank"] = rank
                boards.append(
                    {
                        "group": {
                            "task_id": task_id,
                            "suite_sha256": suite,
                            "environment_key": environment,
                        },
                        "ranking_metric": "geomean_speedup",
                        "entries": entries,
                    }
                )
            result = {
                "schema_version": "1.0.0",
                "generated_at": generated_at,
                "boards": boards,
            }
            atomic_write_json(path, result, schema=schema)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return path

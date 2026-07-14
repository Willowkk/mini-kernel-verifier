"""Compile → load → validate → benchmark → archive orchestration."""

from __future__ import annotations

import contextlib
import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore, make_attempt_id
from .benchmark import run_benchmark
from .compiler import CandidateCompiler
from .correctness import run_correctness
from .environment import collect_environment
from .leaderboard import rebuild_leaderboard
from .models import CandidateManifest, TaskCard
from .operator import implements_task_operator, register_autograd, resolve_operator
from .regression import run_regression
from .task_card import load_candidate_manifest, load_task_card
from .util import canonical_json, sha256_text, utc_now

Progress = Callable[[str], None]


def find_project_root(start: str | Path | None = None) -> Path:
    path = Path(start or Path.cwd()).resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "mini_kv").is_dir():
            return candidate
    raise FileNotFoundError("could not find mini-kernel-verifier project root")


def _source_hash(manifest: CandidateManifest) -> str:
    from .util import sha256_file

    value = {
        "manifest": manifest.raw,
        "sources": [
            {"name": source.name, "sha256": sha256_file(source)} for source in manifest.sources
        ],
    }
    return sha256_text(canonical_json(value))


def _stage(status: str, result_path: str | None = None) -> dict[str, str | None]:
    return {"status": status, "result_path": result_path}


def _base_attempt(
    card: TaskCard,
    manifest: CandidateManifest,
    attempt_id: str,
    source_hash: str,
    card_hash: str,
    environment: dict[str, Any],
    started_at: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "attempt_id": attempt_id,
        "started_at": started_at,
        "finished_at": None,
        "duration_ms": None,
        "overall_status": "internal_error",
        "task": {
            "id": card.task_id,
            "operator": card.operator,
            "operator_version": card.operator_version,
            "card_sha256": card_hash,
            "suite_sha256": None,
        },
        "candidate": {
            "id": manifest.candidate_id,
            "operator": manifest.operator,
            "source_sha256": source_hash,
            "git_commit": environment["git"]["commit"],
            "git_dirty": environment["git"]["dirty"],
        },
        "environment_key": environment["environment_key"],
        "stages": {
            "compile": _stage("not_requested"),
            "correctness": _stage("not_requested"),
            "benchmark": _stage("not_requested"),
            "profile": _stage("not_requested"),
            "regression": _stage("not_requested"),
        },
        "summary": {"correctness": None, "benchmark": None, "regression": None},
        "error": None,
        "files": [],
    }


def _finish_attempt(
    store: ArtifactStore,
    attempt: dict[str, Any],
    *,
    status: str,
    started_perf: float,
) -> Path:
    attempt["overall_status"] = status
    attempt["finished_at"] = utc_now()
    attempt["duration_ms"] = (time.perf_counter() - started_perf) * 1000.0
    final_path = store.finalize(attempt)
    # Index and leaderboard are rebuildable derived views. Once the Attempt
    # directory has been atomically committed, a stale/corrupt historical view
    # must not cause a second finalize or change the Attempt's terminal status.
    with contextlib.suppress(Exception):
        rebuild_leaderboard(store.project_root)
    return final_path


def verify(
    task_path: str | Path,
    *,
    candidate_path: str | Path | None = None,
    project_root: str | Path | None = None,
    skip_benchmark: bool = False,
    skip_regression: bool = False,
    max_jobs: int | None = None,
    progress: Progress = print,
) -> tuple[Path, dict[str, Any]]:
    root = find_project_root(project_root or task_path)
    card = load_task_card(task_path, project_root=root)
    candidate_directory = (
        Path(candidate_path).resolve() if candidate_path else card.default_candidate
    )
    manifest = load_candidate_manifest(candidate_directory)
    if not implements_task_operator(card.operator, manifest.operator):
        raise ValueError(
            f"candidate operator {manifest.operator!r} does not implement task {card.operator!r}"
        )
    source_hash = _source_hash(manifest)
    card_hash = sha256_text(canonical_json(card.raw))
    attempt_id = make_attempt_id(source_hash)
    store = ArtifactStore(root, card.task_id, attempt_id)
    started_at = utc_now()
    started_perf = time.perf_counter()
    environment = collect_environment(root)
    attempt = _base_attempt(
        card, manifest, attempt_id, source_hash, card_hash, environment, started_at
    )
    store.write_json("environment.json", environment)
    store.write_json("task_card.json", card.raw, schema_name=None)
    store.write_json("candidate_manifest.json", manifest.raw, schema_name=None)
    store.archive_sources((*manifest.sources, manifest.path), candidate_directory)

    try:
        progress(f"[....] compile {manifest.candidate_id}")
        compiler = CandidateCompiler(root, max_jobs=max_jobs)
        compile_result = compiler.compile_and_load(manifest)
        store.write_text("compile_stdout.log", compile_result.stdout)
        store.write_text("compile_stderr.log", compile_result.stderr)
        compile_data = compile_result.to_dict(project_root=root)
        compile_data["stdout_path"] = "compile_stdout.log"
        compile_data["stderr_path"] = "compile_stderr.log"
        store.write_json("compile.json", compile_data)
        if not compile_result.success:
            attempt["stages"]["compile"] = _stage("failed", "compile.json")
            attempt["stages"]["correctness"] = _stage("skipped")
            attempt["stages"]["benchmark"] = _stage("skipped")
            attempt["stages"]["regression"] = _stage("skipped")
            attempt["error"] = compile_result.exception
            progress("[FAIL] compile")
            final = _finish_attempt(
                store, attempt, status="compile_failed", started_perf=started_perf
            )
            return final, attempt
        attempt["stages"]["compile"] = _stage("passed", "compile.json")
        progress(f"[PASS] compile ({compile_result.duration_ms:.0f} ms)")

        operator = resolve_operator(manifest.operator)
        register_autograd(manifest.operator)
        progress("[....] correctness + opcheck + gradcheck")
        correctness = run_correctness(card, operator)
        store.write_json("correctness.json", correctness)
        summary = correctness["counts"]
        attempt["summary"]["correctness"] = {
            **summary,
            "opcheck_passed": correctness["opcheck"]["passed"],
            "gradcheck_passed": correctness["gradcheck"]["passed"],
        }
        if not correctness["all_passed"]:
            attempt["stages"]["correctness"] = _stage("failed", "correctness.json")
            attempt["stages"]["benchmark"] = _stage("skipped")
            attempt["stages"]["regression"] = _stage("skipped")
            progress(f"[FAIL] correctness {summary['passed']}/{summary['total']}")
            final = _finish_attempt(
                store, attempt, status="correctness_failed", started_perf=started_perf
            )
            return final, attempt
        attempt["stages"]["correctness"] = _stage("passed", "correctness.json")
        progress(
            f"[PASS] correctness {summary['passed']}/{summary['total']} "
            f"(core {summary['core_passed']}/{summary['core_total']})"
        )

        if skip_benchmark or not card.benchmark.enabled:
            attempt["stages"]["benchmark"] = _stage("skipped")
            attempt["stages"]["regression"] = _stage("skipped")
            final = _finish_attempt(store, attempt, status="passed", started_perf=started_perf)
            return final, attempt

        progress("[....] benchmark")
        try:
            benchmark = run_benchmark(card, operator)
        except Exception as exc:
            error = {
                "schema_version": "1.0.0",
                "created_at": utc_now(),
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            store.write_json("benchmark_error.json", error, schema_name=None)
            attempt["stages"]["benchmark"] = _stage("failed", "benchmark_error.json")
            attempt["stages"]["regression"] = _stage("skipped")
            attempt["error"] = error
            progress(f"[FAIL] benchmark: {exc}")
            final = _finish_attempt(
                store, attempt, status="benchmark_failed", started_perf=started_perf
            )
            return final, attempt
        store.write_json("benchmark.json", benchmark)
        attempt["task"]["suite_sha256"] = benchmark["suite_sha256"]
        primary = next(
            case for case in benchmark["cases"] if case["case_id"] == benchmark["primary_case_id"]
        )
        attempt["summary"]["benchmark"] = {
            "primary_case_id": benchmark["primary_case_id"],
            "candidate_p50_us": primary["candidate"]["stats"]["p50_us"],
            "candidate_p95_us": primary["candidate"]["stats"]["p95_us"],
            "reference_p50_us": primary["reference"]["stats"]["p50_us"],
            "speedup": primary["speedup"],
            "geomean_speedup": benchmark["geomean_speedup"],
            "quality": benchmark["quality"],
        }
        if benchmark["quality"] != "valid":
            attempt["stages"]["benchmark"] = _stage("failed", "benchmark.json")
            attempt["stages"]["regression"] = _stage("skipped")
            progress("[FAIL] benchmark stability gate")
            final = _finish_attempt(
                store, attempt, status="benchmark_failed", started_perf=started_perf
            )
            return final, attempt
        attempt["stages"]["benchmark"] = _stage("passed", "benchmark.json")
        progress(
            f"[PASS] benchmark P50 {primary['candidate']['stats']['p50_us']:.3f} us, "
            f"speedup {primary['speedup']:.2f}x"
        )

        if skip_regression:
            attempt["stages"]["regression"] = _stage("skipped")
        else:
            regression = run_regression(card, benchmark, environment["environment_key"])
            if regression["status"] == "NEEDS_CONFIRMATION":
                progress("[....] regression confirmation batch")
                confirmation = run_benchmark(card, operator)
                store.write_json("benchmark_confirmation.json", confirmation)
                regression = run_regression(
                    card,
                    benchmark,
                    environment["environment_key"],
                    confirmation=confirmation,
                )
            store.write_json("regression.json", regression)
            attempt["summary"]["regression"] = {"status": regression["status"]}
            if regression["status"] == "FAIL":
                attempt["stages"]["regression"] = _stage("failed", "regression.json")
                progress("[FAIL] confirmed performance regression")
                final = _finish_attempt(
                    store, attempt, status="regression_failed", started_perf=started_perf
                )
                return final, attempt
            regression_status = regression["status"]
            stage_status = "passed" if regression_status in {"PASS", "WARN_NOISY"} else "skipped"
            attempt["stages"]["regression"] = _stage(stage_status, "regression.json")
            if regression_status == "PASS":
                progress("[PASS] regression gate")
            elif regression_status == "WARN_NOISY":
                progress("[WARN] regression gate: noisy confirmation")
            else:
                progress(f"[SKIP] regression gate: {regression_status}")

        after_environment = collect_environment(root)
        environment["gpu"]["telemetry_after"] = after_environment["gpu"]["telemetry"]
        store.write_json("environment.json", environment)
        final = _finish_attempt(store, attempt, status="passed", started_perf=started_perf)
        return final, attempt
    except Exception as exc:
        if store.final_path.is_dir():
            # Defensive guard for any future post-commit work added above. A
            # committed append-only Attempt must never be finalized twice.
            progress(f"[WARN] post-finalize refresh failed: {exc}")
            return store.final_path, attempt
        attempt["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        progress(f"[FAIL] internal error: {exc}")
        final = _finish_attempt(store, attempt, status="internal_error", started_perf=started_perf)
        return final, attempt


def load_attempt(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if target.is_dir():
        target = target / "attempt.json"
    return json.loads(target.read_text(encoding="utf-8"))

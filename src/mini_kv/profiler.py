"""Nsight Compute capture for one fixed Task Card case."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .artifacts import atomic_write_json, atomic_write_text
from .compiler import CandidateCompiler, CompileResult
from .environment import collect_environment
from .operator import implements_task_operator, resolve_operator
from .profile_analysis import parse_ncu_csv
from .runner import find_project_root
from .task_card import load_candidate_manifest, load_task_card
from .util import canonical_json, import_symbol, sha256_file, sha256_text, stable_seed, utc_now

SECTIONS = ("SpeedOfLight", "MemoryWorkloadAnalysis", "Occupancy", "WarpStateStats")
PROFILE_LIBRARY_ENV = "MINI_KV_PROFILE_SHARED_LIBRARY"

_CUDA_KERNEL_DECLARATION = re.compile(
    r"__global__\s+(?:(?:__launch_bounds__)\s*\([^)]*\)\s*)?"
    r"void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)


def _schema(root: Path, name: str) -> dict[str, Any]:
    return json.loads((root / "schemas" / name).read_text(encoding="utf-8"))


def _candidate_kernel_name_pattern(source_files: tuple[Path, ...]) -> str:
    names: list[str] = []
    for source in source_files:
        if source.suffix != ".cu":
            continue
        contents = source.read_text(encoding="utf-8")
        names.extend(_CUDA_KERNEL_DECLARATION.findall(contents))
    unique_names = sorted(set(names))
    if not unique_names:
        raise ValueError("candidate CUDA sources do not declare a __global__ kernel")
    if len(unique_names) == 1:
        return re.escape(unique_names[0])
    return "(?:" + "|".join(re.escape(name) for name in unique_names) + ")"


def _archive_profile_inputs(
    output_dir: Path,
    *,
    card_raw: dict[str, Any],
    card_path: Path,
    manifest_raw: dict[str, Any],
    manifest_path: Path,
    sources: tuple[Path, ...],
) -> None:
    atomic_write_json(output_dir / "task_card.json", card_raw)
    atomic_write_json(output_dir / "candidate_manifest.json", manifest_raw)
    shutil.copy2(card_path, output_dir / "task_card.yaml")
    candidate_root = manifest_path.parent
    archive_root = output_dir / "sources"
    archive_root.mkdir(parents=True, exist_ok=True)
    for source in (*sources, manifest_path):
        relative = source.resolve().relative_to(candidate_root.resolve())
        destination = archive_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _write_compile_artifacts(
    root: Path,
    output_dir: Path,
    compiled: CompileResult,
) -> dict[str, Any]:
    atomic_write_text(output_dir / "compile_stdout.log", compiled.stdout)
    atomic_write_text(output_dir / "compile_stderr.log", compiled.stderr)
    compile_data = compiled.to_dict(project_root=root)
    compile_data.update(
        {
            "stdout_path": "compile_stdout.log",
            "stderr_path": "compile_stderr.log",
        }
    )
    atomic_write_json(
        output_dir / "compile.json",
        compile_data,
        schema=_schema(root, "compile.schema.json"),
    )
    return compile_data


def _source_snapshot_matches(
    root: Path,
    output_dir: Path,
    *,
    manifest_path: Path,
    sources: tuple[Path, ...],
    compiled_sources: list[dict[str, str]],
) -> bool:
    expected = {item["path"]: item["sha256"] for item in compiled_sources}
    if len(expected) != len(sources):
        return False
    candidate_root = manifest_path.parent
    for source in sources:
        project_relative = source.resolve().relative_to(root.resolve()).as_posix()
        archive_relative = source.resolve().relative_to(candidate_root.resolve())
        archived_source = output_dir / "sources" / archive_relative
        if expected.get(project_relative) != sha256_file(archived_source):
            return False
    return True


def _empty_report_validation() -> dict[str, Any]:
    return {
        "attempted": False,
        "command": None,
        "command_display": None,
        "return_code": None,
        "kernel_hit": None,
        "csv_parsed": None,
        "csv_column_count": None,
        "kernel_row_count": None,
        "parse_error": None,
        "stdout_path": None,
        "stderr_path": None,
    }


def _validate_report(
    report_path: Path,
    *,
    kernel_name_pattern: str,
    output_dir: Path,
) -> dict[str, Any]:
    command = [
        "ncu",
        "--import",
        str(report_path),
        "--page",
        "raw",
        "--csv",
        "--print-kernel-base",
        "function",
        "--kernel-name-base",
        "function",
        "--kernel-name",
        f"regex:{kernel_name_pattern}",
    ]
    stdout = ""
    stderr = ""
    return_code: int | None = None
    try:
        result = subprocess.run(
            command,
            cwd=output_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        stdout = result.stdout
        stderr = result.stderr
        return_code = result.returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        stderr = f"{type(exc).__name__}: {exc}\n"
    stdout_path = output_dir / "report_validation_stdout.log"
    atomic_write_text(stdout_path, stdout)
    atomic_write_text(output_dir / "report_validation_stderr.log", stderr)
    csv_parsed = False
    csv_column_count = 0
    kernel_row_count = 0
    parse_error = None
    kernel_hit = False
    if return_code == 0:
        try:
            kernel_name, _, csv_column_count = parse_ncu_csv(stdout_path)
            csv_parsed = True
            kernel_row_count = 1
            kernel_hit = re.fullmatch(kernel_name_pattern, kernel_name) is not None
        except ValueError as exc:
            parse_error = str(exc)
    return {
        "attempted": True,
        "command": command,
        "command_display": shlex.join(command),
        "return_code": return_code,
        "kernel_hit": kernel_hit,
        "csv_parsed": csv_parsed,
        "csv_column_count": csv_column_count,
        "kernel_row_count": kernel_row_count,
        "parse_error": parse_error,
        "stdout_path": "report_validation_stdout.log",
        "stderr_path": "report_validation_stderr.log",
    }


def _write_profile_metadata(root: Path, output_dir: Path, metadata: dict[str, Any]) -> None:
    atomic_write_json(
        output_dir / "profile.json",
        metadata,
        schema=_schema(root, "profile.schema.json"),
    )


def run_profile(
    task_path: str | Path,
    *,
    case_id: str,
    candidate_path: str | Path | None = None,
    project_root: str | Path | None = None,
    warmup: int = 10,
) -> tuple[Path, dict[str, Any]]:
    root = find_project_root(project_root or task_path)
    card = load_task_card(task_path, project_root=root)
    candidate = Path(candidate_path).resolve() if candidate_path else card.default_candidate
    manifest = load_candidate_manifest(candidate)
    if not implements_task_operator(card.operator, manifest.operator):
        raise ValueError(
            f"candidate operator {manifest.operator!r} does not implement task {card.operator!r}"
        )
    case = card.case_by_id(case_id)
    kernel_name_pattern = _candidate_kernel_name_pattern(manifest.sources)
    seed = stable_seed(card.task_id, case_id, "profile", base=card.seed)
    task_card_sha256 = sha256_text(canonical_json(card.raw))
    candidate_manifest_sha256 = sha256_text(canonical_json(manifest.raw))

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")
    output_dir = (
        root / "artifacts" / "profiles" / card.task_id / f"{timestamp}_{manifest.candidate_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    _archive_profile_inputs(
        output_dir,
        card_raw=card.raw,
        card_path=card.path,
        manifest_raw=manifest.raw,
        manifest_path=manifest.path,
        sources=manifest.sources,
    )

    environment = collect_environment(root)
    atomic_write_json(
        output_dir / "environment.json",
        environment,
        schema=_schema(root, "environment.schema.json"),
    )

    compiled = CandidateCompiler(root).compile_and_load(manifest)
    compile_data = _write_compile_artifacts(root, output_dir, compiled)
    source_sha256 = sha256_text(canonical_json(compiled.source_files))
    source_snapshot_verified = _source_snapshot_matches(
        root,
        output_dir,
        manifest_path=manifest.path,
        sources=manifest.sources,
        compiled_sources=compiled.source_files,
    )
    shared_library_path = compiled.shared_library_path
    shared_library_sha256 = (
        sha256_file(shared_library_path)
        if compiled.success and shared_library_path is not None and shared_library_path.is_file()
        else None
    )

    report_base = output_dir / "profile"
    archived_task = output_dir / "task_card.yaml"
    archived_candidate = output_dir / "sources"
    command = [
        "ncu",
        "--force-overwrite",
        "--target-processes",
        "all",
        "--kernel-name-base",
        "function",
        "--kernel-name",
        f"regex:{kernel_name_pattern}",
        "--launch-skip",
        str(warmup),
        "--launch-count",
        "1",
    ]
    for section in SECTIONS:
        command.extend(("--section", section))
    command.extend(
        (
            "--export",
            str(report_base),
            sys.executable,
            "-m",
            "mini_kv",
            "_profile-worker",
            "--project-root",
            str(root),
            "--task",
            str(archived_task),
            "--candidate",
            str(archived_candidate),
            "--case-id",
            case_id,
            "--warmup",
            str(warmup),
        )
    )

    metadata: dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": card.task_id,
        "task_card_sha256": task_card_sha256,
        "task_card_source_sha256": sha256_file(card.path),
        "task_card_path": "task_card.yaml",
        "task_card_normalized_path": "task_card.json",
        "candidate_id": manifest.candidate_id,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "candidate_manifest_source_sha256": sha256_file(manifest.path),
        "candidate_manifest_path": "sources/candidate.yaml",
        "candidate_manifest_normalized_path": "candidate_manifest.json",
        "sources_path": "sources",
        "operator": manifest.operator,
        "case_id": case_id,
        "input_spec": case.params,
        "seed": seed,
        "environment": environment,
        "environment_key": environment["environment_key"],
        "environment_path": "environment.json",
        "compile_success": compiled.success,
        "compile_path": "compile.json",
        "compile_stdout_path": "compile_stdout.log",
        "compile_stderr_path": "compile_stderr.log",
        "build_key": compiled.build_key,
        "source_sha256": source_sha256,
        "source_files": compiled.source_files,
        "source_snapshot_verified": source_snapshot_verified,
        "shared_library_path": compile_data["shared_library_path"],
        "shared_library_sha256": shared_library_sha256,
        "kernel_name_base": "function",
        "kernel_name_pattern": kernel_name_pattern,
        "sections": list(SECTIONS),
        "warmup": warmup,
        "command": command,
        "command_display": shlex.join(command),
        "ncu_invoked": False,
        "return_code": None,
        "success": False,
        "failure_reason": "candidate_compile_failed" if not compiled.success else None,
        "report_path": None,
        "report_sha256": None,
        "stdout_path": "ncu_stdout.log",
        "stderr_path": "ncu_stderr.log",
        "report_validation": _empty_report_validation(),
    }

    setup_failure = None
    if not compiled.success:
        setup_failure = "candidate_compile_failed"
    elif not source_snapshot_verified:
        setup_failure = "source_snapshot_mismatch"
    elif shared_library_path is None or shared_library_sha256 is None:
        setup_failure = "candidate_shared_library_missing"
    if setup_failure is not None:
        metadata["failure_reason"] = setup_failure
        atomic_write_text(output_dir / "ncu_stdout.log", "")
        atomic_write_text(
            output_dir / "ncu_stderr.log",
            f"ncu was not invoked: {setup_failure}\n",
        )
        _write_profile_metadata(root, output_dir, metadata)
        return output_dir, metadata

    capture_stdout = ""
    capture_stderr = ""
    capture_return_code: int | None = None
    metadata["ncu_invoked"] = True
    child_environment = os.environ.copy()
    child_environment[PROFILE_LIBRARY_ENV] = str(shared_library_path)
    try:
        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            env=child_environment,
        )
        capture_stdout = result.stdout
        capture_stderr = result.stderr
        capture_return_code = result.returncode
    except OSError as exc:
        capture_stderr = f"{type(exc).__name__}: {exc}\n"
    atomic_write_text(output_dir / "ncu_stdout.log", capture_stdout)
    atomic_write_text(output_dir / "ncu_stderr.log", capture_stderr)
    metadata["return_code"] = capture_return_code

    report_path = report_base.with_suffix(".ncu-rep")
    combined_output = f"{capture_stdout}\n{capture_stderr}"
    if "ERR_NVGPUCTRPERM" in combined_output:
        failure_reason = "gpu_performance_counter_permission_denied"
    elif capture_return_code != 0:
        failure_reason = "ncu_command_failed"
    elif not report_path.is_file():
        failure_reason = "report_missing"
    else:
        failure_reason = None
        validation = _validate_report(
            report_path,
            kernel_name_pattern=kernel_name_pattern,
            output_dir=output_dir,
        )
        metadata["report_validation"] = validation
        if validation["return_code"] != 0 or not validation["csv_parsed"]:
            failure_reason = "report_validation_failed"
        elif not validation["kernel_hit"]:
            failure_reason = "kernel_not_found_in_report"

    success = failure_reason is None
    metadata.update(
        {
            "success": success,
            "failure_reason": failure_reason,
            "report_path": report_path.relative_to(root).as_posix()
            if report_path.is_file()
            else None,
            "report_sha256": sha256_file(report_path) if success else None,
        }
    )
    _write_profile_metadata(root, output_dir, metadata)
    return output_dir, metadata


def profile_worker(
    task_path: str | Path,
    candidate_path: str | Path,
    case_id: str,
    project_root: str | Path,
    warmup: int,
) -> int:
    root = find_project_root(project_root)
    card = load_task_card(task_path, project_root=root)
    manifest = load_candidate_manifest(candidate_path)
    shared_library = os.environ.get(PROFILE_LIBRARY_ENV)
    if shared_library:
        try:
            torch.ops.load_library(shared_library)
        except (OSError, RuntimeError) as exc:
            print(f"failed to load precompiled profile library: {exc}", file=sys.stderr)
            return 3
    else:
        compiled = CandidateCompiler(root).compile_and_load(manifest)
        if not compiled.success:
            print(compiled.stderr, file=sys.stderr)
            return 3
    operator = resolve_operator(manifest.operator)
    factory = import_symbol(card.input_factory)
    case = card.case_by_id(case_id)
    seed = stable_seed(card.task_id, case_id, "profile", base=card.seed)
    args, kwargs = factory(case.params, device="cuda", seed=seed)
    with torch.inference_mode():
        for _ in range(warmup):
            operator(*args, **kwargs)
        operator(*args, **kwargs)
    torch.cuda.synchronize()
    return 0

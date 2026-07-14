from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from mini_kv import profile_analysis, profiler
from mini_kv.compiler import CompileResult
from mini_kv.task_card import load_candidate_manifest, load_task_card
from mini_kv.util import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _ncu_raw_csv(kernel_name: str) -> str:
    metric_names = sorted(
        {
            *profile_analysis._METRIC_NAMES.values(),
            *profile_analysis._STALL_NAMES.values(),
        }
    )
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["Kernel Name", *metric_names])
    writer.writerow(["", *("" for _ in metric_names)])
    writer.writerow([kernel_name, *("1" for _ in metric_names)])
    return output.getvalue()


def _profile_project(
    tmp_path: Path,
    *,
    candidate_id: str,
    kernel_name: str,
) -> tuple[Path, Path, Path]:
    root = tmp_path / "profile_project"
    (root / "src" / "mini_kv").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'profile-test'\n", encoding="utf-8")
    schema_root = root / "schemas"
    schema_root.mkdir()
    for name in ("compile.schema.json", "environment.schema.json", "profile.schema.json"):
        shutil.copy2(PROJECT_ROOT / "schemas" / name, schema_root / name)

    candidate = root / "candidates" / "rmsnorm" / candidate_id
    candidate.mkdir(parents=True)
    source = candidate / "rmsnorm_cuda.cu"
    source.write_text(
        "template <typename scalar_t>\n"
        f"__global__ void {kernel_name}(const scalar_t* input) {{}}\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "1.0.0",
        "candidate_id": candidate_id,
        "operator": f"mini_kv::{candidate_id}",
        "sources": [source.name],
        "build": {
            "cxx_standard": 17,
            "cxx_flags": ["-O3"],
            "cuda_flags": ["-O3", "-lineinfo"],
        },
    }
    (candidate / "candidate.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )

    task = {
        "schema_version": "1.0.0",
        "task_id": "rmsnorm_profile_test",
        "operator": "rmsnorm",
        "operator_version": "1.0.0",
        "reference": "mini_kv.references.rmsnorm:reference",
        "input_factory": "mini_kv.references.rmsnorm:make_inputs",
        "candidate": candidate.relative_to(root).as_posix(),
        "device": "cuda",
        "seed": 20260713,
        "cases": [
            {
                "id": "bench_fp16",
                "kind": "benchmark",
                "params": {"shape": [16, 128], "dtype": "float16", "eps": 1.0e-5},
            }
        ],
        "tolerances": {"float16": {"rtol": 5.0e-3, "atol": 5.0e-3}},
        "opcheck": {"enabled": False, "case_ids": []},
        "gradcheck": {"enabled": False},
        "benchmark": {
            "enabled": True,
            "case_ids": ["bench_fp16"],
            "primary_case_id": "bench_fp16",
            "warmup": 2,
            "iterations": 3,
            "repeats": 3,
            "max_cv": 0.05,
        },
        "regression": {"enabled": False},
    }
    task_path = root / "tasks" / "rmsnorm.yaml"
    task_path.parent.mkdir()
    task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    return root, task_path, source


def _environment() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "created_at": "2026-07-13T00:00:00.000Z",
        "platform": {
            "system": "Linux",
            "release": "test-microsoft-standard-WSL2",
            "machine": "x86_64",
            "wsl": True,
        },
        "python": {"version": "3.12.0", "executable": "/test/python"},
        "torch": {
            "version": "2.11.0+cu128",
            "cuda_build": "12.8",
            "cuda_available": True,
            "cuda_runtime": None,
        },
        "toolchain": {
            "cuda_home": "/usr/local/cuda",
            "nvcc": "Cuda compilation tools, release 12.9",
            "gxx": "g++ 11.4.0",
            "cmake": "cmake version 3.22.1",
            "ninja": "1.13.0",
            "ncu": "NVIDIA Nsight Compute 2025.2.1",
        },
        "gpu": {
            "name": "Test GPU",
            "compute_capability": [12, 0],
            "memory_mib": "12227",
            "uuid_sha256": None,
            "driver": "610.62",
            "telemetry": {
                "pstate": "P0",
                "temperature_c": "60",
                "power_w": "50",
                "sm_clock_mhz": "2797",
                "memory_clock_mhz": "14001",
            },
        },
        "git": {"commit": "a" * 40, "dirty": True},
        "comparison_fields": {
            "gpu_name": "Test GPU",
            "compute_capability": [12, 0],
            "driver": "610.62",
            "torch": "2.11.0+cu128",
            "torch_cuda": "12.8",
            "cuda_toolkit": "12.9",
            "python": "3.12.0",
            "arch_list": "12.0",
        },
        "environment_key": "e" * 64,
    }


def _compile_result(
    root: Path,
    source: Path,
    *,
    success: bool = True,
) -> CompileResult:
    build_directory = root / ".build" / "torch_extensions" / "profile_test"
    build_directory.mkdir(parents=True)
    shared_library = build_directory / "profile_test.so" if success else None
    if shared_library is not None:
        shared_library.write_bytes(b"precompiled profile extension")
    return CompileResult(
        created_at="2026-07-13T00:00:00.000Z",
        success=success,
        duration_ms=12.5,
        extension_name="profile_test",
        build_key="b" * 64,
        build_directory=build_directory,
        shared_library_path=shared_library,
        arch="12.0",
        source_files=[
            {
                "path": source.relative_to(root).as_posix(),
                "sha256": sha256_file(source),
            }
        ],
        cxx_flags=["-O3", "-std=c++17"],
        cuda_flags=["-O3", "-lineinfo", "-std=c++17"],
        stdout="compile stdout\n",
        stderr="compile stderr\n",
        exception=None
        if success
        else {"type": "RuntimeError", "message": "compile failed", "traceback": "trace"},
    )


def _install_stage_fakes(
    monkeypatch: pytest.MonkeyPatch,
    result: CompileResult,
) -> None:
    class FakeCompiler:
        def __init__(self, project_root: Path) -> None:
            self.project_root = project_root

        def compile_and_load(self, manifest: Any) -> CompileResult:
            del manifest
            return result

    monkeypatch.setattr(profiler, "CandidateCompiler", FakeCompiler)
    monkeypatch.setattr(profiler, "collect_environment", lambda root: _environment())


def test_profile_binds_precompiled_sources_environment_and_validated_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, task_path, source = _profile_project(
        tmp_path,
        candidate_id="rmsnorm_v1_block_reduce",
        kernel_name="rmsnorm_block_reduce_kernel",
    )
    compiled = _compile_result(root, source)
    _install_stage_fakes(monkeypatch, compiled)
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "--import" in command:
            assert command[command.index("--print-kernel-base") + 1] == "function"
            return subprocess.CompletedProcess(
                command,
                0,
                _ncu_raw_csv("rmsnorm_block_reduce_kernel"),
                "",
            )
        report_base = Path(command[command.index("--export") + 1])
        report_base.with_suffix(".ncu-rep").write_bytes(b"validated ncu report")
        assert kwargs["env"][profiler.PROFILE_LIBRARY_ENV] == str(compiled.shared_library_path)
        return subprocess.CompletedProcess(command, 0, "capture complete\n", "")

    monkeypatch.setattr(profiler.subprocess, "run", fake_run)
    output_dir, metadata = profiler.run_profile(
        task_path,
        case_id="bench_fp16",
        project_root=root,
        warmup=2,
    )

    assert metadata["success"] is True
    assert metadata["failure_reason"] is None
    assert metadata["build_key"] == "b" * 64
    assert metadata["source_files"][0]["sha256"] == sha256_file(source)
    assert metadata["environment"] == _environment()
    assert metadata["environment_key"] == "e" * 64
    assert metadata["input_spec"] == {
        "shape": [16, 128],
        "dtype": "float16",
        "eps": 1.0e-5,
    }
    assert metadata["seed"] >= 0
    assert metadata["kernel_name_pattern"] == "rmsnorm_block_reduce_kernel"
    assert metadata["report_validation"]["kernel_hit"] is True
    assert metadata["report_validation"]["csv_parsed"] is True
    assert metadata["report_validation"]["kernel_row_count"] == 1
    assert metadata["report_sha256"] == sha256_file(output_dir / "profile.ncu-rep")
    assert len(commands) == 2
    capture_command = commands[0]
    assert capture_command[capture_command.index("--kernel-name-base") + 1] == "function"
    assert (
        capture_command[capture_command.index("--kernel-name") + 1]
        == "regex:rmsnorm_block_reduce_kernel"
    )
    assert Path(capture_command[capture_command.index("--task") + 1]).parent == output_dir
    assert Path(capture_command[capture_command.index("--candidate") + 1]) == output_dir / "sources"

    assert (output_dir / "compile_stdout.log").read_text() == "compile stdout\n"
    assert json.loads((output_dir / "compile.json").read_text())["build_key"] == "b" * 64
    assert json.loads((output_dir / "task_card.json").read_text())["task_id"] == (
        "rmsnorm_profile_test"
    )
    assert (
        json.loads((output_dir / "candidate_manifest.json").read_text())["candidate_id"]
        == "rmsnorm_v1_block_reduce"
    )
    assert (output_dir / "sources" / source.name).read_bytes() == source.read_bytes()
    assert (output_dir / "sources" / "candidate.yaml").is_file()
    archived_card = load_task_card(output_dir / "task_card.yaml", project_root=root)
    archived_manifest = load_candidate_manifest(output_dir / "sources")
    assert archived_card.case_by_id("bench_fp16").params == metadata["input_spec"]
    assert archived_manifest.operator == metadata["operator"]
    assert json.loads((output_dir / "profile.json").read_text()) == metadata


def test_profile_records_counter_permission_failure_without_report_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, task_path, source = _profile_project(
        tmp_path,
        candidate_id="rmsnorm_v0_naive",
        kernel_name="rmsnorm_naive_kernel",
    )
    compiled = _compile_result(root, source)
    _install_stage_fakes(monkeypatch, compiled)
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            1,
            "==ERROR== ERR_NVGPUCTRPERM - permission denied\n",
            "",
        )

    monkeypatch.setattr(profiler.subprocess, "run", fake_run)
    output_dir, metadata = profiler.run_profile(
        task_path,
        case_id="bench_fp16",
        project_root=root,
        warmup=2,
    )

    assert metadata["success"] is False
    assert metadata["failure_reason"] == "gpu_performance_counter_permission_denied"
    assert metadata["ncu_invoked"] is True
    assert metadata["return_code"] == 1
    assert metadata["report_path"] is None
    assert metadata["report_sha256"] is None
    assert metadata["report_validation"] == profiler._empty_report_validation()
    assert metadata["kernel_name_pattern"] == "rmsnorm_naive_kernel"
    assert len(commands) == 1
    assert not (output_dir / "report_validation_stdout.log").exists()
    assert "ERR_NVGPUCTRPERM" in (output_dir / "ncu_stdout.log").read_text()


def test_profile_rejects_report_that_does_not_contain_candidate_kernel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, task_path, source = _profile_project(
        tmp_path,
        candidate_id="rmsnorm_v1_block_reduce",
        kernel_name="rmsnorm_block_reduce_kernel",
    )
    compiled = _compile_result(root, source)
    _install_stage_fakes(monkeypatch, compiled)

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        if "--import" in command:
            return subprocess.CompletedProcess(command, 0, _ncu_raw_csv("other_kernel"), "")
        report_base = Path(command[command.index("--export") + 1])
        report_base.with_suffix(".ncu-rep").write_bytes(b"wrong-kernel report")
        return subprocess.CompletedProcess(command, 0, "capture complete\n", "")

    monkeypatch.setattr(profiler.subprocess, "run", fake_run)
    output_dir, metadata = profiler.run_profile(
        task_path,
        case_id="bench_fp16",
        project_root=root,
    )

    assert metadata["success"] is False
    assert metadata["failure_reason"] == "kernel_not_found_in_report"
    assert metadata["report_path"] == (output_dir / "profile.ncu-rep").relative_to(root).as_posix()
    assert metadata["report_sha256"] is None
    assert metadata["report_validation"]["attempted"] is True
    assert metadata["report_validation"]["return_code"] == 0
    assert metadata["report_validation"]["kernel_hit"] is False


def test_profile_stops_before_ncu_when_outer_compilation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, task_path, source = _profile_project(
        tmp_path,
        candidate_id="rmsnorm_v0_naive",
        kernel_name="rmsnorm_naive_kernel",
    )
    compiled = _compile_result(root, source, success=False)
    _install_stage_fakes(monkeypatch, compiled)

    def unexpected_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del command, kwargs
        raise AssertionError("ncu must not run after a failed outer compilation")

    monkeypatch.setattr(profiler.subprocess, "run", unexpected_run)
    output_dir, metadata = profiler.run_profile(
        task_path,
        case_id="bench_fp16",
        project_root=root,
    )

    assert metadata["success"] is False
    assert metadata["compile_success"] is False
    assert metadata["failure_reason"] == "candidate_compile_failed"
    assert metadata["ncu_invoked"] is False
    assert metadata["return_code"] is None
    assert metadata["shared_library_path"] is None
    assert metadata["shared_library_sha256"] is None
    assert json.loads((output_dir / "compile.json").read_text())["success"] is False
    assert (output_dir / "sources" / source.name).is_file()
    assert "not invoked" in (output_dir / "ncu_stderr.log").read_text()


def test_profile_stops_when_archived_source_does_not_match_compile_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, task_path, source = _profile_project(
        tmp_path,
        candidate_id="rmsnorm_v1_block_reduce",
        kernel_name="rmsnorm_block_reduce_kernel",
    )
    compiled = _compile_result(root, source)
    compiled.source_files[0]["sha256"] = "c" * 64
    _install_stage_fakes(monkeypatch, compiled)

    def unexpected_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del command, kwargs
        raise AssertionError("ncu must not run with a mismatched source snapshot")

    monkeypatch.setattr(profiler.subprocess, "run", unexpected_run)
    output_dir, metadata = profiler.run_profile(
        task_path,
        case_id="bench_fp16",
        project_root=root,
    )

    assert metadata["success"] is False
    assert metadata["compile_success"] is True
    assert metadata["source_snapshot_verified"] is False
    assert metadata["failure_reason"] == "source_snapshot_mismatch"
    assert metadata["ncu_invoked"] is False
    assert metadata["return_code"] is None
    assert "source_snapshot_mismatch" in (output_dir / "ncu_stderr.log").read_text()

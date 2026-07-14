"""JIT compilation and dispatcher loading for candidate extensions."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import CandidateManifest
from .util import canonical_json, sanitize_identifier, sha256_file, sha256_text, utc_now


@dataclass(slots=True)
class CompileResult:
    created_at: str
    success: bool
    duration_ms: float
    extension_name: str
    build_key: str
    build_directory: Path
    shared_library_path: Path | None
    arch: str | None
    source_files: list[dict[str, str]]
    cxx_flags: list[str]
    cuda_flags: list[str]
    stdout: str
    stderr: str
    exception: dict[str, str] | None

    def to_dict(self, *, project_root: Path) -> dict[str, Any]:
        def relative(path: Path | None) -> str | None:
            if path is None:
                return None
            try:
                return path.resolve().relative_to(project_root.resolve()).as_posix()
            except ValueError:
                return path.name

        return {
            "schema_version": "1.0.0",
            "created_at": self.created_at,
            "success": self.success,
            "duration_ms": self.duration_ms,
            "exit_code": 0 if self.success else None,
            "timeout": False,
            "extension_name": self.extension_name,
            "build_key": self.build_key,
            "build_directory": relative(self.build_directory),
            "shared_library_path": relative(self.shared_library_path),
            "arch": self.arch,
            "source_files": self.source_files,
            "cxx_flags": self.cxx_flags,
            "cuda_flags": self.cuda_flags,
            "exception": self.exception,
        }


@dataclass(slots=True)
class _CapturedFileDescriptors:
    stdout: str = ""
    stderr: str = ""


@contextlib.contextmanager
def _capture_file_descriptors():
    captured = _CapturedFileDescriptors()
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout_file.fileno(), 1)
            os.dup2(stderr_file.fileno(), 2)
            yield captured
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
            os.close(saved_stdout)
            os.close(saved_stderr)
            stdout_file.seek(0)
            stderr_file.seek(0)
            captured.stdout = stdout_file.read().decode("utf-8", errors="replace")
            captured.stderr = stderr_file.read().decode("utf-8", errors="replace")


@contextlib.contextmanager
def _temporary_environment(values: dict[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class CandidateCompiler:
    def __init__(self, project_root: str | Path, *, max_jobs: int | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.build_root = self.project_root / ".build" / "torch_extensions"
        self.max_jobs = max_jobs

    def _architecture(self) -> str | None:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        return f"{major}.{minor}"

    def _build_key(
        self, manifest: CandidateManifest, arch: str | None
    ) -> tuple[str, list[dict[str, str]]]:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME

        sources = [
            {
                "path": source.relative_to(self.project_root).as_posix(),
                "sha256": sha256_file(source),
            }
            for source in manifest.sources
        ]
        payload = {
            "candidate": manifest.raw,
            "sources": sources,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_home": str(CUDA_HOME),
            "arch": arch,
        }
        return sha256_text(canonical_json(payload)), sources

    def compile_and_load(self, manifest: CandidateManifest) -> CompileResult:
        from torch.utils.cpp_extension import load

        arch = self._architecture()
        build_key, sources = self._build_key(manifest, arch)
        extension_name = sanitize_identifier(f"{manifest.candidate_id}_{build_key[:12]}")
        build_directory = self.build_root / extension_name
        build_directory.mkdir(parents=True, exist_ok=True)

        cxx_flags = [*manifest.build.cxx_flags, f"-std=c++{manifest.build.cxx_standard}"]
        cuda_flags = [*manifest.build.cuda_flags, f"-std=c++{manifest.build.cxx_standard}"]
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        exception: dict[str, str] | None = None
        shared_library: Path | None = None
        fd_capture = _CapturedFileDescriptors()
        start = time.perf_counter()
        env = {}
        if arch:
            env["TORCH_CUDA_ARCH_LIST"] = arch
        if self.max_jobs is not None:
            env["MAX_JOBS"] = str(self.max_jobs)

        try:
            with (
                _temporary_environment(env),
                contextlib.redirect_stdout(stdout_buffer),
                contextlib.redirect_stderr(stderr_buffer),
                _capture_file_descriptors() as fd_capture,
            ):
                loaded_path = load(
                    name=extension_name,
                    sources=[str(source) for source in manifest.sources],
                    extra_cflags=cxx_flags,
                    extra_cuda_cflags=cuda_flags,
                    build_directory=str(build_directory),
                    verbose=True,
                    with_cuda=any(source.suffix == ".cu" for source in manifest.sources),
                    is_python_module=False,
                    keep_intermediates=True,
                )
            if loaded_path:
                shared_library = Path(loaded_path).resolve()
            else:
                expected = build_directory / f"{extension_name}.so"
                shared_library = expected.resolve() if expected.exists() else None
            success = True
        except Exception as exc:  # compilation errors must become artifacts
            success = False
            exception = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        duration_ms = (time.perf_counter() - start) * 1000.0
        return CompileResult(
            created_at=utc_now(),
            success=success,
            duration_ms=duration_ms,
            extension_name=extension_name,
            build_key=build_key,
            build_directory=build_directory,
            shared_library_path=shared_library,
            arch=arch,
            source_files=sources,
            cxx_flags=cxx_flags,
            cuda_flags=cuda_flags,
            stdout=stdout_buffer.getvalue() + fd_capture.stdout,
            stderr=stderr_buffer.getvalue() + fd_capture.stderr,
            exception=exception,
        )

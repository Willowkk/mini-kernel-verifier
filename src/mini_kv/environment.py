"""Reproducibility metadata and comparison-key generation."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .util import canonical_json, sha256_text, utc_now


def _run(command: list[str], *, cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _first_line(value: str | None) -> str | None:
    return value.splitlines()[0] if value else None


def collect_environment(project_root: str | Path) -> dict[str, Any]:
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    root = Path(project_root).resolve()
    nvcc_output = (
        _run([str(Path(CUDA_HOME) / "bin" / "nvcc"), "--version"], cwd=root) if CUDA_HOME else None
    )
    gpu_query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,uuid,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
            "--id=0",
        ],
        cwd=root,
    )
    gpu_values = [part.strip() for part in gpu_query.split(",")] if gpu_query else []
    capability = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    runtime_version = None
    if torch.cuda.is_available():
        try:
            from cuda.bindings import runtime

            status, version = runtime.cudaRuntimeGetVersion()
            if int(status) == 0:
                runtime_version = int(version)
        except Exception:
            runtime_version = None

    git_commit = _run(["git", "rev-parse", "HEAD"], cwd=root)
    git_status = _run(["git", "status", "--porcelain"], cwd=root)
    comparison_fields = {
        "gpu_name": gpu_name,
        "compute_capability": capability,
        "driver": gpu_values[1] if len(gpu_values) > 1 else None,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_toolkit": _first_line(
            nvcc_output.split("release ", 1)[-1]
            if nvcc_output and "release " in nvcc_output
            else nvcc_output
        ),
        "python": platform.python_version(),
        "arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST")
        or (f"{capability[0]}.{capability[1]}" if capability else None),
    }
    return {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "wsl": "microsoft" in platform.release().lower(),
        },
        "python": {"version": sys.version, "executable": sys.executable},
        "torch": {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": runtime_version,
        },
        "toolchain": {
            "cuda_home": str(CUDA_HOME) if CUDA_HOME else None,
            "nvcc": nvcc_output,
            "gxx": _first_line(_run(["g++", "--version"], cwd=root)),
            "cmake": _first_line(_run(["cmake", "--version"], cwd=root)),
            "ninja": _first_line(_run(["ninja", "--version"], cwd=root)),
            # Keep the Version/build line, not only the generic product title.
            "ncu": _run(["ncu", "--version"], cwd=root),
        },
        "gpu": {
            "name": gpu_name,
            "compute_capability": capability,
            "memory_mib": gpu_values[2] if len(gpu_values) > 2 else None,
            "uuid_sha256": sha256_text(gpu_values[3]) if len(gpu_values) > 3 else None,
            "driver": gpu_values[1] if len(gpu_values) > 1 else None,
            "telemetry": {
                "pstate": gpu_values[4] if len(gpu_values) > 4 else None,
                "temperature_c": gpu_values[5] if len(gpu_values) > 5 else None,
                "power_w": gpu_values[6] if len(gpu_values) > 6 else None,
                "sm_clock_mhz": gpu_values[7] if len(gpu_values) > 7 else None,
                "memory_clock_mhz": gpu_values[8] if len(gpu_values) > 8 else None,
            },
        },
        "git": {
            "commit": git_commit,
            "dirty": bool(git_status),
        },
        "comparison_fields": comparison_fields,
        "environment_key": sha256_text(canonical_json(comparison_fields)),
    }

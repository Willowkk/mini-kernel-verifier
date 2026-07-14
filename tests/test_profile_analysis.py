from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from mini_kv import profile_analysis
from mini_kv.util import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_ncu_csv(
    path: Path,
    kernel_name: str,
    *,
    duration: tuple[float, str],
    grid_blocks: int,
    launched_threads: int,
    occupancy: float,
    dram_throughput: float,
    dram_bandwidth: float,
    sm_throughput: float,
    long_scoreboard: float,
) -> None:
    metric_names = sorted(
        {
            *profile_analysis._METRIC_NAMES.values(),
            *profile_analysis._STALL_NAMES.values(),
        }
    )
    values = {name: 1.0 for name in metric_names}
    units = {name: "%" for name in metric_names}
    values.update(
        {
            profile_analysis._METRIC_NAMES["ncu_duration"]: duration[0],
            profile_analysis._METRIC_NAMES["dram_frequency"]: 12.0,
            profile_analysis._METRIC_NAMES["sm_frequency"]: 900.0,
            profile_analysis._METRIC_NAMES["dram_bandwidth"]: dram_bandwidth,
            profile_analysis._METRIC_NAMES["grid_blocks"]: grid_blocks,
            profile_analysis._METRIC_NAMES["block_threads"]: 256,
            profile_analysis._METRIC_NAMES["launched_threads"]: launched_threads,
            profile_analysis._METRIC_NAMES["sm_count"]: 46,
            profile_analysis._METRIC_NAMES["registers_per_thread"]: 30,
            profile_analysis._METRIC_NAMES["allocated_registers_per_thread"]: 32,
            profile_analysis._METRIC_NAMES["kernel_static_shared_memory"]: 0,
            profile_analysis._METRIC_NAMES["total_shared_memory"]: 1024,
            profile_analysis._METRIC_NAMES["achieved_occupancy_pct"]: occupancy,
            profile_analysis._METRIC_NAMES["dram_throughput_pct"]: dram_throughput,
            profile_analysis._METRIC_NAMES["sm_throughput_pct"]: sm_throughput,
            profile_analysis._STALL_NAMES["long_scoreboard"]: long_scoreboard,
        }
    )
    units.update(
        {
            profile_analysis._METRIC_NAMES["ncu_duration"]: duration[1],
            profile_analysis._METRIC_NAMES["dram_frequency"]: "Ghz",
            profile_analysis._METRIC_NAMES["sm_frequency"]: "Mhz",
            profile_analysis._METRIC_NAMES["dram_bandwidth"]: "Gbyte/s",
            profile_analysis._METRIC_NAMES["kernel_static_shared_memory"]: "byte/block",
            profile_analysis._METRIC_NAMES["total_shared_memory"]: "byte/block",
        }
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Kernel Name", *metric_names])
        writer.writerow(["", *(units[name] for name in metric_names)])
        writer.writerow([kernel_name, *(values[name] for name in metric_names)])


def _write_profile(
    root: Path,
    name: str,
    *,
    candidate_id: str,
    kernel_name: str,
    build_key: str,
    source_sha256: str,
    duration: tuple[float, str],
    grid_blocks: int,
    launched_threads: int,
    occupancy: float,
    dram_throughput: float,
    dram_bandwidth: float,
    sm_throughput: float,
    long_scoreboard: float,
) -> Path:
    directory = root / "artifacts" / "profiles" / "task" / name
    directory.mkdir(parents=True)
    report = directory / "profile.ncu-rep"
    report.write_bytes(f"report:{candidate_id}".encode())
    raw_csv = directory / "report_validation_stdout.log"
    _write_ncu_csv(
        raw_csv,
        kernel_name,
        duration=duration,
        grid_blocks=grid_blocks,
        launched_threads=launched_threads,
        occupancy=occupancy,
        dram_throughput=dram_throughput,
        dram_bandwidth=dram_bandwidth,
        sm_throughput=sm_throughput,
        long_scoreboard=long_scoreboard,
    )
    metadata = {
        "success": True,
        "source_snapshot_verified": True,
        "report_validation": {
            "kernel_hit": True,
            "stdout_path": raw_csv.name,
        },
        "report_path": report.relative_to(root).as_posix(),
        "report_sha256": sha256_file(report),
        "kernel_name_pattern": kernel_name,
        "candidate_id": candidate_id,
        "operator": f"mini_kv::{candidate_id}",
        "task_card_sha256": "1" * 64,
        "candidate_manifest_sha256": "2" * 64,
        "seed": 1234,
        "environment": {"toolchain": {"ncu": "Nsight Compute 2025.2.1"}},
        "build_key": build_key,
        "source_sha256": source_sha256,
        "shared_library_sha256": "d" * 64,
        "task_id": "rmsnorm_test",
        "case_id": "bench_fp16",
        "input_spec": {"shape": [16, 128], "dtype": "float16"},
        "environment_key": "e" * 64,
    }
    (directory / "profile.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def test_compare_profiles_binds_ncu_metrics_to_cuda_event_evidence(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "src" / "mini_kv").mkdir(parents=True)
    (root / "schemas").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    shutil.copy2(
        PROJECT_ROOT / "schemas" / "profile-comparison.schema.json",
        root / "schemas" / "profile-comparison.schema.json",
    )
    before = _write_profile(
        root,
        "before",
        candidate_id="rmsnorm_v0",
        kernel_name="rmsnorm_naive_kernel",
        build_key="a" * 64,
        source_sha256="b" * 64,
        duration=(6.0, "ms"),
        grid_blocks=4,
        launched_threads=1024,
        occupancy=16.0,
        dram_throughput=1.0,
        dram_bandwidth=4.0,
        sm_throughput=0.4,
        long_scoreboard=45.0,
    )
    after = _write_profile(
        root,
        "after",
        candidate_id="rmsnorm_v1",
        kernel_name="rmsnorm_block_reduce_kernel",
        build_key="c" * 64,
        source_sha256="f" * 64,
        duration=(70.0, "us"),
        grid_blocks=1024,
        launched_threads=262144,
        occupancy=89.0,
        dram_throughput=72.0,
        dram_bandwidth=240.0,
        sm_throughput=51.0,
        long_scoreboard=7.0,
    )
    comparison = {
        "task_id": "rmsnorm_test",
        "case_id": "bench_fp16",
        "input_spec": {"shape": [16, 128], "dtype": "float16"},
        "environment_key": "e" * 64,
        "task_card_sha256": "1" * 64,
        "seed": 5678,
        "quality": "valid",
        "timer": "cuda_event",
        "before": {
            "candidate_id": "rmsnorm_v0",
            "build_key": "a" * 64,
            "source_sha256": "b" * 64,
            "stats": {"p50_us": 1900.0, "p95_us": 2200.0},
        },
        "after": {
            "candidate_id": "rmsnorm_v1",
            "build_key": "c" * 64,
            "source_sha256": "f" * 64,
            "stats": {"p50_us": 19.0, "p95_us": 30.0},
        },
        "p50_speedup": 100.0,
        "p50_reduction_fraction": 0.99,
    }
    comparison_path = root / "comparison.json"
    comparison_path.write_text(json.dumps(comparison), encoding="utf-8")

    output_path, result = profile_analysis.compare_profiles(
        before,
        after,
        benchmark_comparison=comparison_path,
        project_root=root,
    )

    assert output_path.is_file()
    assert result["before"]["metrics"]["ncu_duration_us"] == 6000.0
    assert result["after"]["metrics"]["ncu_duration_us"] == 70.0
    assert result["deltas"]["grid_blocks_multiplier"] == 256.0
    assert result["diagnostic_flags"]["before_grid_underfills_device"] is True
    assert result["benchmark_evidence"]["p50_speedup"] == 100.0


def test_profile_report_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "src" / "mini_kv").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    profile = _write_profile(
        root,
        "tampered",
        candidate_id="candidate",
        kernel_name="kernel",
        build_key="a" * 64,
        source_sha256="b" * 64,
        duration=(1.0, "us"),
        grid_blocks=1,
        launched_threads=256,
        occupancy=1.0,
        dram_throughput=1.0,
        dram_bandwidth=1.0,
        sm_throughput=1.0,
        long_scoreboard=1.0,
    )
    (profile / "profile.ncu-rep").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="hash mismatch"):
        profile_analysis._load_profile(root, profile)

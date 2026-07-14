"""Validated Nsight Compute A/B metric extraction and evidence binding."""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json
from .runner import find_project_root
from .util import sha256_file, utc_now

_METRIC_NAMES = {
    "ncu_duration": "gpu__time_duration.avg",
    "dram_frequency": "dram__cycles_elapsed.avg.per_second",
    "sm_frequency": "gpc__cycles_elapsed.avg.per_second",
    "memory_throughput_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_throughput_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_bandwidth": "dram__bytes.sum.per_second",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_throughput_pct": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l2_throughput_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hit_rate_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_rate_pct": "lts__t_sector_hit_rate.pct",
    "theoretical_occupancy_pct": "sm__maximum_warps_per_active_cycle_pct",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "theoretical_active_warps_per_sm": "sm__maximum_warps_avg_per_active_cycle",
    "achieved_active_warps_per_sm": "sm__warps_active.avg.per_cycle_active",
    "issue_active_pct": "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
    "issued_warps_per_scheduler": "smsp__issue_active.avg.per_cycle_active",
    "warp_cycles_per_issued_instruction": "smsp__average_warps_active_per_inst_executed.ratio",
    "grid_blocks": "launch__grid_size",
    "block_threads": "launch__block_size",
    "launched_threads": "launch__thread_count",
    "sm_count": "launch__sm_count",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "registers_per_thread": "launch__registers_per_thread",
    "allocated_registers_per_thread": "launch__registers_per_thread_allocated",
    "kernel_static_shared_memory": "launch__shared_mem_per_block_static",
    "total_shared_memory": "launch__shared_mem_per_block",
}

_STALL_NAMES = {
    "lg_throttle": "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "long_scoreboard": ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
    "not_selected": "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
    "wait": "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "barrier": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "short_scoreboard": (
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    ),
    "math_pipe_throttle": (
        "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"
    ),
    "mio_throttle": "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
}

_INTEGER_METRICS = {
    "grid_blocks",
    "block_threads",
    "launched_threads",
    "sm_count",
    "registers_per_thread",
    "allocated_registers_per_thread",
}


def _resolve_inside(root: Path, value: str | Path, *, label: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside project root: {value}") from exc
    return resolved


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def parse_ncu_csv(path: Path) -> tuple[str, dict[str, tuple[float, str]], int]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise ValueError(f"Nsight Compute raw CSV must contain header, units, and data: {path}")
    header, units = rows[:2]
    if len(header) != len(units) or len(set(header)) != len(header):
        raise ValueError(f"invalid or duplicate Nsight Compute CSV columns: {path}")

    data_rows = [row for row in rows[2:] if any(field.strip() for field in row)]
    if len(data_rows) != 1 or len(data_rows[0]) != len(header):
        raise ValueError(f"expected exactly one complete profiled launch in {path}")
    values = data_rows[0]
    raw = dict(zip(header, zip(values, units, strict=True), strict=True))
    kernel_name = raw.get("Kernel Name", ("", ""))[0]
    if not kernel_name:
        raise ValueError(f"Nsight Compute CSV does not contain a kernel name: {path}")

    required = {*_METRIC_NAMES.values(), *_STALL_NAMES.values()}
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"Nsight Compute CSV is missing required metrics: {', '.join(missing)}")

    metrics: dict[str, tuple[float, str]] = {}
    for name in sorted(required):
        raw_value, unit = raw[name]
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"metric {name} is not numeric: {raw_value!r}") from exc
        if not math.isfinite(value):
            raise ValueError(f"metric {name} is not finite: {raw_value!r}")
        metrics[name] = (value, unit)
    return kernel_name, metrics, len(header)


def _convert(value: float, unit: str, scales: dict[str, float], *, metric: str) -> float:
    try:
        return value * scales[unit]
    except KeyError as exc:
        raise ValueError(f"unsupported unit for {metric}: {unit!r}") from exc


def _extract_metrics(raw: dict[str, tuple[float, str]]) -> dict[str, Any]:
    values = {name: raw[source][0] for name, source in _METRIC_NAMES.items()}
    units = {name: raw[source][1] for name, source in _METRIC_NAMES.items()}

    values["ncu_duration_us"] = _convert(
        values.pop("ncu_duration"),
        units.pop("ncu_duration"),
        {"ns": 1.0e-3, "us": 1.0, "µs": 1.0, "ms": 1.0e3, "s": 1.0e6},
        metric="ncu_duration",
    )
    values["dram_bandwidth_gb_s"] = _convert(
        values.pop("dram_bandwidth"),
        units.pop("dram_bandwidth"),
        {
            "byte/s": 1.0e-9,
            "Kbyte/s": 1.0e-6,
            "Mbyte/s": 1.0e-3,
            "Gbyte/s": 1.0,
            "Tbyte/s": 1.0e3,
        },
        metric="dram_bandwidth",
    )
    frequency_scales_hz = {
        "Hz": 1.0,
        "Khz": 1.0e3,
        "Mhz": 1.0e6,
        "Ghz": 1.0e9,
    }
    values["dram_frequency_ghz"] = (
        _convert(
            values.pop("dram_frequency"),
            units.pop("dram_frequency"),
            frequency_scales_hz,
            metric="dram_frequency",
        )
        / 1.0e9
    )
    values["sm_frequency_mhz"] = (
        _convert(
            values.pop("sm_frequency"),
            units.pop("sm_frequency"),
            frequency_scales_hz,
            metric="sm_frequency",
        )
        / 1.0e6
    )
    for source_name, target_name in (
        ("kernel_static_shared_memory", "kernel_static_shared_memory_bytes"),
        ("total_shared_memory", "total_shared_memory_bytes"),
    ):
        values[target_name] = _convert(
            values.pop(source_name),
            units.pop(source_name),
            {
                "byte/block": 1.0,
                "Kbyte/block": 1.0e3,
                "Mbyte/block": 1.0e6,
            },
            metric=source_name,
        )

    for name in _INTEGER_METRICS:
        value = values[name]
        if not value.is_integer():
            raise ValueError(f"metric {name} must be an integer, got {value}")
        values[name] = int(value)

    stalls = {name: raw[source][0] for name, source in _STALL_NAMES.items()}
    values["warp_stalls_cycles_per_issue"] = stalls
    values["top_warp_stalls"] = [
        {"reason": name, "cycles_per_issue": value}
        for name, value in sorted(stalls.items(), key=lambda item: item[1], reverse=True)
    ]
    return values


def _load_profile(root: Path, directory: str | Path) -> dict[str, Any]:
    profile_dir = _resolve_inside(root, directory, label="profile directory")
    metadata_path = profile_dir / "profile.json"
    metadata = _read_json(metadata_path)
    if not metadata.get("success"):
        raise ValueError(f"profile is not successful: {profile_dir}")
    if not metadata.get("source_snapshot_verified"):
        raise ValueError(f"profile source snapshot was not verified: {profile_dir}")
    validation = metadata.get("report_validation")
    if not isinstance(validation, dict) or validation.get("kernel_hit") is not True:
        raise ValueError(f"profile report did not validate the target kernel: {profile_dir}")

    report_path = _resolve_inside(root, metadata["report_path"], label="profile report")
    try:
        report_path.relative_to(profile_dir)
    except ValueError as exc:
        raise ValueError(
            f"profile report must be stored in its profile directory: {report_path}"
        ) from exc
    if sha256_file(report_path) != metadata["report_sha256"]:
        raise ValueError(f"profile report hash mismatch: {report_path}")

    csv_path = (profile_dir / validation["stdout_path"]).resolve()
    try:
        csv_path.relative_to(profile_dir)
    except ValueError as exc:
        raise ValueError(f"profile validation CSV escapes its directory: {csv_path}") from exc
    kernel_name, raw, _ = parse_ncu_csv(csv_path)
    if re.fullmatch(metadata["kernel_name_pattern"], kernel_name) is None:
        raise ValueError(
            f"profile CSV kernel {kernel_name!r} does not match {metadata['kernel_name_pattern']!r}"
        )

    return {
        "candidate_id": metadata["candidate_id"],
        "operator": metadata["operator"],
        "kernel_name": kernel_name,
        "task_card_sha256": metadata["task_card_sha256"],
        "candidate_manifest_sha256": metadata["candidate_manifest_sha256"],
        "profile_seed": metadata["seed"],
        "ncu_version": metadata["environment"]["toolchain"]["ncu"],
        "build_key": metadata["build_key"],
        "source_sha256": metadata["source_sha256"],
        "shared_library_sha256": metadata["shared_library_sha256"],
        "profile_artifact_path": profile_dir.relative_to(root).as_posix(),
        "profile_metadata_sha256": sha256_file(metadata_path),
        "report_path": report_path.relative_to(root).as_posix(),
        "report_sha256": metadata["report_sha256"],
        "metrics_csv_path": csv_path.relative_to(root).as_posix(),
        "metrics_csv_sha256": sha256_file(csv_path),
        "metrics": _extract_metrics(raw),
        "raw_metrics": {
            name: {"value": value, "unit": unit} for name, (value, unit) in raw.items()
        },
        "_task_id": metadata["task_id"],
        "_case_id": metadata["case_id"],
        "_input_spec": metadata["input_spec"],
        "_environment_key": metadata["environment_key"],
    }


def _require_equal(label: str, *values: Any) -> Any:
    first = values[0]
    if any(value != first for value in values[1:]):
        raise ValueError(f"{label} does not match across profile and benchmark evidence")
    return first


def _throughput_balance(memory_pct: float, compute_pct: float) -> str:
    if memory_pct > compute_pct + 5.0:
        return "memory"
    if compute_pct > memory_pct + 5.0:
        return "compute"
    return "balanced"


def compare_profiles(
    before_profile: str | Path,
    after_profile: str | Path,
    *,
    benchmark_comparison: str | Path,
    project_root: str | Path | None = None,
    summary_output: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Bind two validated NCU captures to the matching CUDA Event A/B comparison."""

    root = find_project_root(project_root or before_profile)
    before = _load_profile(root, before_profile)
    after = _load_profile(root, after_profile)
    comparison_path = _resolve_inside(root, benchmark_comparison, label="benchmark comparison")
    comparison = _read_json(comparison_path)
    if comparison.get("quality") != "valid" or comparison.get("timer") != "cuda_event":
        raise ValueError("benchmark comparison must be valid and use CUDA Event timing")

    task_id = _require_equal(
        "task_id", before.pop("_task_id"), after.pop("_task_id"), comparison.get("task_id")
    )
    case_id = _require_equal(
        "case_id", before.pop("_case_id"), after.pop("_case_id"), comparison.get("case_id")
    )
    input_spec = _require_equal(
        "input_spec",
        before.pop("_input_spec"),
        after.pop("_input_spec"),
        comparison.get("input_spec"),
    )
    environment_key = _require_equal(
        "environment_key",
        before.pop("_environment_key"),
        after.pop("_environment_key"),
        comparison.get("environment_key"),
    )
    task_card_sha256 = _require_equal(
        "task_card_sha256",
        before["task_card_sha256"],
        after["task_card_sha256"],
        comparison.get("task_card_sha256"),
    )
    _require_equal("profile_seed", before["profile_seed"], after["profile_seed"])
    _require_equal("ncu_version", before["ncu_version"], after["ncu_version"])
    for label, profile in (("before", before), ("after", after)):
        benchmark_candidate = comparison.get(label, {})
        for field in ("candidate_id", "build_key", "source_sha256"):
            _require_equal(f"{label}.{field}", profile[field], benchmark_candidate.get(field))

    before_metrics = before["metrics"]
    after_metrics = after["metrics"]
    before_p50 = comparison["before"]["stats"]["p50_us"]
    after_p50 = comparison["after"]["stats"]["p50_us"]
    result = {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": task_id,
        "case_id": case_id,
        "input_spec": input_spec,
        "environment_key": environment_key,
        "before": before,
        "after": after,
        "benchmark_evidence": {
            "comparison_path": comparison_path.relative_to(root).as_posix(),
            "comparison_sha256": sha256_file(comparison_path),
            "task_card_sha256": task_card_sha256,
            "seed": comparison["seed"],
            "timer": "cuda_event",
            "quality": comparison["quality"],
            "before_p50_us": before_p50,
            "before_p95_us": comparison["before"]["stats"]["p95_us"],
            "after_p50_us": after_p50,
            "after_p95_us": comparison["after"]["stats"]["p95_us"],
            "p50_speedup": comparison["p50_speedup"],
            "p50_reduction_fraction": comparison["p50_reduction_fraction"],
        },
        "deltas": {
            "grid_blocks_multiplier": (
                after_metrics["grid_blocks"] / before_metrics["grid_blocks"]
            ),
            "launched_threads_multiplier": (
                after_metrics["launched_threads"] / before_metrics["launched_threads"]
            ),
            "waves_per_sm_delta": (after_metrics["waves_per_sm"] - before_metrics["waves_per_sm"]),
            "achieved_occupancy_delta_percentage_points": (
                after_metrics["achieved_occupancy_pct"] - before_metrics["achieved_occupancy_pct"]
            ),
            "dram_throughput_delta_percentage_points": (
                after_metrics["dram_throughput_pct"] - before_metrics["dram_throughput_pct"]
            ),
            "dram_bandwidth_multiplier": (
                after_metrics["dram_bandwidth_gb_s"] / before_metrics["dram_bandwidth_gb_s"]
            ),
            "ncu_profile_duration_ratio": (
                before_metrics["ncu_duration_us"] / after_metrics["ncu_duration_us"]
            ),
        },
        "diagnostic_flags": {
            "before_grid_underfills_device": (
                before_metrics["grid_blocks"] < before_metrics["sm_count"]
            ),
            "before_dominant_warp_stall": before_metrics["top_warp_stalls"][0]["reason"],
            "after_speed_of_light_balance": _throughput_balance(
                after_metrics["memory_throughput_pct"], after_metrics["sm_throughput_pct"]
            ),
            "after_dominant_warp_stall": after_metrics["top_warp_stalls"][0]["reason"],
        },
        "measurement_note": (
            "CUDA Event A/B timing is the latency source of truth. NCU duration is captured under "
            "multi-section metric replay and is retained only as profiler context."
        ),
    }

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")[:-3]
    output_dir = (
        root
        / "artifacts"
        / "profile_comparisons"
        / task_id
        / f"{timestamp}_{before['candidate_id']}_vs_{after['candidate_id']}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    schema = _read_json(root / "schemas" / "profile-comparison.schema.json")
    output_path = output_dir / "profile_comparison.json"
    atomic_write_json(output_path, result, schema=schema)
    if summary_output is not None:
        summary_path = _resolve_inside(root, summary_output, label="profile summary output")
        atomic_write_json(summary_path, result, schema=schema)
    return output_path, result

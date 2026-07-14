"""Same-process, same-input A/B timing for an optimization evidence chain."""

from __future__ import annotations

import json
import math
import shutil
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .artifacts import atomic_write_json, atomic_write_text
from .benchmark import _measure_repeat, _percentile, latency_stats
from .compiler import CandidateCompiler
from .correctness import run_correctness
from .environment import collect_environment
from .operator import implements_task_operator, register_autograd, resolve_operator
from .runner import find_project_root
from .task_card import load_candidate_manifest, load_task_card
from .util import canonical_json, import_symbol, safe_float, sha256_text, stable_seed, utc_now


def compare_candidates(
    task_path: str | Path,
    *,
    before_path: str | Path,
    after_path: str | Path,
    case_id: str,
    project_root: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = find_project_root(project_root or task_path)
    card = load_task_card(task_path, project_root=root)
    case = card.case_by_id(case_id)
    before_manifest = load_candidate_manifest(before_path)
    after_manifest = load_candidate_manifest(after_path)
    for manifest in (before_manifest, after_manifest):
        if not implements_task_operator(card.operator, manifest.operator):
            raise ValueError(f"{manifest.candidate_id} does not implement {card.operator}")

    compiler = CandidateCompiler(root)
    before_compile = compiler.compile_and_load(before_manifest)
    after_compile = compiler.compile_and_load(after_manifest)
    if not before_compile.success or not after_compile.success:
        raise RuntimeError("both candidates must compile before A/B comparison")
    before_operator = resolve_operator(before_manifest.operator)
    after_operator = resolve_operator(after_manifest.operator)
    register_autograd(before_manifest.operator)
    register_autograd(after_manifest.operator)
    before_correctness = run_correctness(card, before_operator)
    after_correctness = run_correctness(card, after_operator)
    if not before_correctness["all_passed"] or not after_correctness["all_passed"]:
        raise RuntimeError("both candidates must pass full correctness before A/B timing")
    factory = import_symbol(card.input_factory)
    reference = import_symbol(card.reference)
    seed = stable_seed(card.task_id, case_id, "candidate-comparison", base=card.seed)
    args, kwargs = factory(case.params, device="cuda", seed=seed)

    with torch.inference_mode():
        expected = reference(*args, **kwargs)
        before_output = before_operator(*args, **kwargs)
        after_output = after_operator(*args, **kwargs)
    torch.cuda.synchronize()
    tolerance = card.tolerances[case.dtype]
    torch.testing.assert_close(before_output, expected, rtol=tolerance.rtol, atol=tolerance.atol)
    torch.testing.assert_close(after_output, expected, rtol=tolerance.rtol, atol=tolerance.atol)

    def before_call() -> Any:
        return before_operator(*args, **kwargs)

    def after_call() -> Any:
        return after_operator(*args, **kwargs)

    with torch.inference_mode():
        for _ in range(card.benchmark.warmup):
            before_call()
            after_call()
    torch.cuda.synchronize()

    samples = {"before": [], "after": []}
    repeat_medians = {"before": [], "after": []}
    repeat_p95s = {"before": [], "after": []}
    order = []
    for repeat in range(card.benchmark.repeats):
        functions = (
            (("before", before_call), ("after", after_call))
            if repeat % 2 == 0
            else (("after", after_call), ("before", before_call))
        )
        order.append(f"{functions[0][0]}_then_{functions[1][0]}")
        for name, function in functions:
            values = _measure_repeat(function, card.benchmark.iterations)
            samples[name].extend(values)
            repeat_medians[name].append(statistics.median(values))
            repeat_p95s[name].append(_percentile(values, 95))

    before_stats = latency_stats(samples["before"], repeat_medians["before"], repeat_p95s["before"])
    after_stats = latency_stats(samples["after"], repeat_medians["after"], repeat_p95s["after"])
    before_p50 = float(before_stats["p50_us"])
    after_p50 = float(after_stats["p50_us"])
    speedup = before_p50 / after_p50
    quality = "valid"
    for stats in (before_stats, after_stats):
        median_cv = stats["repeat_median_robust_cv"]
        p95_cv = stats["repeat_p95_robust_cv"]
        if (
            median_cv is None
            or not math.isfinite(median_cv)
            or median_cv > card.benchmark.max_cv
            or p95_cv is None
            or not math.isfinite(p95_cv)
            or p95_cv > card.benchmark.max_p95_cv
        ):
            quality = "unstable"

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f")[:-3]
    output_dir = (
        root
        / "artifacts"
        / "comparisons"
        / card.task_id
        / f"{timestamp}_{before_manifest.candidate_id}_vs_{after_manifest.candidate_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_text(output_dir / "before_compile_stdout.log", before_compile.stdout)
    atomic_write_text(output_dir / "before_compile_stderr.log", before_compile.stderr)
    atomic_write_text(output_dir / "after_compile_stdout.log", after_compile.stdout)
    atomic_write_text(output_dir / "after_compile_stderr.log", after_compile.stderr)
    before_compile_data = before_compile.to_dict(project_root=root)
    before_compile_data.update(
        {
            "stdout_path": "before_compile_stdout.log",
            "stderr_path": "before_compile_stderr.log",
        }
    )
    after_compile_data = after_compile.to_dict(project_root=root)
    after_compile_data.update(
        {
            "stdout_path": "after_compile_stdout.log",
            "stderr_path": "after_compile_stderr.log",
        }
    )
    schema_root = root / "schemas"

    def schema(name: str) -> dict[str, Any]:
        return json.loads((schema_root / name).read_text(encoding="utf-8"))

    atomic_write_json(
        output_dir / "before_compile.json",
        before_compile_data,
        schema=schema("compile.schema.json"),
    )
    atomic_write_json(
        output_dir / "after_compile.json",
        after_compile_data,
        schema=schema("compile.schema.json"),
    )
    atomic_write_json(
        output_dir / "before_correctness.json",
        before_correctness,
        schema=schema("correctness.schema.json"),
    )
    atomic_write_json(
        output_dir / "after_correctness.json",
        after_correctness,
        schema=schema("correctness.schema.json"),
    )
    atomic_write_json(
        output_dir / "task_card.json", card.raw, schema=schema("task-card.schema.json")
    )
    atomic_write_json(
        output_dir / "before_candidate_manifest.json",
        before_manifest.raw,
        schema=schema("candidate.schema.json"),
    )
    atomic_write_json(
        output_dir / "after_candidate_manifest.json",
        after_manifest.raw,
        schema=schema("candidate.schema.json"),
    )

    for label, manifest in (("before", before_manifest), ("after", after_manifest)):
        candidate_root = manifest.path.parent
        destination = output_dir / "sources" / label
        destination.mkdir(parents=True)
        for source in (*manifest.sources, manifest.path):
            relative = source.relative_to(candidate_root)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    before_source_sha256 = sha256_text(canonical_json(before_compile.source_files))
    after_source_sha256 = sha256_text(canonical_json(after_compile.source_files))
    environment = collect_environment(root)
    atomic_write_json(
        output_dir / "environment.json",
        environment,
        schema=schema("environment.schema.json"),
    )
    result = {
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "task_id": card.task_id,
        "task_card_sha256": sha256_text(canonical_json(card.raw)),
        "case_id": case_id,
        "input_spec": case.params,
        "seed": seed,
        "environment": environment,
        "environment_key": environment["environment_key"],
        "environment_path": "environment.json",
        "timer": "cuda_event",
        "warmup": card.benchmark.warmup,
        "iterations": card.benchmark.iterations,
        "repeats": card.benchmark.repeats,
        "order": order,
        "before": {
            "candidate_id": before_manifest.candidate_id,
            "operator": before_manifest.operator,
            "build_key": before_compile.build_key,
            "source_sha256": before_source_sha256,
            "source_files": before_compile.source_files,
            "source_archive_root": "sources/before",
            "manifest_path": "before_candidate_manifest.json",
            "compile_result_path": "before_compile.json",
            "correctness": {
                "result_path": "before_correctness.json",
                "all_passed": before_correctness["all_passed"],
                "counts": before_correctness["counts"],
                "opcheck_passed": before_correctness["opcheck"]["passed"],
                "gradcheck_passed": before_correctness["gradcheck"]["passed"],
            },
            "raw_samples_us": samples["before"],
            "stats": before_stats,
        },
        "after": {
            "candidate_id": after_manifest.candidate_id,
            "operator": after_manifest.operator,
            "build_key": after_compile.build_key,
            "source_sha256": after_source_sha256,
            "source_files": after_compile.source_files,
            "source_archive_root": "sources/after",
            "manifest_path": "after_candidate_manifest.json",
            "compile_result_path": "after_compile.json",
            "correctness": {
                "result_path": "after_correctness.json",
                "all_passed": after_correctness["all_passed"],
                "counts": after_correctness["counts"],
                "opcheck_passed": after_correctness["opcheck"]["passed"],
                "gradcheck_passed": after_correctness["gradcheck"]["passed"],
            },
            "raw_samples_us": samples["after"],
            "stats": after_stats,
        },
        "p50_speedup": safe_float(speedup),
        "p50_reduction_fraction": safe_float(1.0 - after_p50 / before_p50),
        "quality": quality,
    }
    schema = json.loads((root / "schemas" / "comparison.schema.json").read_text(encoding="utf-8"))
    atomic_write_json(output_dir / "comparison.json", result, schema=schema)
    return output_dir, result

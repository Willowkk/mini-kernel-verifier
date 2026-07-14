"""Command-line interface for Mini Kernel Verifier."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .artifacts import rebuild_artifact_index
from .comparison import compare_candidates
from .environment import collect_environment
from .leaderboard import rebuild_leaderboard
from .operator import implements_task_operator
from .profile_analysis import compare_profiles
from .profiler import profile_worker, run_profile
from .regression import promote_baseline
from .runner import find_project_root, verify
from .task_card import TaskCardError, load_candidate_manifest, load_task_card

EXIT_CODES = {
    "passed": 0,
    "config_failed": 2,
    "compile_failed": 3,
    "correctness_failed": 4,
    "benchmark_failed": 5,
    "regression_failed": 6,
    "internal_error": 10,
}


def _add_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--project-root", type=Path, help="repository root (auto-detected by default)"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-kv",
        description="Compile, validate, benchmark, and track CUDA custom operators.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser("verify", help="run the complete verifier pipeline")
    verify_parser.add_argument("--task", required=True, type=Path)
    verify_parser.add_argument("--candidate", type=Path, help="override candidate directory")
    verify_parser.add_argument("--skip-benchmark", action="store_true")
    verify_parser.add_argument("--skip-regression", action="store_true")
    verify_parser.add_argument("--max-jobs", type=int)
    _add_root(verify_parser)

    validate = subparsers.add_parser("validate-task", help="validate a Task Card and candidate")
    validate.add_argument("--task", required=True, type=Path)
    validate.add_argument("--candidate", type=Path)
    _add_root(validate)

    doctor = subparsers.add_parser("doctor", help="report build and GPU prerequisites")
    doctor.add_argument("--json", action="store_true", dest="as_json")
    _add_root(doctor)

    index = subparsers.add_parser("rebuild-index", help="rebuild artifact_index.json")
    _add_root(index)

    leaderboard = subparsers.add_parser("leaderboard", help="rebuild leaderboard.json")
    _add_root(leaderboard)

    baseline = subparsers.add_parser("promote-baseline", help="explicitly pin a passed attempt")
    baseline.add_argument("--attempt", required=True, type=Path)
    baseline.add_argument("--output", required=True, type=Path)
    baseline.add_argument("--allow-dirty", action="store_true")
    _add_root(baseline)

    profile = subparsers.add_parser("profile", help="capture one Nsight Compute report")
    profile.add_argument("--task", required=True, type=Path)
    profile.add_argument("--candidate", type=Path)
    profile.add_argument("--case-id", required=True)
    profile.add_argument("--warmup", type=int, default=10)
    _add_root(profile)

    compare = subparsers.add_parser(
        "compare-candidates", help="run same-input CUDA Event A/B timing"
    )
    compare.add_argument("--task", required=True, type=Path)
    compare.add_argument("--before", required=True, type=Path)
    compare.add_argument("--after", required=True, type=Path)
    compare.add_argument("--case-id", required=True)
    _add_root(compare)

    profile_compare = subparsers.add_parser(
        "compare-profiles",
        help="bind two validated Nsight Compute reports to CUDA Event A/B evidence",
    )
    profile_compare.add_argument("--before-profile", required=True, type=Path)
    profile_compare.add_argument("--after-profile", required=True, type=Path)
    profile_compare.add_argument("--benchmark-comparison", required=True, type=Path)
    profile_compare.add_argument(
        "--summary-output",
        type=Path,
        help="also write the validated comparison to a curated in-repository path",
    )
    _add_root(profile_compare)

    return parser


def _profile_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mini-kv _profile-worker")
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--warmup", required=True, type=int)
    parser.add_argument("--project-root", required=True, type=Path)
    return parser


def _root(value: Path | None, fallback: Path | None = None) -> Path:
    return find_project_root(value or fallback or Path.cwd())


def _doctor(args: argparse.Namespace) -> int:
    root = _root(args.project_root)
    environment = collect_environment(root)
    checks = {
        "torch_cuda_available": environment["torch"]["cuda_available"],
        "nvcc": bool(environment["toolchain"]["nvcc"]),
        "ninja": bool(environment["toolchain"]["ninja"]),
        "ncu": bool(environment["toolchain"]["ncu"]),
        "compute_capability": environment["gpu"]["compute_capability"],
    }
    passed = all((checks["torch_cuda_available"], checks["nvcc"], checks["ninja"]))
    payload = {"passed": passed, "checks": checks, "environment": environment}
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for name, value in checks.items():
            label = "PASS" if value is not False and value is not None and value != "" else "FAIL"
            print(f"[{label}] {name}: {value}")
        print(f"environment_key: {environment['environment_key']}")
    return 0 if passed else 2


def _validate(args: argparse.Namespace) -> int:
    root = _root(args.project_root, args.task)
    card = load_task_card(args.task, project_root=root)
    candidate = args.candidate.resolve() if args.candidate else card.default_candidate
    manifest = load_candidate_manifest(candidate)
    if not implements_task_operator(card.operator, manifest.operator):
        raise TaskCardError(
            f"candidate operator {manifest.operator!r} does not implement task {card.operator!r}"
        )
    print(f"[PASS] task: {card.task_id} ({len(card.cases)} cases)")
    print(f"[PASS] candidate: {manifest.candidate_id} -> {manifest.operator}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    path, attempt = verify(
        args.task,
        candidate_path=args.candidate,
        project_root=args.project_root,
        skip_benchmark=args.skip_benchmark,
        skip_regression=args.skip_regression,
        max_jobs=args.max_jobs,
    )
    summary = attempt.get("summary", {}).get("benchmark")
    if summary:
        print(f"candidate P50: {summary['candidate_p50_us']:.3f} us")
        print(f"reference P50: {summary['reference_p50_us']:.3f} us")
        print(f"speedup: {summary['speedup']:.2f}x")
    print(f"artifact: {path}")
    return EXIT_CODES.get(attempt["overall_status"], 10)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "_profile-worker":
        args = _profile_worker_parser().parse_args(arguments[1:])
        return profile_worker(
            args.task,
            args.candidate,
            args.case_id,
            args.project_root,
            args.warmup,
        )
    parser = _parser()
    args = parser.parse_args(arguments)
    try:
        if args.command == "verify":
            return _verify(args)
        if args.command == "validate-task":
            return _validate(args)
        if args.command == "doctor":
            return _doctor(args)
        if args.command == "rebuild-index":
            path = rebuild_artifact_index(_root(args.project_root))
            print(path)
            return 0
        if args.command == "leaderboard":
            path = rebuild_leaderboard(_root(args.project_root))
            print(path)
            return 0
        if args.command == "promote-baseline":
            path = promote_baseline(
                _root(args.project_root, args.attempt),
                args.attempt,
                args.output,
                allow_dirty=args.allow_dirty,
            )
            print(path)
            return 0
        if args.command == "profile":
            if shutil.which("ncu") is None:
                print("ncu is not available", file=sys.stderr)
                return 2
            path, result = run_profile(
                args.task,
                case_id=args.case_id,
                candidate_path=args.candidate,
                project_root=args.project_root,
                warmup=args.warmup,
            )
            print(f"profile: {path}")
            if not result["success"]:
                print(
                    f"profile failed: {result['failure_reason']} "
                    "(see ncu_stdout.log/ncu_stderr.log)",
                    file=sys.stderr,
                )
                return 7
            return 0
        if args.command == "compare-candidates":
            path, result = compare_candidates(
                args.task,
                before_path=args.before,
                after_path=args.after,
                case_id=args.case_id,
                project_root=args.project_root,
            )
            print(
                f"before P50: {result['before']['stats']['p50_us']:.3f} us\n"
                f"after P50: {result['after']['stats']['p50_us']:.3f} us\n"
                f"speedup: {result['p50_speedup']:.2f}x\n"
                f"quality: {result['quality']}\n"
                f"artifact: {path}"
            )
            return 0 if result["quality"] == "valid" else 5
        if args.command == "compare-profiles":
            path, result = compare_profiles(
                args.before_profile,
                args.after_profile,
                benchmark_comparison=args.benchmark_comparison,
                project_root=args.project_root,
                summary_output=args.summary_output,
            )
            before = result["before"]["metrics"]
            after = result["after"]["metrics"]
            print(
                f"achieved occupancy: {before['achieved_occupancy_pct']:.2f}% -> "
                f"{after['achieved_occupancy_pct']:.2f}%\n"
                f"DRAM throughput: {before['dram_throughput_pct']:.2f}% -> "
                f"{after['dram_throughput_pct']:.2f}%\n"
                f"CUDA Event P50 speedup: "
                f"{result['benchmark_evidence']['p50_speedup']:.2f}x\n"
                f"artifact: {path}"
            )
            return 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (TaskCardError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"runtime error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_CODES["internal_error"]
    return 10

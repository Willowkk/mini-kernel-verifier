from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import mini_kv.runner as runner_module
from mini_kv.models import CandidateBuild, CandidateManifest


def _install_verify_fakes(
    card: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, CandidateManifest]:
    root = card.path.parents[1]
    candidate = root / "candidates" / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    source = candidate / "register.cpp"
    source.write_text("// test candidate\n", encoding="utf-8")
    manifest_path = candidate / "candidate.yaml"
    manifest_path.write_text("schema_version: 1.0.0\n", encoding="utf-8")
    manifest = CandidateManifest(
        schema_version="1.0.0",
        candidate_id="vector_add_v0",
        operator="mini_kv::vector_add_v0",
        sources=(source,),
        build=CandidateBuild(),
        path=manifest_path,
        raw={
            "schema_version": "1.0.0",
            "candidate_id": "vector_add_v0",
            "operator": "mini_kv::vector_add_v0",
            "sources": ["register.cpp"],
        },
    )
    schemas = root / "schemas"
    schemas.mkdir(parents=True, exist_ok=True)
    for name in ("attempt.schema.json", "environment.schema.json"):
        (schemas / name).write_text("{}\n", encoding="utf-8")
    environment = {
        "git": {"commit": None, "dirty": False},
        "environment_key": "e" * 64,
    }
    monkeypatch.setattr(runner_module, "find_project_root", lambda _start=None: root)
    monkeypatch.setattr(runner_module, "load_task_card", lambda *_args, **_kwargs: card)
    monkeypatch.setattr(
        runner_module,
        "load_candidate_manifest",
        lambda *_args, **_kwargs: manifest,
    )
    monkeypatch.setattr(runner_module, "implements_task_operator", lambda *_args: True)
    monkeypatch.setattr(runner_module, "collect_environment", lambda _root: environment)
    return root, manifest


@pytest.mark.parametrize("exception", [KeyboardInterrupt(), SystemExit(73)])
def test_verify_does_not_swallow_process_control_exceptions(
    task_card_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    exception: BaseException,
) -> None:
    card = task_card_factory(benchmark_enabled=False)
    root, _manifest = _install_verify_fakes(card, monkeypatch)

    class InterruptingCompiler:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def compile_and_load(self, _manifest: CandidateManifest) -> Any:
            raise exception

    monkeypatch.setattr(runner_module, "CandidateCompiler", InterruptingCompiler)

    with pytest.raises(type(exception)) as caught:
        runner_module.verify(card.path, project_root=root, progress=lambda _message: None)

    if isinstance(exception, SystemExit):
        assert caught.value.code == 73
    assert list((root / "artifacts").glob("*/*.partial"))
    assert not list((root / "artifacts").glob("*/*/attempt.json"))


def test_verify_turns_regular_exception_into_internal_error_attempt(
    task_card_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = task_card_factory(benchmark_enabled=False)
    root, _manifest = _install_verify_fakes(card, monkeypatch)

    class FailingCompiler:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def compile_and_load(self, _manifest: CandidateManifest) -> Any:
            raise RuntimeError("ordinary verifier failure")

    monkeypatch.setattr(runner_module, "CandidateCompiler", FailingCompiler)

    path, attempt = runner_module.verify(
        card.path,
        project_root=root,
        progress=lambda _message: None,
    )

    assert attempt["overall_status"] == "internal_error"
    assert attempt["error"]["type"] == "RuntimeError"
    assert path.is_dir()
    saved = json.loads((path / "attempt.json").read_text(encoding="utf-8"))
    assert saved["overall_status"] == "internal_error"


def test_finish_attempt_ignores_derived_leaderboard_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CommittingStore:
        project_root = tmp_path
        final_path = tmp_path / "attempt"
        finalize_calls = 0

        def finalize(self, _attempt: dict[str, Any]) -> Path:
            self.finalize_calls += 1
            self.final_path.mkdir()
            return self.final_path

    store = CommittingStore()
    monkeypatch.setattr(
        runner_module,
        "rebuild_leaderboard",
        lambda _root: (_ for _ in ()).throw(RuntimeError("corrupt old leaderboard")),
    )
    attempt: dict[str, Any] = {}

    path = runner_module._finish_attempt(
        store,  # type: ignore[arg-type]
        attempt,
        status="passed",
        started_perf=0.0,
    )

    assert path == store.final_path
    assert store.finalize_calls == 1
    assert attempt["overall_status"] == "passed"

from __future__ import annotations

from pathlib import Path

import pytest

import mini_kv.cli as cli_module
from mini_kv.task_card import TaskCardError


def test_compare_runtime_error_is_structured(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_compare(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("candidate compilation failed")

    monkeypatch.setattr(cli_module, "compare_candidates", fail_compare)

    code = cli_module.main(
        [
            "compare-candidates",
            "--task",
            "task.yaml",
            "--before",
            "before",
            "--after",
            "after",
            "--case-id",
            "primary",
        ]
    )

    assert code == 10
    assert "runtime error (RuntimeError): candidate compilation failed" in capsys.readouterr().err


def test_profile_runtime_error_is_structured(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_module.shutil, "which", lambda _name: "/usr/bin/ncu")

    def fail_profile(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("profiler subprocess failed")

    monkeypatch.setattr(cli_module, "run_profile", fail_profile)

    code = cli_module.main(["profile", "--task", "task.yaml", "--case-id", "primary"])

    assert code == 10
    assert "runtime error (RuntimeError): profiler subprocess failed" in capsys.readouterr().err


def test_promote_key_error_is_structured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_module, "_root", lambda *_args: tmp_path)

    def fail_promote(*_args: object, **_kwargs: object) -> object:
        raise KeyError("benchmark")

    monkeypatch.setattr(cli_module, "promote_baseline", fail_promote)

    code = cli_module.main(
        [
            "promote-baseline",
            "--attempt",
            "attempt",
            "--output",
            "baseline.json",
        ]
    )

    assert code == 10
    assert "runtime error (KeyError): 'benchmark'" in capsys.readouterr().err


def test_configuration_error_remains_exit_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli_module,
        "_validate",
        lambda _args: (_ for _ in ()).throw(TaskCardError("bad task")),
    )

    code = cli_module.main(["validate-task", "--task", "task.yaml"])

    assert code == 2
    assert "configuration error: bad task" in capsys.readouterr().err


def test_keyboard_interrupt_returns_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli_module,
        "_verify",
        lambda _args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    code = cli_module.main(["verify", "--task", "task.yaml"])

    assert code == 130
    assert "interrupted" in capsys.readouterr().err


def test_system_exit_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "_verify",
        lambda _args: (_ for _ in ()).throw(SystemExit(77)),
    )

    with pytest.raises(SystemExit) as caught:
        cli_module.main(["verify", "--task", "task.yaml"])

    assert caught.value.code == 77

from __future__ import annotations

import torch

from mini_kv.correctness import _compare_tensor, _tensor_unchanged


def test_nonfinite_mismatch_does_not_report_zero_error() -> None:
    actual = torch.tensor([float("nan"), 1.0])
    expected = torch.tensor([0.0, 1.0])

    passed, metrics, message = _compare_tensor(actual, expected, rtol=0.0, atol=0.0)

    assert passed is False
    assert metrics == {
        "max_abs_error": None,
        "max_rel_error": None,
        "mismatch_count": 1,
    }
    assert message == "1 values differ"


def test_matching_nonfinite_values_are_accepted() -> None:
    values = torch.tensor([float("nan"), float("inf"), float("-inf")])

    passed, metrics, message = _compare_tensor(values, values.clone(), rtol=0.0, atol=0.0)

    assert passed is True
    assert metrics["mismatch_count"] == 0
    assert metrics["max_abs_error"] == 0.0
    assert message is None


def test_nan_input_snapshot_is_not_falsely_reported_as_mutated() -> None:
    before = torch.tensor([float("nan"), 1.0])
    after = before.clone()

    assert _tensor_unchanged(after, before)
    after[1] = 2.0
    assert not _tensor_unchanged(after, before)

from __future__ import annotations

import pytest

from mini_kv.operator import implements_task_operator


@pytest.mark.parametrize(
    ("task_operator", "qualname"),
    [
        ("vector_add", "mini_kv::vector_add"),
        ("vector_add", "mini_kv::vector_add_v0"),
        ("rmsnorm", "mini_kv::rmsnorm_v1_block_reduce"),
    ],
)
def test_versioned_dispatcher_names_implement_logical_operator(
    task_operator: str,
    qualname: str,
) -> None:
    assert implements_task_operator(task_operator, qualname)


@pytest.mark.parametrize(
    ("task_operator", "qualname"),
    [
        ("vector_add", "mini_kv::not_vector_add_v0"),
        ("vector_add", "mini_kv::vector_addition_v0"),
        ("vector_add", "vector_add_v0"),
        ("vector_add", "mini_kv::vector"),
    ],
)
def test_unrelated_dispatcher_names_do_not_match_by_substring(
    task_operator: str,
    qualname: str,
) -> None:
    assert not implements_task_operator(task_operator, qualname)

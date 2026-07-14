from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

from mini_kv.compiler import CandidateCompiler, CompileResult
from mini_kv.correctness import run_correctness
from mini_kv.models import CandidateManifest
from mini_kv.operator import register_autograd, resolve_operator
from mini_kv.task_card import load_candidate_manifest, load_task_card

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = {
    "vector_add_v0": (
        "candidates/vector_add/v0_naive",
        "mini_kv::vector_add_v0",
    ),
    "fused_bias_relu_v0": (
        "candidates/fused_bias_relu/v0_naive",
        "mini_kv::fused_bias_relu_v0",
    ),
    "rmsnorm_v0_naive": (
        "candidates/rmsnorm/v0_naive",
        "mini_kv::rmsnorm_v0_naive",
    ),
    "rmsnorm_v1_block_reduce": (
        "candidates/rmsnorm/v1_block_reduce",
        "mini_kv::rmsnorm_v1_block_reduce",
    ),
}

TASK_CARDS = (
    "tasks/vector_add.yaml",
    "tasks/fused_bias_relu.yaml",
    "tasks/rmsnorm.yaml",
)

FULL_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@dataclass(frozen=True, slots=True)
class LoadedCandidate:
    manifest: CandidateManifest
    compile_result: CompileResult
    operator: Any


@pytest.fixture(scope="session")
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("a CUDA-capable GPU is required")
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc is required to compile CUDA candidates")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(scope="session")
def loaded_candidates(cuda_device: torch.device) -> dict[str, LoadedCandidate]:
    del cuda_device
    qualnames = [qualname for _, qualname in CANDIDATES.values()]
    assert len(qualnames) == len(set(qualnames)), "candidate dispatcher names must be unique"

    compiler = CandidateCompiler(PROJECT_ROOT, max_jobs=2)
    loaded: dict[str, LoadedCandidate] = {}
    for candidate_name, (relative_directory, expected_qualname) in CANDIDATES.items():
        manifest = load_candidate_manifest(PROJECT_ROOT / relative_directory)
        assert manifest.operator == expected_qualname

        result = compiler.compile_and_load(manifest)
        if not result.success:
            pytest.fail(
                "\n".join(
                    (
                        f"failed to compile/load {candidate_name}",
                        f"exception: {json.dumps(result.exception, ensure_ascii=False)}",
                        f"stdout:\n{result.stdout}",
                        f"stderr:\n{result.stderr}",
                    )
                ),
                pytrace=False,
            )

        operator = resolve_operator(manifest.operator)
        register_autograd(manifest.operator)
        loaded[manifest.operator] = LoadedCandidate(manifest, result, operator)

    torch.cuda.synchronize()
    return loaded


def _randn(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, dtype=dtype, device=device, generator=generator)


def _sample(
    candidate_name: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[tuple[Any, ...], torch.Tensor]:
    if candidate_name == "vector_add_v0":
        a = _randn((1025,), dtype=dtype, device=device, seed=101)
        b = _randn((1025,), dtype=dtype, device=device, seed=102)
        return (a, b), torch.add(a, b)

    if candidate_name == "fused_bias_relu_v0":
        x = _randn((7, 129), dtype=dtype, device=device, seed=201)
        bias = _randn((129,), dtype=dtype, device=device, seed=202)
        return (x, bias), torch.relu(x + bias)

    if candidate_name in {"rmsnorm_v0_naive", "rmsnorm_v1_block_reduce"}:
        x = _randn((4, 257), dtype=dtype, device=device, seed=301)
        weight = _randn((257,), dtype=dtype, device=device, seed=302)
        eps = 1.0e-5
        x_compute = x.float() if dtype == torch.float16 else x
        weight_compute = weight.float() if dtype == torch.float16 else weight
        inv_rms = torch.rsqrt(x_compute.square().mean(dim=-1, keepdim=True) + eps)
        expected = (x_compute * inv_rms * weight_compute).to(dtype)
        return (x, weight, eps), expected

    raise AssertionError(f"unhandled candidate: {candidate_name}")


def _opcheck_sample(
    candidate_name: str,
    *,
    device: torch.device,
) -> tuple[Any, ...]:
    dtype = torch.float32
    if candidate_name == "vector_add_v0":
        return (
            _randn((33,), dtype=dtype, device=device, seed=401),
            _randn((33,), dtype=dtype, device=device, seed=402),
        )
    if candidate_name == "fused_bias_relu_v0":
        return (
            _randn((3, 33), dtype=dtype, device=device, seed=501),
            _randn((33,), dtype=dtype, device=device, seed=502),
        )
    if candidate_name in {"rmsnorm_v0_naive", "rmsnorm_v1_block_reduce"}:
        return (
            _randn((2, 33), dtype=dtype, device=device, seed=601),
            _randn((33,), dtype=dtype, device=device, seed=602),
            1.0e-5,
        )
    raise AssertionError(f"unhandled candidate: {candidate_name}")


def test_all_candidates_compile_and_load(
    loaded_candidates: dict[str, LoadedCandidate],
    cuda_device: torch.device,
) -> None:
    expected_qualnames = {qualname for _, qualname in CANDIDATES.values()}
    assert set(loaded_candidates) == expected_qualnames

    expected_arch = ".".join(str(part) for part in torch.cuda.get_device_capability(cuda_device))
    for qualname, candidate in loaded_candidates.items():
        result = candidate.compile_result
        assert result.success
        assert result.arch == expected_arch
        assert result.shared_library_path is not None
        assert result.shared_library_path.is_file()
        assert candidate.manifest.operator == qualname
        assert str(resolve_operator(qualname)) == str(candidate.operator)


@pytest.mark.parametrize("candidate_name", tuple(CANDIDATES))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        pytest.param(torch.float32, 1.0e-5, 1.0e-6, id="fp32"),
        pytest.param(torch.float16, 5.0e-3, 5.0e-3, id="fp16"),
    ),
)
def test_candidate_fp32_fp16_numerics(
    candidate_name: str,
    dtype: torch.dtype,
    rtol: float,
    atol: float,
    loaded_candidates: dict[str, LoadedCandidate],
    cuda_device: torch.device,
) -> None:
    qualname = CANDIDATES[candidate_name][1]
    operator = loaded_candidates[qualname].operator
    args, expected = _sample(candidate_name, dtype=dtype, device=cuda_device)

    with torch.inference_mode():
        actual = operator(*args)
    torch.cuda.synchronize(cuda_device)

    assert actual.dtype == dtype
    assert actual.device == cuda_device
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("candidate_name", tuple(CANDIDATES))
def test_candidate_full_opcheck(
    candidate_name: str,
    loaded_candidates: dict[str, LoadedCandidate],
    cuda_device: torch.device,
) -> None:
    qualname = CANDIDATES[candidate_name][1]
    operator = loaded_candidates[qualname].operator
    args = _opcheck_sample(candidate_name, device=cuda_device)

    outcome = torch.library.opcheck(
        operator,
        args,
        test_utils=FULL_OPCHECK_UTILS,
        raise_exception=False,
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    normalized = {name: str(value) for name, value in outcome.items()}

    assert set(normalized) == set(FULL_OPCHECK_UTILS)
    assert normalized == {name: "SUCCESS" for name in FULL_OPCHECK_UTILS}


def test_task_cards_skip_benchmark_core_36(
    loaded_candidates: dict[str, LoadedCandidate],
) -> None:
    core_total = 0
    core_passed = 0
    case_total = 0
    case_passed = 0
    task_failures: dict[str, Any] = {}

    for relative_card_path in TASK_CARDS:
        card = load_task_card(PROJECT_ROOT / relative_card_path, project_root=PROJECT_ROOT)
        manifest = load_candidate_manifest(card.default_candidate)
        candidate = loaded_candidates[manifest.operator]

        result = run_correctness(card, candidate.operator)
        core_total += result["counts"]["core_total"]
        core_passed += result["counts"]["core_passed"]
        case_total += result["counts"]["total"]
        case_passed += result["counts"]["passed"]
        if not result["all_passed"]:
            task_failures[card.task_id] = {
                "counts": result["counts"],
                "failed_cases": [case["case_id"] for case in result["cases"] if not case["passed"]],
                "opcheck": result["opcheck"],
                "gradcheck": result["gradcheck"],
            }

    assert not task_failures, json.dumps(task_failures, indent=2, ensure_ascii=False)
    assert case_passed == case_total
    assert core_total == 36
    assert core_passed == 36

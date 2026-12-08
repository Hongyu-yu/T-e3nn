"""Real CUDA tests for Phase 3 fusions and deterministic force recomputation."""
import pytest
import torch

from fused_memory_test import exercise_m3, exercise_m4, exercise_stream

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


@pytest.fixture(autouse=True)
def ieee():
    old = torch.backends.cuda.matmul.allow_tf32
    old_det = torch.are_deterministic_algorithms_enabled()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    yield
    torch.backends.cuda.matmul.allow_tf32 = old
    torch.use_deterministic_algorithms(old_det)


@pytest.mark.parametrize("family", ["o3", "soc", "nosoc"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_m4(family, dtype):
    exercise_m4("cuda", dtype, family)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_m3(bias, dtype):
    exercise_m3("cuda", dtype, bias)


@pytest.mark.parametrize("tail", [False, True])
def test_stream(tail):
    exercise_stream("cuda", tail)


def test_single_middle_irrep():
    from fused_memory_test import exercise_one_middle_block

    exercise_one_middle_block("cuda")

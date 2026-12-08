"""Contracts for the experimental tiled UVU forward and fused backward."""

import importlib.util
import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels.tp_ir import lower_tensor_product
from te3nn.kernels.backends.triton import tp_launch


@pytest.fixture
def candidate_device():
    if importlib.util.find_spec("triton") is None:
        pytest.skip("Triton is required")
    interpreted = os.getenv("TRITON_INTERPRET") == "1"
    if not interpreted and not torch.cuda.is_available():
        pytest.skip("CUDA or the Triton interpreter is required")
    return "cpu" if interpreted else "cuda"


def _check_partials(tp, dtype, device, schedule):
    ir = lower_tensor_product(tp)
    dims = (*ir.dims, ir.weight_numel)
    x, y, g, w = (torch.randn((3, dim), device=device, dtype=dtype) / 4 for dim in dims)
    x, y, w = (arg.requires_grad_() for arg in (x, y, w))
    ref = tp(x, y, w)
    ref_partials = torch.autograd.grad(ref, (x, y, w), g)
    with torch.no_grad():
        kind = tp_launch._kind("a", ir, dtype, tp_launch._INTERPRETED, uvu_schedule=schedule)
        assert kind == ("uvu-compact" if schedule == "tuned" else "uvu-tiled")
        out = tp_launch.run("a", x, y, w, ir)
        repeated_out = tp_launch.run("a", x, y, w, ir)
        partials = tp_launch.run_backward(g, x, y, w, ir)
        repeated = tp_launch.run_backward(g, x, y, w, ir)
    assert partials is not None and repeated is not None
    torch.testing.assert_close(out, ref)
    assert torch.equal(out.view(torch.uint8), repeated_out.view(torch.uint8))
    for got, again, expected in zip(partials, repeated, ref_partials):
        torch.testing.assert_close(got, expected)
        assert torch.equal(got.view(torch.uint8), again.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("edge_mul", [1, 4])
def test_tiled_uvu_partials(dtype, edge_mul, candidate_device, monkeypatch):
    schedule = "tuned" if edge_mul == 4 and dtype == torch.float32 else "1"
    monkeypatch.setattr(tp_launch, "_UVU_FUSED_BACKWARD", schedule)
    monkeypatch.setattr(tp_launch, "_UVU_TILED_FORWARD", schedule)
    tp = o3.TensorProduct(
        "7x1o + 32x2e + 7x0e",
        f"{edge_mul}x1o + {edge_mul}x2e + 1x0e",
        "7x2e + 32x1o + 7x1o + 7x0e",
        [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True), (0, 1, 2, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
        backend="codegen",
    ).to(device=candidate_device, dtype=dtype)
    _check_partials(tp, dtype, candidate_device, schedule)


def _make_uvu(lmax, all_even):
    edge = o3.Irreps([(1, (ell, 1 if all_even else (-1) ** ell)) for ell in range(lmax + 1)])
    x = o3.Irreps([(64, ir) for _, ir in edge])
    output, instructions = [], []
    for a, (_, left) in enumerate(x):
        for b, (_, right) in enumerate(edge):
            for target in left * right:
                if target in edge:
                    instructions.append((a, b, len(output), "uvu", True))
                    output.append((64, target))
    return o3.TensorProduct(x, edge, output, instructions, internal_weights=False, shared_weights=False, backend="codegen")


@pytest.mark.parametrize(
    "lmax,all_even,num_paths,schedule",
    [(2, False, 11, "1"), (2, True, 15, "1"), (2, True, 15, "tuned"), (3, False, 23, "tuned")],
)
def test_uvu_u64_partials(lmax, all_even, num_paths, schedule, candidate_device, monkeypatch):
    dtype = torch.get_default_dtype()
    if schedule == "tuned" and dtype != torch.float32:
        pytest.skip("The tuned UVU schedules are FP32-only")
    monkeypatch.setattr(tp_launch, "_UVU_FUSED_BACKWARD", schedule)
    monkeypatch.setattr(tp_launch, "_UVU_TILED_FORWARD", schedule)
    tp = _make_uvu(lmax, all_even).to(device=candidate_device, dtype=dtype)
    assert len(tp.instructions) == num_paths
    _check_partials(tp, dtype, candidate_device, schedule)


@pytest.mark.parametrize("tile_class", ["sm_89", "sm_120", "sm_90"])
def test_uvu_auto_schedule(tile_class, monkeypatch):
    monkeypatch.setattr(tp_launch, "_INTERPRETED", False)
    monkeypatch.setattr(tp_launch.arch, "device_tile_class", lambda device: tile_class)
    device, dtype = torch.device("cuda:0"), torch.get_default_dtype()
    for all_even in (False, True):
        ir = lower_tensor_product(_make_uvu(2, all_even))
        forward_wins = tile_class == "sm_89" and (dtype == torch.float64 or all_even)
        backward_wins = (
            forward_wins
            or (tile_class == "sm_90" and (all_even or dtype == torch.float64))
            or (tile_class == "sm_120" and dtype == torch.float64)
        )
        forward = "1" if forward_wins else "0"
        backward = "1" if backward_wins else "0"
        assert tp_launch._uvu_schedule("auto", ir, dtype, device, 4096) == forward
        assert tp_launch._uvu_schedule("auto", ir, dtype, device, 4096, backward=True) == backward
        assert tp_launch._uvu_schedule("auto", ir, dtype, device, 4097) == "0"
        assert tp_launch._uvu_schedule("auto", ir, dtype, device, 4096, tracing=True) == "0"
        assert tp_launch._uvu_schedule("0", ir, dtype, device, 4096) == "0"
        if dtype == torch.float32:
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4096) == "tuned"
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4096, backward=True) == "tuned"
        else:
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4096) == forward
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4096, backward=True) == backward
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4097) == "0"
            assert tp_launch._uvu_schedule("tuned", ir, dtype, device, 4096, tracing=True) == "0"


def test_uvu_tuned_prepare_and_trace(monkeypatch):
    ir = lower_tensor_product(_make_uvu(2, True))
    monkeypatch.setattr(tp_launch, "_UVU_TILED_FORWARD", "tuned")
    seen = {}

    def plan(op, problem, dtype, interpreted, large_batch=False, *, uvw_schedule, uvu_schedule):
        kind = tp_launch._kind(op, ir, dtype, interpreted, large_batch, uvu_schedule=uvu_schedule)
        seen[op, dtype] = kind
        return kind

    monkeypatch.setattr(tp_launch, "_plan", plan)
    tp_launch.prepare(ir)
    assert seen["a", torch.float32] == "uvu-compact"
    assert seen["a", torch.float64] == "diagonal"

    # Trace forward without a CUDA runtime. The mocked launch exposes the
    # chosen plan, including the usual large-batch schedule for export.
    monkeypatch.setattr(tp_launch, "_run_current", lambda plan, *args: plan)
    for dtype, expected in ((torch.float32, "uvu-compact"), (torch.float64, "diagonal")):
        args = [torch.empty((2, width), dtype=dtype) for width in (*ir.dims[:2], ir.weight_numel)]
        assert tp_launch.run("a", *args, ir, tracing=True) == expected


def test_f64_tuned_plan_cannot_be_generated():
    dtype = torch.float64
    ir = lower_tensor_product(_make_uvu(2, True))
    assert tp_launch._kind("a", ir, dtype, False, uvu_schedule="tuned") == "diagonal"
    assert tp_launch._backward_plan(ir.problem, dtype, "tuned", False).kernel is None


def test_uvu_large_angular_block_uses_general_schedule():
    dtype = torch.get_default_dtype()
    tp = o3.TensorProduct(
        "64x4e",
        "0e",
        "64x4e",
        [(0, 0, 0, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
        backend="codegen",
    )
    ir = lower_tensor_product(tp)
    assert tp_launch._kind("a", ir, dtype, False, uvu_schedule="tuned") in tp_launch.tp_codegen._DIAGONAL_KINDS[:2]
    assert tp_launch._backward_plan(ir.problem, dtype, "tuned", False).kernel is None

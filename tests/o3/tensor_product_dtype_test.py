from contextlib import nullcontext

import pytest
import torch

from te3nn.o3 import TensorProduct, TensorProductConv


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("optimize_einsums", [False, True])
@pytest.mark.parametrize("execution", ["direct", "autocast", "autocast_low"])
@pytest.mark.parametrize("scripted", [False, True])
def test_non_scalar_tp_compute_dtype(device, dtype, optimize_einsums, execution, scripted):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    autocast = execution in ("autocast", "autocast_low")
    if autocast and not hasattr(torch, "autocast"):
        pytest.skip("Device autocast requires newer PyTorch")

    tp = TensorProduct(
        "2x1o",
        "2x1o",
        "2x1e + 2x2e",
        [(0, 0, 0, "uuu", True), (0, 0, 1, "uvw", True)],
        backend="codegen",
        compile_right=True,
        _optimize_einsums=optimize_einsums,
    ).to(device=device, dtype=torch.float32)
    if scripted:
        tp = torch.jit.script(tp)
    storage_dtype = torch.float32 if execution == "autocast" else dtype
    if execution == "autocast_low":
        storage_dtype = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
    x = torch.randn(3, 6, device=device, dtype=storage_dtype).requires_grad_()
    y = torch.randn_like(x).requires_grad_()
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3

    # Compare the low-precision operations against the same uncast module at FP32.
    xr, yr = (feature.detach().float().requires_grad_() for feature in (x, y))
    expected, expected_right = tp(xr, yr), tp.right(yr)
    context = torch.autocast(device, dtype=dtype) if autocast else nullcontext()
    with context:
        out, right = tp(x, y), tp.right(y)
    for result, reference in ((out, expected), (right, expected_right)):
        assert result.dtype == dtype
        torch.testing.assert_close(result.float(), reference, atol=tol, rtol=tol)
    torch.testing.assert_close(torch.einsum("bi,bio->bo", x.float(), right.float()), out.float(), atol=tol, rtol=tol)

    for result, reference, inputs, ref_inputs in (
        (out, expected, (x, y, tp.weight), (xr, yr, tp.weight)),
        (right, expected_right, (y, tp.weight), (yr, tp.weight)),
    ):
        cotangent = torch.randn_like(reference)
        grads = torch.autograd.grad((result.float() * cotangent).sum(), inputs)
        ref_grads = torch.autograd.grad((reference * cotangent).sum(), ref_inputs)
        assert grads[-1].dtype == tp.weight.dtype == torch.float32
        for got, want in zip(grads, ref_grads):
            torch.testing.assert_close(got.float(), want, atol=tol, rtol=tol)


@pytest.mark.parametrize("compile_left_right", [False, True])
@pytest.mark.parametrize("compile_right", [False, True])
def test_torchscript_uncompiled_method_stubs(compile_left_right, compile_right):
    tp = TensorProduct(
        "2x1o",
        "2x1o",
        "2x1e",
        [(0, 0, 0, "uuu", True)],
        backend="codegen",
        compile_left_right=compile_left_right,
        compile_right=compile_right,
    )
    scripted = torch.jit.script(tp)
    x = torch.randn(3, 6)
    y = torch.randn(3, 6)
    if compile_left_right:
        torch.testing.assert_close(scripted(x, y), tp(x, y))
    else:
        with pytest.raises(torch.jit.Error, match="compile_left_right"):
            scripted(x, y)
    if compile_right:
        torch.testing.assert_close(scripted.right(y), tp.right(y))
    else:
        with pytest.raises(torch.jit.Error, match="compile_right"):
            scripted.right(y)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["auto", "folded"])
def test_tensor_product_conv_autocast(device, dtype, backend, monkeypatch):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    if not hasattr(torch, "autocast"):
        pytest.skip("Device autocast requires newer PyTorch")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)

    irreps_in1 = "2x0e + 2x1o"
    irreps_in2 = "0e + 1o"
    irreps_out = "2x0e + 2x1o + 2x2e"
    instructions = [
        (0, 0, 0, "uvu", True),
        (0, 1, 1, "uvu", True),
        (1, 0, 1, "uvu", True),
        (1, 1, 0, "uvu", True),
        (1, 1, 2, "uvu", True),
    ]
    ref = TensorProductConv(irreps_in1, irreps_in2, irreps_out, instructions, backend="codegen", edge_scale=0.5).to(
        device=device, dtype=torch.float32
    )
    conv = TensorProductConv.from_tensor_product(ref.tp, backend=backend, edge_scale=0.5)

    num_nodes, num_edges = 5, 9
    src = torch.tensor([0, 1, 2, 3, 4, 0, 2, 3, 1], device=device, dtype=torch.int64)
    dst = torch.tensor([1, 2, 3, 4, 0, 2, 4, 1, 3], device=device, dtype=torch.int64)
    x = torch.randn(num_nodes, ref.irreps_in1.dim, device=device, dtype=torch.float32, requires_grad=True)
    y = torch.randn(num_edges, ref.irreps_in2.dim, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(num_edges, ref.weight_numel, device=device, dtype=torch.float32, requires_grad=True)
    xr, yr, wr = (t.detach().clone().requires_grad_() for t in (x, y, w))
    tol = 3e-2 if dtype == torch.bfloat16 else 5e-3

    expected = ref(xr, yr, wr, src, dst)
    with torch.autocast(device, dtype=dtype):
        out = conv(x, y, w, src, dst)

    assert out.dtype == dtype
    if device == "cpu" or backend == "folded":
        assert conv.last_impl == "folded"
    elif conv.backend == "triton":
        assert conv.last_impl == "codegen"
        assert "autocast" in conv.fallback_reason
    torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)

    cotangent = torch.randn_like(expected)
    grads = torch.autograd.grad((out.float() * cotangent).sum(), (x, y, w))
    ref_grads = torch.autograd.grad((expected * cotangent).sum(), (xr, yr, wr))
    for got, want in zip(grads, ref_grads):
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)

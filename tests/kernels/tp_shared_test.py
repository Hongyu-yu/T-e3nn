"""Accuracy and determinism of the shared UVW candidates."""

import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels.backends.triton import is_available, tp_shared
from te3nn.kernels.tp_ir import lower_tensor_product

from _problems import default_dtype


def _product(dtype, ell):
    # The two angularly asymmetric paths exercise both operand orientations.
    # Unequal channel dimensions also expose a transpose of the native weights.
    with default_dtype(dtype):
        if ell:
            # d>=9 tests the angular-folded FP64 schedule and the C tiling.
            irreps = f"3x{ell}e"
            return o3.TensorProduct(
                irreps,
                f"{ell}e",
                f"5x{ell}e",
                [(0, 0, 0, "uvw", True, 0.75)],
                backend="codegen",
                shared_weights=True,
                internal_weights=False,
            )
        return o3.TensorProduct(
            "4x0e + 3x1o",
            "0e + 1o",
            "5x0e + 2x1o + 2x2e",
            [(0, 1, 1, "uvw", True, 0.5), (1, 1, 0, "uvw", True, 0.8), (1, 0, 1, "uvw", True, 1.1)],
            backend="codegen",
            shared_weights=True,
            internal_weights=False,
        )


def _inputs(tp, device, dtype, rows):
    shapes = ((rows, tp.irreps_in1.dim), (rows, tp.irreps_in2.dim), (tp.weight_numel,))
    random = torch.Generator().manual_seed(1202)
    return tuple(torch.randn(shape, generator=random, dtype=dtype).to(device).requires_grad_() for shape in shapes)


def _assert_equal_bytes(a, b):
    assert a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _assert_partials(tp, plan, operands):
    x, y, w = operands
    expected = tp(x, y, w)
    g = torch.linspace(-0.5, 0.5, expected.numel(), device=x.device, dtype=x.dtype).view_as(expected)
    gradients = torch.autograd.grad(expected, operands, g)
    tolerances = {"atol": 1e-5, "rtol": 3e-6} if x.dtype == torch.float32 else {"atol": 1e-11, "rtol": 1e-10}
    expected_values = expected, *gradients
    arguments = ((x, y, w), (g, y, w), (g, x, w), (g, x, y))
    for which, (args, ref) in enumerate(zip(arguments, expected_values)):
        value = plan.run(which, *args)
        torch.testing.assert_close(value, ref, **tolerances)
        _assert_equal_bytes(value, plan.run(which, *args))
        owned = torch.ones_like(value)
        assert plan.run(which, *args, output=owned) is owned
        torch.testing.assert_close(owned, ref + 1, **tolerances)
    for result, ref in zip(plan.backward(g, x, y, w), gradients):
        torch.testing.assert_close(result, ref, **tolerances)

    # sum().backward() supplies a full matrix with zero strides.
    expanded = torch.ones((), device=x.device, dtype=x.dtype).expand_as(expected)
    assert expanded.stride() == (0, 0)
    expected_grads = torch.autograd.grad(tp(x, y, w), operands, expanded)
    for result, ref in zip(plan.backward(expanded, x, y, w), expected_grads):
        torch.testing.assert_close(result, ref, **tolerances)

    # A mixed derivative can supply a strided cotangent for the whole weight vector.
    # Combine non-unit feature and weight strides in the same contractions.
    sx, sy, sg = (t.T.contiguous().T for t in (x, y, g))
    for strided_w in (w.repeat_interleave(2)[::2], w[:1].expand_as(w)):
        ref = tp(sx, sy, strided_w)
        torch.testing.assert_close(plan.run(0, sx, sy, strided_w), ref, **tolerances)
        dx, dy = torch.autograd.grad(ref, (sx, sy), sg)
        torch.testing.assert_close(plan.run(1, sg, sy, strided_w), dx, **tolerances)
        torch.testing.assert_close(plan.run(2, sg, sx, strided_w), dy, **tolerances)


_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_NATIVE = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


@pytest.mark.skipif(not is_available() or not (_INTERPRET or _NATIVE), reason="requires CUDA or Triton interpreter")
@pytest.mark.parametrize("ell", [0, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_sform(ell, dtype):
    device = "cpu" if _INTERPRET else "cuda"
    tp = _product(dtype, ell).to(device=device, dtype=dtype)
    ir = lower_tensor_product(tp)
    plan = tp_shared.prepare(ir, dtype)
    assert plan is not None
    _assert_partials(tp, plan, _inputs(tp, device, dtype, 5))


@pytest.mark.skipif(not is_available() or not (_INTERPRET or _NATIVE), reason="requires CUDA or Triton interpreter")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_sform_second_order(dtype, monkeypatch):
    from te3nn.kernels.backends.triton import tp_ops

    device = "cpu" if _INTERPRET else "cuda"
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(tp_ops, "_SHARED_UVW", "fused")
    codegen = _product(dtype, 0).to(device=device, dtype=dtype)
    instructions = [(0, 1, 1, "uvw", True, 0.5), (1, 1, 0, "uvw", True, 0.8), (1, 0, 1, "uvw", True, 1.1)]
    triton = o3.TensorProduct(
        codegen.irreps_in1,
        codegen.irreps_in2,
        codegen.irreps_out,
        instructions,
        backend="triton",
        shared_weights=True,
        internal_weights=False,
    ).to(device=device, dtype=dtype)
    operands = _inputs(codegen, device, dtype, 5)

    def derivatives(module):
        out = module(*operands)
        first = torch.autograd.grad(out.square().sum(), operands, create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), operands)
        return out, *first, *second

    reference = derivatives(codegen)
    actual = derivatives(triton)
    assert triton.last_impl == ("interpreter" if _INTERPRET else "triton")
    tolerance = {"atol": 1e-3, "rtol": 2e-5} if dtype == torch.float32 else {"atol": 1e-9, "rtol": 1e-10}
    for got, want, repeat in zip(actual, reference, derivatives(triton)):
        torch.testing.assert_close(got, want, **tolerance)
        _assert_equal_bytes(got, repeat)


@pytest.mark.parametrize("ell,paths", [(2, 11), (3, 23)])
@pytest.mark.parametrize("dtype,width", [(torch.float32, 4), (torch.float64, 8)])
def test_shared_u64_dispatch_and_workspace(ell, paths, dtype, width, monkeypatch):
    features = o3.Irreps([(64, ir) for _, ir in o3.Irreps.spherical_harmonics(ell)])
    edges = o3.Irreps.spherical_harmonics(ell)
    instructions = [
        (i, j, k, "uvw", True)
        for i, (_, x) in enumerate(features)
        for j, (_, y) in enumerate(edges)
        for k, (_, g) in enumerate(features)
        if g in x * y
    ]
    assert len(instructions) == paths
    with default_dtype(dtype):
        tp = o3.TensorProduct(
            features,
            edges,
            features,
            instructions,
            backend="codegen",
            shared_weights=True,
            internal_weights=False,
        )
    ir = lower_tensor_product(tp)
    assert ir.weight_numel == paths * 4096
    plan = tp_shared.prepare(ir, dtype)
    assert plan is not None
    batches = tuple(tp_shared._weight_batches(plan.paths, 4096, dtype))
    if ell == 2:
        assert len(batches) == 1
        batch, splits = batches[0]
        assert sum(path.count for path in batch) == 45056
        assert splits == 64 // width
        assert splits * 45056 * width == 2883584
    covered = [path.start for batch, _ in batches for path in batch]
    assert covered == [path.weight_offset for path in ir.paths]
    for batch, splits in batches:
        assert 8 <= splits <= 16
        assert sum(path.count for path in batch) * splits * width <= 3 * 2**20

    launched = []

    class Kernel:
        def __init__(self, kind):
            self.kind = kind

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append(self.kind)

            return launch

    monkeypatch.setattr(tp_shared._Plan, "_kernel", lambda self, p, kind, generate: Kernel(kind))
    x, y, g = (torch.empty(1, d, dtype=dtype).expand(4096, -1) for d in ir.dims)
    w = torch.empty(ir.weight_numel, dtype=dtype)
    # Record the actual plan dispatch without requiring a native GPU or compiling a large shape.
    plan.run(0, x, y, w, output=x)
    assert len(launched) == (1 if dtype == torch.float32 else paths)
    launched.clear()
    plan.run(3, g, x, y, output=w)
    assert len(launched) == 2 * len(batches)


@pytest.mark.skipif(not is_available() or not (_INTERPRET or _NATIVE), reason="requires CUDA or Triton interpreter")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_wide_weight_partial(dtype, monkeypatch):
    device = "cpu" if _INTERPRET else "cuda"
    with default_dtype(dtype):
        tp = o3.TensorProduct(
            "64x0e + 64x1o",
            "0e + 1o",
            "64x1o",
            [(0, 1, 0, "uvw", True, 0.5), (1, 0, 0, "uvw", True, 1.2)],
            backend="codegen",
            shared_weights=True,
            internal_weights=False,
        ).to(device=device, dtype=dtype)
    x, y, w = _inputs(tp, device, dtype, 17)
    plan = tp_shared.prepare(lower_tensor_product(tp), dtype)
    assert plan is not None
    # Two weight paths share one group in production. A small test cap also
    # covers more than one group and a short tail of the split reduction.
    expected_tile = (64, 16, 8, 3) if dtype == torch.float32 else (32, 16, 4, 1)
    assert tp_shared._weight_tile(plan.paths, dtype) == expected_tile
    monkeypatch.setattr(tp_shared, "_WEIGHT_WORKSPACE_BYTES", 8 * 4096 * x.element_size())
    batches = tuple(tp_shared._weight_batches(plan.paths, 17, dtype))
    assert len(batches) == 2
    out = tp(x, y, w)
    g = torch.linspace(-0.5, 0.5, out.numel(), dtype=dtype, device=device).view_as(out)
    expected = torch.autograd.grad(out, w, g)[0]
    actual = plan.run(3, g, x, y)
    tolerance = {"atol": 1e-5, "rtol": 3e-6} if dtype == torch.float32 else {"atol": 1e-11, "rtol": 1e-10}
    torch.testing.assert_close(actual, expected, **tolerance)
    _assert_equal_bytes(actual, plan.run(3, g, x, y))


@pytest.mark.skipif(not is_available() or not _NATIVE or _INTERPRET, reason="requires native CUDA Triton")
@pytest.mark.skipif("TE3NN_TP_SHARED_UVW" in os.environ, reason="requires the default shared UVW schedule")
@pytest.mark.parametrize("float_tolerance", ["float64"], indirect=True)
@pytest.mark.parametrize("ell,paths", [(2, 11), (3, 23)], ids=["lmax2", "lmax3"])
@pytest.mark.parametrize("order", [1, 2], ids=["order1", "order2"])
def test_shared_fp64_cuda_auto_large_batch(ell, paths, order, monkeypatch, record_property):
    import triton
    from te3nn.kernels.backends.triton import tp_ops

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    record_property("shared_uvw_schedule", tp_ops._SHARED_UVW)
    harmonics = o3.Irreps.spherical_harmonics(ell)
    features = o3.Irreps([(64, ir) for _, ir in harmonics])
    instructions = [
        (i, j, k, "uvw", True)
        for i, (_, x) in enumerate(features)
        for j, (_, y) in enumerate(harmonics)
        for k, (_, g) in enumerate(features)
        if g in x * y
    ]
    tp, reference = (
        o3.TensorProduct(
            features,
            harmonics,
            features,
            instructions,
            backend=backend,
            shared_weights=True,
            internal_weights=False,
        ).cuda()
        for backend in ("auto", "codegen")
    )
    assert tp.weight_numel == paths * 64**2
    dtype, rows, prefix = torch.float64, 4096, 64
    x, y, w = _inputs(tp, "cuda", dtype, prefix)
    x_full, y_full = tuple(
        torch.cat((operand.detach(), operand.new_zeros((rows - prefix, operand.shape[-1])))).requires_grad_()
        for operand in (x, y)
    )

    def derivatives(module, operands):
        out = module(*operands)
        # Zero features produce zero outputs and all-zero adjoints on the padded
        # rows. The one-dimensional weight adjoints still reduce over all 4096 rows.
        first = torch.autograd.grad(out.square().sum(), operands, create_graph=order == 2)
        if order == 1:
            return out, *first
        second = torch.autograd.grad(sum(value.square().sum() for value in first), operands)
        return out, *first, *second

    want = derivatives(reference, (x, y, w))
    got = derivatives(tp, (x_full, y_full, w))
    torch.cuda.synchronize()
    assert tp.backend == tp.last_impl == "triton"
    assert tp.fallback_reason is None
    plan = tp_ops._candidate(tp._triton_problem, x_full)
    assert plan is not None and any(kind.startswith("weight_") for _, kind in plan.kernels)
    assert got[0].shape == (rows, features.dim)
    assert tuple(value.shape for value in got[1:]) == (x_full.shape, y_full.shape, w.shape) * order
    for result, expected in zip(got, want):
        assert result.dtype == dtype
        assert torch.isfinite(result).all()
        if result.ndim == 2:
            assert torch.count_nonzero(result[prefix:]) == 0
            result = result[:prefix]
        torch.testing.assert_close(result, expected, atol=1e-8, rtol=1e-9)

    # Triton 3.6 is the audited runtime. Its native JIT cache exposes launch
    # metadata populated by the CUDA driver after a successfully loaded kernel.
    if triton.__version__ == "3.6.0" and torch.cuda.get_device_capability() in ((8, 9), (12, 0)):
        device = torch.cuda.current_device()
        metadata = sorted(
            (compiled.name, compiled.metadata.shared, compiled.n_spills)
            for (_, kind), kernel in plan.kernels.items()
            if kind.startswith("weight_") and device in kernel.device_caches
            for compiled in kernel.device_caches[device][0].values()
        )
        assert metadata
        record_property("fp64_weight_kernel_resources", repr(metadata))
        assert all(shared < 96 * 1024 and spills == 0 for _, shared, spills in metadata), metadata

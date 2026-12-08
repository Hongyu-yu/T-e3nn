"""Native standalone GPU path, numerical accuracy, determinism and compiler integration."""

import importlib.util
import os

import pytest
import torch

from te3nn import o3

from _problems import default_dtype, derivative_chain
from tp_triton_test import TOLERANCES, check_derivatives, make_inputs, make_products


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8
    or os.getenv("TRITON_INTERPRET") == "1",
    reason="needs an NVIDIA SM80+ GPU and native Triton",
)

DEVICE = "cuda"


@pytest.mark.parametrize("mode", ("uvu", "uvw"))
@pytest.mark.parametrize("shared", (False, True))
@pytest.mark.parametrize("dtype", (torch.float64, torch.float32))
def test_gpu_third_order_matches_codegen_bitwise_deterministically(mode, shared, dtype):
    codegen, triton = make_products(mode, shared, dtype, DEVICE)
    operands = make_inputs(codegen, dtype, DEVICE, batch=19)
    got = derivative_chain(triton, *operands)
    check_derivatives(derivative_chain(codegen, *operands), got, dtype)
    assert triton.last_impl == "triton"
    for index, (actual, repeat) in enumerate(zip(got, derivative_chain(triton, *operands))):
        assert torch.equal(actual, repeat), (
            f"derivative chain tensor {index} differs in {(actual != repeat).sum().item()} elements "
            f"(maximum absolute difference {(actual - repeat).abs().max().item():.3g})"
        )


def test_gpu_equivariance_under_rotation_parity_and_time_reversal():
    codegen, triton = make_products("uvw", True, torch.float64, DEVICE, internal=True)
    triton.load_state_dict(codegen.state_dict(), strict=True)
    x, y, _ = make_inputs(codegen, torch.float64, DEVICE)
    reference = triton(x, y)
    assert triton.last_impl == "triton"
    alpha, beta, gamma = o3.rand_angles(dtype=torch.float64)
    for apply_rotation, inversion, reversal in ((True, 0, 0), (False, 1, 0), (False, 0, 1), (True, 1, 1)):
        angles = (alpha, beta, gamma) if apply_rotation else (torch.zeros_like(alpha),) * 3
        with default_dtype(torch.float64):
            matrices = [
                irreps.D_from_angles(*angles, k=alpha.new_tensor(inversion), kt=alpha.new_tensor(reversal)).to(DEVICE)
                for irreps in (triton.irreps_in1, triton.irreps_in2, triton.irreps_out)
            ]
        first, second, out = matrices
        torch.testing.assert_close(triton(x @ first.T, y @ second.T), reference @ out.T, **TOLERANCES[torch.float64])
    actual = torch.autograd.grad(triton(x, y).square().sum(), triton.weight)[0]
    expected = torch.autograd.grad(codegen(x, y).square().sum(), codegen.weight)[0]
    torch.testing.assert_close(actual, expected, **TOLERANCES[torch.float64])


def test_gpu_empty_batch_has_zero_shared_weight_gradient():
    _, triton = make_products("uvw", True, torch.float64, DEVICE)
    x, y, w = tuple(value.requires_grad_(True) for value in make_inputs(triton, torch.float64, DEVICE, batch=0))
    out = triton(x, y, w)
    assert out.shape == (0, triton.irreps_out.dim)
    grads = torch.autograd.grad(out.sum(), (x, y, w), create_graph=True)
    assert grads[0].shape == x.shape and grads[1].shape == y.shape
    assert torch.equal(grads[2], torch.zeros_like(w))
    assert triton.last_impl == "triton"


def _observe_bound_forward(monkeypatch, tp_launch, observe):
    from triton import knobs

    bind = tp_launch.bind_forward
    prepared = tp_launch._prepared
    for cache in (bind, prepared):
        if hasattr(cache, "cache_info") and cache.cache_info().currsize:
            cache.cache_clear()

    def tracked_prepared(*args):
        kernel_name = getattr(args[0], "__name__", getattr(args[0], "name", ""))
        if kernel_name.split("_")[2:3] != ["a"]:
            return prepared(*args)
        launcher = prepared(*args)
        if launcher is None:
            return None

        class FinalArguments:
            def __call__(self, grid, args, state=None):
                # args is the tuple passed to the final bound device launcher.
                observe(args[2])
                return launcher(grid, args, state)

        return FinalArguments()

    monkeypatch.setattr(tp_launch, "_prepared", tracked_prepared)

    def tracked_bind(*args):
        bind.cache_clear()
        forward = bind(*args)

        def tracked_forward(x, y, w):
            launches = []

            def hook(metadata):
                launches.append(metadata.get()["name"])

            knobs.runtime.launch_enter_hook.add(hook)
            try:
                result = forward(x, y, w)
            finally:
                knobs.runtime.launch_enter_hook.remove(hook)
            assert len(launches) == 1 and launches[0].split("_")[2] == "a", launches
            return result

        return tracked_forward

    monkeypatch.setattr(tp_launch, "bind_forward", tracked_bind)

    undo = monkeypatch.undo

    def undo_and_clear_bound_caches():
        undo()
        for cache in (bind, prepared):
            if hasattr(cache, "cache_info") and cache.cache_info().currsize:
                cache.cache_clear()

    monkeypatch.undo = undo_and_clear_bound_caches


def test_gpu_broadcast_preserves_native_weight_storage(monkeypatch):
    from te3nn.kernels.backends.triton import tp_launch

    codegen, triton = make_products("uvu", False, torch.float64, DEVICE)
    x, y, w = make_inputs(codegen, torch.float64, DEVICE, batch=6)
    x, y = x[:2].unsqueeze(1), y[:3].unsqueeze(0)
    w = w.reshape(2, 3, triton.weight_numel)
    original = tp_launch.run
    observed = []

    def checked(which, first, second, third, ir, **kwargs):
        if which == "a":
            observed.append(third.data_ptr())
        return original(which, first, second, third, ir, **kwargs)

    _observe_bound_forward(monkeypatch, tp_launch, lambda final_weight: observed.append(final_weight.data_ptr()))
    monkeypatch.setattr(tp_launch, "run", checked)
    torch.testing.assert_close(triton(x, y, w), codegen(x, y, w), **TOLERANCES[torch.float64])
    assert observed == [w.data_ptr()]
    assert triton.last_impl == "triton"


def test_gpu_fp32_created_cg_cast_and_loaded_checkpoint():
    with default_dtype(torch.float32):
        codegen, triton = (
            o3.TensorProduct("2x1o", "1x1o", "2x2e", [(0, 0, 0, "uvu", True)], backend=backend).double().cuda()
            for backend in ("codegen", "triton")
        )
    x, y, _ = make_inputs(codegen, torch.float64, DEVICE)
    check_derivatives((codegen(x, y),), (triton(x, y, codegen.weight),), torch.float64)

    checkpoint = codegen.state_dict()
    (body,) = (name for name in checkpoint if name.rsplit(".", 1)[-1] == "_w3j_1_1_2")
    checkpoint[body] = checkpoint[body] * 0.875
    codegen.load_state_dict(checkpoint, strict=True)
    triton.load_state_dict(checkpoint, strict=True)
    check_derivatives((codegen(x, y),), (triton(x, y),), torch.float64)
    assert triton.last_impl == "triton"


@pytest.mark.parametrize("batch,streams", ((4096, 1), (16383, 1), (16384, 3)))
def test_gpu_backward_stream_threshold_and_bitwise_reductions(monkeypatch, batch, streams):
    from te3nn.kernels.backends.triton import tp_launch, tp_ops

    _, triton = make_products("uvu", False, torch.float64, DEVICE)
    x, y, w = make_inputs(triton, torch.float64, DEVICE, batch=batch)
    primary = torch.cuda.current_stream()
    original_run, original_backward = tp_launch.run, tp_ops._backward
    launches, backward_streams = [], []

    def track_launch(which, *args, **kwargs):
        launches.append((which, torch.cuda.current_stream().cuda_stream))
        return original_run(which, *args, **kwargs)

    def track_backward(ctx, grad, **kwargs):
        backward_streams.append(torch.cuda.current_stream().cuda_stream)
        return original_backward(ctx, grad, **kwargs)

    monkeypatch.setattr(tp_launch, "run", track_launch)
    monkeypatch.setattr(tp_ops, "_backward", track_backward)

    def first_derivatives():
        operands = tuple(value.detach().requires_grad_() for value in (x, y, w))
        return torch.autograd.grad(triton(*operands).tanh().sum(), operands)

    monkeypatch.setattr(tp_ops, "_BACKWARD_STREAMS", False)
    single = first_derivatives()
    assert {stream for _, stream in launches} == {primary.cuda_stream}
    launches.clear()
    backward_streams.clear()
    monkeypatch.setattr(tp_ops, "_BACKWARD_STREAMS", True)
    parallel = first_derivatives()
    assert len({stream for which, stream in launches if which in ("b", "c", "d")}) == streams
    assert set(backward_streams) == {primary.cuda_stream}
    assert all(torch.equal(a, b) for a, b in zip(single, parallel))

    # The threshold must never create extra streams while recording higher
    # derivatives or when a terminal adjoint revisits such a graph.
    if batch != 16384:
        return
    launches.clear()
    backward_streams.clear()
    higher = derivative_chain(triton, x, y, w)
    assert {stream for _, stream in launches} == set(backward_streams) == {primary.cuda_stream}
    assert all(torch.equal(a, b) for a, b in zip(higher, derivative_chain(triton, x, y, w)))


@pytest.mark.parametrize(
    "mode,width,dtype,combine",
    (
        ("uvu", 32, torch.float32, True),
        ("uvu", 32, torch.float64, True),
        ("uvu", 64, torch.float32, True),
        ("uvu", 64, torch.float64, False),
        ("uvw", 16, torch.float32, False),
    ),
)
def test_gpu_unshared_warmed_batch_uses_one_launch_per_partial(monkeypatch, mode, width, dtype, combine):
    from te3nn.kernels.backends.triton import tp_launch, tp_ops

    harmonics = o3.Irreps.spherical_harmonics(2)
    features = o3.Irreps([(width, ir) for _, ir in harmonics])
    mid, paths = [], []
    for i, (_, a) in enumerate(features):
        for j, (_, b) in enumerate(harmonics):
            for k, (_, c) in enumerate(features):
                if c in a * b:
                    paths.append((i, j, len(mid) if mode == "uvu" else k, mode, True))
                    mid.append((width, c))
    output = o3.Irreps(mid) if mode == "uvu" else features
    with default_dtype(dtype):
        ref, tp = (
            o3.TensorProduct(
                features, harmonics, output, paths, internal_weights=False, shared_weights=False, backend=b
            ).cuda()
            for b in ("codegen", "triton")
        )
    args = tuple(value.requires_grad_() for value in make_inputs(ref, dtype, DEVICE, batch=4096))
    cotangent = args[0].new_ones(4096, output.dim)

    def forward_and_adjoint(module):
        out = module(*args)
        return out, *torch.autograd.grad(out, args, cotangent)

    reference = forward_and_adjoint(ref)
    # Packed BCD is the control group. It must match the four separate partial kernels bit-for-bit.
    monkeypatch.setattr(tp_ops, "_MERGE_BACKWARD", False)
    previous = forward_and_adjoint(tp)
    original = tp_launch._launch
    names = []

    def record(kernel, *args, **kwargs):
        name = kernel.__name__
        names.append("uvu_backward" if name.startswith("te3nn_tp_uvu_backward_") else name.split("_")[2])
        return original(kernel, *args, **kwargs)

    _observe_bound_forward(monkeypatch, tp_launch, lambda weight: names.append("a"))
    monkeypatch.setattr(tp_launch, "_launch", record)
    observed = forward_and_adjoint(tp)
    assert sorted(names) == ["a", "b", "c", "d"]
    assert tp.last_impl == "triton"
    check_derivatives(reference, observed, dtype)
    assert all(torch.equal(a, b) for a, b in zip(previous, observed))

    # This control compares the packed b/c/d schedules with their separate, bit-identical kernels.
    monkeypatch.setattr(tp_launch, "_UVU_FUSED_BACKWARD", "0")
    monkeypatch.setattr(tp_ops, "_MERGE_BACKWARD", True)
    forward_and_adjoint(tp)
    names.clear()
    merged = forward_and_adjoint(tp)
    if combine:
        assert names == ["a", "bcd"]
    else:
        assert sorted(names) == ["a", "b", "c", "d"]
    assert all(torch.equal(a, b) for a, b in zip(previous, merged))
    names.clear()
    out = tp(args[0], args[1].detach(), args[2].detach())
    (dx,) = torch.autograd.grad(out, args[:1], cotangent)
    assert names == ["a", "b"]
    assert torch.equal(dx, previous[1])

    if mode == "uvu" and width == 64 and dtype == torch.float64:
        # The default fused UVU winner is compared to codegen tolerance, then
        # checked for exact repeat bytes separately from the packed BCD control.
        monkeypatch.setattr(tp_launch, "_UVU_FUSED_BACKWARD", "auto")
        fused = tp_launch.arch.device_tile_class(args[0].device) in ("sm_89", "sm_90", "sm_120")
        names.clear()
        automatic = forward_and_adjoint(tp)
        if fused:
            assert names == ["a", "uvu_backward"]
        else:
            assert sorted(names) == ["a", "b", "c", "d"]
        check_derivatives(reference, automatic, dtype)
        assert all(torch.equal(a, b) for a, b in zip(automatic, forward_and_adjoint(tp)))


def test_gpu_higher_adjoint_reuses_one_native_weight_allocation(monkeypatch):
    from te3nn.kernels.backends.triton import tp_launch

    ref, tp = make_products("uvu", False, torch.float64, DEVICE)
    operands = tuple(value.requires_grad_() for value in make_inputs(ref, torch.float64, DEVICE))
    expected = derivative_chain(ref, *operands)
    original = tp_launch.run
    calls = []

    def record(op, *args, **kwargs):
        out = original(op, *args, **kwargs)
        if op == "d":
            calls.append((kwargs.get("output") is not None, out.data_ptr()))
        return out

    monkeypatch.setattr(tp_launch, "run", record)
    actual = derivative_chain(tp, *operands)
    check_derivatives(expected, actual, torch.float64)
    first, *rest = calls
    assert not first[0] and any(reused for reused, _ in rest)
    pointer = None
    for reused, current in calls:
        if reused:
            assert pointer == current
        pointer = current


def test_gpu_compile_and_export_keep_native_operator(tmp_path):
    _, triton = make_products("uvw", True, torch.float32, DEVICE)
    args = make_inputs(triton, torch.float32, DEVICE)
    forward = triton(*args)
    exported = torch.export.export(triton, args, strict=True)
    assert any(str(node.target) == "te3nn.tp_triton.default" for node in exported.graph.nodes)
    # Loading the serialized operator must reconstruct the numerical problem from the operator arguments.
    path = tmp_path / "standalone.pt2"
    torch.export.save(exported, path)
    assert torch.equal(torch.export.load(path).module()(*args), forward)

    def first_derivatives(module, inputs):
        inputs = tuple(x.detach().requires_grad_() for x in inputs)
        out = module(*inputs)
        return out.detach(), *torch.autograd.grad(out.square().sum(), inputs)

    compiled = torch.compile(triton, fullgraph=True)
    check_derivatives(first_derivatives(triton, args), first_derivatives(compiled, args), torch.float32)


def test_wide_shared_uvw_fits_rtx_shared_memory():
    """Dense lmax=3 paths with two or more K tiles previously exceeded the RTX per-block limit."""
    harmonics = o3.Irreps.spherical_harmonics(3)
    features = o3.Irreps([(64, ir) for _, ir in harmonics])
    paths = [
        (i, j, k, "uvw", True)
        for i, (_, a) in enumerate(features)
        for j, (_, b) in enumerate(harmonics)
        for k, (_, c) in enumerate(features)
        if c in a * b
    ]
    with default_dtype(torch.float32):
        ref, tp = (
            o3.TensorProduct(
                features, harmonics, features, paths, internal_weights=False, shared_weights=True, backend=b
            ).cuda()
            for b in ("codegen", "triton")
        )
    x, y, w = make_inputs(ref, torch.float32, DEVICE, batch=33)
    x.requires_grad_()
    a, b = ref(x, y, w), tp(x, y, w)
    torch.testing.assert_close(a, b, **TOLERANCES[torch.float32])
    torch.testing.assert_close(
        torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0], **TOLERANCES[torch.float32]
    )
    assert tp.last_impl == "triton"

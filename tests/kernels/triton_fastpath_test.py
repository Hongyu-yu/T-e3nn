"""The eager fast path of the Triton operators (`te3nn.kernels.backends.triton.ops`): autograd Functions that run the
operator implementations directly instead of going through the `torch.library` dispatch. On CPU the implementations
evaluate the folded kernels, so the fast and the triton_op paths are compared bitwise through
the force chain (derivatives of order 1-3); which path a call takes is observed by counting the ``torch.ops.te3nn``
operator calls. Tracing (torch.compile, make_fx, fake tensors), dispatch and ``__torch_function__`` modes, functorch
transforms, ``torch.jit.trace`` and tensor subclasses keep the triton_op path. Under the Triton interpreter the same
comparison runs the kernels (``_triton_interpret_checks.py``: ``fast_path_bitwise``). GPU tests cover CUDA Graph capture
and the independent backward streams in addition to the checks in ``triton_gpu_test.py``.
Skipped without triton.
"""
import importlib.util
from types import SimpleNamespace

import pytest
import torch

if importlib.util.find_spec("triton") is None:
    pytest.skip("triton is not installed", allow_module_level=True)

from te3nn.kernels import Graph  # noqa: E402
from te3nn.kernels.backends import triton as tbackend  # noqa: E402
from te3nn.kernels.backends.triton import eager, launch  # noqa: E402
from te3nn.o3._tensor_product._conv import TensorProductConv  # noqa: E402

from _problems import default_dtype, derivative_chain, spingnn_soc_tps  # noqa: E402

pytestmark = pytest.mark.skipif(not tbackend.is_available(), reason="the triton backend needs torch.library.triton_op")

OPS = ("sform_a_triton", "sform_b_triton", "sform_c_triton", "sform_d_triton", "sform_cd_triton")


def _float64_only():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("covers float32 and float64 itself (runs in the float64 session)")


def _tops():
    from te3nn.kernels.backends.triton import ops

    return ops


class _Counting:
    def __init__(self, name, op, calls):
        self.name, self.op, self.calls = name, op, calls

    def __call__(self, *args, **kwargs):
        self.calls.append(self.name)
        return self.op(*args, **kwargs)

    def __getattr__(self, attribute):
        return getattr(self.op, attribute)


@pytest.fixture
def op_calls(monkeypatch):
    """Records the ``torch.ops.te3nn.sform_*_triton`` calls (the triton_op path); the convolution takes the operator
    path on CPU (its implementations evaluate the folded kernels)."""
    _tops()
    calls = []
    for name in OPS:
        monkeypatch.setattr(torch.ops.te3nn, name, _Counting(name, getattr(torch.ops.te3nn, name), calls))
    monkeypatch.setattr(launch, "impl_reason", lambda device, ir=None: ("triton", ""))  # the runner: operators
    monkeypatch.setattr(launch, "impl_for", lambda device, ir=None: "folded")  # the operators: folded kernels
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    yield calls
    _tops().set_fast_path(True)


_CONVS = {}


def _conv(dtype, layer=1):
    if (dtype, layer) not in _CONVS:
        f_in, edge, mid, ins = spingnn_soc_tps(num_features=2, lmax=1)[layer]
        with default_dtype(dtype):
            _CONVS[dtype, layer] = TensorProductConv(f_in, edge, mid, ins, backend="triton", edge_scale=0.39)
    return _CONVS[dtype, layer]


def _inputs(conv, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src = torch.tensor([0, 3, 1, 1, 2, 0, 3, 2])
    dst = torch.tensor([1, 1, 0, 2, 3, 3, 1, 1])
    x = torch.randn(4, conv.irreps_in1.dim, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(8, conv.irreps_in2.dim, generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn(8, conv.weight_numel, generator=gen, dtype=torch.float64).to(dtype)
    return x, y, w, src, dst


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fast_path_equals_triton_op(op_calls, dtype):
    """Forward and the derivatives of order 1-3 of the force chain are bitwise those of the triton_op path; eager calls
    never enter the dispatcher, and with the fast path off every operator call does."""
    _float64_only()
    tops = _tops()
    conv = _conv(dtype)
    x, y, w, src, dst = _inputs(conv, dtype)
    results = {}
    for fast in (True, False):
        tops.set_fast_path(fast)
        op_calls.clear()
        results[fast] = derivative_chain(lambda a, b, c: conv(a, b, c, src, dst), x, y, w)
        assert conv.last_impl == "triton"
        if fast:
            assert op_calls == []
        else:
            assert {"sform_a_triton", "sform_b_triton", "sform_cd_triton"} <= set(op_calls), op_calls
    assert all(a.dtype == dtype and torch.equal(a, b) for a, b in zip(results[True], results[False]))


def test_fast_path_autograd(op_calls, monkeypatch):
    """The fast path records the operators' closure (same backward calls for every ``requires_grad`` pattern as the
    triton_op path, ``needs_input_grad`` respected), records nothing without grad and under no_grad / inference mode,
    and runs plain implementations then."""
    _float64_only()
    tops = _tops()
    conv = _conv(torch.float64)
    x, y, w, src, dst = _inputs(conv, torch.float64, seed=1)
    trace = []
    for name in ("run_a", "run_b", "run_cd"):  # the implementation calls (any path), with their C / D switches
        real = getattr(launch, name)

        def recorder(*args, _name=name, _real=real, **kwargs):
            trace.append((_name, kwargs.get("compute_dy"), kwargs.get("compute_dw")))
            return _real(*args, **kwargs)

        monkeypatch.setattr(launch, name, recorder)
    monkeypatch.setattr(launch, "impl_for", lambda device, ir=None: "triton")  # reach run_*: launches are mocked
    import triton.runtime.jit as tjit

    monkeypatch.setattr(tjit.JITFunction, "run", lambda self, *args, **kwargs: None)
    sequences = {}
    for fast in (True, False):
        tops.set_fast_path(fast)
        for requires in ((True, True, True), (False, True, False), (False, False, True), (True, False, False)):
            trace.clear()
            inputs = [t.detach().requires_grad_(r) for t, r in zip((x, y, w), requires)]
            out = conv(*inputs, src, dst)
            wrt = [t for t, r in zip(inputs, requires) if r]
            grads = torch.autograd.grad(out.square().sum(), wrt, create_graph=True)
            torch.autograd.grad(sum(g.square().sum() for g in grads), wrt, allow_unused=True)
            sequences[fast, requires] = list(trace)
            if fast:
                assert type(out.grad_fn).__name__ == "_FastABackward", type(out.grad_fn)
    for requires in ((True, True, True), (False, True, False), (False, False, True), (True, False, False)):
        assert sequences[True, requires] == sequences[False, requires], requires
    assert sequences[True, (False, True, False)][:2] == [("run_a", None, None), ("run_cd", True, False)]
    tops.set_fast_path(True)
    op_calls.clear()
    assert conv(x, y, w, src, dst).grad_fn is None  # nothing requires grad: no Function, no graph
    xs = x.detach().requires_grad_(True)
    with torch.no_grad():
        assert conv(xs, y, w, src, dst).grad_fn is None
    with torch.inference_mode():
        assert conv(xs, y, w, src, dst).grad_fn is None
    assert op_calls == []


def test_tracing_and_modes_take_the_triton_op_path(op_calls):
    """Anything that may trace or intercept a call keeps the triton_op path: dispatch modes (FlopCounterMode, a
    pass-through mode, fake tensors), ``__torch_function__`` modes, make_fx, functorch transforms, torch.jit.trace,
    torch.compile (the captured graph calls ``te3nn.sform_a_triton``) and tensor subclasses."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    _float64_only()
    tops = _tops()
    conv = _conv(torch.float64)
    x, y, w, src, dst = _inputs(conv, torch.float64, seed=2)
    graph = Graph(src, dst, 4)
    gt = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    key = conv._runner.problem
    expected = tops.sform_a(x, y, w, *gt, 4, key)
    assert op_calls == []

    class PassThrough(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    class FunctionPassThrough(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    for mode in (FlopCounterMode(display=False), PassThrough(), FunctionPassThrough()):
        op_calls.clear()
        with mode:
            got = tops.sform_a(x, y, w, *gt, 4, key)
        # (under a __torch_function__ mode torch re-enters the operator through its namespace: counted twice)
        assert op_calls and set(op_calls) == {"sform_a_triton"}, type(mode).__name__
        assert torch.equal(got, expected)
    op_calls.clear()
    with FakeTensorMode(allow_non_fake_inputs=True) as fake:
        out = tops.sform_a(fake.from_tensor(x), y, w, *gt, 4, key)
    assert op_calls == ["sform_a_triton"] and out.shape == expected.shape
    op_calls.clear()
    traced = make_fx(lambda a, b, c: tops.sform_a(a, b, c, *gt, 4, key))(x, y, w)
    assert "sform_a_triton" in traced.code and op_calls
    op_calls.clear()
    batched = torch.func.vmap(lambda a: tops.sform_a(a, y, w, *gt, 4, key))(x[None])  # functorch: torch's vmap fallback
    assert op_calls and set(op_calls) == {"sform_a_triton"} and torch.equal(batched[0], expected)
    op_calls.clear()
    jit = torch.jit.trace(lambda a, b, c: tops.sform_a(a, b, c, *gt, 4, key), (x, y, w), check_trace=False)
    assert "te3nn::sform_a_triton" in str(jit.graph) and torch.equal(jit(x, y, w), expected)
    assert op_calls
    sub = torch.Tensor._make_subclass(type("Sub", (torch.Tensor,), {}), x)
    assert not tops._eager((sub, y, w)) and tops._eager((x, y, w))
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        return gm.forward

    torch._dynamo.reset()
    try:
        op_calls.clear()
        compiled = torch.compile(lambda a, b, c: tops.sform_a(a, b, c, *gt, 4, key), backend=backend, fullgraph=True)
        assert torch.equal(compiled(x, y, w), expected)
        assert len(graphs) == 1 and "sform_a_triton" in graphs[0]
    finally:
        torch._dynamo.reset()


def test_fast_path_switch_and_profiler(op_calls):
    """``set_fast_path(False)`` restores the dispatcher route; with the profiler on, a fast call is recorded under the
    operator's name (as the dispatcher records it)."""
    from torch.profiler import ProfilerActivity, profile

    _float64_only()
    tops = _tops()
    conv = _conv(torch.float64)
    x, y, w, src, dst = _inputs(conv, torch.float64, seed=3)
    assert tops.fast_path_enabled()
    tops.set_fast_path(False)
    assert not tops.fast_path_enabled()
    conv(x, y, w, src, dst)
    assert op_calls == ["sform_a_triton"]
    tops.set_fast_path(True)
    op_calls.clear()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        conv(x, y, w, src, dst)
    assert op_calls == [] and "te3nn::sform_a_triton" in {event.name for event in prof.events()}


def _batched_jacobians(conv, x, y, w, src, dst):
    """``d out / d x`` rows by a loop, by ``is_grads_batched=True`` and by ``jacobian(vectorize=True)`` (legacy vmap:
    batched gradients reach the operators' backward)."""
    xs = x.detach().requires_grad_(True)
    out = conv(xs, y, w, src, dst)
    eye = torch.eye(out.numel(), dtype=out.dtype).reshape(out.numel(), *out.shape)[:6]
    loop = torch.stack([torch.autograd.grad(out, xs, e, retain_graph=True)[0] for e in eye])
    batched = torch.autograd.grad(out, xs, eye, is_grads_batched=True)[0]
    f = lambda a: conv(a, y, w, src, dst)  # noqa: E731
    vectorized = torch.autograd.functional.jacobian(f, x, vectorize=True)
    plain = torch.autograd.functional.jacobian(f, x, vectorize=False)
    return loop, batched, vectorized, plain


def test_batched_gradients_keep_the_dispatcher(op_calls):
    """Legacy-vmap gradients (``is_grads_batched=True``, ``jacobian(vectorize=True)``) equal the loop with the fast path
    on and off; wrapped tensors (legacy batched, functorch wrappers that escaped their transform) are not plain."""
    _float64_only()
    tops = _tops()
    conv = _conv(torch.float64)
    x, y, w, src, dst = _inputs(conv, torch.float64, seed=4)
    for fast in (True, False):
        tops.set_fast_path(fast)
        loop, batched, vectorized, plain = _batched_jacobians(conv, x, y, w, src, dst)
        assert torch.allclose(batched, loop, rtol=1e-12, atol=1e-12), fast
        assert torch.allclose(vectorized, plain, rtol=1e-12, atol=1e-12), fast
    tops.set_fast_path(True)
    seen = []
    a = torch.ones(3, dtype=torch.float64, requires_grad=True)
    out = a * 2
    out.register_hook(lambda g: seen.append(launch.plain_eager((g,))) or g)
    torch.autograd.grad(out, a, torch.eye(3, dtype=torch.float64), is_grads_batched=True)
    assert seen == [False]
    escaped = []
    torch.func.vmap(lambda t: escaped.append(t) or t)(torch.ones(2, 2))
    assert type(escaped[0]) is torch.Tensor and not launch.plain_eager((escaped[0],))
    assert launch.plain_eager((a.detach(),)) and launch.plain_eager((a.detach(), src), 1)


def _cuda_convolution():
    _float64_only()
    if not torch.cuda.is_available() or launch.impl_for(torch.device("cuda", torch.cuda.current_device())) != "triton":
        pytest.skip("requires native Triton CUDA kernels")
    spec = spingnn_soc_tps(num_features=16, lmax=1)[1]
    conv = TensorProductConv(*spec, backend="triton", edge_scale=0.39)
    return conv.to("cuda"), tuple(t.cuda() for t in _inputs(conv, torch.float64))


def test_backward_stream_policy(monkeypatch):
    tops = _tops()
    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    assert tops._stream_policy() is False
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "auto")
    assert tops._stream_policy() is None
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "1")
    assert tops._stream_policy() is True
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    assert tops._stream_policy() is False
    for mode, expected in ((None, (False, False, True)), (True, (False, True, True)), (False, (False, False, False))):
        monkeypatch.setattr(tops, "_BACKWARD_STREAMS", mode)
        assert tuple(tops._overlap_allowed(edges) for edges in (0, 8191, 8192)) == expected


def test_prepared_launcher_native_call_abi():
    calls = []
    runtime = SimpleNamespace(launch_enter_hook=None, launch_exit_hook=None)
    launcher = SimpleNamespace(
        launch=lambda *args: calls.append(args),
        global_scratch_size=0,
        profile_scratch_size=0,
        launch_cooperative_grid=False,
        launch_pdl=True,
    )
    compiled = SimpleNamespace(
        run=launcher,
        function=51,
        packed_metadata=(2, 1, 512),
        src=SimpleNamespace(fn=SimpleNamespace(launch_metadata=None)),
    )
    direct = eager._bind_direct(compiled, (3, 2, 1), runtime)
    assert direct((16, 64, 128), 7)
    assert calls == [(3, 2, 1, 7, 51, False, True, None, None, (2, 1, 512), None, None, None, 16, 64, 128)]
    runtime.launch_enter_hook = lambda metadata: None
    assert not direct((16, 64, 128), 7) and len(calls) == 1
    launcher.profile_scratch_size = 32
    assert eager._bind_direct(compiled, (3, 2, 1), runtime) is None


@pytest.mark.parametrize("use_direct", (False, True))
def test_prepared_launcher_forwards_live_accumulation(monkeypatch, use_direct):
    grid = (2,)
    chunk0, chunk1 = torch.tensor([2.0, 3.0]), torch.tensor([-1.0, 4.0])
    out = torch.empty_like(chunk0)
    tensors = {tensor.data_ptr(): tensor for tensor in (chunk0, chunk1, out)}
    jit_calls, launcher_calls = [], []
    runtime = SimpleNamespace(debug=False)
    knobs = SimpleNamespace(runtime=runtime, compilation=SimpleNamespace(instrumentation_mode=""))

    def accumulate(chunk, out, multiplier, flag, scale):
        value = chunk * multiplier * scale
        if flag:
            out.add_(value)
        else:
            out.copy_(value)

    def runner(chunk, out, multiplier, flag, scale, *, stream):
        launcher_calls.append(("runner", flag))
        accumulate(chunk, out, multiplier, flag, scale)

    def direct(args, stream):
        chunk_ptr, out_ptr, multiplier, flag, scale = args
        launcher_calls.append(("direct", flag))
        accumulate(tensors[chunk_ptr], tensors[out_ptr], multiplier, flag, scale)
        return True

    class Compiled:
        def __getitem__(self, padded_grid):
            assert padded_grid == (2, 1, 1)
            return runner

    def run(chunk, out, multiplier, flag, *, grid, warmup, SCALE, num_warps):
        jit_calls.append((multiplier, flag))
        accumulate(chunk, out, multiplier, flag, SCALE)
        return Compiled()

    kernel = SimpleNamespace(
        arg_names=["chunk", "out", "multiplier", "acc_out", "SCALE"],
        do_not_specialize=["acc_out"] if use_direct else [3],
        pre_run_hooks=[],
        run=run,
    )
    monkeypatch.setattr(eager, "_bind_direct", lambda *args: direct)
    prepared = eager.CompiledLaunch(kernel, {"SCALE": 2}, 1, knobs, use_direct)
    prepared(grid, (chunk0, out, 3, 0), ((chunk0.data_ptr(), out.data_ptr()), 7))
    prepared(grid, (chunk1, out, 3, 1), ((chunk1.data_ptr(), out.data_ptr()), 7))
    assert torch.equal(out, 6 * (chunk0 + chunk1))
    assert launcher_calls == [("direct" if use_direct else "runner", 1)]
    assert jit_calls == [(3, 0)] and set(prepared.runners) == {(grid, (3,))}

    prepared(grid, (chunk0, out, 4, 0))
    assert torch.equal(out, 8 * chunk0)
    assert jit_calls == [(3, 0), (4, 0)] and set(prepared.runners) == {(grid, (3,)), (grid, (4,))}


def test_cuda_prepared_launch_preserves_dynamic_triton_hooks(monkeypatch):
    from triton import knobs

    conv, (x, y, w, src, dst) = _cuda_convolution()
    graph = Graph(src, dst, x.shape[0])
    expected = conv(x, y, w, graph=graph)
    bound = []
    original = eager._bind_direct

    def bind(*args):
        direct = original(*args)

        def observe(args, stream):
            handled = direct(args, stream)
            bound.append(handled)
            return handled

        return None if direct is None else observe

    # Resolve on a distinct grid to force creation of a new bound launcher after installing the observer.
    monkeypatch.setattr(eager, "_bind_direct", bind)
    wider_x = torch.cat((x, x[:1]))
    wider_graph = Graph(src, dst, wider_x.shape[0])
    conv(wider_x, y, w, graph=wider_graph)
    new = conv(wider_x, y, w, graph=wider_graph)
    assert torch.equal(new[: x.shape[0]], expected)
    if not bound:
        pytest.skip("native Triton launcher ABI not installed")
    assert all(bound)
    calls = []

    def hook(metadata):
        calls.append(metadata.get()["name"])

    knobs.runtime.launch_enter_hook.add(hook)
    try:
        observed = conv(wider_x, y, w, graph=wider_graph)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook)
    assert torch.equal(observed, new)
    assert len(calls) > 0 and all(name.startswith("sform_") for name in calls)
    assert bound[-len(calls) :] == [False] * len(calls)

    # An unaligned contiguous view needs Triton's ordinary pointer specialization.
    x_unaligned = torch.empty(wider_x.numel() + 1, dtype=wider_x.dtype, device=x.device)[1:].view_as(wider_x)
    x_unaligned.copy_(wider_x)
    bound.clear()
    assert x_unaligned.data_ptr() % 16 != 0
    assert torch.equal(conv(x_unaligned, y, w, graph=wider_graph), new)
    assert not bound


def test_cuda_backward_streams_are_deterministic_through_third_order(monkeypatch):
    conv, (x, y, w, src, dst) = _cuda_convolution()
    tops, observed = _tops(), []
    for name in ("sform_b", "sform_c", "sform_cd"):
        original = getattr(tops, name)

        def observe(*args, _name=name, _original=original):
            observed.append((_name, torch.cuda.current_stream(x.device).cuda_stream))
            return _original(*args)

        monkeypatch.setattr(tops, name, observe)

    default = torch.cuda.current_stream(x.device)
    primary = torch.cuda.Stream(device=x.device)
    primary.wait_stream(default)
    with torch.cuda.stream(primary):
        graph = Graph(src, dst, x.shape[0])
        monkeypatch.setattr(tops, "_BACKWARD_STREAMS", False)
        reference = derivative_chain(lambda a, b, c: conv(a, b, c, graph=graph), x, y, w)
        reference_repeat = derivative_chain(lambda a, b, c: conv(a, b, c, graph=graph), x, y, w)
        assert all(stream == primary.cuda_stream for _, stream in observed)
        observed.clear()
        monkeypatch.setattr(tops, "_BACKWARD_STREAMS", True)
        scheduled = Graph(src, dst, x.shape[0], schedule_by_degree=True)
        actual = derivative_chain(lambda a, b, c: conv(a, b, c, graph=scheduled), x, y, w)
        actual_repeat = derivative_chain(lambda a, b, c: conv(a, b, c, graph=scheduled), x, y, w)
    default.wait_stream(primary)
    assert observed[0] == ("sform_b", primary.cuda_stream)
    side = tops._edge_stream(x.device).cuda_stream
    assert ("sform_c", side) in observed and ("sform_cd", side) in observed
    for got, want, got_repeat, want_repeat in zip(actual, reference, actual_repeat, reference_repeat):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-10)
        assert torch.equal(got.contiguous().view(torch.uint8), got_repeat.contiguous().view(torch.uint8))
        assert torch.equal(want.contiguous().view(torch.uint8), want_repeat.contiguous().view(torch.uint8))


def test_cuda_graph_captures_warmed_raw_edge_api_and_backward(monkeypatch):
    conv, (x, y, w, src, dst) = _cuda_convolution()
    tops = _tops()
    monkeypatch.setattr(tops, "_BACKWARD_STREAMS", True)
    variables = tuple(t.requires_grad_(True) for t in (x, y, w))

    def step():
        out = conv(*variables, src, dst)
        grads = torch.autograd.grad(out.tanh().sum(), variables)
        # Keeping a warmup graph alive also keeps its leaf accumulators tied to the warmup stream.
        return out.detach(), *grads

    reference = step()

    def no_side_stream(device):
        pytest.fail(f"a captured backward requested the secondary stream on {device}")

    captured = torch.cuda.CUDAGraph()
    with monkeypatch.context() as capture:
        capture.setattr(tops, "_edge_stream", no_side_stream)
        with torch.cuda.graph(captured):
            actual = step()
    with torch.no_grad():
        # Replay must still own the CSR allocations after the ordinary cache replaces this graph.
        conv(*variables, src.roll(1), dst)
    captured.replay()
    assert all(torch.equal(a, b) for a, b in zip(actual, reference))


def test_cuda_raw_graph_cache_is_local_to_its_construction_stream():
    conv, (x, y, w, src, dst) = _cuda_convolution()
    default = torch.cuda.current_stream(x.device)
    first, second = torch.cuda.Stream(device=x.device), torch.cuda.Stream(device=x.device)
    first.wait_stream(default)
    second.wait_stream(default)
    with torch.cuda.stream(first):
        expected = conv(x, y, w, src, dst)
        cache = conv._runner._implicit_graph
        conv(x, y, w, src, dst)
        assert conv._runner._implicit_graph is cache
    with torch.cuda.stream(second):
        actual = conv(x, y, w, src, dst)
        switched = conv._runner._implicit_graph
        assert switched[0] == second.cuda_stream and switched[1] is not cache[1]
    default.wait_stream(first)
    default.wait_stream(second)
    assert torch.equal(actual, expected)


def test_bound_static_a_uses_live_addresses_and_stream(monkeypatch):
    grid, scalars = (3, 2, 1), (4, 8, 0)
    observed, slow = [], []
    stream = [71]
    monkeypatch.setattr(eager, "_RAW_STREAM", lambda device: stream[0])

    def direct(args, current):
        observed.append((args, current))
        return True

    class Recorder(eager.CompiledLaunch):
        def __call__(self, grid, args, state=None):
            slow.append(state)
            self.runners[grid, scalars[:-1]] = (None, direct)

    kernel = SimpleNamespace(pre_run_hooks=[], arg_names=[f"tensor{i}" for i in range(9)] + ["A", "B", "acc_out", "C"])
    kernel.do_not_specialize = ["acc_out"]
    knobs = SimpleNamespace(runtime=SimpleNamespace(debug=False), compilation=SimpleNamespace(instrumentation_mode=""))
    prepared = Recorder(kernel, {}, 4, knobs, True)
    prepared.constexprs = (16,)
    submit = prepared.bind_static_a(grid, scalars, torch.device("cuda", 0))
    inputs = tuple(torch.empty(8) for _ in range(7))
    submit(*inputs)
    new = (torch.empty(8),) + inputs[1:]
    stream[0] = 82
    submit(*new)
    pointers = tuple(t.data_ptr() for t in new)
    assert observed == [(pointers + (pointers[4], pointers[0]) + scalars + (16,), 82)]
    submit(new[0][1:], *new[1:])
    assert len(observed) == 1 and slow[-1] is None
    kernel.pre_run_hooks.append(object())
    submit(*inputs)
    assert len(observed) == 1 and len(slow) == 3


def test_bind_a_observes_environment_edits(monkeypatch):
    from te3nn.kernels.backends.triton import tune

    runner = _conv(torch.get_default_dtype())._runner
    args = torch.device("cpu"), torch.get_default_dtype(), 8, 4, False
    monkeypatch.setenv(tune.MODE_ENV, "0")
    before = runner._bind_a(*args)
    assert runner._bind_a(*args) is before
    monkeypatch.setenv(tune.DIR_ENV, "/unused-while-tuning-is-off")
    assert runner._bind_a(*args) is not before

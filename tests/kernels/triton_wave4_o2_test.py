"""Factored double adjoints, deterministic CUDA scheduling, and fallback parity."""

import ctypes
import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import product
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from te3nn.kernels import Graph, ops as folded
from te3nn.kernels.backends.triton import eager, launch, ops, static_bcd2
from te3nn.o3 import DecoupledTensorProduct, TensorProductConv

from triton_wave2_static_test import _plan
from triton_wave4_bcd_test import _inputs, _observe_launches


pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")
_A3, _BCD2 = "sform_a3_", "sform_bcd2_"
_ALL = (True, True, True)


def _masks(width):
    return tuple(mask for mask in product((False, True), repeat=width) if any(mask))


def _select(values, mask):
    return tuple(value for value, selected in zip(values, mask) if selected)


def _problem(soc=False):
    if soc:
        irreps = ("32x1eo + 33x1eo", "1eo + 1eo", "32x1ee + 33x1ee + 32x0ee")
    else:
        irreps = ("32x1o + 33x1o", "1o + 1o", "32x1e + 33x1e + 32x0e")
    # Both source blocks contribute to dy. Multiple paths also write the same
    # destination pack in A3, with distinct coefficients.
    return (
        *irreps,
        [
            (0, 0, 0, "uvu", True, 1.0),
            (0, 1, 0, "uvu", True, 0.5),
            (1, 0, 1, "uvu", True, 1.0),
            (1, 1, 1, "uvu", True, 2.0),
        ],
    )


def _case(device, *, nodes=5, edgeless=False, soc=False, need_src=True):
    plan = _plan(_problem(soc))
    ir = plan.ir
    config = launch.TritonConfig(arch="sm_120")
    meta = (nodes, ir.problem, launch._make_variant(plan, config))
    src = torch.tensor([] if edgeless else [2, 0, 2, 0, 1, 2], dtype=torch.int64, device=device)
    dst = torch.tensor([] if edgeless else [1, 2, 1, 1, 2, 0], dtype=torch.int64, device=device)
    graph = Graph(src, dst, nodes, schedule_by_degree=True)._triton_tensors(need_src)
    x, y, w, g = (value.to(device) for value in _inputs(ir, nodes, src.numel(), scale=8))
    return plan, graph, meta, (g, x, y, w)


def _native(values, graph, meta):
    return ops.sform_a(*values, *graph, *meta)


def _reference(values, graph, meta):
    return folded.sform_a(*values, *graph[:2], *meta[:2], impl="function")


def _cuda_device():
    if launch.interpret_mode() or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires native sm_120 CUDA kernels")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(params=("interpreter", "cuda"))
def device(request, monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    if request.param == "cuda":
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        return _cuda_device()
    if not launch.interpret_mode():
        pytest.skip("requires TRITON_INTERPRET=1")
    return torch.device("cpu")


def _close(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        if want is None:
            assert got is None
        else:
            rtol, atol = (2e-5, 3e-6) if want.dtype == torch.float32 else (1e-9, 1e-10)
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


def _double_adjoint(first, wrt, cotangents, **kwargs):
    have = tuple(value is not None for value in cotangents)
    return torch.autograd.grad(_select(first, have), wrt, _select(cotangents, have), allow_unused=True, **kwargs)


@pytest.mark.parametrize("have", _masks(3), ids=["".join(_select("xyw", mask)) for mask in _masks(3)])
def test_adjoint_masks_and_outputs(device, have, monkeypatch):
    plan, graph, meta, values = _case(device)
    assert static_bcd2.eligible(plan)
    assert all(not value.is_contiguous() for value in values)
    cotangents = tuple(value.cos() if active else None for value, active in zip(values[1:], have))
    g, x, y, w = (value.detach().requires_grad_() for value in values)
    grads = torch.autograd.grad(_reference((x, y, w), graph, meta), (x, y, w), g, create_graph=True)
    expected = _double_adjoint(grads, (g, x, y, w), cotangents)

    calls = _observe_launches(monkeypatch) if device.type == "cpu" else None
    submissions = []
    run_o2 = launch.run_o2

    def observe(inputs, graph, meta, needs, **kwargs):
        result = run_o2(inputs, graph, meta, needs, **kwargs)
        submissions.append((tuple(value is not None for value in inputs[4:]), needs, result is not None))
        return result

    monkeypatch.setattr(launch, "run_o2", observe)
    for requested in _masks(4):
        leaves = tuple(value.detach().requires_grad_(need) for value, need in zip(values, requested))
        # Use the same backward closure as the public operator, with independent
        # control of the requested outputs and the active first adjoints.
        grads = ops._FastBackwardA.apply(_ALL, False, *leaves, *graph, *meta)
        if calls is not None:
            calls.clear()
        submissions.clear()
        actual = _double_adjoint(grads, _select(leaves, requested), cotangents)
        _close(actual, _select(expected, requested))
        needs = tuple(need and value is not None for need, value in zip(requested, expected))
        if any(needs):
            # A cotangent only contributes to derivatives of the other slots.
            used = tuple(active and any(needs[:slot] + needs[slot + 1 :]) for slot, active in enumerate(have, 1))
            assert submissions == [(used, needs, True)]
        if calls is not None:
            names = [name for name, _, _ in calls]
            assert sum(name.startswith(_A3) for name in names) == int(needs[0])
            assert sum(name.startswith(_BCD2) for name in names) == 2 * int(any(needs[1:]))
            assert names.count("sform_reduce_dy") == int(needs[2])


@pytest.mark.parametrize("edge_only", (False, True))
@pytest.mark.parametrize("soc", (False, True), ids=("o3", "soc"))
def test_autograd_through_o3(device, edge_only, soc, monkeypatch):
    plan, graph, meta, (_, x, y, w) = _case(device, soc=soc, need_src=not edge_only)
    # The small SOC shape meets the resource budget, so the routing decision
    # has to reject time-odd irreps independently of shape.
    assert static_bcd2.eligible(plan)
    hits = []
    run_o2 = launch.run_o2

    def observe(*args, **kwargs):
        result = run_o2(*args, **kwargs)
        hits.append(result is not None)
        return result

    monkeypatch.setattr(launch, "run_o2", observe)

    def chain(forward, verify=False):
        values = (x.detach().requires_grad_(not edge_only), y.detach().requires_grad_(), w.detach().requires_grad_())
        wrt = values[1:] if edge_only else values
        out = forward(values, graph, meta)
        first = torch.autograd.grad(out.tanh().sum(), wrt, create_graph=True)
        if verify:
            assert all(type(value.grad_fn).__name__ == "_FastBackwardABackward" for value in first)
        # Leave one first adjoint unused in the full-input case. At o3, leave
        # a different adjoint unused to exercise saved-operand elision.
        objective = sum(value.square().sum() for value in (first[:1] if edge_only else first[::2]))
        second = torch.autograd.grad(objective, wrt, create_graph=True)
        third = torch.autograd.grad(sum(value.square().sum() for value in second[1:]), wrt)
        return (out,) + first + second + third

    actual = chain(_native, verify=not soc)
    expected = chain(_reference)
    assert any(hits) == (not soc)
    _close(actual, expected)


@pytest.mark.parametrize("nodes", (0, 3))
def test_edgeless_adjoint(device, nodes, monkeypatch):
    _, graph, meta, values = _case(device, nodes=nodes, edgeless=True)
    g, x, y, w = (value.detach().requires_grad_() for value in values)
    calls = _observe_launches(monkeypatch)
    forward = _native((x, y, w), graph, meta)
    first = torch.autograd.grad(forward, (x, y, w), g, create_graph=True)
    second = _double_adjoint(first, (g, x, y, w), tuple(torch.ones_like(value) for value in (x, y, w)))
    assert not calls
    for actual, operand in zip(second, (g, x, y, w)):
        torch.testing.assert_close(actual, torch.zeros_like(operand), rtol=0.0, atol=0.0)


def test_nosoc_factorized_autograd_parity(device, monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    tp = DecoupledTensorProduct(
        "2x1e|1e", "1e|1e", "2x1e|1e", [(0, 0, 0, "uvu", True)], shared_weights=False, internal_weights=False
    )
    native = TensorProductConv.from_tensor_product(tp, backend="triton").to(device)
    reference = TensorProductConv.from_tensor_product(tp, backend="folded").to(device)
    graph = Graph(torch.tensor([0, 1], device=device), torch.tensor([1, 0], device=device), 2)
    generator = torch.Generator().manual_seed(175)
    values = tuple(torch.randn(2, d, generator=generator).to(device) / 8 for d in (18, 4, 4, tp.weight_numel))

    def chain(module, dual):
        inputs = tuple(value.detach().requires_grad_() for value in values)
        x, lattice, spin, w = inputs
        y = (lattice, spin) if dual else (lattice[:, 1:, None] * spin[:, None, 1:]).flatten(1)
        out = module(x, y, w, graph=graph)
        first = torch.autograd.grad(out.tanh().sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(value.square().sum() for value in first), inputs, create_graph=True)
        third = torch.autograd.grad(sum(value.square().sum() for value in second), inputs)
        return (out,) + first + second + third

    _close(chain(native, dual=True), chain(reference, dual=False))
    assert native.nosoc_variant == "factorized"


def test_warm_submit_addresses_and_join_order(monkeypatch):
    plan, graph, meta, values = _case(torch.device("cpu"))
    plan = launch.Plan(plan.ir)
    inputs = values + tuple(value.sin() for value in values[1:])
    sequence, submitted, shared = [], {}, []
    primary = SimpleNamespace(cuda_stream=41)
    worker = SimpleNamespace(cuda_stream=73)

    class FakeLaunch:
        bind_operands = eager.CompiledLaunch.bind_operands

        def __init__(self, name):
            self.name = name

        def bind(self, grid, scalars, device, tensor_count):
            def submit(*tensors):
                pytest.fail("a warm call must use the compiled launcher's raw pointer path")

            def raw(pointers, stream):
                assert len(pointers) == tensor_count and grid[0] == meta[0]
                sequence.append((self.name, stream))
                submitted[self.name] = pointers + scalars
                return True

            submit.raw_ready = lambda: True
            submit.raw = raw
            return submit

    def entry(name):
        return launch._Launch(
            kernel=None,
            interpreted=False,
            grid_tail=(1,),
            block_edges=1,
            head=(17,),
            tail=(),
            meta={},
            num_warps=1,
            eager=FakeLaunch(name),
        )

    bcd = tuple(entry(name) for name in ("largest", "middle", "smallest"))
    monkeypatch.setattr(plan, "bcd_enabled", lambda *args: True)
    monkeypatch.setattr(plan, "resolve_a3", lambda *args: entry("a3"))
    monkeypatch.setattr(plan, "resolve_bcd", lambda *args, **kwargs: (bcd, 3, (10, 8, 6)))
    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: primary)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def event(name):
        return SimpleNamespace(
            record=lambda stream: sequence.append((name, "record", stream.cuda_stream)),
            wait=lambda stream: sequence.append((name, "wait", stream.cuda_stream)),
        )

    def state(tensors, device, *, same_device):
        assert same_device
        shared.extend(tensors)
        return tuple(t.data_ptr() for t in tensors), primary.cuda_stream

    def reduce_dy(plan, partial, tracing):
        assert partial is shared[9] and partial.shape == (3,) + tuple(inputs[2].shape)
        sequence.append(("reduce_dy", primary.cuda_stream))
        return partial[0]

    monkeypatch.setattr(eager, "_fork_worker", lambda device: (worker, event("start"), event("done"), Lock()))
    monkeypatch.setattr(eager, "launch_state", state)
    monkeypatch.setattr(launch, "_reduce_cd_dy", reduce_dy)
    hgo, hx, hy, hw = launch.run_o2(inputs, graph, meta, (True,) * 4, plan=plan, interpret=True)
    assert sequence == [
        ("start", "record", 41),
        ("start", "wait", 73),
        ("a3", 73),
        ("smallest", 73),
        ("done", "record", 73),
        ("largest", 41),
        ("middle", 41),
        ("done", "wait", 41),
        ("reduce_dy", 41),
    ]
    g, x, y, w, rx, ry, rw = (t.data_ptr() for t in shared[:7])
    src, dst, dp, dr, sp, sr = (t.data_ptr() for t in graph)
    assert submitted["a3"] == (x, y, w, rx, ry, rw, hgo.data_ptr(), src, dp, dr, src, x, 17, 0)
    bcd_args = (g, x, y, w, rx, ry, rw, hx.data_ptr(), hy.data_ptr(), hw.data_ptr(), dst, sp, sr, graph[0].numel())
    assert all(submitted[name] == bcd_args for name in ("largest", "middle", "smallest"))


def test_cuda_fork_join_storage_and_capture(monkeypatch):
    device = _cuda_device()
    monkeypatch.setattr(eager, "_FORK_WORKERS", {})
    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    caller = torch.cuda.current_stream(device)
    primary = torch.cuda.Stream(device=device)
    primary.wait_stream(caller)
    streams, jit_streams, forked = [], [], []
    bind_direct, jit, fork_join = eager._bind_direct, eager.CompiledLaunch._jit, eager.fork_join

    def bind(compiled, grid, runtime):
        direct = bind_direct(compiled, grid, runtime)
        name = compiled.src.fn.__name__
        if direct is None or not name.startswith((_A3, _BCD2, "sform_reduce_dy")):
            return direct

        def observe(args, stream):
            handled = direct(args, stream)
            if handled:
                streams.append((name, stream, torch.cuda.current_stream(device).cuda_stream))
            return handled

        return observe

    def observe_jit(self, grid, args):
        if self.kernel.fn.__name__.startswith((_A3, _BCD2)):
            jit_streams.append(torch.cuda.current_stream(device).cuda_stream)
        return jit(self, grid, args)

    def observe_fork(*args, **kwargs):
        result = fork_join(*args, **kwargs)
        forked.append(result)
        return result

    def forbid_record_stream(*args, **kwargs):
        pytest.fail("the caller's event wait must protect all worker accesses")

    monkeypatch.setattr(eager, "_bind_direct", bind)
    monkeypatch.setattr(eager.CompiledLaunch, "_jit", observe_jit)
    monkeypatch.setattr(eager, "fork_join", observe_fork)
    monkeypatch.setattr(torch.Tensor, "record_stream", forbid_record_stream)

    with torch.cuda.stream(primary):
        plan, graph, meta, values = _case(device)
        # A fresh plan ensures the first call exercises the cold launch policy.
        plan = launch.Plan(plan.ir)
        monkeypatch.setattr(launch, "get_plan", lambda problem: plan)
        values = tuple(value.contiguous().requires_grad_() for value in values)
        cotangents = tuple(value.cos().contiguous().detach() for value in values[1:])

        def first_step(operands):
            return ops._FastBackwardA.apply(_ALL, False, *operands, *graph, *meta)

        def step(operands):
            first = first_step(operands)
            streams.clear()
            jit_streams.clear()
            forked.clear()
            return _double_adjoint(first, operands, cotangents)

        step(values)
        primary_handle = primary.cuda_stream
        assert jit_streams and set(jit_streams) == {primary_handle}
        assert not any(forked)

        monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
        expected = step(values)
        assert not jit_streams and not any(forked)
        assert streams and all(launched == current == primary_handle for _, launched, current in streams)

        monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS")
        actual = step(values)
        assert forked == [True] and not jit_streams
        worker, _, _, _ = eager._FORK_WORKERS[device]
        assert worker != primary
        assert [stream for name, stream, _ in streams if name.startswith(_A3)] == [worker.cuda_stream]
        assert any(name.startswith(_BCD2) and stream == primary_handle for name, stream, _ in streams)
        assert all(current == primary_handle for _, _, current in streams)
        assert streams[-1] == ("sform_reduce_dy", primary_handle, primary_handle)

        # Overwrite the exact input/output storage on the caller before the
        # host synchronizes, then put the discarded buffers back in the cache.
        copies = []
        for _ in range(4):
            transient = tuple(value.detach().clone().requires_grad_() for value in values)
            results = step(transient)
            copies.append(tuple(value.clone() for value in results))
            with torch.no_grad():
                for value in (*transient, *results):
                    value.fill_(float("nan"))
            del transient, results, value

        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=primary):
            captured_outputs = step(values)
        assert not jit_streams and not any(forked)
        assert streams and all(launched == current == primary_handle for _, launched, current in streams)
        captured.replay()

    caller.wait_stream(primary)
    for result in (actual, *copies, captured_outputs):
        for got, want in zip(result, expected):
            assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@contextmanager
def _nvml_process_memory(device):
    # nvmlProcessInfo_t from CUDA 12.8 nvml.h, used by the v3 query.
    class ProcessInfo(ctypes.Structure):
        _fields_ = (
            ("pid", ctypes.c_uint),
            ("bytes", ctypes.c_ulonglong),
            ("gpu_instance", ctypes.c_uint),
            ("compute_instance", ctypes.c_uint),
        )

    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        query = nvml.nvmlDeviceGetComputeRunningProcesses_v3
    except (OSError, AttributeError) as error:
        pytest.skip(f"NVML process memory is unavailable ({error})")
    if nvml.nvmlInit_v2() != 0:
        pytest.skip("NVML initialization failed")
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode(), ctypes.byref(handle)) != 0:
            pytest.skip("NVML cannot resolve this CUDA device UUID")
        pid = os.getpid()

        def read():
            count = ctypes.c_uint()
            if query(handle, ctypes.byref(count), None) != 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                return None
            count.value += 16  # A process may appear between the size and data queries.
            rows = (ProcessInfo * count.value)()
            if query(handle, ctypes.byref(count), rows) != 0:
                return None
            counts = [row.bytes for row in rows[: count.value] if row.pid == pid and 0 < row.bytes < (1 << 63)]
            return counts[0] if len(counts) == 1 else None

        yield read
    finally:
        nvml.nvmlShutdown()


def test_cuda_nvml_process_memory_is_stable(monkeypatch):
    device = _cuda_device()
    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    nodes, edges = 128, 4096
    plan, _, meta, _ = _case(device, nodes=nodes)
    indices = torch.arange(edges, device=device)
    graph = Graph(indices % nodes, (indices + indices // nodes) % nodes, nodes)._triton_tensors(True)
    x, y, w, g = (value.contiguous().to(device).requires_grad_() for value in _inputs(plan.ir, nodes, edges))
    values = (g, x, y, w)
    cotangents = tuple(value.detach().sin() for value in (x, y, w))
    fork_join = eager.fork_join
    forked_o2 = False

    def observe_fork(*args, **kwargs):
        nonlocal forked_o2
        dispatched = fork_join(*args, **kwargs)
        forked_o2 |= dispatched and bool(kwargs.get("worker_indices"))
        return dispatched

    monkeypatch.setattr(eager, "fork_join", observe_fork)

    def step():
        first = ops._FastBackwardA.apply(_ALL, False, *values, *graph, *meta)
        _double_adjoint(first, values, cotangents)

    with _nvml_process_memory(device) as read:
        for _ in range(20):
            step()
        torch.cuda.synchronize(device)
        assert forked_o2
        baseline = read()
        if baseline is None:
            pytest.skip("NVML has no usable memory counter for this process")

        finished = Event()

        def sample():
            samples = []
            while not finished.wait(0.005):
                samples.append(read())
            return samples

        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(sample)
            try:
                for _ in range(200):
                    step()
                post_enqueue = read()
                torch.cuda.synchronize(device)
                drained = read()
            finally:
                finished.set()
            samples = [*future.result(), post_enqueue, drained]
        if any(value is None for value in samples):
            pytest.skip("NVML process memory became unavailable")
        assert max([baseline, *samples]) == baseline

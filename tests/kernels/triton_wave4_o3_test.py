"""Third-adjoint parity and CUDA scheduling checks for the Triton backend."""

import ctypes
import importlib.util

import pytest
import torch

from te3nn.kernels import Graph, ops as folded
from te3nn.kernels.backends.triton import arch, launch, ops, static_bcd, static_bcd3
from triton_wave2_static_test import _plan
from triton_wave4_bcd_test import _inputs, _luna_problem

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")


def _small_problem(soc=False):
    if soc:
        in1, in2, out = "32x1eo", "1x1eo", "32x0ee"
    else:
        in1, in2, out = "32x1o", "1x1o", "32x0e"
    return in1, in2, out, [(0, 0, 0, "uvu", True)]


def _case(dtype=torch.float32, *, soc=False, edges=True, device="cpu", noncontiguous=False, tile_class=None, problem=None):
    plan = _plan(_small_problem(soc) if problem is None else problem)
    nodes = 2
    src = torch.tensor([0, 1] if edges else [], dtype=torch.int64, device=device)
    dst = torch.tensor([1, 0] if edges else [], dtype=torch.int64, device=device)
    graph = Graph(src, dst, nodes, schedule_by_degree=False)._triton_tensors(True)
    if edges:
        values = _inputs(plan.ir, nodes, src.numel(), scale=4)
        x, y, w, g = (value.to(device=device, dtype=dtype) for value in values)
    else:
        x, y, w, g = (
            torch.randn((nodes, plan.ir.dim_in1), device=device, dtype=dtype),
            torch.empty((0, plan.ir.dim_in2), device=device, dtype=dtype),
            torch.empty((0, plan.ir.weight_numel), device=device, dtype=dtype),
            torch.randn((nodes, plan.ir.dim_out), device=device, dtype=dtype),
        )
    if noncontiguous:
        x, y, w, g = tuple(value.repeat_interleave(2, dim=-1)[..., ::2] for value in (x, y, w, g))
    tile_class = tile_class or (arch.device_tile_class(device) if torch.device(device).type == "cuda" else "sm_120")
    variant = launch._make_variant(plan, launch.TritonConfig(arch=tile_class))
    meta = (nodes, plan.ir.problem, variant)
    return plan, graph, meta, (g, x, y, w)


def _forward(values, graph, meta, backend):
    g, x, y, w = values
    if backend == "triton":
        return ops.sform_a(x, y, w, *graph, *meta)
    return folded.sform_a(x, y, w, *graph[:2], *meta[:2], impl="function")


def _none_as_zero(values, reference):
    return tuple(torch.zeros_like(value) if got is None else got for got, value in zip(values, reference))


def _third_order(values, graph, meta, *, backend, cotangent_mask=(True,) * 4, output_mask=(True,) * 7):
    g, x, y, w = (value.detach().requires_grad_() for value in values)
    generator = torch.Generator(device=x.device).manual_seed(413)
    rx, ry, rw = (
        torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator).requires_grad_()
        for value in (x, y, w)
    )
    first = torch.autograd.grad(_forward((g, x, y, w), graph, meta, backend), (x, y, w), g, create_graph=True)
    second = torch.autograd.grad(first, (g, x, y, w), (rx, ry, rw), create_graph=True, allow_unused=True)
    second = tuple(torch.zeros_like(value) if got is None else got for got, value in zip(second, (g, x, y, w)))
    all_cotangents = tuple(
        torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator) for value in (g, x, y, w)
    )
    active_second = tuple(value for value, active in zip(second, cotangent_mask) if active)
    active_cotangents = tuple(value for value, active in zip(all_cotangents, cotangent_mask) if active)
    requested = (g, x, y, w, rx, ry, rw)
    chosen = tuple(value for value, active in zip(requested, output_mask) if active)
    result = torch.autograd.grad(
        active_second,
        chosen,
        active_cotangents,
        allow_unused=True,
    )
    return _none_as_zero(result, chosen)


def _third_order_masks(values, graph, meta, *, backend, masks):
    g, x, y, w = (value.detach().requires_grad_() for value in values)
    generator = torch.Generator(device=x.device).manual_seed(413)
    all_seeds = tuple(
        torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator).requires_grad_()
        for value in (x, y, w)
    )
    first = torch.autograd.grad(_forward((g, x, y, w), graph, meta, backend), (x, y, w), g, create_graph=True)
    all_cotangents = tuple(
        torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=generator) for value in (g, x, y, w)
    )
    requested_all = (g, x, y, w, *all_seeds)
    results = []
    for index, (seed_mask, cotangent_mask, output_mask) in enumerate(masks):
        active_first = tuple(value for value, active in zip(first, seed_mask) if active)
        active_seeds = tuple(value for value, active in zip(all_seeds, seed_mask) if active)
        second = torch.autograd.grad(
            active_first, (g, x, y, w), active_seeds, create_graph=True, allow_unused=True, retain_graph=True
        )
        active_second = tuple(value for value, active in zip(second, cotangent_mask) if active and value is not None)
        active_cotangents = tuple(
            value
            for value, active, second_value in zip(all_cotangents, cotangent_mask, second)
            if active and second_value is not None
        )
        chosen = tuple(value for value, active in zip(requested_all, output_mask) if active)
        result = torch.autograd.grad(
            active_second,
            chosen,
            active_cotangents,
            allow_unused=True,
            retain_graph=index + 1 < len(masks),
        )
        results.append(_none_as_zero(result, chosen))
    return results


def test_o3_c2_fp32_sources_are_split_per_block():
    plan = _plan(_luna_problem(2))
    sources = static_bcd3.sources(plan, torch.float32, 32)

    assert len(sources) == len(plan.ir.in1) == 3
    assert all(source.role == "all" for source in sources)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_o3_full_and_partial_masks_tiny_interpreter(dtype, monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    if not launch.interpret_mode():
        pytest.skip("requires TRITON_INTERPRET=1 before importing Triton")
    _, graph, meta, values = _case(dtype, noncontiguous=True)
    full = ((True,) * 3, (True,) * 4, (True,) * 7)
    partial = ((True,) * 3, (True, False, True, False), (True, True, False, False, True, False, False))
    masks = [full, partial]
    if dtype == torch.float32:
        masks.extend(((tuple(index == seed for index in range(3))), (True,) * 4, (True,) * 7) for seed in range(3))
        masks.extend(((True,) * 3, tuple(index == cotangent for index in range(4)), (True,) * 7) for cotangent in range(4))
        masks.extend(((True,) * 3, (True,) * 4, tuple(index == output for index in range(7))) for output in range(7))
    masks = tuple(masks)
    # Poison the placeholders for deleted primals. A smaller live alias can otherwise
    # yield allocator-dependent values, including NaN from an out-of-bounds read.
    submit = launch._launch
    guarded = set()

    def poison_unused(kernel, grid, args, options, *rest):
        args = list(args)
        for name in ("g", "x", "y", "w"):
            if options.get("HAVE_" + name.upper()) is False and name in kernel.arg_names:
                index = kernel.arg_names.index(name)
                args[index] = args[index].new_full((max(value.numel() for value in values),), float("nan"))
                guarded.add(name)
        return submit(kernel, grid, tuple(args), options, *rest)

    monkeypatch.setattr(launch, "_launch", poison_unused)
    actual = _third_order_masks(values, graph, meta, backend="triton", masks=masks)
    if dtype == torch.float32:
        assert guarded == {"g", "x", "y", "w"}
    expected = _third_order_masks(values, graph, meta, backend="folded", masks=masks)
    for actual_mask, expected_mask in zip(actual, expected):
        for got, want in zip(actual_mask, expected_mask):
            rtol, atol = (3e-5, 5e-6) if dtype == torch.float32 else (2e-9, 2e-10)
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


def test_o3_mixed_primal_and_gradient_masks_public_autograd(monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    if not launch.interpret_mode():
        pytest.skip("requires TRITON_INTERPRET=1 before importing Triton")
    # g/x/y require gradients; w and rx stay fixed; ry is both a second-order
    # cotangent and a requested differentiable input. The final request selects d_g,d_ry.
    dtype = torch.float64
    problem = (
        "32x1o + 32x1o",
        "1x1o",
        "32x0e + 32x0e",
        [(i, 0, k, "uvu", True) for i in range(2) for k in range(2)],
    )
    _, graph, meta, values = _case(dtype, tile_class="sm_90", problem=problem)
    g, x, y = (value.detach().requires_grad_() for value in values[:3])
    w = values[3].detach()
    rx = torch.ones_like(x)
    ry = torch.ones_like(y, requires_grad=True)

    def evaluate(backend):
        out = _forward((g, x, y, w), graph, meta, backend)
        dx, dy = torch.autograd.grad(out, (x, y), g, create_graph=True)
        _, hx, hy = torch.autograd.grad((dx, dy), (g, x, y), (rx, ry), create_graph=True, allow_unused=True)
        return torch.autograd.grad((hx, hy), (g, ry), (torch.ones_like(hx), torch.ones_like(hy)), allow_unused=True)

    actual = evaluate("triton")
    expected = evaluate("folded")
    for got, want in zip(actual, expected):
        assert got is not None and want is not None
        torch.testing.assert_close(got, want, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("tile_class", ("sm_90", "sm_120"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("shared_blocks", (False, True))
def test_o0_through_o4_autograd_parity_tiny_interpreter(monkeypatch, tile_class, dtype, shared_blocks):
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    if not launch.interpret_mode():
        pytest.skip("requires TRITON_INTERPRET=1 before importing Triton")
    # Shared read operands across paths, but separate output blocks and weight slices.
    problem = ("32x1o + 32x1o", "1x1o", "32x0e + 32x0e", [(i, 0, k, "uvu", True) for i in range(2) for k in range(2)])
    plan, graph, meta, values = _case(dtype, tile_class=tile_class, problem=problem if shared_blocks else None)

    def chain(backend):
        leaves = tuple(value.detach().requires_grad_() for value in values[1:])
        output = _forward((values[0], *leaves), graph, meta, backend)
        results = [output]
        objective = output.square().sum()
        for _ in range(4):
            if objective.requires_grad:
                gradients = torch.autograd.grad(objective, leaves, create_graph=True, allow_unused=True)
            else:
                gradients = (None,) * len(leaves)
            gradients = tuple(torch.zeros_like(value) if grad is None else grad for grad, value in zip(gradients, leaves))
            results.extend(gradients)
            objective = sum(grad.square().sum() for grad in gradients)
        return results

    def through_four(backend):
        return (*chain(backend), *_third_order(values, graph, meta, backend=backend))

    serial, expected = through_four("triton"), through_four("folded")
    # The interpreter has no CUDA streams. Run the actual assigned worker group
    # first and check that interleaving independent writes preserves every byte.
    groups = []

    def worker_first(device, submitters, tensors, *, worker_indices=None, stream_groups=None):
        if stream_groups is None:
            stream_groups = (tuple(i for i in range(len(submitters)) if i not in worker_indices), worker_indices)
        groups.append(stream_groups[1:])
        for indices in (*stream_groups[1:], stream_groups[0]):
            for index in indices:
                submitters[index](*tensors)
        return True

    # Interpreted BCD/BCD2 have no bound CUDA submitters. Reverse their real
    # kernel launches, keeping the canonical dy plane indices in each source.
    resolve = plan.resolve_bcd
    reordered_sources = set()

    def reverse_entries(*args, **kwargs):
        entries, parts, *costs = resolve(*args, **kwargs)
        if len(entries) > 1:
            reordered_sources.add(bool(kwargs.get("seeds")))
        return (entries[::-1], parts, *(cost[::-1] for cost in costs))

    monkeypatch.setattr(plan, "resolve_bcd", reverse_entries)
    # Use a fresh binding key for the same enabled static kernels.
    meta = (*meta[:2], launch._make_variant(plan, launch.TritonConfig(arch=tile_class, cd_static=True)))
    monkeypatch.setattr(launch._eager_launch, "fork_join", worker_first)
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "1")
    reordered = through_four("triton")
    assert any(groups)
    if shared_blocks and (tile_class == "sm_90" or dtype == torch.float64):
        assert reordered_sources == {False, True}
    assert len(serial) == len(reordered) == len(expected)
    for got, parallel, want in zip(serial, reordered, expected):
        assert torch.equal(got.contiguous().view(torch.uint8), parallel.contiguous().view(torch.uint8))
        rtol, atol = (3e-5, 5e-6) if dtype == torch.float32 else (2e-9, 2e-10)
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


@pytest.mark.parametrize("case", (1, 2, 4, 6))
def test_hopper_full_o3_with_wide_channel_tiles(case):
    if not launch.interpret_mode():
        pytest.skip("requires the Triton interpreter")
    dtype = torch.get_default_dtype()
    plan, graph, meta, values = _case(dtype, tile_class="sm_90", problem=_luna_problem(case))
    entries, parts, _ = plan.resolve_bcd3(dtype, meta[2], (True,) * 7, (True,) * 6, values[0].device, True)
    assert all(entry.num_warps == 1 for entry in entries)
    if dtype == torch.float32:
        expected = {32} if case == 6 else {32, 64}
        assert {entry.meta["BU"] for entry in entries} == expected
    bundles = static_bcd._bundles(plan, tile_class="sm_90")
    assert parts == sum(
        (w + bu - 1) // bu for w, paths in bundles for bu in [static_bcd.hopper_tile(plan, dtype, "bcd3", w, paths)]
    )
    actual = _third_order(values, graph, meta, backend="triton")
    expected = _third_order(values, graph, meta, backend="folded")
    rtol, atol = (3e-5, 5e-6) if dtype == torch.float32 else (2e-9, 2e-10)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


def test_partitioned_o3_output_ownership_and_sparse_masks(monkeypatch):
    if not launch.interpret_mode():
        pytest.skip("requires Triton interpreter")
    dtype = torch.float64
    plan, graph, meta, values = _case(dtype, tile_class="sm_90", problem=_luna_problem(2))
    masks = [
        ((True,) * 3, (True,) * 4, (True,) * 7),
        ((True, False, True), (False, True, False, True), (True, False, True, True, False, False, False)),
        ((False, True, True), (True, True, False, True), (False, True, False, False, True, False, False)),
    ]
    sources = static_bcd3.sources(plan, dtype, tile_class="sm_90")
    assert any(s.role == "all" and s.x_part for s in sources)
    expected = _third_order_masks(values, graph, meta, backend="folded", masks=masks)
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    serial = _third_order_masks(values, graph, meta, backend="triton", masks=masks)

    def reversed_launches(device, calls, tensors, **schedule):
        for call in reversed(calls):
            call(*tensors)
        return True

    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "1")
    monkeypatch.setattr(launch._eager_launch, "fork_join", reversed_launches)
    repeated = _third_order_masks(values, graph, meta, backend="triton", masks=masks)
    for group, ref_group, repeated_group in zip(serial, expected, repeated):
        for a, b, c in zip(group, ref_group, repeated_group):
            torch.testing.assert_close(a, b, rtol=2e-9, atol=2e-10)
            assert torch.equal(a.contiguous().view(torch.uint8), c.contiguous().view(torch.uint8))


def test_dense_fp64_hopper_partitions_match_folded():
    if not launch.interpret_mode() or torch.get_default_dtype() != torch.float64:
        pytest.skip("checks FP64 Triton interpreter")
    problem = (
        "32x5o",
        "1x4e + 1x5o",
        "32x5o + 32x4e",
        [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True)],
    )
    plan, _, meta, values = _case(torch.float64, tile_class="sm_90", problem=problem)
    graph = Graph(torch.tensor([0, 1]), torch.tensor([1, 1]), 2, schedule_by_degree=True)._triton_tensors(True)
    assert graph[3].tolist()[-2:] == [1, 0]
    entries = plan.resolve_a6(torch.float64, meta[2], (True,) * 7, True, True, values[0].device, True, 2, 2)
    assert any("_k" in entry.kernel.fn.__name__ for entry in entries)
    for actual, reference in zip(
        _third_order(values, graph, meta, backend="triton"), _third_order(values, graph, meta, backend="folded")
    ):
        torch.testing.assert_close(actual, reference, rtol=2e-9, atol=2e-10)


def test_empty_graph_and_soc_fallback_tiny_interpreter(monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    if not launch.interpret_mode():
        pytest.skip("requires TRITON_INTERPRET=1 before importing Triton")
    plan, graph, meta, values = _case(edges=False)
    actual = _forward((values[0], *values[1:]), graph, meta, "triton")
    expected = _forward((values[0], *values[1:]), graph, meta, "folded")
    assert torch.equal(actual, torch.zeros_like(actual))
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    soc_plan, soc_graph, soc_meta, soc_values = _case(soc=True)
    assert not soc_plan.nonmagnetic_o3
    assert (
        launch.run_o3(
            (soc_values[0], *soc_values[1:], *([None] * 7)), soc_graph, soc_meta, (True,) * 7, plan=soc_plan, interpret=True
        )
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", (1, 2, 4, 6), ids=lambda case: f"C{case}")
def test_o3_cuda_parity_and_serial_fork_join_bytes(case, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    problem = _luna_problem(case)
    plan = _plan(problem)
    nodes = 2
    src = torch.tensor([0, 1], dtype=torch.int64, device=device)
    dst = torch.tensor([1, 0], dtype=torch.int64, device=device)
    graph = Graph(src, dst, nodes, schedule_by_degree=True)._triton_tensors(True)
    x, y, w, g = _inputs(plan.ir, nodes, src.numel(), scale=4)
    values = tuple(value.to(device) for value in (g, x, y, w))
    meta = (nodes, plan.ir.problem, launch._make_variant(plan, launch.TritonConfig(arch=arch.device_tile_class(device))))
    expected = _third_order(values, graph, meta, backend="folded")
    serial = []
    for stream_mode in ("1", "0"):
        monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", stream_mode)
        serial.append(_third_order(values, graph, meta, backend="triton"))
    for actual, reference, folded_value in zip(serial[0], serial[1], expected):
        assert torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
        torch.testing.assert_close(actual, folded_value, rtol=3e-5, atol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_o3_cuda_graph_capture_and_nvml_residency(monkeypatch):
    # CUDA graph and residency checks are intentionally exercised by the RTX 5090 job.
    # Keep this local test small and use the same public autograd entry point as benchmarks.
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "1")
    _, graph, meta, values = _case(device=device)
    caller = torch.cuda.current_stream(device)
    primary = torch.cuda.Stream(device=device)
    primary.wait_stream(caller)

    with torch.cuda.stream(primary):
        static_values = tuple(value.detach().requires_grad_() for value in values[1:])

        def step():
            output = _forward((values[0], *static_values), graph, meta, "triton")
            first = torch.autograd.grad(output.sum(), static_values, create_graph=True)
            second = torch.autograd.grad(sum(value.sum() for value in first), static_values, create_graph=True)
            torch.autograd.grad(sum(value.sum() for value in second), static_values)

        step()
        torch.cuda.synchronize(device)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.stream(primary):
        with torch.cuda.graph(capture, stream=primary):
            step()
        capture.replay()
    torch.cuda.synchronize(device)

    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        pytest.skip("NVML is unavailable")
    assert nvml.nvmlInit_v2() == 0
    try:
        handle = ctypes.c_void_p()
        uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        by_uuid = getattr(nvml, "nvmlDeviceGetHandleByUUID", None)
        identifier = "GPU-" + str(uuid).removeprefix("GPU-")
        if uuid is None or by_uuid is None or by_uuid(identifier.encode(), ctypes.byref(handle)) != 0:
            index = torch.cuda._get_nvml_device_index(device)
            assert nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == 0
            if uuid is not None:
                actual = ctypes.create_string_buffer(96)
                assert nvml.nvmlDeviceGetUUID(handle, actual, len(actual)) == 0
                assert actual.value.decode() == identifier

        class Memory(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        with torch.cuda.stream(torch.cuda.default_stream(device)):
            _third_order(values, graph, meta, backend="triton")
        torch.cuda.synchronize(device)
        memory = Memory()
        assert nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0
        baseline = memory.used
        for _ in range(200):
            _third_order(values, graph, meta, backend="triton")
        assert nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0
        assert memory.used == baseline
        torch.cuda.synchronize(device)
        assert nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0
        assert memory.used == baseline
    finally:
        nvml.nvmlShutdown()

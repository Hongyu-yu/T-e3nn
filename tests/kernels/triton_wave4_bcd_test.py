"""Fused source-stationary first adjoints and the C6 forward schedule."""

import importlib.util
from itertools import product
from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from te3nn.kernels import Graph, ops as folded
from te3nn.kernels.backends.triton import eager, launch, ops, static_bcd, static_bcd2, static_cd, static_node

from _problems import derivative_chain, spingnn_soc_tps
from triton_wave2_static_test import _luna_problem, _plan

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")
_NEEDS = tuple(mask for mask in product((True, False), repeat=3) if any(mask))
_INTERPRETER = pytest.mark.skipif(not launch.interpret_mode(), reason="runs the Triton interpreter")


def _problem(layout):
    if layout == "direct":
        return (
            "32x1o",
            "1o",
            "32x1e + 32x1e",
            [(0, 0, 0, "uvu", True, 0.5), (0, 0, 1, "uvu", True, 2.0)],
        )
    widths = (32, 64, 128) if layout == "mixed" else (33, 37, 65)
    a, b, c = widths
    x_tail, y_tail = ("", "") if layout == "mixed" else (" + 16x4e", " + 2e + 3o")
    return (
        f"{a}x0e + {b}x1o + {c}x2e{x_tail}",
        "0e + 1o" + y_tail,
        f"{a}x1o + {b}x1e + {c}x2e + {c}x3o",
        [(0, 1, 0, "uvu", True), (1, 1, 1, "uvu", True), (2, 0, 2, "uvu", True), (2, 1, 3, "uvu", True)],
    )


def _inputs(ir, nodes, edges, scale=4):
    generator = torch.Generator().manual_seed(452)
    return tuple(
        torch.randn((width, rows), generator=generator).T / scale
        for rows, width in ((nodes, ir.dim_in1), (edges, ir.dim_in2), (edges, ir.weight_numel), (nodes, ir.dim_out))
    )


def _observe_launches(monkeypatch, bcd_kernels=None):
    calls = []
    submit = launch._launch

    def record(kernel, grid, args, meta, *options):
        is_bcd = kernel.fn.__name__.startswith("sform_bcd_")
        if is_bcd and bcd_kernels is not None:
            bcd_kernels.append(kernel)
        shape = tuple(args[5].shape) if is_bcd else None
        calls.append((kernel.fn.__name__, grid, shape))
        return submit(kernel, grid, args, meta, *options)

    monkeypatch.setattr(launch, "_launch", record)
    return calls


@_INTERPRETER
@pytest.mark.parametrize("layout", ("direct", "mixed", "mixed_tail"))
@pytest.mark.parametrize("needs", _NEEDS, ids=["".join(axis for axis, need in zip("xyw", mask) if need) for mask in _NEEDS])
def test_bcd_needs_and_partitioned_writes(layout, needs, monkeypatch):
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    plan = _plan(_problem(layout))
    ir = plan.ir
    nodes = 5
    src, dst = torch.tensor([2, 0, 2, 0, 1, 2]), torch.tensor([1, 2, 4, 1, 2, 0])
    graph = Graph(src, dst, nodes, schedule_by_degree=True)._triton_tensors(needs[0])
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    x, y, w, g = _inputs(ir, nodes, src.numel())
    x, y, w = (tensor.requires_grad_(need) for tensor, need in zip((x, y, w), needs))
    assert all(not tensor.is_contiguous() for tensor in (x, y, w, g))

    comparison = (folded.sform_b, folded.sform_c, folded.sform_d)
    operands = ((g, y, w), (g, x, w), (g, x, y))
    expected = tuple(
        fn(*args, src, dst, nodes, ir.problem, impl="function") for fn, args, need in zip(comparison, operands, needs) if need
    )
    differentiated = tuple(tensor for tensor in (x, y, w) if tensor.requires_grad)
    kernels = []
    calls = _observe_launches(monkeypatch, kernels)
    entries, parts = plan.resolve_bcd(g.dtype, variant, needs, g.device)
    count = len(entries)
    assert count == (1 if layout == "direct" else 3 if g.dtype == torch.float64 else 2)
    assert (parts == 1) == (layout == "direct")

    def gradients():
        forward = ops.sform_a(x, y, w, *graph, nodes, ir.problem, variant)
        calls.clear()
        kernels.clear()
        result = torch.autograd.grad(forward, differentiated, g)
        assert kernels == [entry.kernel for entry in entries]
        assert [call[:2] for call in calls[:count]] == [
            (entry.kernel.fn.__name__, (nodes,) + entry.grid_tail) for entry in entries
        ]
        if needs[1]:
            shape = (src.numel(), ir.dim_in2)
            assert all(call[2] == (shape if parts == 1 else (parts,) + shape) for call in calls[:count])
        assert [name for name, _, _ in calls[count:]] == (["sform_reduce_dy"] if needs[1] and parts > 1 else [])
        return result

    actual = gradients()
    repeated = gradients()
    rtol, atol = (2e-5, 3e-6) if g.dtype == torch.float32 else (1e-9, 1e-10)
    for got, want, again in zip(actual, expected, repeated):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
        assert torch.equal(got.contiguous().view(torch.uint8), again.contiguous().view(torch.uint8))


@_INTERPRETER
def test_bcd_edgeless_graph(monkeypatch):
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    plan = _plan(_problem("mixed_tail"))
    ir = plan.ir
    nodes = 3
    index = torch.empty(0, dtype=torch.int64)
    graph = Graph(index, index, nodes)._triton_tensors(True)
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    x, y, w, g = _inputs(ir, nodes, 0)
    differentiated = tuple(tensor.requires_grad_() for tensor in (x, y, w))
    out = ops.sform_a(*differentiated, *graph, nodes, ir.problem, variant)
    calls = _observe_launches(monkeypatch)
    gradients = torch.autograd.grad(out, differentiated, g)
    assert not calls
    for gradient, tensor in zip(gradients, differentiated):
        assert torch.equal(gradient, torch.zeros_like(tensor))


@_INTERPRETER
@pytest.mark.parametrize(
    "case, dtype, need_dw",
    (
        (2, torch.float32, True),
        (2, torch.float32, False),
        (4, torch.float32, True),
        (6, torch.float32, True),
        (8, torch.float32, True),
        (2, torch.float64, True),
        (4, torch.float64, True),
    ),
    ids=("C2-all", "C2-xy", "C4", "C6", "C8", "C2-fp64", "C4-fp64"),
)
@pytest.mark.parametrize("tile_class", ("sm_90", "sm_120"))
def test_bcd_audited_shapes_match_folded(case, dtype, need_dw, tile_class, monkeypatch):
    if torch.get_default_dtype() != dtype:
        pytest.skip("checks the audited dtype")
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    plan = _plan(_luna_problem(case))
    ir = plan.ir
    nodes = 3
    src, dst = torch.tensor([0, 0]), torch.tensor([1, 2])
    graph = Graph(src, dst, nodes)._triton_tensors(True)
    variant = launch._make_variant(plan, launch.TritonConfig(arch=tile_class))
    x, y, w, g = _inputs(ir, nodes, src.numel())
    x, y, w = x.requires_grad_(), y.requires_grad_(), w.requires_grad_(need_dw)
    differentiated = (x, y, w) if need_dw else (x, y)
    out = ops.sform_a(x, y, w, *graph, nodes, ir.problem, variant)
    kernels = []
    calls = _observe_launches(monkeypatch, kernels)
    actual = torch.autograd.grad(out, differentiated, g)
    entries, parts = plan.resolve_bcd(dtype, variant, (True, True, need_dw), g.device)
    if tile_class == "sm_90":
        assert len(entries) == len(ir.in1)
        expected_parts = sum(
            (width + entry.meta["BU"] - 1) // entry.meta["BU"]
            for (width, _), entry in zip(static_bcd._bundles(plan, dtype, tile_class), entries)
        )
    else:
        fused_c2 = case == 2 and dtype == torch.float32
        assert len(entries) == ((1 if fused_c2 else 2) if dtype == torch.float32 else len(ir.in1))
        expected_parts = {2: 12, 4: 32, 6: 20, 8: 18}[case]
        if fused_c2:
            expected_parts = 4
        elif dtype == torch.float64:
            expected_parts = {2: 8, 4: 24}[case]
    assert kernels == [entry.kernel for entry in entries]
    assert parts == expected_parts
    *bcd, reduction = calls
    swizzled = tile_class == "sm_90" and dtype == torch.float32
    assert [call[:2] for call in bcd] == [
        (entry.kernel.fn.__name__, entry.grid_tail + (nodes,) if swizzled else (nodes,) + entry.grid_tail) for entry in entries
    ]
    assert all(shape == (parts,) + tuple(y.shape) for _, _, shape in bcd)
    assert reduction[0] == "sform_reduce_dy"
    expected = (
        folded.sform_b(g, y, w, src, dst, nodes, ir.problem, impl="function"),
        folded.sform_c(g, x, w, src, dst, nodes, ir.problem, impl="function"),
        folded.sform_d(g, x, y, src, dst, nodes, ir.problem, impl="function"),
    )
    rtol, atol = (2e-5, 3e-6) if dtype == torch.float32 else (1e-9, 1e-10)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


@_INTERPRETER
def test_bcd_autograd_chain(monkeypatch):
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    plan = _plan(_problem("mixed_tail"))
    ir = plan.ir
    nodes = 4
    src, dst = torch.tensor([2, 0, 1, 0]), torch.tensor([1, 2, 0, 2])
    graph = Graph(src, dst, nodes)._triton_tensors(True)
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    x, y, w, _ = _inputs(ir, nodes, src.numel(), scale=8)

    def reference(a, b, c):
        return folded.sform_a(a, b, c, src, dst, nodes, ir.problem, impl="function")

    def native(a, b, c):
        return ops.sform_a(a, b, c, *graph, nodes, ir.problem, variant)

    xg, yg, wg = (tensor.detach().requires_grad_() for tensor in (x, y, w))
    calls = _observe_launches(monkeypatch)
    values = torch.autograd.grad(native(xg, yg, wg).sin().sum(), (xg, yg, wg), create_graph=True)
    assert all(type(value.grad_fn).__name__ == "_FastBackwardABackward" for value in values)
    assert sum(name.startswith("sform_bcd_") for name, _, _ in calls) == (2 if x.dtype == torch.float32 else 3)
    # The nonlinear chain amplifies rounding in both implementations. Evaluate
    # folded at higher precision on the same input values.
    expected = derivative_chain(reference, x.double(), y.double(), w.double())
    actual = derivative_chain(native, x, y, w)
    rtol, atol = (2e-5, 3e-6) if x.dtype == torch.float32 else (1e-9, 1e-10)
    for index, (got, want) in enumerate(zip(actual, expected)):
        order = (0, 1, 1, 2, 2, 3, 3, 3)[index]
        torch.testing.assert_close(
            got.double(), want, rtol=rtol, atol=atol, msg=lambda error: f"Derivative order {order}\n{error}"
        )


@_INTERPRETER
def test_fp64_cd_multi_combines_cold_chunks_after_bcd(monkeypatch):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("exercises the FP64 single-term chunk policy")
    plan = launch.Plan(_plan(_luna_problem(2)).ir)
    ir = plan.ir
    dtype = torch.float64
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    nodes = 3
    src, dst = torch.tensor([0, 1, 0]), torch.tensor([2, 0, 1])
    graph = Graph(src, dst, nodes)._triton_tensors(True)
    x, y, w, g = _inputs(ir, nodes, src.numel())
    rx, ry, rw = x.cos(), y.square(), w.tanh()
    x, y, w = (tensor.requires_grad_() for tensor in (x, y, w))
    monkeypatch.setattr(launch, "get_plan", lambda problem: plan)
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    forward = ops.sform_a(x, y, w, *graph, nodes, ir.problem, variant)
    calls = _observe_launches(monkeypatch)
    first = torch.autograd.grad(forward, (x, y, w), g, create_graph=True)
    assert all(type(gradient.grad_fn).__name__ == "_FastBackwardABackward" for gradient in first)
    assert any(name.startswith("sform_bcd_") for name, _, _ in calls)
    assert all(key[0] != "cd" for key in plan._launches)

    assert static_cd.multi_chunk_size(plan, dtype) == 1
    # Keep exercising the legacy CD chunking policy behind the Wave 4B fast path.
    monkeypatch.setattr(launch, "run_o2", lambda *args, **kwargs: None)
    observed = []
    run_cd_multi = launch.run_cd_multi

    def record(c_terms, d_terms, *args, **kwargs):
        observed.append((c_terms, d_terms))
        return run_cd_multi(c_terms, d_terms, *args, **kwargs)

    monkeypatch.setattr(launch, "run_cd_multi", record)
    calls.clear()
    hx, hy, hw = torch.autograd.grad(first, (x, y, w), (rx, ry, rw))
    ((c_terms, d_terms),) = observed
    expected_c = ((g, rx, w), (g, x, rw))
    expected_d = ((g, rx, y), (g, x, ry))
    for observed_terms, expected_terms in ((c_terms, expected_c), (d_terms, expected_d)):
        assert len(observed_terms) == 2
        for actual, expected in zip(observed_terms, expected_terms):
            assert all(a is e for a, e in zip(actual, expected))
    cd_names = [name for name, _, _ in calls if name.startswith("sform_scd_")]
    assert len(cd_names) == 2 and cd_names[0] == cd_names[1]
    assert sum(name == "sform_reduce_dy" for name, _, _ in calls) == 1
    assert {key[3] for key in plan._launches if key[0] == "cd"} == {(True, True)}

    b_terms = ((g, ry, w), (g, y, rw))
    for actual, fn, terms in (
        (hx, folded.sform_b, b_terms),
        (hy, folded.sform_c, expected_c),
        (hw, folded.sform_d, expected_d),
    ):
        expected = sum(fn(*args, src, dst, nodes, ir.problem, impl="function") for args in terms)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("case", (1, 2, 3, 4, 5, 6, 8), ids=lambda case: f"C{case}")
def test_fp32_forward_budgets_and_bcd_partition_count(case):
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("checks FP32 plan geometry")
    plan = _plan(_luna_problem(case))
    config = launch.TritonConfig(arch="sm_120")
    variant = launch._make_variant(plan, config)
    policy = launch.merged.parse_merge(variant)
    dtype = torch.float32
    assert plan.operator_node_budget("a", config, policy, dtype) == {6: 32, 8: 32}.get(case, 16)
    if case == 6:
        assert static_node.operator_tiles(plan, "a", dtype, config)[:3] == (1, 128, 4)
        assert static_node.operator_tiles(plan, "a", torch.float64, config)[:3] == (1, 32, 1)
        if not launch.interpret_mode():
            _, (entry,) = plan.resolve("a", dtype, variant, device=torch.device("cuda:0"))
            assert entry.meta["maxnreg"] == 96
    elif case == 5:
        assert static_node.operator_tiles(plan, "a", dtype, config)[:3] == (1, 32, 1)
    if case == 8:
        assert max(static_node.envelope(plan, "a")[:3]) == 11
        assert static_node.operator_tiles(plan, "a", dtype, config)[:3] == (1, 128, 4)
    entries, parts = plan.resolve_bcd(dtype, variant, (True, True, True), torch.device("cuda:0"))
    assert len(entries) == (1 if case == 2 else 2)
    if case == 2:
        assert parts == 4
    else:
        assert parts == sum((block.mul + 31) // 32 for block in plan.ir.in1)
    assert sum(entry.grid_tail[0] for entry in entries) == parts
    assert {(entry.meta["BU"], entry.num_warps) for entry in entries} == {(32, 1)}


@pytest.mark.parametrize("case", (1, 2, 4, 5, 6, 8), ids=lambda case: f"C{case}")
def test_bcd_source_partitions_preserve_bundle_ownership(case, monkeypatch):
    plan = _plan(_luna_problem(case))
    dtype = torch.get_default_dtype()
    bundles = static_bcd._bundles(plan, dtype)
    groups = static_bcd._partition(bundles, dtype)
    assert sorted(index for group in groups for index in group) == list(range(len(bundles)))
    if dtype == torch.float32 and case == 2:
        assert len(bundles) == 1
    else:
        assert len(bundles) == len(plan.ir.in1)
    costs = [static_bcd._cost(bundle) for bundle in bundles]
    ordered = sorted(range(len(bundles)), key=lambda index: -costs[index])
    if dtype == torch.float64:
        assert [tuple(group) for group in groups] == [(index,) for index in ordered]
    else:
        expected_groups = 1 if case == 2 else 2
        assert len(groups) == expected_groups
        if expected_groups == 2:
            load = [sum(costs[index] for index in group) for group in groups]
            assert abs(load[0] - load[1]) <= max(costs)
        if case == 8:
            assert [len(group) for group in groups] == [3, 3]
        if case in (1, 5):
            # Compact mixed widths must not silently split by width or assume equal costs.
            assert len(set(costs)) > 1

    bu, warps = static_bcd.tiles(plan, dtype)
    assert (bu, warps) == (32, 1)
    emitted = []
    emit_bundle = static_bcd._emit_bundle

    def record(emit, level, paths, width, local_base, global_base, active_y, direct):
        emitted.append((paths, width, local_base, global_base, direct))
        return emit_bundle(emit, level, paths, width, local_base, global_base, active_y, direct)

    monkeypatch.setattr(static_bcd, "_emit_bundle", record)
    sources = static_bcd.sources(plan, dtype, bu)
    assert len(sources) == len(groups)
    tile_counts = [
        (width + source_bu - 1) // source_bu
        for (width, paths) in bundles
        for source_bu in (64 if dtype == torch.float64 and max((path.body.dim1 for path in paths), default=0) <= 3 else bu,)
    ]
    expected = []
    for source, group in zip(sources, groups):
        local_base = 0
        for index in group:
            width, paths = bundles[index]
            expected.append((paths, width, local_base, sum(tile_counts[:index]), False))
            local_base += (width + source.bu - 1) // source.bu
            assert source.bu == (64 if dtype == torch.float64 and max(path.body.dim1 for path in paths) <= 3 else bu)
        assert source.part_count == local_base
    assert sum(source.part_count for source in sources) == sum(tile_counts)
    assert emitted == expected


@pytest.mark.parametrize("case", (7, 8), ids=lambda case: f"C{case}")
def test_bcd2_lmax5_three_way_partition_owns_canonical_planes(case, monkeypatch):
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("checks FP32 lmax=5 source partitioning")
    plan = _plan(_luna_problem(case))
    dtype = torch.float32
    bu, warps = static_bcd2.tiles(plan, dtype)
    assert (bu, warps) == (32, 1)
    bundles = static_bcd._bundles(plan, dtype)
    partitions = static_bcd._partition(bundles, dtype, count=3)
    assert len(partitions) == 3
    assert sorted(index for partition in partitions for index in partition) == list(range(len(bundles)))

    emitted = []
    emit_bundle = static_bcd2._emit_bundle

    def record(emit, level, paths, width, local_base, global_base, active_y, direct):
        emitted.append((paths, width, local_base, global_base, direct))
        return emit_bundle(emit, level, paths, width, local_base, global_base, active_y, direct)

    monkeypatch.setattr(static_bcd2, "_emit_bundle", record)
    sources = static_bcd2.sources(plan, dtype, bu)
    assert len(sources) == 3
    tile_counts = [(width + bu - 1) // bu for width, _ in bundles]
    expected_emitted = []
    total_parts = 0
    for source, partition in zip(sources, partitions):
        local_base = 0
        for index in partition:
            width, paths = bundles[index]
            expected_emitted.append((paths, width, local_base, sum(tile_counts[:index]), False))
            local_base += tile_counts[index]
        assert source.part_count == local_base
        assert source.bu == bu
        total_parts += source.part_count

    assert emitted == expected_emitted
    assert total_parts == sum(tile_counts)


def test_soc_bcd_scope():
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("eligibility is independent of dtype")
    specs = (*spingnn_soc_tps(num_features=16, lmax=2), spingnn_soc_tps(num_features=16, lmax=3)[1])
    device = torch.device("cuda:0")
    for spec in specs:
        plan = _plan(spec)
        variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
        assert not static_bcd.eligible(plan)
        assert plan.resolve_bcd(torch.float32, variant, (True, True, True), device) is None
        for op in ("b", "cd"):
            _, entries = plan.resolve(op, torch.float32, variant, device=device)
            assert entries and all(entry.unit.startswith(f"static:{op}:") for entry in entries)


def test_soc_l3_fp64_fallback_cd(monkeypatch):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("checks the FP64 fallback")
    plan = _plan(spingnn_soc_tps(num_features=16, lmax=3)[1])
    ir = plan.ir
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    device = torch.device("cuda:0")
    needs = (True, True, True)
    assert plan.resolve_bcd(torch.float64, variant, needs, device) is None
    _, entries = plan.resolve("cd", torch.float64, variant, device=device)
    assert entries and all(entry.unit.startswith("static:cd:") for entry in entries)
    assert {(entry.meta["BE"], entry.meta["BU"], entry.num_warps) for entry in entries} == {(2, 16, 1)}

    if launch.interpret_mode():
        monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
        nodes = 3
        src, dst = torch.tensor([0, 1, 0]), torch.tensor([1, 0, 2])
        graph = Graph(src, dst, nodes)._triton_tensors(True)
        x, y, w, g = _inputs(ir, nodes, src.numel())
        differentiated = tuple(tensor.requires_grad_() for tensor in (x, y, w))
        out = ops.sform_a(*differentiated, *graph, nodes, ir.problem, variant)
        calls = _observe_launches(monkeypatch)
        actual = torch.autograd.grad(out, differentiated, g)
        assert any(name.startswith("sform_scd_") and grid[0] == 2 for name, grid, _ in calls)
        comparison = (folded.sform_b, folded.sform_c, folded.sform_d)
        operands = ((g, y, w), (g, x, w), (g, x, y))
        for got, fn, args in zip(actual, comparison, operands):
            expected = fn(*args, src, dst, nodes, ir.problem, impl="function")
            torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("tensor_count", (2, 10), ids=("reduce_dy", "bcd"))
def test_bound_launch_reads_live_addresses_and_stream(tensor_count, monkeypatch):
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("checks the launcher ABI")
    grid, scalars = (3, 2), (11,)
    stream = [71]
    slow, direct_calls = [], []
    monkeypatch.setattr(eager, "_RAW_STREAM", lambda device: stream[0])

    def direct(args, current):
        direct_calls.append((args, current))
        return True

    class Recorder(eager.CompiledLaunch):
        def _jit(self, grid, args):
            slow.append((grid, args))

        def __call__(self, grid, args, state=None):
            if self.kernel.pre_run_hooks:
                self._jit(grid, args)
                return
            self.runners[grid, scalars] = (None, direct)

    kernel = SimpleNamespace(pre_run_hooks=[], arg_names=[f"tensor{i}" for i in range(tensor_count)] + ["E", "BU"])
    knobs = SimpleNamespace(runtime=SimpleNamespace(debug=False), compilation=SimpleNamespace(instrumentation_mode=""))
    prepared = Recorder(kernel, {}, 1, knobs, True)
    prepared.constexprs = (16,)
    submit = prepared.bind(grid, scalars, torch.device("cuda:0"), tensor_count)
    old = tuple(torch.empty(8) for _ in range(tensor_count))
    submit(*old)
    new = (torch.empty(8),) + old[1:]
    stream[0] = 82
    submit(*new)
    submit(new[0][1:], *new[1:])
    kernel.pre_run_hooks.append(object())
    submit(*new)
    assert direct_calls == [(tuple(t.data_ptr() for t in new) + scalars + (16,), 82)]
    assert len(slow) == 2


@pytest.mark.parametrize(
    "condition", ("ready", "cold", "unaligned", "capture", "worker", "decline", "submit-error", "wait-error")
)
def test_fork_join_schedules_only_safe_warm_launches(condition, monkeypatch):
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("checks the launcher ABI")
    events = []
    primary = SimpleNamespace(cuda_stream=10)
    worker = SimpleNamespace(cuda_stream=20, synchronize=lambda: events.append(("synchronize", 20)))
    pointers, tensors = (137, 191), (object(), object())

    def event(name):
        def wait(stream):
            events.append((name, "wait", stream.cuda_stream))
            if condition == "wait-error" and name == "done":
                raise RuntimeError("event wait failed")

        return SimpleNamespace(record=lambda stream: events.append((name, "record", stream.cuda_stream)), wait=wait)

    monkeypatch.setattr(eager, "launch_state", lambda *args, **kwargs: None if condition == "unaligned" else (pointers, 10))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: condition == "capture")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: worker if condition == "worker" else primary)
    monkeypatch.setattr(eager, "_fork_worker", lambda device: (worker, event("start"), event("done"), Lock()))

    def make_submit(index):
        def submit(*args):
            assert args == tensors
            events.append(("deferred", index))

        def raw(args, stream):
            assert args == pointers
            events.append(("raw", index, stream))
            if index == 3 and condition == "submit-error":
                raise RuntimeError("raw submit failed")
            return not (index == 1 and condition == "decline")

        submit.raw = raw
        submit.raw_ready = lambda: condition != "cold" or index != 0
        return submit

    submitters = tuple(make_submit(index) for index in range(4))
    device = torch.device("cuda:0")
    if condition in ("cold", "unaligned", "capture", "worker"):
        assert not eager.fork_join(device, submitters, tensors)
        assert not events
        return

    expected = [("start", "record", 10), ("start", "wait", 20), ("raw", 1, 20), ("raw", 3, 20), ("done", "record", 20)]
    if condition != "submit-error":
        expected.extend((("raw", 0, 10), ("raw", 2, 10)))
    expected.append(("done", "wait", 10))
    if condition == "decline":
        expected.append(("deferred", 1))
    if condition == "wait-error":
        expected.append(("synchronize", 20))
    if condition in ("submit-error", "wait-error"):
        with pytest.raises(RuntimeError, match="failed"):
            eager.fork_join(device, submitters, tensors)
    else:
        assert eager.fork_join(device, submitters, tensors)
    assert events == expected


@pytest.mark.parametrize("failure", (None, "submit", "wait", "decline", "capture"))
def test_hopper_four_stream_join_and_cleanup(monkeypatch, failure):
    primary = SimpleNamespace(cuda_stream=10)
    events, raw_calls, deferred = [], [], []

    def stream(handle):
        return SimpleNamespace(cuda_stream=handle, synchronize=lambda: events.append(("sync", handle)))

    def event(name):
        def wait(target):
            events.append((name, "wait", target.cuda_stream))
            if name == "done3" and failure == "wait":
                raise RuntimeError("wait failure")

        return SimpleNamespace(record=lambda target: events.append((name, "record", target.cuda_stream)), wait=wait)

    workers = iter((stream(30), stream(40)))
    done = iter((event("done2"), event("done3")))
    monkeypatch.setattr(eager, "_FORK_WORKERS", {})
    monkeypatch.setattr(eager, "_fork_worker", lambda device: (stream(20), event("start"), event("done1"), Lock()))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: next(workers))
    monkeypatch.setattr(torch.cuda, "Event", lambda: next(done))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: failure == "capture")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: primary)
    monkeypatch.setattr(eager.arch, "device_tile_class", lambda device: "sm_90")
    monkeypatch.setattr(eager, "launch_state", lambda *args, **kwargs: ((101, 102), 10))

    def submitter(index):
        def submit(*tensors):
            assert sum(e[1:] == ("wait", 10) for e in events) == 3
            deferred.append(index)

        def raw(pointers, handle):
            assert pointers == (101, 102)
            raw_calls.append((index, handle))
            if index == 3 and failure == "submit":
                raise RuntimeError("submit failure")
            return not (index == 1 and failure == "decline")

        submit.raw_ready = lambda: True
        submit.raw = raw
        return submit

    calls = tuple(map(submitter, range(6)))
    groups = launch._lpt_stream_groups((10, 8, 7, 6, 4, 2))
    assert groups == ((0,), (1,), (2, 5), (3, 4))

    def run():
        return eager.fork_join(torch.device("cuda:0"), calls, (object(), object()), stream_groups=groups)

    if failure == "capture":
        assert not run() and not raw_calls and not events
        return
    if failure in ("submit", "wait"):
        with pytest.raises(RuntimeError, match="failure"):
            run()
    else:
        assert run()
        assert set(raw_calls) == {(i, 10 * (s + 1)) for s, group in enumerate(groups) for i in group}
    assert [e for e in events if e[0] == "start"] == [
        ("start", "record", 10),
        ("start", "wait", 20),
        ("start", "wait", 30),
        ("start", "wait", 40),
    ]
    for i in range(1, 4):
        assert (f"done{i}", "record", 10 * (i + 1)) in events and (f"done{i}", "wait", 10) in events
    assert (("sync", 40) in events) == (failure == "wait")
    assert deferred == ([1] if failure == "decline" else [])


@pytest.mark.parametrize("policy", ("0", None))
@pytest.mark.parametrize("ready", (False, True), ids=("cold", "warm"))
def test_bcd_launcher_joins_before_reduction(policy, ready, monkeypatch):
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("checks the launcher policy")
    if policy is None:
        monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    else:
        monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", policy)
    plan = _plan(_problem("mixed"))
    ir = plan.ir
    nodes = 3
    src, dst = torch.tensor([0, 1]), torch.tensor([1, 2])
    graph = Graph(src, dst, nodes)._triton_tensors(True)
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    x, y, w, g = _inputs(ir, nodes, src.numel())
    calls = []
    submitters = (lambda *args: calls.append("first"), lambda *args: calls.append("second"))
    monkeypatch.setattr(plan, "bind_static_bcd", lambda *args: submitters)

    def fork_join(device, bound, tensors):
        assert bound == submitters
        calls.append("try_fork")
        if ready:
            for submit in reversed(bound):
                submit(*tensors)
            calls.append("join")
        return ready

    def reduce(plan, partial, tracing):
        calls.append("reduce")
        assert partial.shape == (7, src.numel(), ir.dim_in2)
        return partial[0]

    monkeypatch.setattr(eager, "fork_join", fork_join)
    monkeypatch.setattr(launch, "_reduce_cd_dy", reduce)
    launch.run_bcd(g, x, y, w, src, dst, *graph[4:], nodes, ir.problem, variant=variant, plan=plan, interpret=True)
    if policy == "0":
        assert calls == ["first", "second", "reduce"]
    elif ready:
        assert calls == ["try_fork", "second", "first", "join", "reduce"]
    else:
        assert calls == ["try_fork", "first", "second", "reduce"]


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64), ids=("fp32", "fp64"))
def test_cuda_bcd_fork_join_matches_opt_out_and_capture(dtype, monkeypatch):
    if torch.get_default_dtype() != dtype:
        pytest.skip("runs once for each audited dtype")
    if launch.interpret_mode() or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires native sm_120 CUDA kernels")
    device = torch.device("cuda", torch.cuda.current_device())
    case = 4 if dtype == torch.float32 else 2
    plan = launch.Plan(_plan(_luna_problem(case)).ir)
    ir = plan.ir
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    monkeypatch.setattr(launch, "get_plan", lambda problem: plan)
    monkeypatch.setattr(eager, "_FORK_WORKERS", {})
    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")

    entries, parts = plan.resolve_bcd(dtype, variant, (True, True, True), device)
    if dtype == torch.float32:
        assert len(entries) == 2 and parts == sum((block.mul + 31) // 32 for block in ir.in1)
    else:
        assert len(entries) == 3 and parts == 8
    if any(entry.eager is None or not entry.eager.direct for entry in entries):
        pytest.skip("requires the compiled launcher ABI")

    streams = []
    original = eager._bind_direct

    def bind(compiled, grid, runtime):
        direct = original(compiled, grid, runtime)
        name = compiled.src.fn.__name__
        if direct is None or not name.startswith(("sform_bcd_", "sform_reduce_dy")):
            return direct

        def observe(args, stream):
            handled = direct(args, stream)
            if handled:
                streams.append((name, stream))
            return handled

        return observe

    monkeypatch.setattr(eager, "_bind_direct", bind)

    def forbid_record_stream(*args, **kwargs):
        pytest.fail("BCD may only retain caller allocations through its join")

    monkeypatch.setattr(torch.Tensor, "record_stream", forbid_record_stream)
    nodes = 4
    src = torch.tensor([0, 1, 0, 2, 2], device=device)
    dst = torch.tensor([2, 0, 1, 1, 3], device=device)
    graph = Graph(src, dst, nodes)
    caller = torch.cuda.current_stream(device)
    primary = torch.cuda.Stream(device=device)
    primary.wait_stream(caller)
    with torch.cuda.stream(primary):
        tensors = tuple(t.contiguous().to(device) for t in _inputs(ir, nodes, src.numel()))
        x, y, w, g = tensors
        x, y, w = (t.requires_grad_() for t in (x, y, w))
        operands = (x, y, w)
        graph_tensors = graph._triton_tensors(True)

        def step(operands):
            out = ops.sform_a(*operands, *graph_tensors, nodes, ir.problem, variant)
            return torch.autograd.grad(out, operands, g)

        step(operands)
        streams.clear()
        expected = step(operands)
        assert set(stream for _, stream in streams) == {primary.cuda_stream}
        assert not eager._FORK_WORKERS

        monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS")
        streams.clear()
        actual = step(operands)
        worker, _, _, _ = eager._FORK_WORKERS[device]
        assert worker != primary
        assert streams == [
            *((entry.kernel.__name__, worker.cuda_stream) for entry in entries[1::2]),
            *((entry.kernel.__name__, primary.cuda_stream) for entry in entries[::2]),
            ("sform_reduce_dy", primary.cuda_stream),
        ]

        # Release ephemeral operands and gradients before the caller synchronizes.
        # Their storage can immediately be reused on the primary stream.
        copies = []
        for _ in range(4):
            transient = tuple(t.detach().clone().requires_grad_() for t in operands)
            copies.append(tuple(t.detach().clone() for t in step(transient)))
            del transient
            scratch = tuple(torch.empty_like(t).fill_(float("nan")) for t in (*operands, *actual))
            del scratch

        streams.clear()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=primary):
            captured_outputs = step(operands)
        assert streams and set(stream for _, stream in streams) == {primary.cuda_stream}
        captured.replay()

    caller.wait_stream(primary)
    for result in (actual, *copies, captured_outputs):
        for got, want in zip(result, expected):
            assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))

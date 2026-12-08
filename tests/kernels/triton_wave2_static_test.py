"""Static graph plans for the LunaTP Table 1 and SpinGNN SOC shapes."""

import ast
import importlib.util

import pytest
import torch

from te3nn import o3
from te3nn.kernels.backends.triton import launch, static_cd, static_node
from te3nn.kernels.ir import lower_tensor_product

from _problems import interaction_tp_spec, spingnn_soc_tps


# arXiv:2610.18393, Table 1. C1 uses even parity for all degrees and C2
# carries l=3 edge and output irreps with only l<=2 in its input features.
_LUNA_WIDTHS = (
    (128, 64, 32),
    (128, 128, 128),
    (128, 64, 32, 32),
    (256, 256, 256, 256),
    (320, 96, 64, 32, 32),
    (128, 128, 128, 128, 128),
    (128, 64, 32, 32, 32, 32),
    (96, 96, 96, 96, 96, 96),
    (128, 64, 32, 32, 32, 32, 32),
    (64, 64, 64, 64, 64, 64, 64),
)

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")


def _luna_problem(case):
    widths = _LUNA_WIDTHS[case - 1]
    edge = o3.Irreps.spherical_harmonics(3 if case == 2 else len(widths) - 1, p=1 if case == 1 else -1)
    features = o3.Irreps((width, irrep) for width, (_, irrep) in zip(widths, edge))
    return interaction_tp_spec(features, edge, edge)


def _plan(spec):
    tp = o3.TensorProduct(*spec, backend="codegen", internal_weights=False, shared_weights=False, _optimize_einsums=False)
    return launch.get_plan(lower_tensor_product(tp))


def _assert_static(plan, dtype):
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    device = torch.device("cuda:0")
    for op in ("a", "b", "cd"):
        _, entries = plan.resolve(op, dtype, variant, device=device)
        assert entries and all(entry.unit.startswith(f"static:{op}:") for entry in entries)
    for description in plan.static_cd_sources():
        tree = ast.parse(description.text, filename=description.name)
        for fn in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
            (decorator,) = fn.decorator_list
            flags = next(kw.value for kw in decorator.keywords if kw.arg == "do_not_specialize")
            assert ast.literal_eval(flags) == ["acc_dy", "acc_dw"]
        if max(description.body[:3]) > 7:
            assert "noinline=True" in description.text
            assert "tl.static_assert(BE == 1)" in description.text
        assert "evict_first" in description.text and "evict_last" in description.text


@pytest.mark.parametrize("case", range(1, 11), ids=[f"C{i}" for i in range(1, 11)])
def test_luna_static_plans(case):
    _assert_static(_plan(_luna_problem(case)), torch.get_default_dtype())


@pytest.mark.parametrize("width", (16, 32, 64))
@pytest.mark.parametrize("lmax", (1, 2, 3))
def test_soc_static_plans(width, lmax):
    for spec in spingnn_soc_tps(num_features=width, lmax=lmax):
        _assert_static(_plan(spec), torch.get_default_dtype())


def test_static_cd_pack_offsets_are_disjoint(monkeypatch):
    plan = _plan(_luna_problem(1))
    monkeypatch.setattr(static_cd, "_PACK_PATHS", 1)
    sources = static_cd.sources(plan)
    assert sum(source.num_packs for source in sources) == len(plan.ir.paths)
    assert any(source.num_parts > 1 for source in sources)
    previous = 0
    entries = plan._resolve_static_cd(
        torch.get_default_dtype(), launch.TritonConfig(arch="sm_120"), (True, True), sources=sources
    )
    for source, entry in zip(sources, entries):
        assert entry.meta["DY_TILE_OFFSET"] == previous
        previous += source.num_parts * entry.grid_tail[1]


@pytest.mark.parametrize("case", [1, 2, 3, 4, 5, 6, 8, 10, "soc_l2", "soc_l3"])
def test_adjoint_chunk_policy_and_single_kernel_reuse(case, monkeypatch):
    # Exercise the production resolvers on the audited shapes. Bypass only device execution.
    spec = (
        spingnn_soc_tps(num_features=16, lmax=2 if case == "soc_l2" else 3)[1]
        if isinstance(case, str)
        else _luna_problem(case)
    )
    plan = _plan(spec)
    dtype = torch.get_default_dtype()
    high_path = case in (8, 10, "soc_l2", "soc_l3")
    if dtype == torch.float32:
        node_chunk = 1 if high_path else 2 if case in (5, 6) else 3
        cd_chunk = 1 if high_path else 2
    else:
        node_chunk = 1 if high_path or case in (5, 6) else 2
        cd_chunk = 1
    assert launch.node_multi_chunk_size(plan, "a", 3, dtype) == node_chunk
    assert launch.node_multi_chunk_size(plan, "b", 4, dtype) == min(node_chunk, 2)
    assert static_cd.multi_chunk_size(plan, dtype) == cd_chunk
    if case in ("soc_l2", "soc_l3"):
        assert static_node.operator_reuse_window(plan, "b", dtype) == 8
    if not high_path:
        return

    launched = []
    monkeypatch.setattr(launch, "_launch", lambda kernel, *args: launched.append(kernel))
    ir = plan.ir
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    index = torch.tensor([0])
    rowptr = torch.tensor([0, 1])
    x, y, w, g = (torch.ones(1, dim) for dim in (ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out))
    graph = (index, index, rowptr, 1, ir.problem, variant)
    launch.run_a(x, y, w, *graph, plan=plan)
    launch.run_b(g, y, w, *graph, plan=plan)
    launch.run_cd(g, x, y, w, index, index, ir.problem, variant=variant, plan=plan)
    warmed = set(launched)
    keys = plan._kernel_keys.copy()
    launched.clear()
    launch.run_a_multi(((x, y, w),) * 3, *graph, plan=plan)
    launch.run_b_multi(((g, y, w),) * 2, *graph, plan=plan)
    launch.run_cd_multi(((g, x, w),) * 2, ((g, x, y),) * 2, index, index, ir.problem, variant, plan=plan)
    assert launched and set(launched) == warmed
    assert plan._kernel_keys == keys


@pytest.mark.parametrize("case", [1, 2, 3])
def test_first_adjoint_cd_geometry(case, monkeypatch):
    dtype = torch.get_default_dtype()
    plan = _plan(_luna_problem(case))
    ir = plan.ir
    # Record the kernels actually submitted by run_cd, including any reduction.
    config = launch.TritonConfig(arch="sm_120")
    variant = launch._make_variant(plan, config)
    index = torch.tensor([0])
    g, x, y, w = (torch.ones(1, dim) for dim in (ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel))
    _, entries = plan.resolve("cd", dtype, variant, device=g.device)
    called = []
    monkeypatch.setattr(launch, "_launch", lambda kernel, *args: called.append(kernel))
    launch.run_cd(g, x, y, w, index, index, ir.problem, variant=variant, plan=plan)
    widths = (128,) if case == 2 else (32, 64, 128)
    assert [entry.unit for entry in entries] == [f"static:cd:{width}" for width in widths]
    assert called[: len(entries)] == [entry.kernel for entry in entries]
    if case == 2 and dtype == torch.float32:
        (entry,) = entries
        assert (entry.meta["BU"], entry.num_warps, entry.grid_tail[1]) == (128, 4, 1)
        assert len(called) == 1
    else:
        assert called[len(entries) :] == [plan.cd_reduction()]


def test_c4_fp64_a_tile():
    plan = _plan(_luna_problem(4))
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    _, (entry,) = plan.resolve("a", torch.float64, variant, device=torch.device("cuda:0"))
    assert (entry.meta["BU"], entry.num_warps) == (128, 4)


@pytest.mark.parametrize("angular", (1, 4))
@pytest.mark.parametrize("outputs", ((True, True), (True, False), (False, True)))
@pytest.mark.parametrize("chunk_size", (1, 2))
def test_static_multi_cd(angular, outputs, chunk_size, monkeypatch):
    if not launch.interpret_mode():
        pytest.skip("runs the Triton interpreter")
    parity = "e" if angular % 2 == 0 else "o"
    features = o3.Irreps(f"18x0e + 32x{angular}{parity}")
    edge = o3.Irreps(f"0e + {angular}{parity}")
    # Force both kinds of dy partials: multiple paths for one edge target
    # within a width bucket, and several channel tiles for its rows.
    monkeypatch.setattr(static_cd, "_PACK_PATHS", 1)
    monkeypatch.setattr(static_cd, "multi_chunk_size", lambda plan, dtype: chunk_size)
    plan = _plan(interaction_tp_spec(features, edge, edge))
    ir = plan.ir
    edges, nodes = 3, 2
    src, dst = torch.tensor([0, 1, 0]), torch.tensor([1, 0, 1])
    g, gg = (torch.randn(nodes, ir.dim_out) for _ in range(2))
    x, xx = (torch.randn(ir.dim_in1, nodes).T for _ in range(2))
    y, yy = (torch.randn(edges, ir.dim_in2) for _ in range(2))
    w = torch.randn(edges, ir.weight_numel)
    ww = torch.randn(edges, 1).expand_as(w)
    c_terms = ((g, x, w), (gg, x, ww), (g, xx, w)) if outputs[0] else ()
    d_terms = ((g, x, y), (g, xx, yy)) if outputs[1] else ()
    variant = launch._make_variant(plan, launch.TritonConfig(cd_block_channels=16, node_group_budget=0))
    from te3nn.kernels import ops

    reference = (
        sum(ops.sform_c(*term, src, dst, nodes, ir.problem) for term in c_terms) if c_terms else None,
        sum(ops.sform_d(*term, src, dst, nodes, ir.problem) for term in d_terms) if d_terms else None,
    )
    launched = []
    submit = launch._launch

    def observe(kernel, grid, args, meta, *options):
        if "acc_dy" in kernel.arg_names:
            assert not {"acc_dy", "acc_dw"}.intersection(meta)
            dy_arg = kernel.arg_names.index("acc_dy")
            dw_arg = kernel.arg_names.index("acc_dw")
            launched.append((kernel, args[dy_arg], args[dw_arg]))
        return submit(kernel, grid, args, meta, *options)

    monkeypatch.setattr(launch, "_launch", observe)
    before = set(plan._static_cd_multi)
    actual = launch.run_cd_multi(c_terms, d_terms, src, dst, ir.problem, variant, plan=plan)
    repeat = launch.run_cd_multi(c_terms, d_terms, src, dst, ir.problem, variant, plan=plan)
    # The K=1 branch executes only the per-width sources. K=2 caches the canonical
    # source selected by the live call, independent of the accumulation flags.
    assert launched and launched[0][1:] == (0, 0)
    assert any(dy for _, dy, _ in launched) == bool(c_terms)
    assert any(dw for _, _, dw in launched) == bool(d_terms and chunk_size == 1)
    for kernel, _, _ in launched:
        assert set(kernel.kwargs["do_not_specialize"]) == {"acc_dy", "acc_dw"}
    if chunk_size == 1:
        assert set(plan._static_cd_multi) == before
    else:
        assert plan._static_cd_multi
        for _, (entry,), partials in plan._static_cd_multi.values():
            assert entry.unit == "static:cd:multi" and partials > 1
            assert not {"acc_dy", "acc_dw"}.intersection(entry.meta)
    rtol, atol = (1.3e-6, 1e-5) if g.dtype == torch.float32 else (1e-9, 1e-10)
    for got, repeated, want in zip(actual, repeat, reference):
        if want is None:
            assert got is repeated is None
        else:
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
            assert torch.equal(got.view(torch.uint8), repeated.view(torch.uint8))

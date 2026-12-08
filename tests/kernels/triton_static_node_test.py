"""Static path packing and execution of writable node targets."""

import importlib.util
import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.backends.triton import launch, merged, static_node
from te3nn.kernels.ir import lower_tensor_product

from _problems import interaction_tp_spec, spingnn_tp

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")


def test_static_packs_partition_targets_and_reuse_operands():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("problem structure is independent of the default dtype")
    ir = lower_tensor_product(spingnn_tp(1, 16, lmax=2, dtype=torch.float64))
    plan = launch.get_plan(ir)
    for op, target_index in (("a", "i_out"), ("b", "i_in1")):
        targets = ir.out if op == "a" else ir.in1
        classes = merged.merged_classes(plan, op, merged.MergePolicy())
        assert classes and all(static_node.eligible(plan, cls) for cls in classes)
        for cls in classes:
            expected_offsets = {
                ir.paths[q].weight_offset: targets[getattr(ir.paths[q], target_index)]
                for g in cls.groups
                for q in ir.groups[g].paths
            }
            for beta in static_node.GROUP_BUDGETS:
                packs = static_node.path_packs(plan, op, cls, beta)
                assert sorted(p.weight for pack in packs for p in pack) == sorted(expected_offsets)
                owned = set()
                for pack in packs:
                    blocks = {expected_offsets[p.weight] for p in pack}
                    assert sum(block.dim for block in blocks) <= beta
                    assert not owned & {block.offset for block in blocks}
                    owned.update(block.offset for block in blocks)
                    assert tuple(p.weight for p in pack) == tuple(sorted(p.weight for p in pack))
                assert owned == {block.offset for block in expected_offsets.values()}
            description = plan.static_node_source(op, cls, 8)
            count, source = description.num_packs, description.text
            assert count <= cls.num_targets and "tl.load(itab_ptr" not in source
            assert "acc" in source and "tl.full((BE, BU)," in source
            assert "tl.sum(tile" in source
    off = launch._make_variant(plan, launch.TritonConfig(node_group_budget=0))
    config = launch.TritonConfig(node_group_budget=8)
    static = launch._make_variant(plan, config)
    assert off != static and launch.parse_variant(static).node_group_budget == 8
    counts = merged.launch_counts(plan, config=config)
    assert (counts["a"], counts["b"]) == (1, 1)
    table_counts = merged.launch_counts(plan, config=launch.TritonConfig(node_group_budget=0, cd_static=False))
    assert table_counts == {"a": 3, "b": 3, "cd": 3}

    for op, target_index in (("a", "i_out"), ("b", "i_in1")):
        blocks = ir.out if op == "a" else ir.in1
        assert static_node.operator_eligible(plan, op, merged.MergePolicy())
        assert not static_node.operator_eligible(plan, op, merged.MergePolicy(enabled=False))
        assert not static_node.operator_eligible(plan, op, merged.MergePolicy(max_nonzeros=1))
        groups = [index for cls in plan.classes[op] for index in cls.groups]
        pack_budget = static_node.operator_pack_budget(op, 8)
        paths = static_node._path_packs(plan, op, groups, pack_budget)
        assert sorted(path.weight for pack in paths for path in pack) == sorted(p.weight_offset for p in ir.paths)
        expected = {blocks[getattr(path, target_index)].offset for path in ir.paths}
        target_packs = [{path.target for path in pack} for pack in paths]
        assert set.union(*target_packs) == expected
        assert sum(map(len, target_packs)) == len(expected)
        scalar = static_node.operator_source(plan, op, 8, scalar_edge=True)
        packed = static_node.operator_source(plan, op, 8)
        assert scalar.key != packed.key and scalar.num_packs == packed.num_packs == len(paths)
        assert "tl.sum(tile" not in scalar.text and "tl.sum(tile" in packed.text
        assert "tl.load(itab_ptr" not in scalar.text and "tl.load(itab_ptr" not in packed.text
        assert 'do_not_specialize=["acc_out"]' in scalar.text and 'do_not_specialize=["acc_out"]' in packed.text


@pytest.mark.parametrize("coalesced", (False, True))
def test_static_nodes_match_table_kernels(coalesced):
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("run on a CUDA device or in the Triton interpreter")
    device = "cpu" if interpret else "cuda"
    dtype = torch.get_default_dtype()
    irreps = o3.Irreps("32x0e+32x1o+32x2e")
    edge = o3.Irreps("0e+1o+2e")
    paths = [
        (i, j, irrep)
        for i, (_, a) in enumerate(irreps)
        for j, (_, b) in enumerate(edge)
        for _, irrep in irreps
        if irrep in a * b
    ]
    out = o3.Irreps([(32, irrep) for _, _, irrep in paths])
    instructions = [(i, j, k, "uvu", True) for k, (i, j, _) in enumerate(paths)]
    tp = o3.TensorProduct(irreps, edge, out, instructions, internal_weights=False, shared_weights=False)
    ir = lower_tensor_product(tp)
    plan = launch.get_plan(ir)
    src = torch.tensor((0, 2, 0, 1, 1, 2, 2, 1, 3), device=device)
    dst = torch.tensor((1, 1, 2, 0, 2, 0, 1, 2, 2), device=device)
    graph = Graph(src, dst, 5)
    generator = torch.Generator().manual_seed(12)
    x, y, w = [
        torch.randn(shape, generator=generator).to(device)
        for shape in ((5, ir.dim_in1), (9, ir.dim_in2), (9, ir.weight_numel))
    ]
    table = launch._make_variant(plan, launch.TritonConfig(node_group_budget=0))
    static = launch._make_variant(plan, launch.TritonConfig(node_group_budget=8, node_coalesced=coalesced))
    assert plan._node_sources
    operands = x, y, w, src, graph.dst_perm, graph.dst_rowptr, 5, plan.key
    reference = launch.run_a(*operands, variant=table)
    actual = launch.run_a(*operands, variant=static)
    rtol, atol = (1.3e-6, 1e-5) if dtype == torch.float32 else (1e-9, 1e-10)
    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
    assert torch.equal(actual, launch.run_a(*operands, variant=static))
    ordered = Graph(src, dst, 5, schedule_by_degree=True)
    _, _, order_perm, order_rowptr, _, _ = ordered._triton_tensors(False)
    assert torch.equal(actual, launch.run_a(x, y, w, src, order_perm, order_rowptr, 5, plan.key, variant=static))


def test_unified_scalar_operators_against_table():
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("run on a CUDA device or in the Triton interpreter")
    device = "cpu" if interpret else "cuda"
    dtype = torch.get_default_dtype()
    irreps = o3.Irreps("16x0e+16x1o+16x2e")
    edge = o3.Irreps("0e+1o+2e")
    instructions = [
        (i, j, k, "uvu", True)
        for i, (_, a) in enumerate(irreps)
        for j, (_, b) in enumerate(edge)
        for k, (_, c) in enumerate(irreps)
        if c in a * b
    ]
    tp = o3.TensorProduct(irreps, edge, irreps, instructions, internal_weights=False, shared_weights=False)
    plan = launch.get_plan(lower_tensor_product(tp))
    ir = plan.ir
    src = torch.tensor((0, 2, 0, 1, 1, 2, 2, 1, 3), device=device)
    dst = torch.tensor((1, 1, 2, 0, 2, 0, 1, 2, 2), device=device)
    graph = Graph(src, dst, 5, schedule_by_degree=True)
    gen = torch.Generator().manual_seed(17)
    x, y, w = [
        torch.randn(shape, generator=gen).to(device) for shape in ((5, ir.dim_in1), (9, ir.dim_in2), (9, ir.weight_numel))
    ]
    table = launch._make_variant(plan, launch.TritonConfig(node_group_budget=0))
    _, _, dst_perm, dst_row, src_perm, src_row = graph._triton_tensors(True)
    for op, run, index, perm, rowptr in (
        ("a", launch.run_a, src, dst_perm, dst_row),
        ("b", launch.run_b, dst, src_perm, src_row),
    ):
        reference = run(x, y, w, index, perm, rowptr, 5, plan.key, variant=table)
        description = static_node.operator_source(plan, op, 8, scalar_edge=True)
        kernel = static_node.load_kernel(description, plan._kernel_keys)
        out = torch.full_like(reference, float("nan"))
        args = x, y, w, out, index, perm, rowptr, index, x
        head = 0, description.num_packs, 16, ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out
        options = dict(BE=1, BU=16, STAGES=1, ORDERED=True, SCALAR_EDGE=True, COMPENSATED=True)
        grid = 5, description.num_packs, 1
        kernel[grid](*args, *head, 0, **options, num_warps=1)
        rtol, atol = (1.3e-6, 1e-5) if dtype == torch.float32 else (1e-9, 1e-10)
        torch.testing.assert_close(out, reference, rtol=rtol, atol=atol)
        saved = out.clone()
        out.fill_(float("nan"))
        kernel[grid](*args, *head, 0, **options, num_warps=1)
        assert torch.equal(out, saved)
        if not interpret:
            binaries = kernel.device_caches[torch.cuda.current_device()][0]
            binary_count = len(binaries)
        kernel[grid](*args, *head, 1, **options, num_warps=1)
        assert torch.equal(out, saved + saved)
        if not interpret:
            assert len(binaries) == binary_count


@pytest.mark.parametrize("edge_tile", (1, 2))
def test_mixed_width_node_multi_matches_separate_terms(edge_tile, monkeypatch):
    import triton.language as tl

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("run on a CUDA device or in the Triton interpreter")
    device = "cpu" if interpret else "cuda"
    dtype = torch.get_default_dtype()
    irreps_in = o3.Irreps("19x0e+32x2e+17x4e")
    irreps_edge = o3.Irreps("0e+2e")
    irreps_out = o3.Irreps("19x0e+32x2e+17x4e+19x2e")
    instructions = [
        (i, j, k, "uvu", True, 0.37 + 0.09 * i + j)
        for i, (width, left) in enumerate(irreps_in)
        for j, (_, right) in enumerate(irreps_edge)
        for k, (out_width, out) in enumerate(irreps_out)
        if width == out_width and out in left * right
    ]
    tp = o3.TensorProduct(
        irreps_in, irreps_edge, irreps_out, instructions, internal_weights=False, shared_weights=False, backend="codegen"
    )
    plan = launch.get_plan(lower_tensor_product(tp))
    ir = plan.ir
    src = torch.tensor((0, 2, 1, 1, 2, 2), device=device)
    dst = torch.tensor((1, 1, 0, 2, 0, 1), device=device)
    graph = Graph(src, dst, 4, schedule_by_degree=True)
    _, _, dperm, drow, sperm, srow = graph._triton_tensors(True)
    generator = torch.Generator().manual_seed(417)

    def random(rows, width):
        return torch.randn((rows, width), generator=generator, dtype=dtype).to(device)

    yy = random(len(src), ir.dim_in2), random(ir.dim_in2, len(src)).T
    ww = random(len(src), ir.weight_numel), random(1, 1).expand(len(src), ir.weight_numel)
    static = launch._make_variant(plan, launch.TritonConfig(block_edges=edge_tile, node_coalesced=True))
    for mode, basic, multi, indices, width in (
        ("a", launch.run_a, launch.run_a_multi, (src, dperm, drow), ir.dim_in1),
        ("b", launch.run_b, launch.run_b_multi, (dst, sperm, srow), ir.dim_out),
    ):
        v0, v1 = random(4, width), random(width, 4).T
        y0, y1 = yy
        w0, w1 = ww
        terms = ((v0, y0, w0), (v1, y0, w0), (v0, y1, w0), (v0, y0, w1), (v1, y1, w1), (v1, y0, w1))
        shape = (*indices, 4, plan.key, static)
        outputs = sum(basic(*term, *shape) for term in terms)
        result = multi(terms, *shape)
        torch.testing.assert_close(
            result, outputs, rtol=2e-6 if dtype == torch.float32 else 1e-9, atol=2e-5 if dtype == torch.float32 else 1e-10
        )
        assert torch.equal(result.view(torch.uint8), multi(terms, *shape).view(torch.uint8))
        entries = [
            entry for key, entry in plan._launches.items() if key[:2] == (mode, "multi") and key[2:4] == (dtype, static)
        ]
        assert len(entries) == 1
        assert entries[0].grid_tail[1] == 1 and entries[0].meta["BE"] == 1
        assert "acc_out" in entries[0].kernel.arg_names
        assert entries[0].kernel.fn.__annotations__["acc_out"] is tl.int32
        if not interpret:
            assert "acc_out" in entries[0].kernel.do_not_specialize
        # Splitting all terms into singletons must select the same sources as
        # the separate calls above, including for noncontiguous cotangents.
        kernel_keys = plan._kernel_keys.copy()
        with monkeypatch.context() as patch:
            patch.setattr(plan, "single_term_adjoint", lambda dtype: True)
            singletons = multi(terms, *shape)
        torch.testing.assert_close(
            singletons, outputs, rtol=2e-6 if dtype == torch.float32 else 1e-9, atol=2e-5 if dtype == torch.float32 else 1e-10
        )
        assert plan._kernel_keys == kernel_keys


def test_high_path_soc_b_shares_relative_offsets():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("FP64 SOC register-pressure regression")
    tp = spingnn_tp(1, 16, lmax=3, backend="codegen", _optimize_einsums=False)
    ir = lower_tensor_product(tp)
    plan = launch.get_plan(ir)
    kwargs = dict(scalar_edge=True, componentwise=True)
    fp64 = plan.operator_node_source("b", 8, dtype=torch.float64, **kwargs)
    fp32 = plan.operator_node_source("b", 8, dtype=torch.float32, **kwargs)
    assert "weight1 = offset_shift" in fp64.text
    assert "offset_shift" not in fp32.text
    if launch.interpret_mode():
        graph = Graph(torch.tensor([0]), torch.tensor([1]), 2)
        src, dst, _, _, perm, rowptr = graph._triton_tensors(True)
        g, y, w = (torch.randn(rows, width) for rows, width in ((2, ir.dim_out), (1, ir.dim_in2), (1, ir.weight_numel)))
        result = launch.run_b(g, y, w, dst, perm, rowptr, 2, plan.key)
        x = torch.zeros(2, ir.dim_in1, requires_grad=True)
        (reference,) = torch.autograd.grad(tp(x[src], y, w), x, g[dst])
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)


def test_c4_fp64_static_forward_matches_table():
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("run on a CUDA device or in the Triton interpreter")
    device = "cpu" if interpret else "cuda"
    dtype = torch.float64
    irreps = o3.Irreps("256x0e+256x1o+256x2e+256x3o")
    edge = o3.Irreps.spherical_harmonics(3)
    spec = interaction_tp_spec(irreps, edge, irreps)
    with torch.autocast(device_type=device, enabled=False):
        tp = o3.TensorProduct(*spec, backend="codegen", internal_weights=False, shared_weights=False).to(
            device=device, dtype=dtype
        )
    plan = launch.get_plan(lower_tensor_product(tp))
    static = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    table = launch._make_variant(plan, launch.TritonConfig(arch="sm_120", node_group_budget=0))
    assert plan.operator_node_budget("a", launch.parse_variant(static), launch.merged.parse_merge(static), dtype) > 0
    src = torch.tensor((0, 2, 1, 1, 2, 0), device=device)
    dst = torch.tensor((1, 1, 0, 2, 0, 2), device=device)
    graph = Graph(src, dst, 4)
    _, _, permutation, rowptr, _, _ = graph._triton_tensors(True)
    x = torch.randn((4, tp.irreps_in1.dim), device=device, dtype=dtype)
    y = torch.randn((len(src), tp.irreps_in2.dim), device=device, dtype=dtype)
    w = torch.randn((len(src), tp.weight_numel), device=device, dtype=dtype)
    expected = launch.run_a(x, y, w, src, permutation, rowptr, 4, plan.key, variant=table)
    got = launch.run_a(x, y, w, src, permutation, rowptr, 4, plan.key, variant=static)
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-10)
    assert torch.equal(
        got.view(torch.uint8), launch.run_a(x, y, w, src, permutation, rowptr, 4, plan.key, variant=static).view(torch.uint8)
    )

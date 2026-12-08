"""Deterministic CD channel tiling and disjoint weight-gradient stores."""

import importlib.util

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels import ops as folded
from te3nn.kernels.backends.triton import launch, merged, ops
from te3nn.kernels.ir import lower_tensor_product


pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs Triton")


def _case(dtype, device):
    # The scalar edge block has paths with both 32 and 128 channels. With BU=32, the scalar and vector
    # blocks do not have the same number of partials. This also exercises multiple legacy writers to one block.
    tp = o3.TensorProduct(
        "32x0e + 128x1o",
        "1x0e + 1x1o",
        "32x0e + 128x1o + 128x0e",
        [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 2, "uvu", True)],
        shared_weights=False,
        internal_weights=False,
    )
    ir = lower_tensor_product(tp)
    num_nodes, num_edges = 5, 13
    generator = torch.Generator(device=device).manual_seed(1234)
    src, dst = (torch.randint(num_nodes, (num_edges,), device=device, generator=generator) for _ in range(2))
    graph = Graph(src, dst, num_nodes)
    graph_tensors = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    shapes = ((num_nodes, ir.dim_out), (num_nodes, ir.dim_in1), (num_edges, ir.dim_in2), (num_edges, ir.weight_numel))
    g, x, y, w = (torch.randn(shape, device=device, dtype=dtype, generator=generator) * 0.1 for shape in shapes)
    return ir, (g, x, y, w), graph_tensors, num_nodes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "policy,static", [(merged.MergePolicy(), False), (merged.MergePolicy(enabled=False), False), (merged.MergePolicy(), True)]
)
def test_tiled_cd_mixed_channel_counts(dtype, policy, static):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("checks explicit dtypes in the float64 session")
    device = "cpu" if launch.interpret_mode() else "cuda"
    if device == "cuda" and not (torch.cuda.is_available() and launch.device_support(torch.device(device))[0]):
        pytest.skip("needs a GPU supported by the Triton backend or TRITON_INTERPRET=1")
    ir, (g, x, y, w), graph_tensors, num_nodes = _case(dtype, device)
    src, dst = graph_tensors[:2]
    key = folded.register_problem(ir)
    config = launch.TritonConfig(cd_block_channels=32, block_edges=4, cd_static=static)
    try:
        launch.set_config(config, problem=key)
        merged.set_merge(policy, problem=key)
        variant = launch.variant(key)
        entries = launch.get_plan(ir).launches("cd", dtype, variant, device=g.device)
        expected_tiles = {4} if policy.enabled and not static else {1, 4}
        assert {entry.grid_tail[1] for entry in entries} == expected_tiles
        if static:
            assert [entry.unit for entry in entries] == ["static:cd:32", "static:cd:128"]
            assert [entry.meta["DY_TILE_OFFSET"] for entry in entries] == [0, 1]
        dy, dw = ops.sform_cd(g, x, y, w, *graph_tensors, num_nodes, key, variant)
        assert torch.equal(dy, ops.sform_c(g, x, w, *graph_tensors, num_nodes, key, variant))
        assert torch.equal(dw, ops.sform_d(g, x, y, *graph_tensors, num_nodes, key, variant))
        for first, second in zip((dy, dw), ops.sform_cd(g, x, y, w, *graph_tensors, num_nodes, key, variant)):
            assert torch.equal(first, second)
        rtol, atol = (1.3e-6, 1e-5) if dtype == torch.float32 else (1e-9, 1e-10)
        torch.testing.assert_close(dy, folded.sform_c(g, x, w, src, dst, num_nodes, key), rtol=rtol, atol=atol)
        torch.testing.assert_close(dw, folded.sform_d(g, x, y, src, dst, num_nodes, key), rtol=rtol, atol=atol)
    finally:
        launch.set_config(None, problem=key)
        merged.set_merge(None, problem=key)


def test_static_cd_affine_and_constant_templates():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("runs in the float64 session")
    device = "cpu" if launch.interpret_mode() else "cuda"
    if device == "cuda" and not (torch.cuda.is_available() and launch.device_support(torch.device(device))[0]):
        pytest.skip("needs a GPU supported by the Triton backend or TRITON_INTERPRET=1")
    # The first two targets share one template with affine edge/weight offsets; the third has fixed offsets.
    tp = o3.TensorProduct(
        "16x1o",
        "1x0e + 1x0e + 1x1o",
        "16x1o + 16x0e",
        [(0, 0, 0, "uvu", True), (0, 1, 0, "uvu", True), (0, 2, 1, "uvu", True)],
        shared_weights=False,
        internal_weights=False,
    )
    ir = lower_tensor_product(tp)
    plan = launch.get_plan(ir)
    variant = launch._make_variant(plan, launch.TritonConfig(cd_static=True))
    (source,) = plan.static_cd_sources()
    assert "edge_off0 += (pack.to(tl.int64)" in source.text
    assert source.text.count("edge_off0 = tl.full((),") == 2
    src = torch.tensor([0, 1, 0], device=device)
    dst = torch.tensor([1, 0, 1], device=device)
    torch.manual_seed(3114)
    shapes = ((2, ir.dim_out), (2, ir.dim_in1), (3, ir.dim_in2), (3, ir.weight_numel))
    g, x, y, w = (torch.randn(shape, device=device) for shape in shapes)
    key = folded.register_problem(ir)
    dy, dw = launch.run_cd(g, x, y, w, src, dst, key, variant=variant)
    torch.testing.assert_close(dy, folded.sform_c(g, x, w, src, dst, 2, key), rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(dw, folded.sform_d(g, x, y, src, dst, 2, key), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("static", [False, True])
def test_tiled_cd_compile_and_capture(static):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("checks explicit dtypes in the float64 session")
    cuda = torch.device("cuda")
    if launch.interpret_mode() or not (torch.cuda.is_available() and launch.device_support(cuda)[0]):
        pytest.skip("needs a GPU supported by the Triton backend")
    ir, inputs, graph, num_nodes = _case(torch.float32, cuda)
    key = folded.register_problem(ir)
    try:
        launch.set_config(launch.TritonConfig(cd_block_channels=32, block_edges=4, cd_static=static), problem=key)
        variant = launch.variant(key)

        def cd(g, x, y, w):
            return ops.sform_cd(g, x, y, w, *graph, num_nodes, key, variant)

        expected = cd(*inputs)
        if static:

            class ConvolutionGrad(torch.nn.Module):
                def forward(self, g, x, y, w):
                    return cd(g, x, y, w)

            exported = torch.export.export(ConvolutionGrad(), inputs)
            for actual, reference in zip(exported.module()(*inputs), expected):
                torch.testing.assert_close(actual, reference, rtol=1.3e-6, atol=1e-5)
        compiled = torch.compile(cd, fullgraph=True)
        for actual, reference in zip(compiled(*inputs), expected):
            torch.testing.assert_close(actual, reference, rtol=1.3e-6, atol=1e-5)
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            outputs = cd(*inputs)
        cuda_graph.replay()
        assert all(torch.equal(actual, reference) for actual, reference in zip(outputs, expected))
    finally:
        launch.set_config(None, problem=key)
        torch._dynamo.reset()

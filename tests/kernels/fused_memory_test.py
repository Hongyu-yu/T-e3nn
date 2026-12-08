"""Numerical, memory-shape and streaming contracts for the Phase 3 interfaces."""

from contextlib import contextmanager

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph


@contextmanager
def precision(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def problem(family, backend, device):
    if family == "nosoc":
        irreps = o3.DIrreps
        a, b, c = "0e|0e", "1o|2e", "0e|1o"
        linear = o3.DecoupledLinear
    else:
        irreps = o3.Irreps
        a, b, c = "0ee", "1oe", ("1oo" if family == "soc" else "2ee")
        linear = o3.Linear
    inputs = irreps(f"2x{a} + 2x{b} + 2x{c}")
    edges = irreps(f"1x{a} + 1x{b} + 1x{c}")
    blocks, paths = [], []
    for i, (_, ir1) in enumerate(inputs):
        for j, (_, ir2) in enumerate(edges):
            for _, target in inputs:
                if target in ir1 * ir2:
                    paths.append((i, j, len(blocks), "uvu", True))
                    blocks.append((2, target))
    mid = irreps(blocks)
    out = irreps(f"2x{a} + 2x{b} + 2x{c}")
    conv = o3.TensorProductConv(inputs, edges, mid, paths, backend=backend, edge_scale=0.7).to(device)
    tail = linear(mid, out, biases=True).to(device)
    return conv, tail


def tiny_graph(device):
    src = torch.tensor([4, 1, 2, 0, 1, 4, 2, 0, 0, 2, 3, 1, 3], device=device)
    dst = torch.tensor([2, 0, 0, 0, 0, 0, 1, 1, 1, 3, 3, 4, 0], device=device)
    return Graph(src, dst, 6)


def derivatives(fn, args):
    value = fn(*args)
    loss = value.tanh().square().sum()
    first = torch.autograd.grad(loss, args, create_graph=True)
    second = torch.autograd.grad(sum(g.sin().sum() for g in first), args)
    return [value.detach()] + [v.detach() for v in first + second]


def check_values(wanted, actual, dtype):
    assert len(wanted) == len(actual)
    for a, b in zip(wanted, actual):
        torch.testing.assert_close(
            b, a, rtol=1.3e-6 if dtype == torch.float32 else 1e-9, atol=1e-5 if dtype == torch.float32 else 1e-10
        )
        if dtype == torch.float64 and a.numel():
            assert (a - b).abs().max() <= 1e-12 * a.abs().max().clamp_min(1.0)


@contextmanager
def reject_shapes(forbidden):
    # Inspect ephemeral factory/op results as well as tensors retained by autograd.
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class NoFullIntermediate(TorchDispatchMode):
        def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
            result = fn(*args, **(kwargs or {}))
            for tensor in tree_leaves(result):
                if isinstance(tensor, torch.Tensor):
                    assert tuple(tensor.shape) not in forbidden, (str(fn), tensor.shape)
            return result

    with NoFullIntermediate():
        yield


def exercise_m4(device, dtype, family):
    with precision(dtype):
        conv, tail = problem(family, "triton" if device == "cuda" else "folded", device)
        model = o3.TensorProductConvLinear(conv, tail, block_size=6)
        ref = torch.nn.ModuleDict({"conv": conv, "linear_2": tail})
        ref.load_state_dict(model.state_dict(), strict=True)
        model.load_state_dict(ref.state_dict(), strict=True)
        g = tiny_graph(device)
        x, y, w = (
            torch.randn(s, device=device).div(4).requires_grad_()
            for s in ((g.num_nodes, conv.irreps_in1.dim), (g.num_edges, conv.irreps_in2.dim), (g.num_edges, conv.weight_numel))
        )
        weights = (x, y, w, tail.weight, tail.bias)

        def ref_output(a, b, c, z, q):
            return tail(conv(a, b, c, graph=g), z, q)

        def fused(a, b, c, z, q):
            return model(a, b, c, graph=g, linear_weight=z, linear_bias=q)

        wanted = derivatives(ref_output, weights)
        with reject_shapes({(g.num_nodes, conv.irreps_out.dim)}):
            got = derivatives(fused, weights)
        check_values(wanted, got, dtype)
        if device == "cuda":
            repeated = derivatives(fused, weights)
            for i, (a, b) in enumerate(zip(got, repeated)):
                assert torch.equal(a, b), (i, (a - b).abs().max().item(), (a != b).sum().item())
        if dtype == torch.float64:
            # The reference Wigner generators live on CPU. The action on the
            # features and the convolution under test both execute on the target device.
            rotation = o3.rand_matrix()
            spin = o3.rand_matrix()

            def mat(ir):
                if family == "nosoc":
                    return ir.D_from_matrices(rotation, spin, k_inv=1, k_t=1).to(device)
                return ir.D_from_matrix(-rotation, time_reversal=True).to(device)

            transformed = fused(x @ mat(conv.irreps_in1).T, y @ mat(conv.irreps_in2).T, w, tail.weight, tail.bias)
            torch.testing.assert_close(transformed, got[0] @ mat(tail.irreps_out).T, atol=1e-10, rtol=1e-9)


def exercise_m3(device, dtype, bias):
    with precision(dtype):
        conv, _ = problem("soc", "triton" if device == "cuda" else "folded", device)
        model = o3.TensorProductConvRadial(conv, chunk_size=4)
        g = tiny_graph(device)
        shapes = [
            (g.num_nodes, conv.irreps_in1.dim),
            (g.num_edges, conv.irreps_in2.dim),
            (g.num_edges, 5),
            (5, conv.weight_numel),
        ]
        if bias:
            shapes.append((conv.weight_numel,))
        values = tuple(torch.randn(s, device=device).div(4).requires_grad_() for s in shapes)

        def separate(x, y, h, L, b=None):
            return conv(x, y, h @ L if b is None else (h @ L) + b, graph=g)

        def fused(x, y, h, L, b=None):
            return model(x, y, h, L, b, graph=g)

        wanted = derivatives(separate, values)
        with reject_shapes({(g.num_edges, conv.weight_numel)}):
            got = derivatives(fused, values)
        check_values(wanted, got, dtype)
        if device == "cuda":
            repeated = derivatives(fused, values)
            assert all(torch.equal(a, b) for a, b in zip(got, repeated))


def exercise_stream(device, tail):
    with precision(torch.float64):
        conv = o3.TensorProductConv(
            "2x0e",
            "1x0e",
            "2x0e+2x0e",
            [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", True)],
            backend="triton" if device == "cuda" else "folded",
        ).to(device)
        linear = o3.Linear(conv.irreps_out, "1x0e", biases=True).to(device)
        with torch.no_grad():
            linear.bias.fill_(0.7)
        seen = []

        def attributes(r, ids):
            seen.append(ids.numel())
            return (r.square().sum(-1, keepdim=True) + 1), r

        net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, conv.weight_numel)).to(device)
        module = o3.TensorProductConvLinear(conv, linear, block_size=2) if tail else conv
        stream = o3.StreamingConvolution(module, attributes, net, max_edges=3, max_nodes=2)
        graph = tiny_graph(device)
        x = torch.randn(graph.num_nodes, 2, device=device)
        pos = torch.randn(graph.num_nodes, 3, device=device).div(4).requires_grad_()
        shifts = torch.randn(graph.num_edges, 3, device=device).div(4)
        r = pos[graph.edge_src] - pos[graph.edge_dst] + shifts
        a, h = attributes(r, torch.arange(graph.num_edges, device=device))
        expected = conv(x, a, net(h), graph=graph)
        if tail:
            expected = linear(expected)

        def head(v):
            return v.tanh().square().sum(-1)

        e = head(expected).sum()
        f = -torch.autograd.grad(e, pos)[0]
        seen.clear()
        check_values(
            [expected, e, f],
            [stream(x, pos, graph, shifts), *stream.energy_and_forces(x, pos, graph, head, shifts)],
            torch.float64,
        )
        assert max(seen) <= 3
        e2, f2 = stream.energy_and_forces(x, pos, graph, head, shifts)
        assert torch.equal(f2, stream.energy_and_forces(x, pos, graph, head, shifts)[1])
        empty = Graph(graph.edge_src[:0], graph.edge_dst[:0], graph.num_nodes)
        result = stream(x, pos, empty)
        value, force = stream.energy_and_forces(x, pos, empty, head)
        assert torch.equal(force, torch.zeros_like(pos))
        torch.testing.assert_close(value, head(result).sum())


@pytest.mark.parametrize("family", ["o3", "soc", "nosoc"])
def test_m4_cpu(family):
    exercise_m4("cpu", torch.float64, family)


@pytest.mark.parametrize("bias", [True, False])
def test_m3_cpu(bias):
    exercise_m3("cpu", torch.float64, bias)


@pytest.mark.parametrize("tail", [True, False])
def test_stream_cpu(tail):
    exercise_stream("cpu", tail)


def test_stream_noncontiguous_edges_and_nonlinear_energy():
    """The chunk callback sees global IDs in the new destination order after graph edits."""
    with precision(torch.float64):
        conv = o3.TensorProductConv("1x0e", "1x0e", "1x0e", [(0, 0, 0, "uvu", True)], backend="folded")
        graph = tiny_graph("cpu")
        positions = torch.randn(graph.num_nodes, 3).requires_grad_()
        x = torch.randn(graph.num_nodes, 1)

        def attr(r, ids):
            return r.square().sum(-1, keepdim=True), (ids[:, None] + 1).to(r) / 10

        model = o3.StreamingConvolution(conv, attr, torch.nn.Identity(), max_edges=2, max_nodes=2)

        def head(out):
            return out.tanh().sum(-1)

        for reverse in (False, True):
            if reverse:
                graph.edge_dst.copy_(graph.edge_dst.flip(0))
            ids = torch.arange(graph.num_edges)
            a, w = attr(positions[graph.edge_src] - positions[graph.edge_dst], ids)
            expected = conv(x, a, w, graph=graph)
            energy = head(expected).sum()
            force = -torch.autograd.grad(energy, positions)[0]
            measured = model.energy_and_forces(x, positions, graph, head)
            check_values((energy, force), measured, torch.float64)


def exercise_one_middle_block(device):
    """One wide mid irrep still needs tiling when there is only one projection path."""
    with precision(torch.float64):
        conv = o3.TensorProductConv(
            "32x0e + 32x1o",
            "0e + 1o",
            "32x1o",
            [(0, 1, 0, "uvu", True), (1, 0, 0, "uvu", True)],
            backend="triton" if device == "cuda" else "folded",
        ).to(device)
        tail = o3.Linear(conv.irreps_out, "2x1o").to(device)
        fused = o3.TensorProductConvLinear(conv, tail, block_size=12)
        g = tiny_graph(device)
        x, y, w = (
            torch.randn(shape, device=device).div(4).requires_grad_()
            for shape in ((g.num_nodes, 128), (g.num_edges, 4), (g.num_edges, 64))
        )
        args = (x, y, w, tail.weight)

        def ref(x, y, w, linear):
            return tail(conv(x, y, w, graph=g), linear)

        def candidate(x, y, w, linear):
            return fused(x, y, w, graph=g, linear_weight=linear)

        expected = derivatives(ref, args)
        with reject_shapes({(g.num_nodes, 96)}):
            check_values(expected, derivatives(candidate, args), torch.float64)


def test_single_irrep_mid_cpu():
    exercise_one_middle_block("cpu")

import copy
import pickle

import numpy as np
import pytest
import torch

from te3nn.kernels import Graph


def _brute_force_csr(index, num_nodes):
    perm = sorted(range(len(index)), key=lambda e: (int(index[e]), e))  # stable by construction
    rowptr = [0]
    for n in range(num_nodes):
        rowptr.append(rowptr[-1] + sum(1 for i in index.tolist() if i == n))
    return torch.tensor(perm, dtype=torch.int64), torch.tensor(rowptr, dtype=torch.int64)


@pytest.mark.parametrize("num_nodes, num_edges", [(1, 1), (5, 13), (7, 40), (9, 0)])
def test_csr_matches_brute_force(num_nodes, num_edges):
    src = torch.randint(0, num_nodes, (num_edges,))
    dst = torch.randint(0, num_nodes, (num_edges,))
    g = Graph(src, dst, num_nodes)
    for index, perm, rowptr in ((dst, g.dst_perm, g.dst_rowptr), (src, g.src_perm, g.src_rowptr)):
        ref_perm, ref_rowptr = _brute_force_csr(index, num_nodes)
        assert perm.dtype == rowptr.dtype == torch.int64
        assert torch.equal(perm, ref_perm), "stable sort"
        assert torch.equal(rowptr, ref_rowptr)
        assert torch.equal(index[perm], torch.sort(index).values)
        for n in range(num_nodes):
            assert bool((index[perm[rowptr[n] : rowptr[n + 1]]] == n).all())
    assert g.num_nodes == num_nodes and g.num_edges == num_edges and g.device == torch.device("cpu")
    assert repr(g) == f"Graph(num_nodes={num_nodes}, num_edges={num_edges}, device=cpu)"


def test_sorted_input_is_not_sorted_again():
    dst = torch.tensor([0, 0, 1, 3, 3, 3])
    src = torch.tensor([2, 1, 0, 0, 1, 2])
    g = Graph(src, dst, 4)
    assert g.is_dst_sorted and not g.is_src_sorted
    assert torch.equal(g.dst_perm, torch.arange(6))
    assert torch.equal(g.dst_rowptr, torch.tensor([0, 2, 3, 3, 6]))  # node 2 is isolated
    assert torch.equal(g.src_perm, torch.tensor([2, 3, 1, 4, 0, 5]))
    assert g.dst_perm is g.dst_perm  # cached


def test_empty_graph_and_isolated_nodes():
    empty = torch.zeros(0, dtype=torch.int64)
    g = Graph(empty, empty, 3)
    assert g.num_edges == 0 and g.is_dst_sorted and g.is_src_sorted
    assert g.dst_perm.shape == (0,) and torch.equal(g.dst_rowptr, torch.zeros(4, dtype=torch.int64))
    assert torch.equal(g.src_rowptr, torch.zeros(4, dtype=torch.int64))
    g0 = Graph(empty, empty, 0)
    assert torch.equal(g0.dst_rowptr, torch.zeros(1, dtype=torch.int64))
    lonely = Graph(torch.tensor([0, 0]), torch.tensor([4, 4]), 6)
    assert torch.equal(lonely.dst_rowptr, torch.tensor([0, 0, 0, 0, 0, 2, 2]))


def test_repeated_edges_keep_their_order():
    src = torch.tensor([1, 0, 1, 1, 0])
    dst = torch.tensor([2, 2, 0, 2, 2])
    g = Graph(src, dst, 3)
    assert torch.equal(g.dst_perm, torch.tensor([2, 0, 1, 3, 4]))
    assert torch.equal(g.dst_rowptr, torch.tensor([0, 1, 1, 5]))


def test_degree_order_and_cached_triton_tensors_follow_edge_versions():
    src = torch.tensor([0, 1, 1, 2, 2, 3])
    dst = torch.tensor([1, 3, 1, 3, 1, 2])
    g = Graph(src, dst, 5, schedule_by_degree=True)
    assert g.dst_order.tolist() == [1, 3, 2, 0, 4]
    assert g.src_order.tolist() == [1, 2, 0, 3, 4]
    dst_only = g._triton_tensors(False)
    both = g._triton_tensors(True)
    assert g._triton_tensors(False) is dst_only and g._triton_tensors(True) is both
    assert dst_only[3] is both[3] and dst_only[4] is dst_only[5] and dst_only[4].numel() == 0
    for clone in (g, g.to("cpu"), copy.deepcopy(g), pickle.loads(pickle.dumps(g))):
        packed = clone._triton_tensors(True)
        assert torch.equal(packed[3], torch.cat((clone.dst_rowptr, clone.dst_order)))
        assert torch.equal(packed[5], torch.cat((clone.src_rowptr, clone.src_order)))
    dst.copy_(torch.tensor([0, 3, 0, 3, 2, 2]))
    updated = g._triton_tensors(True)
    assert updated is not both and g.dst_order.tolist() == [0, 2, 3, 1, 4]
    assert torch.equal(updated[3][:6], g.dst_rowptr)
    ordinary = Graph(src, dst, 5)
    assert ordinary._triton_tensors(True)[3] is ordinary.dst_rowptr
    assert torch.equal(ordinary.dst_order, g.dst_order)


def test_disjoint_union_of_frames():
    a = Graph(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]), 3)
    b = Graph(torch.tensor([1, 0]), torch.tensor([0, 1]), 2)
    c = Graph(torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64), 2)  # frame without edges
    u = Graph.disjoint_union([a, b, c])
    assert u.num_nodes == 7 and u.num_edges == 5
    assert torch.equal(u.edge_src, torch.tensor([0, 1, 2, 4, 3]))
    assert torch.equal(u.edge_dst, torch.tensor([1, 2, 0, 3, 4]))
    assert torch.equal(u.dst_rowptr, torch.tensor([0, 1, 2, 3, 4, 5, 5, 5]))
    with pytest.raises(ValueError):
        Graph.disjoint_union([])


def test_validation():
    ok = torch.tensor([0, 1])
    with pytest.raises(TypeError):
        Graph(ok.int(), ok, 2)
    with pytest.raises(TypeError):
        Graph([0, 1], ok, 2)
    with pytest.raises(ValueError):
        Graph(ok.view(1, 2), ok.view(1, 2), 2)
    with pytest.raises(ValueError):
        Graph(ok, torch.tensor([0, 1, 1]), 2)
    with pytest.raises(ValueError, match="range"):
        Graph(ok, torch.tensor([0, 2]), 2)
    with pytest.raises(ValueError, match="range"):
        Graph(torch.tensor([-1, 0]), ok, 2)
    with pytest.raises(ValueError):
        Graph(ok, ok, -1)
    Graph(ok, torch.tensor([0, 5]), 2, validate=False)  # unchecked on request
    assert Graph(ok, ok, torch.tensor(2)).num_nodes == 2
    for count in (np.int64(2), np.int32(3), np.uint8(4)):  # any integral number of nodes, stored as a Python int
        g = Graph(ok, ok, count)
        assert g.num_nodes == int(count) and type(g.num_nodes) is int
    for bad in (True, 2.0, np.float64(2.0), "2"):
        with pytest.raises(ValueError):
            Graph(ok, ok, bad)


def test_to_and_serialization():
    g = Graph(torch.tensor([2, 0, 1]), torch.tensor([1, 1, 0]), 3)
    perm = g.dst_perm
    moved = g.to("cpu")
    assert torch.equal(moved.dst_perm, perm) and torch.equal(moved.edge_src, g.edge_src)
    for clone in (copy.deepcopy(g), pickle.loads(pickle.dumps(g))):
        assert torch.equal(clone.dst_perm, perm) and torch.equal(clone.src_rowptr, g.src_rowptr)
        assert clone.num_nodes == 3


def _assert_views(g):
    for index, perm, rowptr in ((g.edge_dst, g.dst_perm, g.dst_rowptr), (g.edge_src, g.src_perm, g.src_rowptr)):
        ref_perm, ref_rowptr = _brute_force_csr(index, g.num_nodes)
        assert torch.equal(perm, ref_perm) and torch.equal(rowptr, ref_rowptr)
    assert g.is_dst_sorted == bool((g.edge_dst[1:] >= g.edge_dst[:-1]).all())
    assert g.is_src_sorted == bool((g.edge_src[1:] >= g.edge_src[:-1]).all())


def test_views_follow_in_place_changes_of_the_edge_tensors():
    """The cached CSR views are keyed on the version counters of the edge tensors: an in-place change of the indices of
    a reused graph rebuilds them (they used to be served stale), an unchanged graph keeps serving the cached tensors."""
    gen = torch.Generator().manual_seed(0)
    edge_index = torch.randint(0, 6, (2, 17), generator=gen)
    src, dst = edge_index[0], edge_index[1]  # views: they share the version counter of edge_index
    g = Graph(src, dst, 6)
    _assert_views(g)
    perm, rowptr = g.dst_perm, g.dst_rowptr
    assert g.dst_perm is perm and g.dst_rowptr is rowptr and g.revision == 0  # cached while nothing changes
    dst.copy_(torch.randint(0, 6, (17,), generator=gen))  # e.g. a neighbour list refreshed in place
    assert g.revision == 1 and not torch.equal(g.dst_perm, perm)
    _assert_views(g)
    perm = g.src_perm
    edge_index[0, :5] = torch.tensor([5, 5, 0, 5, 0])  # through the tensor the indices are views of
    assert g.revision == 2 and not torch.equal(g.src_perm, perm)
    _assert_views(g)
    dst.copy_(torch.sort(dst).values)  # the sorted flag follows too
    assert g.is_dst_sorted and torch.equal(g.dst_perm, torch.arange(17))
    _assert_views(g)
    perm = g.dst_perm
    with torch.no_grad():
        dst.add_(0)  # any in-place operation counts, even one that changes nothing
    assert g.dst_perm is not perm and torch.equal(g.dst_perm, perm) and g.revision == 4
    assert g.dst_perm is g.dst_perm and g.src_rowptr is g.src_rowptr and g.revision == 4


def test_in_place_changes_are_validated_again():
    src, dst = torch.tensor([0, 1, 2, 1]), torch.tensor([1, 2, 0, 0])
    g = Graph(src, dst, 3)
    assert torch.equal(g.dst_rowptr, torch.tensor([0, 2, 3, 4]))
    dst[0] = 3  # out of range now
    for _ in range(2):  # at every access, until the indices are valid again
        with pytest.raises(ValueError, match="range"):
            g.dst_perm
        with pytest.raises(ValueError, match="range"):
            g.src_rowptr
        with pytest.raises(ValueError, match="range"):
            g.revision
    with pytest.raises(ValueError, match="range"):
        Graph.disjoint_union([g, g])
    with pytest.raises(ValueError, match="range"):
        g.to("cpu")
    src[1] = -1
    dst[0] = 2
    with pytest.raises(ValueError, match="range"):  # the other tensor is checked as well
        g.dst_perm
    src[1] = 1
    _assert_views(g)
    assert torch.equal(g.dst_rowptr, torch.tensor([0, 2, 2, 4]))
    unchecked = Graph(src, dst, 3, validate=False)  # unchecked on request, also after a change
    unchecked.dst_perm
    dst[0] = 1
    _assert_views(unchecked)


def test_conversions_after_in_place_changes():
    """`Graph.to`, pickling and `Graph.disjoint_union` only ever see views of the current contents."""
    src, dst = torch.tensor([2, 0, 1, 1]), torch.tensor([1, 1, 0, 2])
    g = Graph(src, dst, 3)
    g.dst_perm, g.src_perm
    dst.copy_(torch.tensor([2, 0, 2, 0]))
    moved = g.to("cpu")
    assert not moved._cache  # the stale views were not carried over
    _assert_views(moved)
    g.dst_perm  # rebuilt for the new contents: carried over from now on
    for clone in (g.to("cpu"), copy.deepcopy(g), pickle.loads(pickle.dumps(g))):
        assert "dst_perm" in clone._cache and "src_perm" not in clone._cache
        _assert_views(clone)
    clone = pickle.loads(pickle.dumps(g))
    clone.edge_dst.copy_(torch.tensor([0, 0, 1, 1]))  # the loaded tensors are tracked like any other
    _assert_views(clone)
    with pytest.raises(ValueError, match="range"):  # and validated like those of the graph that was pickled
        clone.edge_dst[0] = 7
        clone.dst_perm
    union = Graph.disjoint_union([g, g])
    assert torch.equal(union.edge_dst, torch.tensor([2, 0, 2, 0, 5, 3, 5, 3]))
    _assert_views(union)
    union.edge_src[0] = 6  # a union of validated graphs validates its own later changes
    with pytest.raises(ValueError, match="range"):
        union.dst_perm
    old = dict(g.__getstate__())  # a graph pickled before the flag and the revision were kept
    del old["validate"], old["revision"]
    restored = Graph.__new__(Graph)
    restored.__setstate__(old)
    _assert_views(restored)
    assert restored.revision == 0


def test_inference_tensors_are_compared():
    """Inference tensors have no version counter: the graph keeps a copy of the indices and compares it."""
    with torch.inference_mode():
        src, dst = torch.tensor([2, 0, 1, 1, 0]), torch.tensor([1, 1, 0, 2, 2])
        assert src.is_inference()
        g = Graph(src, dst, 3)
        _assert_views(g)
        perm = g.dst_perm
        assert g.dst_perm is perm and g.revision == 0
        dst.copy_(torch.tensor([2, 2, 2, 0, 1]))
        assert g.revision == 1 and not torch.equal(g.dst_perm, perm)
        _assert_views(g)
        src[0] = 0
        _assert_views(g)
        assert g.revision == 2
        dst[0] = 3
        with pytest.raises(ValueError, match="range"):
            g.dst_rowptr
        dst[0] = 0
        _assert_views(g)
        _assert_views(g.to("cpu"))
        _assert_views(pickle.loads(pickle.dumps(g)))
    _assert_views(g)  # read outside of inference mode


def test_reused_graph_with_changed_edges_matches_the_reference():
    """A convolution called with a reused `Graph` whose edges changed in place computes the new graph on every backend
    (on CPU the triton backend runs the folded kernels; the interpreter check ``graph_in_place_edit`` covers its CSR)."""
    from te3nn import o3
    from te3nn.kernels import dispatch

    spec = ("2x0ee + 2x1oe", "0ee + 1oe", "2x0ee + 2x1oe", [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)])
    instructions = [(a, b, c, "uvu", True) for a, b, c in spec[3]]
    backends = ("codegen", "folded") + (("triton",) if "triton" in dispatch.available_backends() else ())
    convs = {b: o3.TensorProductConv(*spec[:3], instructions, backend=b) for b in backends}
    gen = torch.Generator().manual_seed(0)
    src, dst = torch.randint(0, 4, (9,), generator=gen), torch.randint(0, 4, (9,), generator=gen)
    conv = convs["codegen"]
    x = torch.randn(4, conv.irreps_in1.dim, generator=gen)
    y, w = torch.randn(9, conv.irreps_in2.dim, generator=gen), torch.randn(9, conv.weight_numel, generator=gen)
    graph = Graph(src, dst, 4)
    tolerance = 1e-12 if x.dtype == torch.float64 else 1e-5
    for _ in range(3):
        expected = convs["codegen"](x, y, w, src.clone(), dst.clone())
        for backend, conv in convs.items():
            assert (conv(x, y, w, graph=graph) - expected).abs().max() <= tolerance, backend
        dst.copy_(torch.randint(0, 4, (9,), generator=gen))
        src.copy_(torch.randint(0, 4, (9,), generator=gen))


def test_size_differs_guards_only_guardable_symbols():
    """Shape checks on symbolic sizes guard (a compiled program re-traces for other sizes) unless a symbol cannot be
    guarded (sizes of dynamo constants: `ConstantSource`); then only a statically known difference counts."""
    pytest.importorskip("torch._dynamo")
    from torch._dynamo.source import ConstantSource, LocalSource, TensorProperty, TensorPropertySource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from te3nn.kernels.graph import _guardable, _size_differs

    env = ShapeEnv()

    def size(value, base):
        source = TensorPropertySource(base, TensorProperty.SIZE, 1)
        return env.create_symintnode(env.create_symbol(value, source), hint=value, source=source)

    bound, constant = size(16, LocalSource("x")), size(5, ConstantSource("table"))
    assert _guardable(bound) and not _guardable(constant) and not _guardable(constant + bound)
    assert not _size_differs(bound, 16) and env.guards  # guarded: Eq(s0, 16)
    guards = len(env.guards)
    # (bound is now specialized to 16): no guard on the constant's symbol, even where its value would decide
    assert not _size_differs(constant, 7) and not _size_differs(constant + bound, 21) and len(env.guards) == guards
    assert _size_differs(constant, 1) and _size_differs(constant + bound, 3)  # statically known: sizes are >= 2

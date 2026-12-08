import copy
import pickle

import numpy as np
import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph, dispatch, ops
from te3nn.o3._tensor_product._conv import TensorProductConv
from te3nn.util.test import equivariance_error

from _problems import default_dtype, irregular_problem, reference_conv, relerr, spingnn_soc_tps

FP32_TOL = dict(rtol=1.3e-6, atol=1e-5)


def _spec(layer=1, num_features=1, lmax=1):
    """SpinGNN convolution (default: layer 2, nf=1, lmax=1: 104 paths, all (l, p, t) combinations)."""
    return spingnn_soc_tps(num_features=num_features, lmax=lmax)[layer]


_TP_CACHE = {}


def _pair(edge_scale=1.0, chunk_size=None, spec=None, name="default"):
    """(codegen conv, folded conv) wrapping the same front-end TensorProduct (built once per module and dtype)."""
    dtype = torch.get_default_dtype()
    if (name, dtype) not in _TP_CACHE:
        f_in, edge, mid, ins = spec or _spec()
        with default_dtype(dtype):
            _TP_CACHE[name, dtype] = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False)
    tp = _TP_CACHE[name, dtype]
    ref = TensorProductConv.from_tensor_product(tp, backend="codegen", edge_scale=edge_scale)
    new = TensorProductConv.from_tensor_product(tp, backend="folded", edge_scale=edge_scale, chunk_size=chunk_size)
    return ref, new


def _close(a, b):
    if a.dtype == torch.float64:
        assert relerr(a, b) <= 1e-12, relerr(a, b)
    else:
        torch.testing.assert_close(a, b, **FP32_TOL)


def _inputs(conv, num_nodes, src, dst, seed=0):
    gen = torch.Generator().manual_seed(seed)
    dtype = torch.get_default_dtype()
    x = torch.randn(num_nodes, conv.irreps_in1.dim, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(src.shape[0], conv.irreps_in2.dim, generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn(src.shape[0], conv.weight_numel, generator=gen, dtype=torch.float64).to(dtype)
    return x, y, w


def _check_same(ref, new, x, y, w, src, dst, **kwargs):
    """Forward and first derivatives of both backends (and the explicit reference formula) agree."""
    xs = [x.clone().requires_grad_(True) for _ in range(3)]
    ys = [y.clone().requires_grad_(True) for _ in range(3)]
    ws = [w.clone().requires_grad_(True) for _ in range(3)]
    outs = [
        ref(xs[0], ys[0], ws[0], src, dst, **kwargs),
        new(xs[1], ys[1], ws[1], src, dst, **kwargs),
        reference_conv(ref.tp, xs[2], ys[2], ws[2], src, dst, ref.edge_scale),
    ]
    assert outs[1].shape == (x.shape[0], ref.irreps_out.dim)
    grads = [torch.autograd.grad(torch.tanh(o).sum(), (a, b, c)) for o, a, b, c in zip(outs, xs, ys, ws)]
    for i in (1, 2):
        _close(outs[i].detach(), outs[0].detach())
        for g, g0 in zip(grads[i], grads[0]):
            _close(g, g0)


def test_auto_selects_fastest_native_backend():
    f_in, edge, mid, ins = _spec(layer=0)
    expected_auto = "triton" if "triton" in dispatch.available_backends() else "folded"
    conv = TensorProductConv(f_in, edge, mid, ins)
    assert conv.backend == expected_auto and conv.requested_backend == "auto"
    assert dispatch.resolve_backend("auto") == expected_auto
    assert TensorProductConv(f_in, edge, mid, ins, backend="codegen").backend == "codegen"
    assert TensorProductConv(f_in, edge, mid, ins, backend="folded").backend == "folded"
    assert f"backend='{expected_auto}'" in repr(conv)
    # the front end is an ordinary TensorProduct with per-edge weights
    assert isinstance(conv.tp, o3.TensorProduct) and not conv.tp.shared_weights and not conv.tp.internal_weights
    assert conv.weight_numel == conv.tp.weight_numel and conv.instructions == conv.tp.instructions


def test_backend_registry():
    assert {"codegen", "folded"} <= set(dispatch.list_backends())
    assert {"codegen", "folded"} <= set(dispatch.available_backends())
    with pytest.raises(ValueError):
        dispatch.get_backend("no-such-backend")
    with pytest.raises(ValueError):
        dispatch.register_backend("codegen", dispatch.CodegenRunner.from_tensor_product)
    with pytest.raises(ValueError):
        dispatch.register_backend("auto", dispatch.CodegenRunner.from_tensor_product)
    f_in, edge, mid, ins = _spec(layer=0)
    with pytest.raises(ValueError):
        TensorProductConv(f_in, edge, mid, ins, backend="no-such-backend")


@pytest.mark.parametrize("edge_scale", [1.0, 0.37])
def test_folded_matches_codegen(edge_scale):
    ref, new = _pair(edge_scale=edge_scale)
    assert new.backend == "folded" and new.tp is ref.tp
    if edge_scale != 1.0:  # folded into the coefficients: a different problem key
        assert new._runner.ir.scale == edge_scale
    num_nodes = 6
    src, dst = torch.randint(0, num_nodes, (17,)), torch.randint(0, num_nodes, (17,))
    _check_same(ref, new, *_inputs(ref, num_nodes, src, dst), src, dst)


@pytest.mark.parametrize("case", ["unsorted", "empty", "isolated", "repeated", "frames", "chunk1", "chunk3"])
def test_graph_edge_cases(case):
    chunk = {"chunk1": 1, "chunk3": 3}.get(case)
    ref, new = _pair(chunk_size=chunk)
    num_nodes = 5
    if case == "empty":
        src = dst = torch.zeros(0, dtype=torch.int64)
    elif case == "isolated":  # nodes 0 and 4 have no edges at all
        src, dst = torch.tensor([1, 2, 3, 1]), torch.tensor([2, 3, 1, 3])
    elif case == "repeated":
        src, dst = torch.tensor([1, 1, 1, 0, 0]), torch.tensor([2, 2, 2, 2, 0])
    elif case == "frames":
        g = Graph.disjoint_union(
            [Graph(torch.tensor([0, 1, 1]), torch.tensor([1, 0, 2]), 3), Graph(torch.tensor([0, 1]), torch.tensor([1, 0]), 2)]
        )
        src, dst = g.edge_src, g.edge_dst
    else:  # unsorted (also used for the chunk sizes)
        src, dst = torch.tensor([4, 0, 3, 1, 0, 2, 4, 1]), torch.tensor([0, 3, 1, 4, 2, 2, 0, 3])
    _check_same(ref, new, *_inputs(ref, num_nodes, src, dst, seed=1), src, dst)


def test_graph_argument():
    ref, new = _pair()
    graph = Graph(torch.tensor([3, 0, 1, 2]), torch.tensor([0, 2, 2, 1]), 4)
    x, y, w = _inputs(ref, 4, graph.edge_src, graph.edge_dst)
    expected = ref(x, y, w, graph.edge_src, graph.edge_dst)
    for conv in (ref, new):
        _close(conv(x, y, w, graph=graph), expected)
        _close(conv(x, y, w, None, None, graph), expected)
    with pytest.raises(ValueError):
        new(x[:3], y, w, graph=graph)
    with pytest.raises(ValueError):
        new(x, y, w)


def test_equivariance_with_true_labels():
    """Rotation, inversion and time reversal, against the true (l, p, t) labels, for the label-blind folded kernels."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("float64 equivariance check (runs in the float64 session)")
    ref, new = _pair(spec=_spec(layer=1, num_features=1, lmax=2), name="lmax2", edge_scale=0.5, chunk_size=4)
    num_nodes = 5
    src, dst = torch.randint(0, num_nodes, (11,)), torch.randint(0, num_nodes, (11,))
    x, y, w = _inputs(ref, num_nodes, src, dst)
    irreps_in = [ref.irreps_in1, ref.irreps_in2, o3.Irreps(f"{ref.weight_numel}x0ee")]
    for conv in (new, ref):
        errors = equivariance_error(
            lambda a, b, c: conv(a, b, c, src, dst),
            [x, y, w],
            irreps_in=irreps_in,
            irreps_out=[ref.irreps_out],
            do_parity=True,
            do_time_reversal=True,
        )
        assert {(k[0], k[2]) for k in errors} == {(0, 0), (0, 1), (1, 0), (1, 1)}
        assert max(float(e.max()) for e in errors.values()) < 1e-9


def test_unsupported_problems_fall_back_or_raise():
    f_in, edge, mid, ins = _spec(layer=0)
    # shared or internal weights: explicit folded raises, auto stays on codegen
    with pytest.raises(NotImplementedError):
        TensorProductConv(f_in, edge, mid, ins, shared_weights=True, backend="folded")
    shared = TensorProductConv(f_in, edge, mid, ins, shared_weights=True, internal_weights=True)
    assert shared.backend == "codegen" and shared.tp.weight.shape == (shared.weight_numel,)
    x = torch.randn(3, f_in.dim)
    y = torch.randn(2, edge.dim)
    src, dst = torch.tensor([0, 2]), torch.tensor([1, 1])
    expected = torch.zeros(3, mid.dim).index_add(0, dst, shared.tp(x[src], y))
    torch.testing.assert_close(shared(x, y, None, src, dst), expected)
    # other connection modes
    uvw = [(0, 0, 0, "uvw", True)]
    with pytest.raises(NotImplementedError):
        TensorProductConv("2x0ee", "1x0ee", "3x0ee", uvw, backend="folded")
    assert TensorProductConv("2x0ee", "1x0ee", "3x0ee", uvw).backend == "codegen"
    with pytest.raises(ValueError):
        TensorProductConv(f_in, edge, mid, ins, chunk_size=0)
    with pytest.raises(TypeError):
        TensorProductConv.from_tensor_product(torch.nn.Linear(2, 2))
    folded = TensorProductConv(f_in, edge, mid, ins, backend="folded")
    with pytest.raises(ValueError):
        folded(x, y, None, src, dst)


def test_irregular_problem():
    ref, new = _pair(spec=irregular_problem(), name="irregular", chunk_size=2)
    num_nodes = 4
    src, dst = torch.tensor([0, 3, 3, 1, 2, 0]), torch.tensor([1, 1, 0, 2, 2, 3])
    _check_same(ref, new, *_inputs(ref, num_nodes, src, dst, seed=2), src, dst)


@pytest.mark.parametrize("backend", ["codegen", "folded"])
def test_pickle_and_deepcopy(backend):
    ref, folded = _pair(edge_scale=0.8, chunk_size=3)
    conv = ref if backend == "codegen" else folded
    num_nodes = 4
    src, dst = torch.tensor([0, 1, 2, 3, 1]), torch.tensor([1, 2, 3, 0, 0])
    x, y, w = _inputs(conv, num_nodes, src, dst)
    expected = conv(x, y, w, src, dst)
    blob = pickle.dumps(conv)
    if backend == "folded":  # simulate a fresh process: the process-local registry is empty
        key = ops.problem_key(conv._runner.problem)
        ops._PROBLEMS.pop(key)
        ops._KERNELS.pop(key, None)
        with pytest.raises(KeyError):
            ops.get_problem(key)  # a bare key cannot be rebuilt (the problem string can, see sform_ops_test)
    for clone in (pickle.loads(blob), copy.deepcopy(conv)):
        assert clone.backend == backend and clone.edge_scale == 0.8 and clone.chunk_size == conv.chunk_size
        assert torch.equal(clone(x, y, w, src, dst), expected)
    if backend == "folded":
        assert ops.get_problem(conv._runner.problem).key == ops.problem_key(conv._runner.problem)


def test_state_dict_matches_tensor_product():
    f_in, edge, mid, ins = _spec(layer=0)
    tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=True, internal_weights=True)
    conv = TensorProductConv.from_tensor_product(tp)
    assert conv.tp is tp
    assert set(conv.state_dict()) == {"tp." + k for k in tp.state_dict()}


def _triton_backend_available():
    return "triton" in dispatch.available_backends()


def test_codegen_conv_bypasses_standalone_triton(monkeypatch):
    if not _triton_backend_available():
        pytest.skip("needs triton")
    tp = o3.TensorProduct("2x0e", "0e", "2x0e", [(0, 0, 0, "uvu", True)], shared_weights=False, backend="auto")
    assert tp.backend == "triton"
    conv = TensorProductConv.from_tensor_product(tp, backend="codegen", edge_scale=0.5)
    src, dst = torch.tensor([0, 2]), torch.tensor([1, 1])
    x, y, w = _inputs(conv, 3, src, dst)
    messages = tp._compiled_main_left_right(x[src], y, w)
    expected = 0.5 * messages.new_zeros((3, messages.shape[-1])).index_add(0, dst, messages)

    def unexpected_triton(*args):
        pytest.fail("codegen convolution dispatched to standalone Triton")

    monkeypatch.setattr(tp, "_forward_triton", unexpected_triton)
    torch.testing.assert_close(conv(x, y, w, src, dst), expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["codegen", "folded", "triton"])
def test_edge_scale_and_chunk_size_assignment(backend):
    """Assigning ``edge_scale`` / ``chunk_size`` rebuilds the runner (the scale is folded into the kernel coefficients,
    so a plain attribute would be silently ignored)."""
    if backend == "triton" and not _triton_backend_available():
        pytest.skip("needs triton")
    f_in, edge, mid, ins = _spec(layer=0)
    conv = TensorProductConv(f_in, edge, mid, ins, backend=backend)
    num_nodes = 4
    src, dst = torch.tensor([0, 1, 2, 3, 1, 2]), torch.tensor([1, 2, 3, 0, 0, 0])
    x, y, w = _inputs(conv, num_nodes, src, dst)
    before = conv(x, y, w, src, dst)
    conv.edge_scale = 0.25
    assert conv.edge_scale == 0.25 and "edge_scale=0.25" in repr(conv) and conv.backend == backend
    _close(conv(x, y, w, src, dst), 0.25 * before)
    if backend != "codegen":
        assert conv._runner.ir.scale == 0.25
    conv.chunk_size = np.int64(2)
    assert conv.chunk_size == 2 and type(conv.chunk_size) is int
    if backend != "codegen":
        assert conv._runner.chunk_size == 2
    _close(conv(x, y, w, src, dst), 0.25 * before)
    with pytest.raises(ValueError):
        conv.chunk_size = 0
    clone = pickle.loads(pickle.dumps(conv))
    assert clone.edge_scale == 0.25 and clone.chunk_size == 2
    _close(clone(x, y, w, src, dst), 0.25 * before)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int16])
def test_edge_index_dtypes(dtype):
    """Integer edge indices other than int64 are converted once in forward, so every backend behaves the same; other
    dtypes raise. numpy integers are accepted as chunk sizes."""
    f_in, edge, mid, ins = _spec(layer=0)
    backends = ["codegen", "folded"] + (["triton"] if _triton_backend_available() else [])
    num_nodes = 5
    src, dst = torch.tensor([0, 1, 2, 3, 4, 1]), torch.tensor([1, 2, 3, 4, 0, 0])
    for backend in backends:
        conv = TensorProductConv(f_in, edge, mid, ins, backend=backend, chunk_size=np.int32(4))
        assert conv.chunk_size == 4 and type(conv.chunk_size) is int
        x, y, w = _inputs(conv, num_nodes, src, dst)
        expected = conv(x, y, w, src, dst)
        assert torch.equal(conv(x, y, w, src.to(dtype), dst.to(dtype)), expected)
        for bad in (src.float(), src.bool()):
            with pytest.raises(TypeError, match="integer"):
                conv(x, y, w, bad, dst)


def _width_case_inputs(conv, num_nodes, num_edges, seed, dx=0, dy=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, conv.irreps_in1.dim + dx, generator=gen, dtype=torch.float64)
    y = torch.randn(num_edges, conv.irreps_in2.dim + dy, generator=gen, dtype=torch.float64)
    w = torch.randn(num_edges, conv.weight_numel, generator=gen, dtype=torch.float64)
    src = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    return x, y, w, src, dst


@pytest.mark.parametrize("backend", ["codegen", "folded", "triton"])
@pytest.mark.parametrize("dynamic", [True, None])
def test_compiled_conv_rejects_wrong_widths(backend, dynamic):
    """Under torch.compile with symbolic sizes (``dynamic=True``, or automatic dynamic shapes after a recompile) inputs
    of the wrong feature width are rejected, not silently accepted (the operators' fake implementations guard on
    widths whose symbols can be guarded); valid inputs still match eager."""
    if backend == "triton" and not _triton_backend_available():
        pytest.skip("needs triton")
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    f_in, edge, mid, ins = _spec(layer=0)
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend=backend)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(conv, backend="eager", dynamic=dynamic)
        for num_nodes, num_edges in ((5, 9), (7, 13)):  # (automatic dynamic: the second size recompiles dynamically)
            args = _width_case_inputs(conv, num_nodes, num_edges, seed=num_edges)
            assert relerr(compiled(*args), conv(*args)) <= 1e-12
        for dx, dy in ((3, 0), (-1, 0), (0, 2)):
            with pytest.raises(Exception, match="dimension|shape") as info:
                compiled(*_width_case_inputs(conv, 6, 11, seed=3, dx=dx, dy=dy))
            if backend != "codegen":  # rejected while re-tracing (a width guard failed), not by the kernels at run time
                assert isinstance(info.value, torch._dynamo.exc.TorchDynamoException), repr(info.value)
    finally:
        torch._dynamo.reset()


def test_forward_without_symint(monkeypatch):
    """The shape checks do not need ``torch.SymInt`` (torch < 2.0)."""
    from te3nn.kernels.graph import _size_differs

    ref, _ = _pair()
    src, dst = torch.tensor([0, 1, 2, 0]), torch.tensor([1, 2, 0, 0])
    x, y, w = _inputs(ref, 3, src, dst)
    expected = ref(x, y, w, src, dst)
    monkeypatch.delattr(torch, "SymInt")
    assert not _size_differs(5, 5) and _size_differs(4, 5)
    assert torch.equal(ref(x, y, w, src, dst), expected)
    with pytest.raises(ValueError, match="x must have shape"):
        ref(x[:, :-1], y, w, src, dst)


def test_runner_repr():
    _, folded = _pair(edge_scale=0.5, chunk_size=3)
    assert repr(folded._runner) == f"FoldedRunner(problem={folded._runner.ir.key[:12]}, chunk_size=3)"


def test_meta_device_conv_init_does_not_poison_wigner_cache():
    """Constructing default O(3) and decoupled TensorProductConv inside ``torch.device('meta')`` succeeds without
    poisoning the process-global CG LRU caches."""
    from te3nn.o3 import _wigner

    _wigner._so3_clebsch_gordan.cache_clear()
    _wigner._su2_clebsch_gordan.cache_clear()
    o3_spec = (
        "4x0e + 4x1o + 4x2e",
        "1x0e + 1x1o",
        "4x0e + 4x1o + 4x2e",
        [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 2, "uvu", True)],
    )
    dec_spec = (
        "2x0e|0e + 2x0e|1o",
        "0e|0e + 1o|1o",
        "2x0e|0e + 2x1o|1o + 2x1o|0e",
        [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 1, 2, "uvu", True)],
    )
    with torch.device("meta"):
        meta_o3 = TensorProductConv(*o3_spec)
        meta_dec = TensorProductConv(*dec_spec)
        meta_dec_shared = TensorProductConv(*dec_spec, shared_weights=True, internal_weights=True)
        assert meta_o3.tp.output_mask.device.type == "meta"
        assert meta_dec.backend in ("triton", "folded")
        assert meta_dec_shared.tp.weight.device.type == "meta"

    assert _wigner._so3_clebsch_gordan(1, 1, 2).device.type == "cpu"
    assert _wigner._su2_clebsch_gordan(1, 1, 2).device.type == "cpu"

    cpu_o3 = TensorProductConv(*o3_spec)
    cpu_dec = TensorProductConv(*dec_spec)
    src, dst = torch.tensor([0, 1, 2, 1]), torch.tensor([1, 2, 0, 0])
    x, y, w = _inputs(cpu_o3, 3, src, dst)
    out = cpu_o3(x, y, w, src, dst)
    assert out.shape == (3, cpu_o3.irreps_out.dim) and out.device.type == "cpu"
    xd, yd, wd = _inputs(cpu_dec, 3, src, dst)
    out_d = cpu_dec(xd, yd, wd, src, dst)
    assert out_d.shape == (3, cpu_dec.irreps_out.dim) and out_d.device.type == "cpu"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_auto_half_precision_falls_back_to_codegen(dtype):
    """Default ``backend='auto'`` transparently falls back to codegen for bfloat16/float16 inputs (including decoupled
    ``_defer_cg=True``), while explicit ``backend='triton'`` still raises TypeError."""
    if torch.get_default_dtype() != torch.float32:
        pytest.skip("runs once in the float32 session")
    o3_spec = (
        "4x0e + 4x1o",
        "1x0e + 1x1o",
        "4x0e + 4x1o",
        [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True)],
    )
    auto = TensorProductConv(*o3_spec, edge_scale=0.5)
    ref = TensorProductConv(*o3_spec, backend="codegen", edge_scale=0.5)
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(5, auto.irreps_in1.dim, generator=gen, dtype=dtype)
    y = torch.randn(8, auto.irreps_in2.dim, generator=gen, dtype=dtype)
    w = torch.randn(8, auto.weight_numel, generator=gen, dtype=dtype)
    src = torch.randint(0, 5, (8,), generator=gen)
    dst = torch.randint(0, 5, (8,), generator=gen)

    xa, ya, wa = (t.clone().requires_grad_(True) for t in (x, y, w))
    xr, yr, wr = (t.clone().requires_grad_(True) for t in (x, y, w))
    out_auto = auto(xa, ya, wa, src, dst)
    out_ref = ref(xr, yr, wr, src, dst)
    assert out_auto.dtype == dtype
    torch.testing.assert_close(out_auto, out_ref, rtol=2e-2, atol=2e-2)
    grads_auto = torch.autograd.grad(out_auto.sum(), (xa, ya, wa))
    grads_ref = torch.autograd.grad(out_ref.sum(), (xr, yr, wr))
    for ga, gr in zip(grads_auto, grads_ref):
        torch.testing.assert_close(ga, gr, rtol=2e-2, atol=2e-2)
    if auto.backend == "triton":
        assert auto.last_impl == "codegen"
        assert str(dtype) in auto.fallback_reason
        out_f32 = auto(x.float(), y.float(), w.float(), src, dst)
        assert out_f32.dtype == torch.float32 and auto.last_impl != "codegen"
        explicit = TensorProductConv(*o3_spec, backend="triton", edge_scale=0.5)
        with pytest.raises(TypeError):
            explicit(x, y, w, src, dst)

    # l <= 2 with persisted _w3j_* buffers (cast module) and decoupled (_defer_cg=True)
    l2_spec = (
        "4x0e + 4x1o + 4x2e",
        "1x0e + 1x1o",
        "4x0e + 4x1o + 4x2e",
        [(0, 0, 0, "uvu", True), (1, 1, 2, "uvu", True)],
    )
    auto_l2 = TensorProductConv(*l2_spec, edge_scale=0.5).to(dtype=dtype)
    ref_l2 = TensorProductConv(*l2_spec, backend="codegen", edge_scale=0.5).to(dtype=dtype)
    x2 = torch.randn(5, auto_l2.irreps_in1.dim, generator=gen, dtype=dtype)
    y2 = torch.randn(8, auto_l2.irreps_in2.dim, generator=gen, dtype=dtype)
    w2 = torch.randn(8, auto_l2.weight_numel, generator=gen, dtype=dtype)
    torch.testing.assert_close(auto_l2(x2, y2, w2, src, dst), ref_l2(x2, y2, w2, src, dst), rtol=2e-2, atol=2e-2)

    dec_spec = (
        "2x0e|0e + 2x0e|1o",
        "0e|0e + 1o|1o",
        "2x0e|0e + 2x1o|1o + 2x1o|0e",
        [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 1, 2, "uvu", True)],
    )
    auto_dec = TensorProductConv(*dec_spec, edge_scale=0.5)
    ref_dec = TensorProductConv(*dec_spec, backend="codegen", edge_scale=0.5)
    xd = torch.randn(5, auto_dec.irreps_in1.dim, generator=gen, dtype=dtype)
    yd = torch.randn(8, auto_dec.irreps_in2.dim, generator=gen, dtype=dtype)
    wd = torch.randn(8, auto_dec.weight_numel, generator=gen, dtype=dtype)
    out_dec = auto_dec(xd, yd, wd, src, dst)
    torch.testing.assert_close(out_dec, ref_dec(xd, yd, wd, src, dst), rtol=2e-2, atol=2e-2)
    if auto_dec.backend == "triton":
        assert auto_dec.tp._defer_cg and auto_dec.last_impl == "codegen" and auto_dec.nosoc_variant is None

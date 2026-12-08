"""``backend="luna"`` / ``backend="oeq"`` (`te3nn.kernels.backends.external`) on the CPU with fake libraries.

The fakes are modules injected into ``sys.modules`` under the libraries' import names. They implement the API surface
the backend uses (LunaEquivariance 0.2.0: ``TensorProductConv(..., dtype=...)``, ``create_graph``, ``forward(...,
graph=...)``; openequivariance 0.7.0: ``TPProblem``, ``TensorProductConv(problem, deterministic=...)``,
``reorder_weights_from_e3nn``, ``forward(X, Y, W, rows, cols, sender_perm)``) with a reference computation: T-e3nn's
own ``o3.TensorProduct`` on the *erased* irreps, built from the arguments the backend passed, and they enforce the
libraries' graph-order contracts. Deliberately wrong variants (scaled results, ignored normalization, a float32 build
that is off, missing or wrong derivatives of some order) must be refused. A permissive ``check_device`` lets CPU
tensors through; the device checks themselves are tested separately.
"""
import copy
import pickle
import re
import subprocess
import sys
import textwrap
import types

import numpy
import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph, dispatch, erase_labels, lower_tensor_product
from te3nn.kernels.backends import external
from te3nn.o3._tensor_product._conv import TensorProductConv

from _problems import default_dtype, irregular_problem, relerr, spingnn_soc_tps


@pytest.fixture(autouse=True)
def _float64_session():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent checks with explicit dtypes (run in the float64 session)")
    external.clear_cache()
    yield
    external.clear_cache()


# --- fake libraries ---------------------------------------------------------------------------------------------------


def float64_tp(irreps_in1, irreps_in2, irreps_out, instructions, **kwargs):
    with default_dtype(torch.float64):
        return o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, instructions, **kwargs)


def limited(fn, orders, wrong=None, level=1, inner=False):
    """``fn(*tensors) -> tuple`` with derivatives exact up to order ``orders`` (the next order is missing) and, if
    ``wrong``, the derivative of that order scaled by 1.5 (still differentiable: silently wrong values).

    Every level computes *partial* derivatives on fresh leaves: its arguments may carry autograd history (a cotangent
    that depends on the inputs), and differentiating through that history is the engine's job, not the level's.
    """

    def call(arguments, leaves):
        return fn(*arguments, leaves=leaves) if inner else fn(*arguments)

    class Limited(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *tensors):
            ctx.save_for_backward(*tensors)
            with torch.enable_grad():
                values = call(tensors, False)
            return tuple(v.detach() for v in values)

        @staticmethod
        def backward(ctx, *grads):
            if level > orders:
                raise RuntimeError(f"fake library: no derivative of order {level}")
            tensors = ctx.saved_tensors
            count = len(tensors)

            def vjp(*args, leaves=False):
                with torch.enable_grad():
                    if leaves:  # fresh leaves of the next level: stay differentiable w.r.t. them
                        primals, cotangents = list(args[:count]), list(args[count:])
                    else:
                        primals = [a.detach().requires_grad_(True) for a in args[:count]]
                        cotangents = [a.detach() for a in args[count:]]
                    outputs = call(primals, True)
                    result = torch.autograd.grad(outputs, primals, cotangents, create_graph=True, allow_unused=True)
                result = tuple(torch.zeros_like(p) if r is None else r for r, p in zip(result, primals))
                return tuple(r * 1.5 for r in result) if level == wrong else result

            if level == orders:
                return tuple(r.detach() for r in vjp(*tensors, *grads))
            return limited(vjp, orders, wrong, level + 1, inner=True)(*tensors, *grads)

    return Limited.apply


def _conv_fn(tp, src, dst, num_nodes, scale):
    def conv(x, y, w):
        edge = tp(x.index_select(0, src), y, w)
        return (edge.new_zeros(num_nodes, edge.shape[1]).index_add(0, dst, edge) * scale,)

    return conv


def make_luna(
    scale=1.0,
    float32_scale=1.0,
    honour_normalization=True,
    orders=None,
    wrong=None,
    static_graph=True,
    version="0.2.0",
    float32_wrong=None,
):
    """A fake ``LunaEquivariance`` module and the record of its calls."""
    calls = {"init": [], "create_graph": 0, "forward": 0}

    class TensorProductConv(torch.nn.Module):
        def __init__(
            self,
            irreps_in1,
            irreps_in2=None,
            irreps_out=None,
            instructions=None,
            in1_var=None,
            in2_var=None,
            out_var=None,
            irrep_normalization=None,
            path_normalization=None,
            internal_weights=None,
            shared_weights=None,
            *,
            dtype=None,
            mode=None,
        ):
            super().__init__()
            calls["init"].append(
                dict(
                    irreps=(irreps_in1, irreps_in2, irreps_out),
                    instructions=list(instructions),
                    normalization=(irrep_normalization, path_normalization),
                    weights=(shared_weights, internal_weights),
                    dtype=dtype,
                )
            )
            normalization = dict(irrep_normalization=irrep_normalization, path_normalization=path_normalization)
            tp = float64_tp(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                shared_weights=shared_weights,
                internal_weights=internal_weights,
                **(normalization if honour_normalization else {}),
            )
            self.tp = tp.to(dtype)
            self.instructions, self.weight_numel = self.tp.instructions, self.tp.weight_numel
            self.dtype = dtype

        def _graph(self, src, dst, num_nodes=None):
            calls["create_graph"] += 1
            assert bool((dst[1:] >= dst[:-1]).all()), "LunaEquivariance needs destination-sorted edges"
            return types.SimpleNamespace(src=src, dst=dst, num_nodes=num_nodes, owner=self)

        def forward(self, x, edge_attr, weight=None, *, graph):
            calls["forward"] += 1
            assert static_graph or graph.owner is self, "a graph of another build"
            factor = scale * (float32_scale if self.dtype == torch.float32 else 1.0)
            conv = _conv_fn(self.tp, graph.src, graph.dst, graph.num_nodes, factor)
            if self.dtype == torch.float32 and float32_wrong is not None:  # only the float32 build is wrong
                return limited(conv, 4, float32_wrong)(x, edge_attr, weight)[0]
            return (conv if orders is None else limited(conv, orders, wrong))(x, edge_attr, weight)[0]

    if static_graph:
        TensorProductConv.create_graph = staticmethod(
            lambda src, dst, num_nodes=None: TensorProductConv._graph(None, src, dst, num_nodes)
        )
    else:
        TensorProductConv.create_graph = TensorProductConv._graph
    module = types.ModuleType("LunaEquivariance")
    module.__version__ = version
    module.__file__ = "<fake LunaEquivariance>"
    module.TensorProductConv = TensorProductConv
    return module, calls


def make_oeq(scale=1.0, orders=None, wrong=None, transpose_weights=True, version="0.7.0", large_scale=1.0):
    """A fake ``openequivariance`` module (``reorder_weights_from_e3nn`` transposes every path's ``[mul1, mul2]`` block
    when ``transpose_weights``, like the library) and the record of its calls."""
    calls = {"problems": [], "convs": [], "forward": 0}

    class TPProblem:
        def __init__(
            self,
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            in1_var=None,
            in2_var=None,
            out_var=None,
            irrep_normalization="component",
            path_normalization="element",
            internal_weights=False,
            shared_weights=None,
            label=None,
            irrep_dtype=numpy.float32,
            weight_dtype=numpy.float32,
            layout="mul_ir",
        ):
            calls["problems"].append(
                dict(
                    irreps=(irreps_in1, irreps_in2, irreps_out),
                    instructions=list(instructions),
                    normalization=(irrep_normalization, path_normalization),
                    dtypes=(irrep_dtype, weight_dtype),
                )
            )
            dtype = torch.float64 if irrep_dtype is numpy.float64 else torch.float32
            tp = float64_tp(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                irrep_normalization=irrep_normalization,
                path_normalization=path_normalization,
                internal_weights=internal_weights,
                shared_weights=True if shared_weights is None else shared_weights,
            )
            self.tp = tp.to(dtype)
            self.instructions = self.tp.instructions

    class TensorProductConv(torch.nn.Module):
        def __init__(self, problem, *, deterministic=False, kahan=False, torch_op=True, use_opaque=False):
            super().__init__()
            calls["convs"].append(dict(deterministic=deterministic, torch_op=torch_op))
            self.tp, self.deterministic = problem.tp, deterministic
            self.weight_numel = problem.tp.weight_numel

        def _blocks(self):
            for ins in self.tp.instructions:
                mul1, mul2 = ins.path_shape
                yield mul1, mul2

        def reorder_weights_from_e3nn(self, weights, has_batch_dim=True):
            if not transpose_weights:
                return weights.clone()
            parts, offset = [], 0
            for mul1, mul2 in self._blocks():
                block = weights[..., offset : offset + mul1 * mul2]
                parts.append(block.reshape(*block.shape[:-1], mul1, mul2).transpose(-1, -2).reshape(block.shape))
                offset += mul1 * mul2
            return torch.cat(parts, dim=-1)

        def _to_e3nn(self, weights):
            parts, offset = [], 0
            for mul1, mul2 in self._blocks():
                block = weights[..., offset : offset + mul1 * mul2]
                parts.append(block.reshape(*block.shape[:-1], mul2, mul1).transpose(-1, -2).reshape(block.shape))
                offset += mul1 * mul2
            return torch.cat(parts, dim=-1)

        def forward(self, X, Y, W, rows, cols, sender_perm=None):
            calls["forward"] += 1
            if self.deterministic:
                key = rows * X.shape[0] + cols
                assert bool((key[1:] >= key[:-1]).all()), "deterministic mode needs row-major sorted edges"
                pairs = list(zip(rows.tolist(), cols.tolist()))
                triples = sorted(((c, r, i) for i, (r, c) in enumerate(pairs)), key=lambda t: (t[0], t[1]))
                assert sender_perm.tolist() == [t[2] for t in triples], "sender_perm is not CoordGraph.transpose_perm"
            weight = self._to_e3nn(W) if transpose_weights else W
            factor = scale * (large_scale if X.shape[0] > external.PROBE_GRAPH["num_nodes"] else 1.0)  # probe-proof bug
            conv = _conv_fn(self.tp, cols, rows, X.shape[0], factor)
            return (conv if orders is None else limited(conv, orders, wrong))(X, Y, weight)[0]

    module = types.ModuleType("openequivariance")
    module.__version__ = version
    module.__file__ = "<fake openequivariance>"
    module.TPProblem = TPProblem
    module.TensorProductConv = TensorProductConv
    return module, calls


@pytest.fixture
def cpu_allowed(monkeypatch):
    """Let CPU tensors through the device check (the libraries are CUDA-only; the fakes run anywhere)."""
    original = external.check_device

    def check(device, name):
        if torch.device(device).type != "cpu":
            original(device, name)

    monkeypatch.setattr(external, "check_device", check)


@pytest.fixture
def install(monkeypatch, cpu_allowed):
    """``install(name, **options)``: put a fake library into ``sys.modules``; returns its call record."""

    def install(name, **options):
        module, calls = (make_luna if name == "luna" else make_oeq)(**options)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        external.clear_cache()
        return calls

    return install


# --- problems ---------------------------------------------------------------------------------------------------------

_TPS = {}


def front_end(case="layer0"):
    """Front-end TensorProducts (float64, built once): SpinGNN layers 1 and 2 and the irregular problem."""
    if case not in _TPS:
        if case == "irregular":
            spec = irregular_problem()
        else:
            spec = spingnn_soc_tps(num_features=2, lmax=1)[0] if case == "layer0" else spingnn_soc_tps(1, 1)[1]
        _TPS[case] = float64_tp(*spec, shared_weights=False, internal_weights=False)
    return _TPS[case]


def make_conv(backend, case="layer0", edge_scale=1.0):
    return TensorProductConv.from_tensor_product(front_end(case), backend=backend, edge_scale=edge_scale)


def graph_inputs(conv, num_nodes=6, num_edges=14, seed=0, dtype=torch.float64):
    """Unsorted edges with repeats and an isolated node, reciprocal for candidates that can use OEq."""
    gen = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes - 1, (num_edges,), generator=gen)
    dst = torch.randint(0, num_nodes - 1, (num_edges,), generator=gen)
    if conv.backend in ("oeq", "fastest"):
        pairs = num_edges // 2
        src[pairs : 2 * pairs], dst[pairs : 2 * pairs] = dst[:pairs], src[:pairs]
        if num_edges % 2:
            dst[-1] = src[-1]  # the unpaired edge is a self-loop
        src, dst = torch.cat((src, src[:1], dst[:1])), torch.cat((dst, dst[:1], src[:1]))
    else:
        src, dst = torch.cat([src, src[:2]]), torch.cat([dst, dst[:2]])

    def randn(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float64).to(dtype)

    return (
        randn(num_nodes, conv.irreps_in1.dim),
        randn(src.shape[0], conv.irreps_in2.dim),
        randn(src.shape[0], conv.weight_numel),
        src,
        dst,
    )


def chain(conv, x, y, w, src, dst, order=3, graph=None):
    """Output and derivatives up to ``order`` of a force-training-like chain (nonlinear functionals)."""
    x, y, w = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w, src, dst, graph=graph)
    values = [out.detach()]
    if order >= 1:
        fx, fy, fw = torch.autograd.grad(torch.tanh(out).sum(), (x, y, w), create_graph=order > 1)
        values += [fx.detach(), fy.detach(), fw.detach()]
    if order >= 2:
        gx, gy, gw = torch.autograd.grad(
            fx.square().sum() + fy.square().sum() + fw.square().sum(), (x, y, w), create_graph=order > 2
        )
        values += [gx.detach(), gy.detach(), gw.detach()]
    if order >= 3:
        values += list(torch.autograd.grad(gx.square().sum() + gy.square().sum() + gw.square().sum(), (x, y, w)))
    return values


def assert_close(values, expected, tol=1e-12):
    assert len(values) == len(expected)
    for n, (a, b) in enumerate(zip(values, expected)):
        assert a.dtype == b.dtype and a.shape == b.shape, n
        assert relerr(a, b) <= tol, (n, relerr(a, b))


# --- import guards, registry, installation advice -----------------------------------------------------------------------


def test_e3nn_imports_without_the_libraries_and_never_imports_them():
    program = textwrap.dedent(
        """
        import sys
        import te3nn
        assert "te3nn.kernels" not in sys.modules
        from te3nn import o3
        from te3nn.kernels import dispatch
        assert {"luna", "oeq", "fastest"} <= set(dispatch.list_backends())
        assert dispatch.AUTO_CANDIDATES == ("triton", "folded", "codegen")
        assert dispatch.resolve_backend("auto") in ("triton", "folded")
        for name in ("luna", "oeq"):
            assert not dispatch.get_backend(name).is_available()
            assert name not in dispatch.available_backends()
            try:
                o3.TensorProductConv("2x0ee", "0ee", "2x0ee", [(0, 0, 0, "uvu", True)], backend=name)
            except RuntimeError as error:
                assert "not installed" in str(error) and "--no-deps" in str(error), error
            else:
                raise AssertionError("an unavailable external backend was accepted")
        assert "LunaEquivariance" not in sys.modules and "openequivariance" not in sys.modules
        import te3nn.kernels.backends.external
        assert "LunaEquivariance" not in sys.modules and "openequivariance" not in sys.modules
        print("guards-ok")
        """
    )
    if external.is_installed("luna") or external.is_installed("oeq"):
        pytest.skip("a real library is installed")
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, universal_newlines=True, timeout=300)
    assert result.returncode == 0 and "guards-ok" in result.stdout, result.stderr[-3000:]


def test_installed_fakes_are_available(install):
    install("luna")
    install("oeq")
    assert {"luna", "oeq"} <= set(dispatch.available_backends())
    assert external.library_version("luna") == "0.2.0" and external.unavailable_reason("luna") == ""
    conv = make_conv("luna")
    assert conv.backend == "luna" and conv.selected_backend == "luna" and conv.last_impl is None
    with default_dtype(torch.float64):
        built = o3.TensorProductConv(*spingnn_soc_tps(num_features=2, lmax=1)[0], backend="oeq")
    assert not built.tp._optimize_einsums  # the front end is never evaluated (same state dict)


def test_unverified_versions_warn_and_strict_imports_refuse(install):
    install("luna", version="9.9.9")
    with pytest.warns(RuntimeWarning, match="verified its API against"):
        make_conv("luna")
    with pytest.raises(external.ExternalBackendUnavailable, match=r"9\.9\.9.*only"):
        external.library_module("luna").import_library(strict=True)


def test_te3nn_guard_names_no_deps(monkeypatch):
    import te3nn

    assert external.require_te3nn()["version"] == te3nn.__version__
    monkeypatch.setattr(te3nn, "__version__", "")
    with pytest.raises(external.ExternalBackendUnavailable, match=r"not a valid T-e3nn installation"):
        external.require_te3nn()


# --- devices ----------------------------------------------------------------------------------------------------------


def test_cpu_tensors_are_refused_without_fallback(monkeypatch):
    module, _ = make_luna()
    monkeypatch.setitem(sys.modules, "LunaEquivariance", module)
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv)
    with pytest.raises(external.ExternalBackendUnavailable, match="CUDA devices only.*folded"):
        conv(x, y, w, src, dst)
    assert conv.last_impl is None  # nothing ran, nothing fell back


@pytest.mark.parametrize("name", ["luna", "oeq"])
def test_device_gate(monkeypatch, name):
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(external.ExternalBackendUnavailable, match="not available"):
        external.check_device(cuda, name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    for capability in ((7, 0), (7, 5), (6, 1), None):
        monkeypatch.setattr(external, "_capability", lambda index, c=capability: c)
        with pytest.raises(external.ExternalBackendUnavailable, match=r"compute capability >= 8\.0"):
            external.check_device(cuda, name)
    for capability in ((8, 0), (8, 6), (9, 0), (12, 0)):
        monkeypatch.setattr(external, "_capability", lambda index, c=capability: c)
        external.check_device(cuda, name)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    if name == "luna":
        with pytest.raises(external.ExternalBackendUnavailable, match="NVIDIA GPUs only"):
            external.check_device(cuda, name)
    else:
        external.check_device(cuda, name)  # OpenEquivariance builds for HIP
    with pytest.raises(external.ExternalBackendUnavailable, match="CUDA devices only"):
        external.check_device("cpu", name)


# --- numerics, erasure, graphs, weights ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["luna", "oeq"])
@pytest.mark.parametrize("case", ["layer0", "layer1", "irregular"])
def test_matches_folded_to_third_order(install, name, case):
    calls = install(name)
    conv, folded = make_conv(name, case), make_conv("folded", case)
    x, y, w, src, dst = graph_inputs(conv, seed=3)
    assert_close(chain(conv, x, y, w, src, dst), chain(folded, x, y, w, src, dst))
    assert conv.last_impl == name and conv.fallback_reason == ""
    record = conv._runner.verification["cpu", "torch.float64"]
    assert record["status"] == "PASS" and record["verified_order"] == 3 == conv._runner.max_order
    assert record["reference_device"] == "cpu" and record["path_weight_max_rel_error"] <= 1e-15
    assert [row["tensor"] for row in record["tensors"]][:4] == ["output", "d1/x", "d1/edge_attr", "d1/weight"]
    # the library received the erased problem, with c * c under "none" normalization and per-edge weights
    erased = erase_labels(lower_tensor_product(front_end(case)))
    received = calls["init" if name == "luna" else "problems"][0]
    assert received["irreps"] == (erased.irreps_in1, erased.irreps_in2, erased.irreps_out)
    for irreps in received["irreps"]:  # upstream (l, p) labels only: no time-reversal letter
        assert re.fullmatch(r"\d+x\d+[eo](\+\d+x\d+[eo])*", irreps), irreps
    assert received["normalization"] == ("none", "none")
    assert [ins[:5] for ins in received["instructions"]] == [ins[:5] for ins in erased.instructions]
    assert [ins[5] for ins in received["instructions"]] == [ins[5] ** 2 for ins in erased.instructions]
    if name == "luna":
        assert received["weights"] == (False, False) and received["dtype"] == torch.float64
    else:
        assert calls["convs"][0]["deterministic"] is True


def test_weight_layout_reordering_is_applied_only_when_needed(install):
    install("oeq", transpose_weights=True)
    mixed = make_conv("oeq", "irregular")  # mul2 > 1: the library's layout differs from te3nn's
    x, y, w, src, dst = graph_inputs(mixed, seed=5)
    assert_close(chain(mixed, x, y, w, src, dst, order=1), chain(make_conv("folded", "irregular"), x, y, w, src, dst, order=1))
    instance = next(iter(mixed._runner._instances.values()))
    assert instance.conv.reorder_weights and instance.conv.describe()["weight_reorder"] is True
    spin = make_conv("oeq", "layer1")  # SpinGNN: every in2 multiplicity is 1, the reordering is the identity
    x, y, w, src, dst = graph_inputs(spin, seed=5)
    spin(x, y, w, src, dst)
    assert not next(iter(spin._runner._instances.values())).conv.reorder_weights


@pytest.mark.parametrize("name", ["luna", "oeq"])
@pytest.mark.parametrize("edge_scale", [0.37, -0.5, 0.0])
def test_edge_scale(install, name, edge_scale):
    install(name)
    conv, folded = make_conv(name, edge_scale=edge_scale), make_conv("folded", edge_scale=edge_scale)
    x, y, w, src, dst = graph_inputs(conv, seed=1)
    assert_close(chain(conv, x, y, w, src, dst, order=2), chain(folded, x, y, w, src, dst, order=2))


@pytest.mark.parametrize("static_graph", [True, False])
def test_luna_graph_is_built_once_per_graph_and_keyed_safely(install, static_graph):
    calls = install("luna", static_graph=static_graph)
    first, second, folded = make_conv("luna"), make_conv("luna", edge_scale=0.5), make_conv("folded")
    x, y, w, src, dst = graph_inputs(first, seed=2)
    graph = Graph(src, dst, x.shape[0])
    assert calls["create_graph"] == 0
    for _ in range(3):
        assert_close([first(x, y, w, graph=graph)], [folded(x, y, w, graph=graph)])
        second(x, y, w, graph=graph)
    # two probe graphs (each problem is verified on first use), then a static builder builds one graph shared by every
    # build, other builders one per build (and a build never receives another build's graph)
    assert calls["create_graph"] == 2 + (1 if static_graph else 2)
    views = graph.__dict__["_te3nn_external_views"]
    assert len(views) == (1 if static_graph else 2)
    before = calls["create_graph"]
    first(x, y, w, src, dst)  # no Graph: a graph per call
    first(x, y, w, src.clone(), dst.clone(), graph=graph)  # other edge tensors than the Graph's: not its cache
    assert calls["create_graph"] == before + 2
    graph.edge_dst[0] = graph.edge_dst[0]  # an in-place write (same values) bumps the version: rebuilt
    first(x, y, w, graph=graph)
    assert calls["create_graph"] == before + 3
    for copied in (pickle.loads(pickle.dumps(graph)), copy.deepcopy(graph), graph.to("cpu")):
        assert "_te3nn_external_views" not in copied.__dict__
    # a sorted graph is not permuted
    order = torch.sort(dst, stable=True).indices
    view = external._graph_view(first._runner._instances["cpu", torch.float64].conv, None, src[order], dst[order], x.shape[0])
    assert view.order is None and view.info["edge_permutation"] is False


def test_oeq_graph_view_is_cached_and_sorted_row_major(install):
    calls = install("oeq")
    conv, folded = make_conv("oeq"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, seed=4)
    graph = Graph(src, dst, x.shape[0])
    for _ in range(2):
        assert_close([conv(x, y, w, graph=graph)], [folded(x, y, w, graph=graph)])  # the fake checks sender_perm
    (view,) = (entry[1] for entry in graph.__dict__["_te3nn_external_views"].values())
    rows, cols, sender_perm = view.data
    assert view.info == {"edge_permutation": True, "sorted_by": "dst,src", "deterministic": True, "weight_layout": "e3nn"}
    key = rows * x.shape[0] + cols
    assert bool((key[1:] >= key[:-1]).all()) and torch.equal(torch.sort(key).values, torch.sort(dst * x.shape[0] + src).values)
    probe = conv._runner.verification["cpu", "torch.float64"]["graph"]
    assert probe["symmetric"] and probe["num_edges"] == 2 * (external.PROBE_GRAPH["num_edges"] + 1)
    assert calls["forward"] >= 2


@pytest.mark.parametrize("src,dst", [([0], [1]), ([0, 1, 0], [1, 0, 1])])
def test_deterministic_oeq_requires_reciprocal_edge_multiplicities(install, src, dst):
    install("oeq")
    conv = make_conv("oeq")
    x, y, w, _, _ = graph_inputs(conv)
    with pytest.raises(external.ExternalBackendUnavailable, match="reciprocal edge multiplicities"):
        conv(x, y[: len(src)], w[: len(src)], torch.tensor(src), torch.tensor(dst))


@pytest.mark.parametrize("name", ["luna", "oeq"])
def test_empty_graph_returns_exact_zeros(install, name):
    install(name)
    conv = make_conv(name)
    x = torch.randn(3, conv.irreps_in1.dim, dtype=torch.float64, requires_grad=True)
    y = torch.zeros(0, conv.irreps_in2.dim, dtype=torch.float64)
    w = torch.zeros(0, conv.weight_numel, dtype=torch.float64)
    empty = torch.zeros(0, dtype=torch.int64)
    out = conv(x, y, w, empty, empty)
    assert out.shape == (3, conv.irreps_out.dim) and not out.any()
    (grad,) = torch.autograd.grad(out.sum(), x)
    assert not grad.any()
    assert conv.last_impl == "folded" and "without edges" in conv.fallback_reason


# --- verification refuses wrong libraries -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,options,match",
    [
        ("luna", dict(scale=1 + 1e-7), "disagrees with the T-e3nn float64 reference"),
        ("oeq", dict(scale=1 + 1e-7), "disagrees with the T-e3nn float64 reference"),
        ("luna", dict(honour_normalization=False), "path weights"),
        ("luna", dict(orders=0), "failed the float64 probe"),  # no derivatives at all
        ("oeq", dict(orders=2, wrong=1), "disagrees"),  # a wrong first derivative
        ("oeq", dict(transpose_weights=False), "disagrees"),  # a weight layout the wrapper does not know
    ],
)
def test_wrong_libraries_are_refused_before_first_use(install, name, options, match, monkeypatch):
    if options.get("transpose_weights") is False:
        # the library reorders, but claims (through reorder_weights_from_e3nn) that it does not
        module, _ = make_oeq(transpose_weights=True)
        module.TensorProductConv.reorder_weights_from_e3nn = lambda self, weights, has_batch_dim=True: weights.clone()
        monkeypatch.setitem(sys.modules, "openequivariance", module)
        case = "irregular"
    else:
        install(name, **options)
        case = "layer0"
    conv = make_conv(name, case)
    x, y, w, src, dst = graph_inputs(conv)
    with pytest.raises(external.ExternalBackendMismatch, match=match) as caught:
        conv(x, y, w, src, dst)
    assert conv.last_impl is None
    assert caught.value.details is None or all(isinstance(row, dict) for row in caught.value.details)
    with pytest.raises(external.ExternalBackendMismatch):  # refused again, never used
        conv(x, y, w, src, dst)


def test_float32_build_is_checked_separately(install):
    install("luna", float32_scale=1.01)  # the float64 build is right, the float32 build is not
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv)
    conv(x, y, w, src, dst)  # float64: fine
    with pytest.raises(external.ExternalBackendMismatch, match="disagrees") as caught:
        conv(x.float(), y.float(), w.float(), src, dst)
    assert any(not row["passed"] for row in caught.value.details)
    install("luna")
    conv = make_conv("luna")
    out = conv(x.float(), y.float(), w.float(), src, dst)
    record = conv._runner.verification["cpu", "torch.float32"]
    assert record["tolerance"] == {"normwise_rtol": external.LOW_PRECISION_NORMWISE_RTOL} and record["verified_order"] == 3
    assert out.dtype == torch.float32 and relerr(out.double(), make_conv("folded")(x, y, w, src, dst)) <= 1e-5


# --- derivative orders ------------------------------------------------------------------------------------------------


def test_orders_above_the_verified_one_are_refused(install, caplog):
    install("luna", orders=3, wrong=3)  # orders 1 and 2 right; the third is silently wrong (but differentiable)
    conv, folded = make_conv("luna"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, seed=6)
    expected = chain(folded, x, y, w, src, dst)
    assert_close(chain(conv, x, y, w, src, dst, order=2), expected[:7])
    assert conv._runner.max_order == 2 and "verified up to order 2" in caplog.text
    with pytest.raises(RuntimeError, match="refuses a derivative of order 3"):
        chain(conv, x, y, w, src, dst, order=3)
    # the probe's chained linear functionals are counted as well
    inputs = (x, y, w)
    cotangents = [torch.randn(x.shape[0], conv.irreps_out.dim, dtype=torch.float64)]
    cotangents += [[torch.randn_like(t) for t in inputs] for _ in range(2)]
    apply = lambda a, b, c: conv(a, b, c, src, dst)  # noqa: E731
    reference = lambda a, b, c: folded(a, b, c, src, dst)  # noqa: E731
    probe, expected_probe = (external.derivative_probe(f, inputs, cotangents, 2) for f in (apply, reference))
    assert [label for label, _ in probe] == [label for label, _ in expected_probe]
    assert_close([value for _, value in probe], [value for _, value in expected_probe])
    with pytest.raises(RuntimeError, match="refuses a derivative of order 3"):
        external.derivative_probe(apply, inputs, cotangents, 3)


def test_fourth_order_is_refused(install):
    install("oeq", orders=4)  # the fake would differentiate four times; only three orders are verified
    conv = make_conv("oeq")
    x, y, w, src, dst = graph_inputs(conv, seed=7)
    x, y, w = (t.requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w, src, dst)
    (g1,) = torch.autograd.grad(torch.tanh(out).sum(), (x,), create_graph=True)
    (g2,) = torch.autograd.grad(g1.square().sum(), (x,), create_graph=True)
    (g3,) = torch.autograd.grad(g2.square().sum(), (x,), create_graph=True)
    assert conv._runner.max_order == 3 and g3.requires_grad
    with pytest.raises(RuntimeError, match="refuses a derivative of order 4"):
        torch.autograd.grad(g3.square().sum(), (x,))


def test_missing_third_order_lowers_the_verified_order(install):
    install("luna", orders=2)  # the second derivatives are not differentiable: no third order
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv, seed=8)
    conv(x, y, w, src, dst)
    record = conv._runner.verification["cpu", "torch.float64"]
    assert record["status"] == "PASS" and record["verified_order"] == 2 and "grad" in record["error"]
    assert len(record["tensors"]) == 1 + 3 * 2
    with pytest.raises(RuntimeError):
        chain(conv, x, y, w, src, dst, order=3)


# --- module semantics ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["luna", "oeq"])
def test_state_dict_pickle_and_deepcopy(install, name):
    install(name)
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=2, lmax=1)[0]
    with default_dtype(torch.float64):
        conv = o3.TensorProductConv(f_in, edge, mid, ins, backend=name, edge_scale=0.5)
        codegen = o3.TensorProductConv(f_in, edge, mid, ins, backend="codegen", edge_scale=0.5)
    sd, sd_codegen = conv.state_dict(), codegen.state_dict()
    assert list(sd) == list(sd_codegen) and all(torch.equal(sd[k], sd_codegen[k]) for k in sd)
    conv.load_state_dict(sd_codegen, strict=True)
    codegen.load_state_dict(sd, strict=True)
    x, y, w, src, dst = graph_inputs(conv, seed=9)
    out = conv(x, y, w, src, dst)
    assert relerr(out, codegen(x, y, w, src, dst)) <= 1e-12
    for clone in (pickle.loads(pickle.dumps(conv)), copy.deepcopy(conv)):
        assert clone.backend == name and clone.last_impl is None  # imports the library again on first use
        assert torch.equal(clone(x, y, w, src, dst), out) and clone.last_impl == name


def test_unsupported_inputs_and_problems(install):
    install("luna")
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv)
    with pytest.raises(TypeError, match="float32 and float64"):
        conv(x.half(), y.half(), w.half(), src, dst)
    with pytest.raises(TypeError, match="one dtype"):
        conv(x, y.float(), w, src, dst)
    with pytest.raises(ValueError, match="weight must have shape"):
        conv(x, y, w[:, :-1], src, dst)
    with pytest.raises(ValueError, match="per-edge weights"):
        conv._runner(conv.tp, x, y, None, src, dst, x.shape[0])
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=2, lmax=1)[0]
    with pytest.raises(NotImplementedError, match="shared_weights=False"):
        o3.TensorProductConv(f_in, edge, mid, ins, shared_weights=True, backend="luna")
    with pytest.raises(NotImplementedError, match=r"\(l, p, t\) problems"):  # decoupled O(3)xO(3) irreps
        o3.TensorProductConv(
            "2x0e|0e + 2x0e|1o", "0e|0e + 1o|1o", "2x0e|0e + 2x1o|1o", [(0, 0, 0, "uvu", True)], backend="luna"
        )


class _Forward(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)


@pytest.mark.skipif(not hasattr(torch, "export"), reason="needs torch.export")
def test_tracing_is_refused_and_compile_breaks_the_graph(install):
    calls = install("luna")
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv)
    expected = make_conv("folded")(x, y, w, src, dst)
    with pytest.raises(Exception, match="runs eagerly only"):
        torch.export.export(_Forward(conv), (x, y, w, src, dst))
    assert relerr(conv(x, y, w, src, dst), expected) <= 1e-12  # eager still works
    torch._dynamo.reset()
    try:
        before = calls["forward"]
        compiled = torch.compile(_Forward(conv), backend="eager")  # the library call runs eagerly (graph break)
        assert relerr(compiled(x, y, w, src, dst), expected) <= 1e-12 and calls["forward"] == before + 1
        torch._dynamo.reset()  # (else the graph-broken frame of the previous compilation is reused)
        with pytest.raises(Exception, match="disable"):  # a whole-graph compilation cannot contain it
            torch.compile(_Forward(conv), backend="eager", fullgraph=True)(x, y, w, src, dst)
    finally:
        torch._dynamo.reset()


def test_order_guard_counts_passes_per_call(install):
    """A pass that takes the second derivative of one call and the first of another tags each call's gradients with
    its own order: the second call's gradient can still be differentiated once more (verified order 2)."""
    install("luna", orders=3, wrong=3)
    conv = make_conv("luna")
    x, y, w, src, dst = graph_inputs(conv, seed=10)
    x1, x2, y, w = (t.clone().requires_grad_(True) for t in (x, x, y, w))
    first = conv(x1, y, w, src, dst)
    (g1,) = torch.autograd.grad(torch.tanh(first).sum(), (x1,), create_graph=True)
    second = conv(x2, y, w, src, dst)
    gx1, gx2 = torch.autograd.grad(g1.square().sum() + torch.tanh(second).sum(), (x1, x2), create_graph=True)
    (h2,) = torch.autograd.grad(gx2.square().sum(), (x2,))  # second order of the second call: allowed
    assert torch.isfinite(h2).all() and h2.norm() > 0
    with pytest.raises(RuntimeError, match="refuses a derivative of order 3"):  # third order of the first call
        torch.autograd.grad(gx1.square().sum(), (x1,))


@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_first_use_without_autograd_still_verifies_derivatives(install, mode):
    install("oeq")
    conv, folded = make_conv("oeq"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, seed=11)
    with getattr(torch, mode)():
        out = conv(x, y, w, src, dst)
    assert relerr(out, folded(x, y, w, src, dst)) <= 1e-12
    assert conv._runner.verification["cpu", "torch.float64"]["verified_order"] == 3


def test_benchmark_adapters_reuse_the_library(install):
    """benchmarks/adapters builds its convolutions with this package (one implementation of the library calls)."""
    import importlib.util
    from pathlib import Path

    folder = Path(__file__).resolve().parents[2] / "benchmarks" / "adapters"
    if not (folder / "__init__.py").exists():
        pytest.skip("no benchmarks/adapters in this tree")
    name = "te3nn_kernel_test_adapters"
    spec = importlib.util.spec_from_file_location(name, str(folder / "__init__.py"), submodule_search_locations=[str(folder)])
    adapters = importlib.util.module_from_spec(spec)
    sys.modules[name] = adapters
    try:
        spec.loader.exec_module(adapters)
        erased = erase_labels(lower_tensor_product(front_end()))
        for backend in ("luna", "oeq"):
            install(backend)
            module = adapters.load(backend)
            conv = module.Conv(sys.modules[external.library_module(backend).MODULE], erased, torch.float64, "cpu")
            assert type(conv) is external.library_module(backend).Conv
            assert module.SUPPORTED_VERSIONS == external.library_module(backend).SUPPORTED_VERSIONS
        with pytest.raises(adapters.AdapterMismatch, match="path weights"):  # library errors become adapter errors
            adapters.check_path_weights("fake", erased, [0.0] * len(erased.instructions))
    finally:
        for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
            del sys.modules[key]


def test_float32_build_verifies_its_own_derivative_orders(install):
    install("luna", float32_wrong=2)  # float64 right to order 3; float32 second derivatives silently wrong
    conv, folded = make_conv("luna"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, seed=12)
    assert_close(chain(conv, x, y, w, src, dst), chain(folded, x, y, w, src, dst))  # float64: three orders
    x32, y32, w32 = x.float(), y.float(), w.float()
    first = chain(conv, x32, y32, w32, src, dst, order=1)
    assert all(relerr(a.double(), b) <= 1e-4 for a, b in zip(first, chain(folded, x, y, w, src, dst, order=1)))
    record = conv._runner.verification["cpu", "torch.float32"]
    assert record["order"] == external.MAX_ORDER and record["verified_order"] == 1 and conv._runner.max_order == 1
    with pytest.raises(RuntimeError, match="refuses a derivative of order 2"):
        chain(conv, x32, y32, w32, src, dst, order=2)


def test_float64_agreement_is_1e12(install):
    assert external.FP64_TOLERANCE == {"normwise_rtol": 1e-12}
    install("luna", scale=1 + 1e-11)  # within the old elementwise 1e-9 gate, outside the repository's 1e-12
    conv = make_conv("luna")
    with pytest.raises(external.ExternalBackendMismatch, match="disagrees"):
        conv(*graph_inputs(conv))

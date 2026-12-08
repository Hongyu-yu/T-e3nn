"""S-form operators against the reference (gather -> TensorProduct -> index_add), to third order."""
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from te3nn import o3
from te3nn.kernels import ops
from te3nn.kernels.ir import TPProblemIR, lower_problem, lower_tensor_product, o3_body, o3_body_key
from te3nn.o3._tensor_product._conv import TensorProductConv

from _problems import (
    default_dtype,
    derivative_chain,
    ir_reference,
    irregular_problem,
    kron_body,
    kron_key,
    kron_problem,
    random_graph,
    reference_conv,
    relerr,
    spingnn_soc_tps,
    spingnn_tp,
)

IMPLS = ["function"] + (["custom_op"] if ops.HAS_CUSTOM_OP else [])
FP32_TOL = dict(rtol=1.3e-6, atol=1e-5)  # repository tolerance

_TP_CACHE = {}


def _tp(layer, num_features, lmax, dtype):
    """SpinGNN TensorProduct built under ``dtype`` as default dtype (exact Wigner buffers), cached per module."""
    key = (layer, num_features, lmax, dtype)
    if key not in _TP_CACHE:
        _TP_CACHE[key] = spingnn_tp(layer, num_features, lmax=lmax, dtype=dtype)
    return _TP_CACHE[key]


def _inputs(ir, num_nodes, num_edges, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src, dst = random_graph(num_nodes, num_edges, generator=gen)
    x = torch.randn(num_nodes, ir.dim_in1, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(num_edges, ir.dim_in2, generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn(num_edges, ir.weight_numel, generator=gen, dtype=torch.float64).to(dtype)
    return x, y, w, src, dst


def _first_derivatives(conv, x, y, w):
    x, y, w = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w)
    grads = torch.autograd.grad(torch.tanh(out).sum(), (x, y, w))
    return [out.detach()] + list(grads)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("chunk", [0, 4])
@pytest.mark.parametrize("layer", [0, 1])
def test_spingnn_matches_reference(layer, chunk, impl):
    """fp64: forward and 1st-3rd derivatives to 1e-12; fp32 (session dtype): forward and 1st derivatives, repo tolerance."""
    dtype = torch.get_default_dtype()
    tp = _tp(layer, 2, 2, dtype)
    key = ops.register_problem(lower_tensor_product(tp))
    num_nodes, num_edges = 5, 13
    x, y, w, src, dst = _inputs(ops.get_problem(key), num_nodes, num_edges, dtype)

    def new(a, b, c):
        return ops.sform_a(a, b, c, src, dst, num_nodes, key, chunk, impl=impl)

    def ref(a, b, c):
        return reference_conv(tp, a, b, c, src, dst)

    if dtype == torch.float64:
        for n, (a, b) in enumerate(zip(derivative_chain(new, x, y, w), derivative_chain(ref, x, y, w))):
            assert a.dtype == torch.float64 and a.shape == b.shape
            assert relerr(a, b) <= 1e-12, f"output {n}: rel. err {relerr(a, b):.2e}"
    else:
        for a, b in zip(_first_derivatives(new, x, y, w), _first_derivatives(ref, x, y, w)):
            assert a.dtype == torch.float32
            torch.testing.assert_close(a, b, **FP32_TOL)


@pytest.mark.parametrize("impl", IMPLS)
def test_irregular_problem_matches_reference(impl):
    """Non-grid groups, shared output blocks, non-uniform coefficients, mul2 > 1, zero multiplicities."""
    irreps_in1, irreps_in2, irreps_out, instructions = irregular_problem()
    with default_dtype(torch.float64):
        tp = o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False)
    ir = lower_tensor_product(tp)
    assert any(not g.grid for g in ir.groups) and any(g.coefficient is None for g in ir.groups)
    key = ops.register_problem(ir)
    x, y, w, src, dst = _inputs(ir, 4, 9, torch.float64, seed=1)
    for chunk in (0, 2):

        def new(a, b, c):
            return ops.sform_a(a, b, c, src, dst, 4, key, chunk, impl=impl)

        def ref(a, b, c):
            return reference_conv(tp, a, b, c, src, dst)

        for a, b in zip(derivative_chain(new, x, y, w), derivative_chain(ref, x, y, w)):
            assert relerr(a, b) <= 1e-12


@pytest.mark.parametrize("impl", IMPLS)
def test_generic_kron_bodies(impl):
    """The same kernels on a decoupled (O3 x O3) problem whose bodies are Kronecker products."""
    ir = lower_problem(*kron_problem(), kron_body, kron_key)
    key = ops.register_problem(ir)
    x, y, w, src, dst = _inputs(ir, 4, 7, torch.float64, seed=2)
    new_chain = derivative_chain(lambda a, b, c: ops.sform_a(a, b, c, src, dst, 4, key, 3, impl=impl), x, y, w)
    ref_chain = derivative_chain(lambda a, b, c: ir_reference(ir, a, b, c, src, dst), x, y, w)
    for a, b in zip(new_chain, ref_chain):
        assert relerr(a, b) <= 1e-12


@pytest.mark.parametrize("impl", IMPLS)
def test_operators_are_the_partial_derivatives(impl):
    """B, C, D are the vector-Jacobian products of A (checked through the reference with autograd)."""
    dtype = torch.float64
    tp = _tp(0, 2, 2, dtype)
    key = ops.register_problem(lower_tensor_product(tp))
    num_nodes, num_edges = 4, 10
    x, y, w, src, dst = _inputs(ops.get_problem(key), num_nodes, num_edges, dtype, seed=3)
    g = torch.randn(num_nodes, tp.irreps_out.dim, dtype=dtype)
    xs, ys, ws = (t.clone().requires_grad_(True) for t in (x, y, w))
    gx, gy, gw = torch.autograd.grad(reference_conv(tp, xs, ys, ws, src, dst), (xs, ys, ws), g)
    args = (src, dst, num_nodes, key, 3)
    assert relerr(ops.sform_a(x, y, w, *args, impl=impl), reference_conv(tp, x, y, w, src, dst)) <= 1e-12
    assert relerr(ops.sform_b(g, y, w, *args, impl=impl), gx) <= 1e-12
    assert relerr(ops.sform_c(g, x, w, *args, impl=impl), gy) <= 1e-12
    assert relerr(ops.sform_d(g, x, y, *args, impl=impl), gw) <= 1e-12


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("layer", [0, 1])
def test_gradcheck(layer, impl):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("float64-only finite-difference check (runs in the float64 session)")
    tp = _tp(layer, 1, 1, torch.float64)
    key = ops.register_problem(lower_tensor_product(tp))
    num_nodes, num_edges = 3, 4
    x, y, w, src, dst = _inputs(ops.get_problem(key), num_nodes, num_edges, torch.float64, seed=4)
    proj = torch.randn(tp.irreps_out.dim, 2, dtype=torch.float64)

    def f(a, b, c):
        return ops.sform_a(a, b, c, src, dst, num_nodes, key, 3, impl=impl) @ proj

    args = tuple(t.clone().requires_grad_(True) for t in (x, y, w))
    # the 104-path layer uses gradcheck's fast mode (random projections of the Jacobian) to bound the test time
    fast = {"fast_mode": True} if layer == 1 else {}
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-6, **fast)
    assert torch.autograd.gradgradcheck(f, args, eps=1e-6, atol=1e-6, **fast)


@pytest.mark.parametrize("impl", IMPLS)
def test_needs_input_grad(impl, monkeypatch):
    """Backward only runs the kernels whose inputs require grad; the forward saves only its inputs."""
    tp = _tp(0, 2, 2, torch.get_default_dtype())
    key = ops.register_problem(lower_tensor_product(tp))
    x, y, w, src, dst = _inputs(ops.get_problem(key), 4, 6, torch.get_default_dtype(), seed=5)
    calls = []
    run = ops._run

    def counting(op, *args):
        calls.append(op)
        return run(op, *args)

    monkeypatch.setattr(ops, "_run", counting)
    for requires, expected in (((True, False, False), ["b"]), ((False, True, False), ["c"]), ((False, False, True), ["d"])):
        a, b, c = (t.clone().requires_grad_(r) for t, r in zip((x, y, w), requires))
        out = ops.sform_a(a, b, c, src, dst, 4, key, 0, impl=impl)
        saved = {t.data_ptr() for t in (a, b, c, src, dst)}
        fn = out.grad_fn
        # whatever the implementation, nothing edge-sized beyond the inputs is kept alive
        for name in dir(fn):
            if name.startswith("_saved_") or name == "saved_tensors":
                for t in getattr(fn, name) if name == "saved_tensors" else [getattr(fn, name)]:
                    if isinstance(t, torch.Tensor):
                        assert t.data_ptr() in saved
        calls.clear()
        out.sum().backward()
        assert calls == expected


@pytest.mark.parametrize("impl", IMPLS)
def test_no_edges_and_no_paths(impl):
    dtype = torch.get_default_dtype()
    tp = _tp(0, 2, 2, dtype)
    key = ops.register_problem(lower_tensor_product(tp))
    ir = ops.get_problem(key)
    x, y, w, src, dst = _inputs(ir, 3, 0, dtype)
    xs, ys, ws = (t.clone().requires_grad_(True) for t in (x, y, w))
    out = ops.sform_a(xs, ys, ws, src, dst, 3, key, 0, impl=impl)
    assert out.shape == (3, ir.dim_out) and not out.any()
    gx, gy, gw = torch.autograd.grad(out.square().sum() + out.sum(), (xs, ys, ws))
    assert gx.shape == x.shape and not gx.any() and gy.shape == (0, ir.dim_in2) and gw.shape == (0, ir.weight_numel)
    g = torch.randn(3, ir.dim_out, dtype=dtype)
    assert ops.sform_c(g, x, w, src, dst, 3, key, impl=impl).shape == (0, ir.dim_in2)
    assert ops.sform_d(g, x, y, src, dst, 3, key, impl=impl).shape == (0, ir.weight_numel)
    # a problem without paths: zeros of the right shape, still differentiable
    empty = ops.register_problem(lower_problem("2x0ee", "1x0ee", "2x0ee", [], kron_body, kron_key))
    x0 = torch.randn(3, 2, dtype=dtype, requires_grad=True)
    y0, w0 = torch.randn(4, 1, dtype=dtype), torch.zeros(4, 0, dtype=dtype)
    src0, dst0 = torch.tensor([0, 1, 2, 0]), torch.tensor([1, 2, 0, 0])
    out0 = ops.sform_a(x0, y0, w0, src0, dst0, 3, empty, impl=impl)
    assert out0.shape == (3, 2) and not out0.any()
    (gx0,) = torch.autograd.grad(out0.sum(), x0)
    assert not gx0.any()


def test_errors():
    tp = _tp(0, 2, 2, torch.get_default_dtype())
    key = ops.register_problem(lower_tensor_product(tp))
    ir = ops.get_problem(key)
    x, y, w, src, dst = _inputs(ir, 3, 5, torch.float64)
    with pytest.raises(KeyError, match="not registered"):
        ops.get_problem("0" * 64)
    with pytest.raises(TypeError):
        ops.register_problem("not an ir")
    with pytest.raises(ValueError):
        ops.sform_a(x, y, w, src, dst, 3, key, impl="triton")
    with pytest.raises((TypeError, RuntimeError)):
        ops.sform_a(x, y.float(), w, src, dst, 3, key, impl="function")
    with pytest.raises((ValueError, RuntimeError)):
        ops.sform_a(x, y[:, :-1], w, src, dst, 3, key, impl="function")
    with pytest.raises((ValueError, RuntimeError)):
        ops.sform_a(x, y, w, src.int(), dst, 3, key, impl="function")
    with pytest.raises((ValueError, RuntimeError)):  # node tensor rows must match num_nodes
        ops.sform_a(x, y, w, src, dst, 4, key, impl="function")
    assert ops.register_problem(ir) == key  # idempotent
    # same key (body keys, labels, paths) but different body values: a broken key_fn contract is not silently reused
    clash = lower_problem(
        tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tp.instructions, lambda *irs: 2 * o3_body(*irs), o3_body_key
    )
    assert clash.key == ops.problem_key(key) == ir.key
    with pytest.raises(ValueError, match="different CG body"):
        ops.register_problem(clash)


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch.library, "opcheck"), reason="needs torch>=2.4")
@pytest.mark.parametrize("op", ["a", "b", "c", "d"])
def test_opcheck(op):
    """Schema, fake (meta) implementation and autograd registration of the te3nn:: operators."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    tp = _tp(0, 1, 1, torch.float64)
    key = ops.register_problem(lower_tensor_product(tp))
    ir = ops.get_problem(key)
    x, y, w, src, dst = _inputs(ir, 3, 5, torch.float64, seed=6)
    g = torch.randn(3, ir.dim_out, dtype=torch.float64)
    first = {"a": x, "b": g, "c": g, "d": g}[op]
    second = {"a": y, "b": y, "c": x, "d": x}[op]
    third = {"a": w, "b": w, "c": w, "d": y}[op]
    args = tuple(t.clone().requires_grad_(True) for t in (first, second, third)) + (src, dst, 3, key, 2)
    torch.library.opcheck(getattr(torch.ops.te3nn, "sform_" + op).default, args)


class _Forward(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)


def _folded_conv():
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[1]
    with default_dtype(torch.float64):
        return TensorProductConv(f_in, edge, mid, ins, backend="folded", chunk_size=3, edge_scale=0.5)


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "export"), reason="needs torch.library.custom_op")
def test_export_forward():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    conv = _folded_conv()
    x, y, w, src, dst = _inputs(ops.get_problem(conv._runner.problem), 4, 9, torch.float64, seed=7)
    eager = conv(x, y, w, src, dst)
    exported = torch.export.export(_Forward(conv), (x, y, w, src, dst))
    targets = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    assert targets == ["te3nn.sform_a.default"]
    assert torch.equal(exported.module()(x, y, w, src, dst), eager)
    # new inputs of the same shapes through the exported program
    x2, y2, w2, src2, dst2 = _inputs(ops.get_problem(conv._runner.problem), 4, 9, torch.float64, seed=8)
    assert torch.equal(exported.module()(x2, y2, w2, src2, dst2), conv(x2, y2, w2, src2, dst2))
    # dynamic numbers of nodes and edges (molecular dynamics): one program for all graphs
    nodes, edges = torch.export.Dim("nodes", min=2), torch.export.Dim("edges", min=2)
    dynamic = torch.export.export(
        _Forward(conv), (x, y, w, src, dst), dynamic_shapes=({0: nodes}, {0: edges}, {0: edges}, {0: edges}, {0: edges})
    )
    for num_nodes, num_edges in ((6, 17), (3, 2)):
        args = _inputs(ops.get_problem(conv._runner.problem), num_nodes, num_edges, torch.float64, seed=num_edges)
        assert torch.equal(dynamic.module()(*args), conv(*args))


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "compile"), reason="needs torch.library.custom_op")
def test_compile_aot_eager_forward():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    torch._dynamo.reset()
    conv = _folded_conv()
    x, y, w, src, dst = _inputs(ops.get_problem(conv._runner.problem), 4, 9, torch.float64, seed=9)
    compiled = torch.compile(_Forward(conv), backend="aot_eager", fullgraph=True)
    assert torch.equal(compiled(x, y, w, src, dst), conv(x, y, w, src, dst))
    torch._dynamo.reset()


def test_fallback_without_custom_op():
    """torch < 2.4 has no torch.library.custom_op: the package must import and use the autograd.Function closure."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    code = textwrap.dedent(
        """
        import torch
        if hasattr(torch.library, "custom_op"):
            del torch.library.custom_op
        from te3nn.kernels import ops
        from te3nn.kernels.ir import lower_problem, o3_body, o3_body_key
        assert not ops.HAS_CUSTOM_OP
        paths = [(0, 1, 1, "uvu", True, 0.5), (1, 1, 2, "uvu", True, 1.0)]
        ir = lower_problem("2x0ee + 1x1oe", "1x0ee + 1x1oe", "2x0ee + 2x1oe + 1x0ee", paths, o3_body, o3_body_key)
        key = ops.register_problem(ir)
        x = torch.randn(3, ir.dim_in1, dtype=torch.float64, requires_grad=True)
        y = torch.randn(4, ir.dim_in2, dtype=torch.float64, requires_grad=True)
        w = torch.randn(4, ir.weight_numel, dtype=torch.float64, requires_grad=True)
        src, dst = torch.tensor([0, 1, 2, 2]), torch.tensor([1, 2, 0, 1])
        f = lambda a, b, c: ops.sform_a(a, b, c, src, dst, 3, key)
        assert torch.autograd.gradgradcheck(f, (x, y, w))
        print("fallback-ok", type(f(x, y, w).grad_fn).__name__)
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, universal_newlines=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "fallback-ok _FunctionABackward" in result.stdout


def test_register_problem_tolerates_environment_bits():
    """CG bodies computed elsewhere differ in their last bits (wigner_3j with and without opt_einsum: ~6e-17): the same
    problem registers again (the first IR is kept); a real difference still raises."""
    tp = _tp(0, 2, 2, torch.get_default_dtype())
    ir = lower_tensor_product(tp)
    problem = ops.register_problem(ir)
    first = ops.get_problem(problem)

    def nudged(factor):
        return [torch.where(b != 0, b * (1 + factor), b) for b in ir.bodies]

    noisy = TPProblemIR(ir.in1, ir.in2, ir.out, ir.paths, ir.body_keys, nudged(2.0**-52), ir.scale)
    assert noisy.key == ir.key and not all(torch.equal(a, b) for a, b in zip(noisy.bodies, ir.bodies))
    assert ops.register_problem(noisy) == problem and ops.get_problem(problem) is first
    broken = TPProblemIR(ir.in1, ir.in2, ir.out, ir.paths, ir.body_keys, nudged(1e-9), ir.scale)
    with pytest.raises(ValueError, match="different CG body"):
        ops.register_problem(broken)


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "export"), reason="needs torch.library.custom_op")
def test_exported_program_runs_in_a_fresh_process(tmp_path):
    """torch.export.save in one process, torch.export.load(...).module() in a fresh one: the problem string in the
    graph rebuilds the IR. The reader computes its CG bodies without opt_einsum (other last bits) and also unpickles the
    writer's module and constructs the same convolution itself; the Triton operators accept the problem string too."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    common = textwrap.dedent(
        """
        import pickle, sys, torch
        sys.path.insert(0, sys.argv[1])
        from _problems import default_dtype, spingnn_soc_tps
        from te3nn.o3._tensor_product._conv import TensorProductConv

        def build():
            f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=2)[1]
            with default_dtype(torch.float64):
                return TensorProductConv(f_in, edge, mid, ins, backend="folded", chunk_size=3, edge_scale=0.5)

        class Forward(torch.nn.Module):
            def __init__(self, conv):
                super().__init__()
                self.conv = conv

            def forward(self, x, y, w, src, dst):
                return self.conv(x, y, w, src, dst)
        """
    )
    writer = common + textwrap.dedent(
        """
        conv = build()
        gen = torch.Generator().manual_seed(0)
        src, dst = torch.tensor([0, 1, 2, 3, 0, 1, 2]), torch.tensor([1, 2, 3, 0, 2, 3, 3])
        x = torch.randn(4, conv.irreps_in1.dim, generator=gen, dtype=torch.float64)
        y = torch.randn(7, conv.irreps_in2.dim, generator=gen, dtype=torch.float64)
        w = torch.randn(7, conv.weight_numel, generator=gen, dtype=torch.float64)
        torch.export.save(torch.export.export(Forward(conv), (x, y, w, src, dst)), sys.argv[2] + "/conv.pt2")
        torch.save(((x, y, w, src, dst), conv(x, y, w, src, dst), conv._runner.problem), sys.argv[2] + "/data.pt")
        with open(sys.argv[2] + "/conv.pkl", "wb") as f:
            pickle.dump(conv, f)
        print("written")
        """
    )
    reader = common + textwrap.dedent(
        """
        torch.backends.opt_einsum.enabled = False  # other last bits of the CG bodies, as in another environment
        import te3nn.kernels  # defines the te3nn:: operators
        from te3nn.kernels import Graph, ops
        from _problems import relerr
        (args, expected, problem) = torch.load(sys.argv[2] + "/data.pt")
        assert ops.problem_key(problem) not in ops._PROBLEMS
        program = torch.export.load(sys.argv[2] + "/conv.pt2")
        assert relerr(program.module()(*args), expected) <= 1e-12
        assert ops.problem_key(problem) in ops._PROBLEMS  # rebuilt from the string in the graph
        local = build()  # same problem constructed here: its bodies agree within the tolerance
        with open(sys.argv[2] + "/conv.pkl", "rb") as f:
            clone = pickle.load(f)
        assert relerr(clone(*args), expected) <= 1e-12 and relerr(local(*args), expected) <= 1e-12
        from te3nn.kernels.backends.triton import is_available
        if is_available():
            from te3nn.kernels.backends.triton import launch, ops as tops
            ops._PROBLEMS.clear()
            x, y, w, src, dst = args
            g = Graph(src, dst, x.shape[0])
            graph = (src, dst, g.dst_perm, g.dst_rowptr, g.src_perm, g.src_rowptr)
            variant = "be=auto,bu=auto,warps=auto;0000000000000000"
            out = tops.sform_a(x, y, w, *graph, x.shape[0], problem, variant)  # CPU: folded inside the Triton op
            assert relerr(out, expected) <= 1e-12
        print("fresh-process-ok")
        """
    )
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    env.pop("TRITON_INTERPRET", None)
    for code, marker in ((writer, "written"), (reader, "fresh-process-ok")):
        result = subprocess.run(
            [sys.executable, "-c", code, here, str(tmp_path)],
            capture_output=True,
            universal_newlines=True,
            timeout=300,
            env=env,
        )
        assert result.returncode == 0 and marker in result.stdout, result.stderr[-3000:]


def _dynamic_conv(kind):
    if kind == "o3":
        return _folded_conv()
    from te3nn.o3 import DIrreps

    node, edge = DIrreps("2x0e|0e + 2x1o|1o"), DIrreps("0e|0e + 1o|1o + 1e|1o")
    ins = [(0, 0, 0, "uvu", True), (1, 1, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True)]
    with default_dtype(torch.float64):
        return TensorProductConv(node, edge, "2x0e|0e + 2x1o|1o", ins, backend="folded", chunk_size=3, edge_scale=0.5)


class _Energy(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return torch.tanh(self.conv(x, y, w, src, dst)).square().sum()


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "compile"), reason="needs torch.library.custom_op")
@pytest.mark.parametrize("kind", ["o3", "o3xo3"])
@pytest.mark.parametrize("dynamic", [True, None])
def test_compile_dynamic_shapes_forward_backward(kind, dynamic):
    """torch.compile with symbolic numbers of nodes and edges (``dynamic=True``, and the default automatic dynamic
    shapes after a shape change): forward and backward through AOTAutograd (fake implementations and backward formulas
    with symbolic ``num_nodes``) equal eager; graphs of a third size reuse the dynamic graph."""
    from torch._dynamo.testing import CompileCounterWithBackend

    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    conv = _dynamic_conv(kind)
    model = _Energy(conv)
    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(model, backend=counter, dynamic=dynamic)
        for num_nodes, num_edges in ((5, 9), (7, 13), (6, 11)):
            args = _inputs(ops.get_problem(conv._runner.problem), num_nodes, num_edges, torch.float64, seed=num_edges)
            results = []
            for module in (compiled, model):
                x, y, w = (t.clone().requires_grad_(True) for t in args[:3])
                energy = module(x, y, w, *args[3:])
                results.append([energy.detach()] + list(torch.autograd.grad(energy, (x, y, w))))
            for a, b in zip(*results):
                assert relerr(a, b) <= 1e-12, (num_nodes, num_edges, relerr(a, b))
        assert counter.frame_count == (1 if dynamic else 2), counter.frame_count  # (static, then one dynamic graph)
    finally:
        torch._dynamo.reset()

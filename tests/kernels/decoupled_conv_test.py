"""No-SOC convolutions on the kernel IR: `TensorProductConv` with a `DecoupledTensorProduct` front end.

The symmetry group is O(3)_lattice x O(3)_spin with irreps (l, p | lam, t). The folded backend lowers the front end's
paths with Kronecker CG bodies; the ``"codegen"`` backend (the front end between gather and index_add) is the reference.
Exact comparisons run in the float64 session of the suite (``float_tolerance`` fixture); the float32 session checks
forward and first derivatives with the repository tolerance.
"""
import copy
import importlib.util
import itertools
import os
import pickle
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph, dispatch, ops
from te3nn.kernels.ir import lower_problem, lower_tensor_product
from te3nn.o3 import DecoupledLinear, DecoupledTensorProduct, DIrrep, DIrreps, TensorProductConv, decoupled_clebsch_gordan
from te3nn.o3._decoupled import decoupled_body_key

from _problems import derivative_chain, reference_conv, relerr

FP32_TOL = dict(rtol=1.3e-6, atol=1e-5)  # repository tolerance

NODE = DIrreps("2x0e|0e + 2x0e|1o + 2x0e|2e")  # [1, Y^1(s), Y^2(s)], two channels each
EDGE = DIrreps.spherical_harmonics_products(2, 2)  # Y^l(r) (x) Y^lam(s), l, lam <= 2
# unsorted edges, repeated ones (0->3, 4->1, 1->4 and 3->0 twice each), node 5 isolated; chunks of 3 < E edges
SRC = torch.tensor([3, 0, 4, 1, 0, 2, 4, 1, 3, 0])
DST = torch.tensor([0, 3, 1, 4, 2, 2, 1, 4, 0, 3])
NUM_NODES = 6
CHUNK = 3


def nequip_problem(irreps_in1=NODE, irreps_in2=EDGE, lmax=2, lammax=2):
    """Every uvu path ``ir1 x ir2 -> ir3`` with ``l3 <= lmax`` and ``lam3 <= lammax``, one output block per path
    (NequIP style), output blocks sorted and the instructions permuted accordingly."""
    out, ins = [], []
    for i1, (mul, ir1) in enumerate(irreps_in1):
        for i2, (_, ir2) in enumerate(irreps_in2):
            for ir3 in ir1 * ir2:
                if ir3.l <= lmax and ir3.lam <= lammax:
                    ins.append((i1, i2, len(out), "uvu", True))
                    out.append((mul, ir3))
    out, p, _ = DIrreps(out).sort()
    return irreps_in1, irreps_in2, out, [(a, b, p[c], mode, w) for a, b, c, mode, w in ins]


def merged_problem():
    """Several paths per output block and per CG body (complete grids with more than one path): two in1 blocks with the
    same (l, lam) but different p, the edge attributes of both spins of an edge (repeated in2 blocks), and explicit path
    weights on some paths (non-uniform group coefficients)."""
    irreps_in1 = DIrreps("2x0e|0e + 2x0o|0e + 2x0e|1o + 2x1o|1o")
    irreps_in2 = DIrreps.spherical_harmonics_products(1, 1) + DIrreps.spherical_harmonics_products(1, 1)
    targets = {ir3 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2 for ir3 in ir1 * ir2 if ir3.l <= 1 and ir3.lam <= 1}
    irreps_out = DIrreps([(2, ir) for ir in sorted(targets)])
    ins = []
    for i1, (_, ir1) in enumerate(irreps_in1):
        for i2, (_, ir2) in enumerate(irreps_in2):
            for i3, (_, ir3) in enumerate(irreps_out):
                if ir3 in ir1 * ir2:
                    ins.append((i1, i2, i3, "uvu", True) + ((0.5 + len(ins) % 3,) if len(ins) % 4 == 1 else ()))
    return irreps_in1, irreps_in2, irreps_out, ins


PROBLEMS = {"nequip": nequip_problem, "merged": merged_problem}
_TP_CACHE = {}


def _pair(problem="nequip", edge_scale=1.0, chunk_size=CHUNK):
    """(reference conv, folded conv) sharing one `DecoupledTensorProduct` front end (float64 CG buffers, so one
    front end serves both sessions)."""
    if problem not in _TP_CACHE:
        _TP_CACHE[problem] = DecoupledTensorProduct(*PROBLEMS[problem](), shared_weights=False, internal_weights=False)
    tp = _TP_CACHE[problem]
    ref = TensorProductConv.from_tensor_product(tp, backend="codegen", edge_scale=edge_scale)
    new = TensorProductConv.from_tensor_product(tp, backend="folded", edge_scale=edge_scale, chunk_size=chunk_size)
    return ref, new


def _inputs(conv, seed=0, num_edges=None):
    gen = torch.Generator().manual_seed(seed)
    dtype = torch.get_default_dtype()
    num_edges = SRC.shape[0] if num_edges is None else num_edges
    x = torch.randn(NUM_NODES, conv.irreps_in1.dim, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(num_edges, conv.irreps_in2.dim, generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn(num_edges, conv.weight_numel, generator=gen, dtype=torch.float64).to(dtype)
    return x, y, w


def _float64_only():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("float64 check (runs in the float64 session)")


def _factorized_spec(l, spin, repeats=False):
    node = str(DIrrep(l, 1, spin, 1))
    edge = DIrreps([DIrrep(l, 1, spin, 1)] * (1 + repeats))
    instructions = [(0, i, 0, "uvu", True, 1.0 + i) for i in range(len(edge))]
    return f"2x{node}", edge, f"2x{node}", instructions


def _packed_edge_products(irreps, lattice, spin):
    """Independent explicit expansion for the reference backend."""
    return torch.cat(
        [
            (lattice[:, ir.l**2 : (ir.l + 1) ** 2, None] * spin[:, None, ir.lam**2 : (ir.lam + 1) ** 2]).flatten(1)
            for _, ir in irreps
        ],
        dim=1,
    )


def _phase4_device():
    if importlib.util.find_spec("triton") is None or not hasattr(torch.library, "triton_op"):
        pytest.skip("requires the Triton backend")
    from te3nn.kernels.backends.triton import launch

    if launch.interpret_mode():
        return "cpu"
    return "cuda" if torch.cuda.is_available() and launch.device_support(torch.device("cuda"))[0] else "cpu"


@pytest.mark.parametrize("l, spin", [(2, 2), (2, 0), (0, 2)])
def test_nosoc_factorized_dual_derivatives(monkeypatch, l, spin):
    device = _phase4_device()
    from te3nn.kernels.backends.triton import launch

    interpreting = launch.interpret_mode()
    if interpreting and torch.get_default_dtype() != torch.float64:
        pytest.skip("the interpreter checks the dual derivative closure in float64")
    tp = DecoupledTensorProduct(
        *_factorized_spec(l, spin, repeats=not interpreting), shared_weights=False, internal_weights=False
    )
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    conv = TensorProductConv.from_tensor_product(tp, backend="triton", edge_scale=0.31).to(device)
    ref = TensorProductConv.from_tensor_product(tp, backend="codegen", edge_scale=0.31).to(device)
    edges = 2 if interpreting else 3
    src, dst = SRC[:edges].to(device), DST[:edges].to(device)
    graph = Graph(src, dst, NUM_NODES)
    x, _, weight = _inputs(conv, seed=18, num_edges=src.shape[0])
    lattice = torch.randn(src.numel(), (l + 1) ** 2)
    spin_factors = torch.randn(src.numel(), (spin + 1) ** 2)
    values = tuple(0.2 * t.to(device) for t in (x, lattice, spin_factors, weight))
    expanded = _packed_edge_products(conv.irreps_in2, values[1], values[2])
    error = dict(rtol=1e-9, atol=1e-10) if x.dtype == torch.float64 else FP32_TOL
    torch.testing.assert_close(
        conv(values[0], expanded, values[3], graph=graph), ref(values[0], expanded, values[3], graph=graph), **error
    )

    def chain(module, use_dual):
        operands = tuple(t.detach().requires_grad_(True) for t in values)
        a, b, c, w = operands
        edge = (b, c) if use_dual else _packed_edge_products(conv.irreps_in2, b, c)
        out = module(a, edge, w, graph=graph)
        first = torch.autograd.grad(out.tanh().square().sum(), operands, create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), operands, create_graph=True)
        third = torch.autograd.grad(sum(t.square().sum() for t in second), operands)
        return (out,) + first + second + third

    actual, expected = chain(conv, True), chain(ref, False)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, **error)
    if not interpreting:
        for i, (a, b) in enumerate(zip(actual, chain(conv, True))):
            assert torch.equal(a, b), (i, (a - b).abs().max().item())
    assert conv.nosoc_variant == "factorized" and conv.triton_config["edge_layout"] == "dual"
    if device == "cuda":
        assert conv.last_impl == "triton"


def test_nosoc_factorized_expanded_derivatives(monkeypatch):
    _float64_only()
    device = _phase4_device()
    from te3nn.kernels.backends.triton import launch

    if launch.interpret_mode():
        pytest.skip("the native CPU interpreter is exercised by the dual derivative cases")
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "auto")
    tp = DecoupledTensorProduct(*_factorized_spec(2, 2), shared_weights=False, internal_weights=False)
    new = TensorProductConv.from_tensor_product(tp, backend="triton", edge_scale=0.27).to(device)
    ref = TensorProductConv.from_tensor_product(tp, backend="codegen", edge_scale=0.27).to(device)
    src, dst = SRC[:3].to(device), DST[:3].to(device)
    graph = Graph(src, dst, NUM_NODES)
    args = tuple(0.2 * value.to(device) for value in _inputs(new, seed=918, num_edges=src.numel()))
    actual = derivative_chain(lambda x, y, w: new(x, y, w, graph=graph), *args)
    expected = derivative_chain(lambda x, y, w: ref(x, y, w, graph=graph), *args)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    assert new.nosoc_variant == "factorized" and new.triton_config["edge_layout"] == "expanded"


def test_nosoc_factorized_selection_and_validation(monkeypatch):
    _float64_only()
    _phase4_device()
    for spin, mode, expected in ((1, "auto", "kron"), (2, "auto", "factorized"), (2, "kron", "kron")):
        monkeypatch.setenv("TE3NN_TRITON_NOSOC", mode)
        conv = TensorProductConv(*_factorized_spec(2, spin), backend="triton")
        old = copy.deepcopy(conv)
        x, y, w = _inputs(conv, num_edges=3)
        for module in (conv, old):
            module(x, y, w, SRC[:3], DST[:3])
            assert module.nosoc_variant == expected
        lattice, spin_factors = torch.randn(3, 9), torch.randn(3, (spin + 1) ** 2)
        with pytest.raises(ValueError, match="edge factor must have shape"):
            conv(x, (lattice[:, :-1], spin_factors), w, SRC[:3], DST[:3])
        with pytest.raises(TypeError, match="share dtype and device"):
            conv(x, (lattice, spin_factors.float()), w, SRC[:3], DST[:3])
        if mode == "kron":
            conv(x, (lattice, spin_factors), w, SRC[:3], DST[:3])
            assert conv.nosoc_variant == "factorized"


def test_nosoc_factorized_dual_compile_export(monkeypatch, tmp_path):
    _float64_only()
    device = _phase4_device()
    from te3nn.kernels.backends.triton import launch

    if launch.interpret_mode():
        pytest.skip("the Triton interpreter cannot be compiled")
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    conv = TensorProductConv(*_factorized_spec(2, 2), backend="triton").to(device)
    src, dst = SRC[:3].to(device), DST[:3].to(device)
    x, _, w = _inputs(conv, num_edges=3)
    edge = (torch.randn(3, 9), torch.randn(3, 9))
    args = (x.to(device), tuple(t.to(device) for t in edge), w.to(device), src, dst)
    reference = conv(*args)
    compiled = torch.compile(conv, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
    exported = torch.export.export(conv, args)
    for fn in (compiled, exported.module()):
        torch.testing.assert_close(fn(*args), reference, rtol=1e-9, atol=1e-10)
    exported_file = str(tmp_path / "nosoc-export.pt2")
    data_file = str(tmp_path / "nosoc-data.pt")
    torch.export.save(exported, exported_file)
    torch.save((args, reference), data_file)
    if device == "cuda":
        assert "te3nn.nosoc_triton" in exported.graph_module.code
        package = str(tmp_path / "nosoc.pt2")
        torch._inductor.aoti_compile_and_package(exported, package_path=package)
        loaded = torch._inductor.aoti_load_package(package)
        torch.testing.assert_close(loaded(*args), reference, rtol=1e-9, atol=1e-10)

    # Check that self-describing problem text reconstructs the kernel plan in a new process.
    module_path = str(Path(__file__).resolve().parents[2])
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (module_path, os.getenv("PYTHONPATH")))))
    script = """
import sys
import torch
from te3nn.kernels.backends.triton import ops
from te3nn.kernels.backends.triton import factorized_nosoc
from te3nn.kernels import ops as registry

assert not factorized_nosoc._PLANS and not registry._PROBLEMS
args, reference = torch.load(sys.argv[2], weights_only=True)
graph = torch.export.load(sys.argv[1]).module()
torch.testing.assert_close(graph(*args), reference, rtol=1e-9, atol=1e-10)
"""
    subprocess.run([sys.executable, "-c", script, exported_file, data_file], env=environment, check=True)

    @torch.no_grad()
    def checked_inputs(mask):
        x, (lattice, spin), w, src, dst = args
        # Both factors are column-strided views. Tuple packing must preserve the path and return adjoints of the
        # original shape without accidentally requesting unfrozen inputs' gradients.
        b = torch.stack((lattice, lattice), dim=-1)[..., 0]
        c = torch.stack((spin, spin), dim=-1)[..., 0]
        values = tuple(v.detach().requires_grad_(grad) for v, grad in zip((x, b, c, w), mask))
        return values, (src, dst)

    def first_derivatives(module, mask=(False, True, True, True)):
        values, (src, dst) = checked_inputs(mask)
        a, b, c, d = values
        out = module(a, (b, c), d, src, dst)
        return torch.autograd.grad(out.tanh().sum(), tuple(v for v in values if v.requires_grad))

    for a, b in zip(first_derivatives(compiled), first_derivatives(conv)):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    for mask in (
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, True, True, False),
    ):
        grads = first_derivatives(conv, mask)
        expected = first_derivatives(compiled, mask)
        for a, b in zip(grads, expected):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)


def test_nosoc_factorized_dynamic_packed_export(monkeypatch):
    _float64_only()
    device = _phase4_device()
    from te3nn.kernels.backends.triton import launch

    if launch.interpret_mode():
        pytest.skip("the Triton interpreter cannot be compiled")
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    conv = TensorProductConv(*_factorized_spec(2, 2), backend="triton").to(device)

    def inputs(nodes, edges, row_width):
        x = torch.randn(nodes, conv.irreps_in1.dim, device=device)
        dense = torch.randn(edges, row_width, device=device)
        # Unit component stride with wider, shared rows. The backend needs the actual strides, including after
        # decomposition of the packed training operator by AOTAutograd.
        y = (dense[:, 1:10].detach().requires_grad_(True), dense[:, -9:].detach().requires_grad_(True))
        w = torch.randn(edges, conv.weight_numel, device=device).requires_grad_(True)
        src = torch.arange(edges, device=device) % nodes
        dst = (src + 1) % nodes
        return x, y, w, src, dst

    nodes, edges = torch.export.Dim("nodes", min=2), torch.export.Dim("edges", min=2)
    dynamic = ({0: nodes}, ({0: edges}, {0: edges}), {0: edges}, {0: edges}, {0: edges})
    initial = inputs(6, 3, 23)
    exported = torch.export.export(conv, initial, dynamic_shapes=dynamic)
    assert "te3nn.nosoc_packed_triton" in exported.graph_module.code
    for args in (initial, inputs(5, 4, 23)):
        expected = conv(*args)
        actual = exported.module()(*args)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        grad_inputs = (*args[1], args[2])
        for a, b in zip(torch.autograd.grad(expected.sum(), grad_inputs), torch.autograd.grad(actual.sum(), grad_inputs)):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)


def test_nosoc_factorized_init_and_pickle_defer_dense_bodies(monkeypatch):
    _float64_only()
    _phase4_device()
    from te3nn.o3 import _decoupled

    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    spec = _factorized_spec(2, 2)
    prototype = TensorProductConv(*spec, backend="codegen")

    def expanded(*args):
        pytest.fail("the factorized convolution built a dense Kronecker body")

    with monkeypatch.context() as patch:
        patch.setattr(_decoupled, "_decoupled_cg", expanded)
        conv = TensorProductConv(*spec, backend="triton", edge_scale=0.91)
        assert conv.state_dict().keys() == prototype.state_dict().keys()
        assert not any(name.startswith("_cg_") for name, _ in conv.tp.named_buffers())
        x, _, w = _inputs(conv, num_edges=3)
        edge = (torch.randn(3, 9), torch.randn(3, 9))
        expected = conv(x, edge, w, SRC[:3], DST[:3])
    clone = pickle.loads(pickle.dumps(conv))
    torch.testing.assert_close(clone(x, edge, w, SRC[:3], DST[:3]), expected, rtol=1e-9, atol=1e-10)
    assert clone.nosoc_variant == "factorized"
    # A caller reusing the original front end can still evaluate its expanded tensor product.
    dense = _packed_edge_products(conv.irreps_in2, *edge)
    torch.testing.assert_close(conv.tp(x[SRC[:3]], dense, w), prototype.tp(x[SRC[:3]], dense, w), rtol=1e-9, atol=1e-10)


def test_decoupled_front_end_and_lowering():
    irreps_in1, irreps_in2, irreps_out, ins = nequip_problem()
    assert len(ins) == 45 and irreps_out.dim == 918
    # strings containing "|" select the decoupled front end as well
    conv = TensorProductConv(str(irreps_in1), irreps_in2, irreps_out, ins, backend="folded", chunk_size=4)
    assert isinstance(conv.tp, DecoupledTensorProduct) and conv.backend == "folded"
    assert isinstance(conv._runner, dispatch.FoldedRunner)
    assert isinstance(conv.irreps_in1, DIrreps) and conv.irreps_in1 == irreps_in1 and conv.irreps_out == irreps_out
    assert conv.weight_numel == conv.tp.weight_numel == 2 * len(ins) and conv.instructions == conv.tp.instructions
    ir = conv._runner.ir
    assert ir.num_paths == 45 and ir.weight_numel == conv.weight_numel and ir.dim_out == irreps_out.dim
    assert [p.path_weight for p in ir.paths] == [i.path_weight for i in conv.tp.instructions]
    labels = tuple(tuple(str(i) for _, i in irreps) for irreps in (irreps_in1, irreps_in2, irreps_out))
    assert ir.labels == labels and "0e|1o" in labels[0]
    for p in ir.paths:  # Kronecker bodies, lattice index major
        irs = (irreps_in1[p.i_in1].ir, irreps_in2[p.i_in2].ir, irreps_out[p.i_out].ir)
        assert ir.body_keys[p.body] == decoupled_body_key(*irs)
        assert torch.equal(ir.bodies[p.body], decoupled_clebsch_gordan(*irs))
    # the lowering of the spec, also reachable through lower_tensor_product
    explicit = lower_problem(
        irreps_in1, irreps_in2, irreps_out, conv.tp.instructions, decoupled_clebsch_gordan, decoupled_body_key, labels
    )
    assert explicit.key == ir.key == lower_tensor_product(conv.tp).key

    def flip(irreps):  # rule R5: the time-reversal labels enter the key (same bodies and numbers, different problem)
        return DIrreps([(mul, (i.l, i.p, i.lam, -i.t)) for mul, i in irreps])

    flipped = TensorProductConv(flip(irreps_in1), irreps_in2, flip(irreps_out), ins, backend="folded")
    assert flipped._runner.ir.key != ir.key and flipped._runner.ir.body_keys == ir.body_keys
    # "auto" selects the fastest available native backend ("triton" -> "folded" -> "codegen") for decoupled problems too
    expected_auto = "triton" if "triton" in dispatch.available_backends() else "folded"
    auto = TensorProductConv(irreps_in1, irreps_in2, irreps_out, ins)
    assert auto.backend == expected_auto
    assert isinstance(auto.tp, DecoupledTensorProduct) and f"backend='{expected_auto}'" in repr(auto)


def test_unsupported_and_invalid_problems():
    uvu = [(0, 0, 0, "uvu", True)]
    with pytest.raises(ValueError):  # the two groups cannot be mixed
        TensorProductConv("2x0e|0e", o3.Irreps("1x0ee"), "2x0e|0e", uvu)
    with pytest.raises(ValueError):  # the decoupled selection rules apply (t_out = t1 t2)
        TensorProductConv("2x0e|1o", "1x0e|0e", "2x0e|1e", uvu, backend="folded")
    uvw = [(0, 0, 0, "uvw", True)]
    with pytest.raises(NotImplementedError):
        TensorProductConv("2x0e|0e", "1x0e|0e", "3x0e|0e", uvw, backend="folded")
    assert TensorProductConv("2x0e|0e", "1x0e|0e", "3x0e|0e", uvw).backend == "codegen"
    with pytest.raises(NotImplementedError):
        TensorProductConv("2x0e|0e", "1x0e|0e", "2x0e|0e", uvu, shared_weights=True, backend="folded")
    shared = TensorProductConv("2x0e|0e", "1x0e|0e", "2x0e|0e", uvu, shared_weights=True, internal_weights=True)
    assert shared.backend == "codegen" and shared.tp.weight.shape == (2,)
    x, y = torch.randn(3, 2), torch.randn(2, 1)
    src, dst = torch.tensor([0, 2]), torch.tensor([1, 1])
    torch.testing.assert_close(shared(x, y, None, src, dst), torch.zeros(3, 2).index_add(0, dst, shared.tp(x[src], y)))
    with pytest.raises(TypeError):
        TensorProductConv.from_tensor_product(DecoupledLinear("2x0e|0e", "2x0e|0e"))
    _, folded = _pair()
    x, y, w = _inputs(folded)
    with pytest.raises(ValueError):
        folded(x, y, None, SRC, DST)


@pytest.mark.parametrize("problem, edge_scale", [("nequip", 1.0), ("nequip", 0.5), ("merged", 0.7)])
def test_folded_matches_reference(problem, edge_scale):
    """fp64: forward and 1st-3rd derivatives to 1e-12; fp32: forward and 1st derivatives, repository tolerance."""
    ref, new = _pair(problem, edge_scale)
    if problem == "merged":
        groups = new._runner.ir.groups
        assert any(g.grid and g.num_paths > 1 for g in groups) and any(g.coefficient is None for g in groups)
    x, y, w = _inputs(ref, seed=1)

    def folded(a, b, c):
        return new(a, b, c, SRC, DST)

    def reference(a, b, c):
        return ref(a, b, c, SRC, DST)

    out = folded(x, y, w)
    assert out.shape == (NUM_NODES, ref.irreps_out.dim) and not out[5].any()  # node 5 has no edges
    assert torch.equal(reference(x, y, w), reference_conv(ref.tp, x, y, w, SRC, DST, edge_scale))
    if torch.get_default_dtype() == torch.float64:
        for n, (a, b) in enumerate(zip(derivative_chain(folded, x, y, w), derivative_chain(reference, x, y, w))):
            assert a.dtype == torch.float64 and a.shape == b.shape
            assert relerr(a, b) <= 1e-12, f"output {n}: rel. err {relerr(a, b):.2e}"
    else:
        results = []
        for f in (folded, reference):
            xs, ys, ws = (t.clone().requires_grad_(True) for t in (x, y, w))
            o = f(xs, ys, ws)
            results.append([o.detach()] + list(torch.autograd.grad(torch.tanh(o).sum(), (xs, ys, ws))))
        for a, b in zip(*results):
            assert a.dtype == torch.float32
            torch.testing.assert_close(a, b, **FP32_TOL)


def test_no_edges():
    ref, new = _pair()
    src = dst = torch.zeros(0, dtype=torch.int64)
    x, y, w = _inputs(ref, num_edges=0)
    for conv in (ref, new):
        xs, ys, ws = (t.clone().requires_grad_(True) for t in (x, y, w))
        out = conv(xs, ys, ws, src, dst)
        assert out.shape == (NUM_NODES, ref.irreps_out.dim) and not out.any()
        gx, gy, gw = torch.autograd.grad(out.square().sum() + out.sum(), (xs, ys, ws))
        assert not gx.any() and gy.shape == (0, ref.irreps_in2.dim) and gw.shape == (0, ref.weight_numel)


def _sh(l, v):
    return o3.spherical_harmonics(l, v, normalize=True, normalization="component")


def _edge_attrs(irreps, r, s):
    """``Y^l(r) (x) Y^lam(s)`` for every block ``l|lam`` (lattice index major), as labelled by
    `DIrreps.spherical_harmonics_products`."""
    return torch.cat([torch.einsum("zi,zj->zij", _sh(ir.l, r), _sh(ir.lam, s)).reshape(r.shape[0], -1) for _, ir in irreps], 1)


def _node_features(spin):
    """``[1, Y^1(s), Y^2(s)]`` with two channels each: `NODE`."""
    return torch.cat([spin.new_ones(spin.shape[0], 2), _sh(1, spin).repeat(1, 2), _sh(2, spin).repeat(1, 2)], dim=1)


def test_equivariance_independent_rotations():
    """Independent lattice and spin rotations x lattice inversion x time reversal (`DIrreps.D_from_matrices`), on
    random features and on geometric ones (bonds and spins transformed, edge attributes and node features recomputed)."""
    _float64_only()
    ref, new = _pair(edge_scale=0.5)
    x, y, w = _inputs(ref, seed=2)
    gen = torch.Generator().manual_seed(3)
    pos, spin = torch.randn(NUM_NODES, 3, generator=gen), torch.randn(NUM_NODES, 3, generator=gen)

    def geometric(conv, pos, spin):
        r = pos[DST] - pos[SRC]
        return conv(_node_features(spin), _edge_attrs(EDGE, r, spin[SRC]), w, SRC, DST)

    for conv in (new, ref):
        out = conv(x, y, w, SRC, DST)
        out_geo = geometric(conv, pos, spin)
        for k_inv, k_t in itertools.product((0, 1), (0, 1)):
            R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
            D1, D2, D3 = (irreps.D_from_matrices(R_l, R_s, k_inv, k_t) for irreps in (NODE, EDGE, ref.irreps_out))
            err = relerr(conv(x @ D1.T, y @ D2.T, w, SRC, DST), out @ D3.T)
            assert err < 1e-10, (conv.backend, k_inv, k_t, err)
            moved = geometric(conv, (-1) ** k_inv * pos @ R_l.T, (-1) ** k_t * spin @ R_s.T)
            err = relerr(moved, out_geo @ D3.T)
            assert err < 1e-10, (conv.backend, k_inv, k_t, err)
        # the lattice and the spin rotations are independent: a joint rotation is not the only symmetry
        R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
        assert relerr(geometric(conv, pos @ R_l.T, spin @ R_s.T), out_geo @ ref.irreps_out.D_from_matrices(R_l, R_s).T) < 1e-10


@pytest.mark.parametrize("backend", ["codegen", "folded"])
def test_pickle_and_deepcopy(backend):
    ref, new = _pair("merged", edge_scale=0.8)
    conv = ref if backend == "codegen" else new
    x, y, w = _inputs(conv, seed=4)
    expected = conv(x, y, w, SRC, DST)
    blob = pickle.dumps(conv)
    if backend == "folded":  # simulate a fresh process: the process-local registry is empty
        key = ops.problem_key(conv._runner.problem)
        ops._PROBLEMS.pop(key)
        ops._KERNELS.pop(key, None)
    for clone in (pickle.loads(blob), copy.deepcopy(conv)):
        assert clone.backend == backend and isinstance(clone.tp, DecoupledTensorProduct) and clone.edge_scale == 0.8
        assert torch.equal(clone(x, y, w, SRC, DST), expected)
    if backend == "folded":
        assert ops.get_problem(conv._runner.problem).key == ops.problem_key(conv._runner.problem)


class _Forward(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "export"), reason="needs torch.library.custom_op")
def test_export_forward():
    _float64_only()
    _, conv = _pair(edge_scale=0.5)
    x, y, w = _inputs(conv, seed=5)
    eager = conv(x, y, w, SRC, DST)
    exported = torch.export.export(_Forward(conv), (x, y, w, SRC, DST))
    targets = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    assert targets == ["te3nn.sform_a.default"]
    assert torch.equal(exported.module()(x, y, w, SRC, DST), eager)
    x2, y2, w2 = _inputs(conv, seed=6)  # new inputs of the same shapes
    assert torch.equal(exported.module()(x2, y2, w2, SRC, DST), conv(x2, y2, w2, SRC, DST))


def test_dirrep_strings_are_detected():
    """Only `DIrreps`, `DIrrep` and strings containing ``|`` select the decoupled front end."""
    from te3nn.o3._tensor_product._conv import _is_decoupled

    assert _is_decoupled(DIrreps("1x0e|0e")) and _is_decoupled(DIrrep("1o|1o")) and _is_decoupled("2x1o|1o + 0e|0e")
    assert not any(_is_decoupled(i) for i in ("2x1oe", o3.Irreps("1x0ee"), o3.Irrep("1oe"), "", None))


@pytest.mark.parametrize("decoupled", [True, False])
def test_codegen_internal_weights_after_jit_compile(decoupled):
    """With internal weights the codegen runner calls ``tp(x, y)``: a front end traced by `te3nn.util.jit.compile`
    (``@compile_mode("trace")``, e.g. `DecoupledTensorProduct`) has no weight argument."""
    from te3nn.util.jit import compile as jit_compile

    _float64_only()
    if decoupled:
        irreps = (DIrreps("2x0e|0e + 2x1o|1o"), DIrreps("0e|0e + 1o|1o"), DIrreps("2x0e|0e + 2x1o|1o"))
    else:
        irreps = (o3.Irreps("2x0ee + 2x1oe"), o3.Irreps("1x0ee + 1x1oe"), o3.Irreps("2x0ee + 2x1oe"))
    ins = [(0, 0, 0, "uvu", True), (1, 1, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True)]
    conv = TensorProductConv(*irreps, ins, shared_weights=True, internal_weights=True, backend="codegen", edge_scale=0.5)
    x, y = conv.irreps_in1.randn(NUM_NODES, -1), conv.irreps_in2.randn(SRC.shape[0], -1)
    expected = conv(x, y, None, SRC, DST)
    jit_compile(conv)  # replaces conv.tp by its traced (decoupled) or scripted (O(3)) module, in place
    assert isinstance(conv.tp, torch.jit.ScriptModule)
    assert relerr(conv(x, y, None, SRC, DST), expected) <= 1e-12

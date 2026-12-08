"""Checks of the Triton S-form kernels under the Triton interpreter (``TRITON_INTERPRET=1``, CPU tensors).

Run by ``triton_interpret_test.py`` in subprocesses with ``TRITON_INTERPRET=1`` set before triton is imported::

    TRITON_INTERPRET=1 python _triton_interpret_checks.py --json out.json [check names...]

Every ``check_*`` function raises on failure and returns a dict of details (errors, timings). The reference is the
folded backend:

* fp64: relative error (max-norm, ``_problems.relerr``) <= 1e-12 for every output;
* fp32: errors w.r.t. an fp64 ground truth (folded fp64 on the same fp32-rounded inputs). The fp32 errors of both
  backends are at the rounding level (a few ulp), where the max-norm of a single output is dominated by one element, so
  the 1.5x rule is applied to a stable statistic: the root mean square over the outputs of a check of the norm-wise
  relative errors ``|a - t|_F / |t|_F`` must be at most 1.5x that of folded fp32; in addition every single output's
  max-norm error must be at most 1.5x folded's plus 2 ulp (``2**-22``). For the convolution the fp32 derivatives of
  order 1-3 come from the linear chain (see `_conv_check`).

The interpreter executes every program in Python, so the problems are tiny (N <= 6, E <= 16, nf <= 2). Importing this
module has no side effects (pytest's doctest collection imports it); ``main`` refuses to run without
``TRITON_INTERPRET=1``.
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402

from te3nn import o3  # noqa: E402
from te3nn.kernels import Graph  # noqa: E402
from te3nn.kernels import ops as p1  # noqa: E402
from te3nn.kernels.backends.triton import launch, merged  # noqa: E402
from te3nn.o3 import DecoupledTensorProduct, DIrreps  # noqa: E402
from te3nn.o3._tensor_product._conv import TensorProductConv  # noqa: E402

from _problems import default_dtype, derivative_chain, irregular_problem, relerr, spingnn_soc_tps  # noqa: E402

FP64_TOL = 1e-12
FP32_RATIO = 1.5
FP32_ULPS = 2.0**-22  # two float32 ulp at the scale of an output's largest entry
CHECKS = {}


def _tops():
    from te3nn.kernels.backends.triton import ops  # defines the te3nn::sform_*_triton operators (imports triton)

    return ops


def check(fn):
    CHECKS[fn.__name__[len("check_") :]] = fn
    return fn


# ---------------------------------------------------------------------------------------------------------------------
# problems and graphs

_CONVS = {}


def _pair(tp, edge_scale=0.5):
    triton = TensorProductConv.from_tensor_product(tp, backend="triton", edge_scale=edge_scale)
    folded = TensorProductConv.from_tensor_product(tp, backend="folded", edge_scale=edge_scale)
    assert triton._runner.ir.key == folded._runner.ir.key
    return triton, folded


def spingnn(layer, num_features, lmax):
    """(triton conv, folded conv) of a SpinGNN convolution (layer 0 or 1)."""
    key = ("spingnn", layer, num_features, lmax)
    if key not in _CONVS:
        f_in, edge, mid, ins = spingnn_soc_tps(num_features=num_features, lmax=lmax)[layer]
        with default_dtype(torch.float64):
            tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False)
        _CONVS[key] = _pair(tp)
    return _CONVS[key]


def o3xo3():
    """Small decoupled O(3) x O(3) problem (lam <= 1): node features ``[1, Y^1(s)]`` (2 channels), bond (x) spin edge
    attributes ``Y^l(r) (x) Y^lam(s)`` (l, lam <= 1, multiplicity 1), all uvu paths with l3, lam3 <= 1 (Kronecker
    bodies up to 9 x 9 x 9)."""
    if "o3xo3" not in _CONVS:
        node = DIrreps("2x0e|0e + 2x0e|1o")
        edge = DIrreps.spherical_harmonics_products(1, 1)
        out, ins = [], []
        for i1, (mul, ir1) in enumerate(node):
            for i2, (_, ir2) in enumerate(edge):
                for ir3 in ir1 * ir2:
                    if ir3.l <= 1 and ir3.lam <= 1:
                        ins.append((i1, i2, len(out), "uvu", True))
                        out.append((mul, ir3))
        out, perm, _ = DIrreps(out).sort()
        ins = [(a, b, perm[c], mode, has_weight) for a, b, c, mode, has_weight in ins]
        tp = DecoupledTensorProduct(node, edge, out, ins, shared_weights=False, internal_weights=False)
        _CONVS["o3xo3"] = _pair(tp)
    return _CONVS["o3xo3"]


def mixed():
    """Supported (in2 multiplicity 1) problem with everything SpinGNN lacks: two paths of one group into the same
    output block with different path weights (a non-uniform group), an output block written by two groups, an input
    block repeated, and an output block without paths."""
    if "mixed" not in _CONVS:
        irreps_in1 = o3.Irreps("2x1oe + 2x1oe + 2x0ee")
        irreps_in2 = o3.Irreps("1x1oe + 1x0ee + 1x1ee")
        irreps_out = o3.Irreps("2x1ee + 2x0ee + 2x1oe + 2x2ee")
        paths = [
            (0, 0, 0, "uvu", True, 1.0),
            (1, 0, 0, "uvu", True, 2.0),
            (2, 2, 0, "uvu", True, 0.5),
            (0, 1, 2, "uvu", True, 1.0),
            (2, 1, 1, "uvu", True, 1.0),
        ]
        with default_dtype(torch.float64):
            tp = o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, paths, shared_weights=False, internal_weights=False)
        _CONVS["mixed"] = _pair(tp)
    return _CONVS["mixed"]


def odd_channels():
    """Supported problem with ``U = 5`` (not a power of two: masked channels) whose output blocks are written by two
    groups each (accumulation)."""
    if "odd" not in _CONVS:
        ins = [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", True), (1, 0, 2, "uvu", True), (0, 1, 2, "uvu", True)]
        ins.append((1, 1, 0, "uvu", True))
        with default_dtype(torch.float64):
            tp = o3.TensorProduct(
                "5x1oe + 5x0ee", "1x1oe + 1x0ee", "5x0ee + 5x1ee + 5x1oe", ins, shared_weights=False, internal_weights=False
            )
        _CONVS["odd"] = _pair(tp)
    return _CONVS["odd"]


# unsorted edges, repeated edges (2 -> 0 twice, 4 -> 3 twice), a self-loop (3 -> 3); node 5 has no edges at all
GRAPH6 = (torch.tensor([3, 0, 2, 2, 4, 1, 3, 4, 0]), torch.tensor([0, 2, 0, 0, 3, 3, 3, 3, 1]), 6)
# three nodes for the 104-path SpinGNN layer: repeated edges and self-loops
GRAPH3 = (torch.tensor([2, 0, 1, 1, 0, 2]), torch.tensor([0, 1, 1, 1, 2, 0]), 3)
# two nodes for its derivative chain: a repeated edge (1 -> 0) and a self-loop
GRAPH2 = (torch.tensor([1, 0, 1, 1]), torch.tensor([0, 1, 1, 0]), 2)
# unsorted, a repeated edge (1 -> 0), node 4 isolated
GRAPH5 = (torch.tensor([2, 0, 1, 1, 3, 2]), torch.tensor([0, 2, 0, 0, 2, 3]), 5)


def _rand(shape, gen, dtype):
    """Standard normal values generated in float64 and rounded to ``dtype`` (identical across dtypes up to rounding)."""
    return torch.randn(shape, generator=gen, dtype=torch.float64).to(dtype)


def _inputs(conv, graph, dtype, seed=0):
    src, dst, num_nodes = graph
    gen = torch.Generator().manual_seed(seed)
    x = _rand((num_nodes, conv.irreps_in1.dim), gen, dtype)
    y = _rand((src.shape[0], conv.irreps_in2.dim), gen, dtype)
    w = _rand((src.shape[0], conv.weight_numel), gen, dtype)
    g = _rand((num_nodes, conv.irreps_out.dim), gen, dtype)
    return x, y, w, g


def _graph_tensors(src, dst, num_nodes):
    graph = Graph(src, dst, num_nodes)
    return (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)


# ---------------------------------------------------------------------------------------------------------------------
# comparisons


def _close64(outputs, reference, label, details):
    worst = 0.0
    for n, (a, b) in enumerate(zip(outputs, reference)):
        assert a.dtype == torch.float64 and a.shape == b.shape, (label, n, a.dtype, a.shape, b.shape)
        err = relerr(a, b)
        assert err <= FP64_TOL, f"{label}: output {n} rel. err {err:.3e} > {FP64_TOL}"
        worst = max(worst, err)
    details[label + " fp64 max rel err"] = worst


def _normwise(a, t):
    scale = t.norm().item()
    diff = (a - t).norm().item()
    return diff / scale if scale > 0 else diff


def _close32(outputs, reference, truth, label, details):
    """fp32 accuracy w.r.t. the fp64 truth, against folded fp32 (see the module docstring)."""
    norm_new, norm_ref, worst = [], [], 0.0
    for n, (a, b, t) in enumerate(zip(outputs, reference, truth)):
        assert a.dtype == torch.float32 and a.shape == t.shape, (label, n, a.dtype, a.shape, t.shape)
        err, ref_err = relerr(a.double(), t), relerr(b.double(), t)
        assert err <= FP32_RATIO * ref_err + FP32_ULPS, f"{label}: output {n}: fp32 error {err:.3e} vs folded {ref_err:.3e}"
        worst = max(worst, err)
        norm_new.append(_normwise(a.double(), t))
        norm_ref.append(_normwise(b.double(), t))
    rms_new = (sum(e * e for e in norm_new) / len(norm_new)) ** 0.5
    rms_ref = (sum(e * e for e in norm_ref) / len(norm_ref)) ** 0.5
    assert rms_new <= FP32_RATIO * rms_ref, f"{label}: fp32 rms norm-wise error {rms_new:.3e} vs folded {rms_ref:.3e}"
    details[label + " fp32 max rel err"] = worst
    details[label + " fp32 rms norm-wise rel err (triton, folded)"] = (rms_new, rms_ref)


def _linear_chain(conv, x, y, w, graph_args, requires=(True, True, True), seed=7, round_to=None):
    """Forward and derivatives of order 1-3 of ``<out, r>``, ``<grad, s>``, ``<grad2, t>`` (random r, s, t).

    Lighter than the force-training chain (``A`` runs once) but every order goes through the closure. ``round_to``
    rounds r, s, t through a dtype (the fp64 truth of an fp32 run).
    """
    gen = torch.Generator().manual_seed(seed)
    inputs = [t.detach().requires_grad_(r) for t, r in zip((x, y, w), requires)]
    wrt = [t for t, r in zip(inputs, requires) if r]

    def rand_like(t):
        v = torch.randn(t.shape, generator=gen, dtype=torch.float64)
        if round_to is not None:
            v = v.to(round_to)
        return v.to(t.dtype)

    out = conv(*inputs, *graph_args)
    g1 = torch.autograd.grad((out * rand_like(out)).sum(), wrt, create_graph=True)
    g2 = torch.autograd.grad(sum((a * rand_like(a)).sum() for a in g1), wrt, create_graph=True, allow_unused=True)
    g2 = [torch.zeros_like(v) if a is None else a for a, v in zip(g2, wrt)]
    live = [a for a in g2 if a.requires_grad]
    g3 = torch.autograd.grad(sum((a * rand_like(a)).sum() for a in live), wrt, allow_unused=True) if live else []
    g3 = [torch.zeros_like(v) if a is None else a for a, v in zip(g3, wrt)]
    return [out.detach()] + [a.detach() for a in list(g1) + list(g2)] + list(g3)


def _chain(kind, conv, x, y, w, graph_args, **kwargs):
    if kind == "force":  # the force-training pattern of the prototype (tanh energy, forces, force loss)
        return derivative_chain(lambda a, b, c: conv(a, b, c, *graph_args), x, y, w)
    return _linear_chain(conv, x, y, w, graph_args, **kwargs)


def _conv_check(triton, folded, graph, kind, details, label, seed=0):
    """Forward + derivatives of order 1-3 of the triton conv against the folded conv.

    fp64 (exactness of the kernels and of every backward formula): the ``kind`` chain, ``"force"`` reaches every
    wiring of the closure (also the gradients w.r.t. the node tensor ``g`` of B, C, D, CD). fp32 (accuracy): the linear
    chain; the third derivatives of the force chain amplify rounding errors by 1e2-1e3 (its fp32 error ratios to folded
    spread over 0.4-3.6 across random inputs while orders 0-2 agree within ~1.1x), the linear chain's do not.
    """
    src, dst, num_nodes = graph
    x, y, w, _ = _inputs(triton, graph, torch.float64, seed)
    start = time.time()
    new = _chain(kind, triton, x, y, w, (src, dst))
    details[label + f" fp64 {kind} chain interpreter seconds"] = round(time.time() - start, 2)
    assert triton.last_impl == "interpreter", triton.last_impl
    _close64(new, _chain(kind, folded, x, y, w, (src, dst)), label + f" {kind} chain", details)
    x32, y32, w32 = (t.float() for t in (x, y, w))
    start = time.time()
    new32 = _linear_chain(triton, x32, y32, w32, (src, dst))
    details[label + " fp32 linear chain interpreter seconds"] = round(time.time() - start, 2)
    ref32 = _linear_chain(folded, x32, y32, w32, (src, dst))
    truth = _linear_chain(folded, x32.double(), y32.double(), w32.double(), (src, dst), round_to=torch.float32)
    _close32(new32, ref32, truth, label + " linear chain", details)


def _ops(impl, key, x, y, w, g, graph_tensors, num_nodes):
    """``[A, B, C, D, CD.dy, CD.dw]`` with the Triton operators or the folded kernels."""
    if impl == "triton":
        cd = _tops().sform_cd(g, x, y, w, *graph_tensors, num_nodes, key)
        return [
            _tops().sform_a(x, y, w, *graph_tensors, num_nodes, key),
            _tops().sform_b(g, y, w, *graph_tensors, num_nodes, key),
            _tops().sform_c(g, x, w, *graph_tensors, num_nodes, key),
            _tops().sform_d(g, x, y, *graph_tensors, num_nodes, key),
            cd[0],
            cd[1],
        ]
    kernels = p1._kernels(key)
    src, dst = graph_tensors[0], graph_tensors[1]
    c, d = kernels.c(g, x, w, src, dst, num_nodes), kernels.d(g, x, y, src, dst, num_nodes)
    return [kernels.a(x, y, w, src, dst, num_nodes), kernels.b(g, y, w, src, dst, num_nodes), c, d, c, d]


def _ops_check(conv, graph, details, label, block_edges=None):
    src, dst, num_nodes = graph
    key = conv._runner.problem
    gt = _graph_tensors(src, dst, num_nodes)
    if block_edges is not None:
        launch.set_config(launch.TritonConfig(block_edges=block_edges), problem=key)
    try:
        x, y, w, g = _inputs(conv, graph, torch.float64, seed=3)
        start = time.time()
        new = _ops("triton", key, x, y, w, g, gt, num_nodes)
        details[label + " fp64 interpreter seconds"] = round(time.time() - start, 2)
        _close64(new, _ops("folded", key, x, y, w, g, gt, num_nodes), label, details)
        assert torch.equal(new[2], new[4]) and torch.equal(new[3], new[5]), "C / D variants differ from the fused CD"
        x32, y32, w32, g32 = (t.float() for t in (x, y, w, g))
        new32 = _ops("triton", key, x32, y32, w32, g32, gt, num_nodes)
        ref32 = _ops("folded", key, x32, y32, w32, g32, gt, num_nodes)
        truth = _ops("folded", key, x32.double(), y32.double(), w32.double(), g32.double(), gt, num_nodes)
        _close32(new32, ref32, truth, label, details)
        assert torch.equal(new32[2], new32[4]) and torch.equal(new32[3], new32[5])
    finally:
        launch.set_config(None, problem=key)


# ---------------------------------------------------------------------------------------------------------------------
# operator checks: A, B, C, D and CD against the folded kernels


@check
def check_ops_spingnn_layer1():
    details = {}
    triton, _ = spingnn(0, 2, 2)
    _ops_check(triton, GRAPH6, details, "layer 1 nf=2 lmax=2")
    return details


@check
def check_ops_spingnn_layer2():
    details = {}
    triton, _ = spingnn(1, 1, 1)
    details["paths / groups"] = (triton._runner.ir.num_paths, len(triton._runner.ir.groups))
    _ops_check(triton, GRAPH3, details, "layer 2 nf=1")
    return details


@check
def check_ops_o3xo3():
    details = {}
    triton, _ = o3xo3()
    ir = triton._runner.ir
    details["paths / groups / max body dim"] = (
        ir.num_paths,
        len(ir.groups),
        max(max(g.dim1, g.dim2, g.dim3) for g in ir.groups),
    )
    _ops_check(triton, GRAPH6, details, "o3xo3 BE=2", block_edges=2)  # several edge tiles per CSR row and edge block
    return details


@check
def check_ops_mixed():
    details = {}
    triton, _ = mixed()
    groups = triton._runner.ir.groups
    assert any(g.coefficient is None for g in groups)  # explicit path weights: a non-uniform group
    plan = launch.get_plan(triton._runner.problem)
    assert any(g.path_coef for g in plan.groups) and plan.zero_init["a"]
    assert any(g.sections["a"].accumulate for g in plan.groups)
    _ops_check(triton, GRAPH6, details, "mixed BE=2", block_edges=2)
    _ops_check(triton, GRAPH6, details, "mixed")
    return details


# ---------------------------------------------------------------------------------------------------------------------
# convolution checks: forward and derivatives of order 1-3


@check
def check_conv_spingnn_layer1():
    details = {}
    triton, folded = spingnn(0, 2, 1)
    _conv_check(triton, folded, GRAPH6, "force", details, "layer 1 nf=2")
    return details


@check
def check_conv_spingnn_layer2():
    details = {}
    triton, folded = spingnn(1, 1, 1)
    _conv_check(triton, folded, GRAPH2, "linear", details, "layer 2 nf=1")
    return details


@check
def check_conv_o3xo3():
    details = {}
    triton, folded = o3xo3()
    _conv_check(triton, folded, GRAPH5, "force", details, "o3xo3")
    return details


@check
def check_conv_mixed():
    details = {}
    triton, folded = mixed()
    _conv_check(triton, folded, GRAPH6, "force", details, "mixed")
    return details


@check
def check_ops_odd_channels():
    """U = 5 with several channel blocks per node program (BU = 2: three blocks, the last one partial) and the default
    single masked block (BU = 8); several edge tiles per row (BE = 2)."""
    details = {}
    triton, _ = odd_channels()
    key = triton._runner.problem
    assert {g.mul1 for g in triton._runner.ir.groups} == {5}
    for config in (launch.TritonConfig(block_edges=2, block_channels=2), launch.TritonConfig()):
        launch.set_config(config, problem=key)
        try:
            tiles = launch.tiles("a", torch.float64, launch.get_plan(key).groups[0].body, 5, config)
            assert tiles[1] == (config.block_channels or 8), tiles
            _ops_check(triton, GRAPH3, details, f"U=5 BU={tiles[1]}")
        finally:
            launch.set_config(None, problem=key)
    return details


@check
def check_conv_odd_channels():
    """Forward and derivatives of order 1-3 with U = 5 split into three channel blocks (A and B in every order)."""
    details = {}
    triton, folded = odd_channels()
    key = triton._runner.problem
    launch.set_config(launch.TritonConfig(block_edges=2, block_channels=2), problem=key)
    try:
        _conv_check(triton, folded, GRAPH2, "linear", details, "U=5 BU=2")
    finally:
        launch.set_config(None, problem=key)
    return details


@check
def check_dispatch_modes():
    """Under dispatch modes that are not tracing (FlopCounterMode, a pass-through TorchDispatchMode) the interpreter
    still runs (``last_impl``), with bitwise the results of a plain call."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    class PassThrough(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    triton, _ = spingnn(0, 1, 1)
    src, dst, _ = GRAPH6
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=13)

    def run():
        xs, ys, ws = (t.detach().requires_grad_(True) for t in (x, y, w))
        out = triton(xs, ys, ws, src, dst)
        out.square().sum().backward()  # FlopCounterMode does not support autograd.grad on leaves
        return [out.detach(), xs.grad, ys.grad, ws.grad]

    expected = run()
    for mode in (FlopCounterMode(display=False), PassThrough()):
        with mode:
            got = run()
        assert triton.last_impl == "interpreter" and triton.fallback_reason == "", (triton.last_impl, mode)
        assert all(torch.equal(a, b) for a, b in zip(got, expected)), type(mode).__name__
    return {"modes": "FlopCounterMode, pass-through"}


@check
def check_partial_requires_grad():
    """Chains where only two of (x, y, w) require grad: the C-only / D-only kernels and their backward formulas."""
    details = {}
    triton, folded = spingnn(0, 1, 1)
    src, dst, _ = GRAPH6
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=5)
    for requires in ((True, True, False), (True, False, True), (False, True, True)):
        label = "requires " + "".join(n for n, r in zip("xyw", requires) if r)
        new = _linear_chain(triton, x, y, w, (src, dst), requires=requires)
        _close64(new, _linear_chain(folded, x, y, w, (src, dst), requires=requires), label, details)
    return details


# ---------------------------------------------------------------------------------------------------------------------
# determinism, graphs, edge cases


@check
def check_determinism():
    """Two runs give bitwise identical results (operators on the 104-path layer, a convolution with derivatives)."""
    triton, _ = o3xo3()
    src, dst, num_nodes = GRAPH6
    gt = _graph_tensors(src, dst, num_nodes)
    x, y, w, g = (t.float() for t in _inputs(triton, GRAPH6, torch.float64, seed=11))
    first = _ops("triton", triton._runner.problem, x, y, w, g, gt, num_nodes)
    second = _ops("triton", triton._runner.problem, x, y, w, g, gt, num_nodes)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    small, _ = spingnn(0, 1, 1)
    x, y, w, _ = (t.float() for t in _inputs(small, GRAPH6, torch.float64, seed=12))
    runs = [_linear_chain(small, x, y, w, GRAPH6[:2]) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(*runs))
    return {"bitwise equal outputs": len(first) + len(runs[0])}


@check
def check_edge_cases():
    """E = 0, isolated nodes, repeated edges, unsorted and sorted edges, self-loops (forward + derivatives)."""
    details = {}
    triton, folded = spingnn(0, 1, 1)
    cases = {
        "empty": (torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64), 4),
        "isolated": (torch.tensor([1, 2, 1]), torch.tensor([2, 1, 2]), 5),  # nodes 0, 3, 4 have no edges
        "repeated": (torch.tensor([1, 1, 1, 0, 0]), torch.tensor([2, 2, 2, 2, 0]), 3),
        "unsorted": (torch.tensor([4, 0, 3, 1, 0, 2, 4, 1]), torch.tensor([0, 3, 1, 4, 2, 2, 0, 3]), 5),
        "sorted": (torch.tensor([1, 2, 0, 3, 3, 4]), torch.tensor([0, 0, 1, 2, 3, 4]), 5),
    }
    for name, graph in cases.items():
        src, dst, num_nodes = graph
        x, y, w, _ = _inputs(triton, graph, torch.float64, seed=2)
        if name in ("repeated", "unsorted"):  # several edge tiles per CSR row and per edge block
            launch.set_config(launch.TritonConfig(block_edges=2), problem=triton._runner.problem)
        try:
            new = _linear_chain(triton, x, y, w, (src, dst))
        finally:
            launch.set_config(None, problem=triton._runner.problem)
        assert triton.last_impl == "interpreter"
        ref = _linear_chain(folded, x, y, w, (src, dst))
        _close64(new, ref, name, details)
        if name == "empty":
            assert not new[0].any() and new[0].shape == (4, triton.irreps_out.dim)
            assert new[2].shape == (0, triton.irreps_in2.dim) and new[3].shape == (0, triton.weight_numel)
        if name == "isolated":
            assert not new[0][[0, 3, 4]].any() and not new[1][[0, 3, 4]].any()
    return details


@check
def check_graph_argument():
    """A passed `Graph` is reused (its cached CSR views); results are bitwise those of building one per call."""
    triton, _ = spingnn(0, 1, 1)
    src, dst, num_nodes = GRAPH6
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=4)
    expected = triton(x, y, w, src, dst)
    graph = Graph(src, dst, num_nodes)
    assert torch.equal(triton(x, y, w, graph=graph), expected) and "dst_perm" in graph._cache
    assert "src_perm" not in graph._cache  # x does not require grad: no src CSR, no B
    xs = x.clone().requires_grad_(True)
    (gx,) = torch.autograd.grad(triton(xs, y, w, graph=graph).square().sum(), xs)
    assert "src_perm" in graph._cache
    xs2 = x.clone().requires_grad_(True)
    (gx2,) = torch.autograd.grad(triton(xs2, y, w, src, dst).square().sum(), xs2)
    assert torch.equal(gx, gx2)
    other = Graph(src.clone(), dst.clone(), num_nodes)  # same edges, other tensors: a new Graph is built
    assert torch.equal(triton(x, y, w, src, dst, graph=other), expected)
    return {"graph reuse": "ok"}


@check
def check_noncontiguous_and_expanded():
    """Non-contiguous inputs and the expanded (stride 0) gradient of ``.sum()`` give correct results."""
    details = {}
    triton, folded = spingnn(0, 1, 1)
    src, dst, num_nodes = GRAPH6
    gen = torch.Generator().manual_seed(9)
    x = _rand((num_nodes, 2 * triton.irreps_in1.dim), gen, torch.float64)[:, 1::2]  # strided views
    y = _rand((triton.irreps_in2.dim, src.shape[0]), gen, torch.float64).t()  # transposed view
    w = _rand((src.shape[0], 2 * triton.weight_numel), gen, torch.float64)[:, ::2]
    assert not (x.is_contiguous() or y.is_contiguous() or w.is_contiguous())
    results = []
    for conv in (triton, folded):
        xs, ys, ws = (t.detach().requires_grad_(True) for t in (x, y, w))
        out = conv(xs, ys, ws, src, dst)
        grads = torch.autograd.grad(out.sum(), (xs, ys, ws), create_graph=True)  # d out.sum() is an expanded tensor
        second = torch.autograd.grad(sum(g.sum() for g in grads), (xs, ys, ws))
        results.append([out.detach()] + [g.detach() for g in grads] + list(second))
    _close64(results[0], results[1], "non-contiguous", details)
    return details


@check
def check_cd_fusion_and_launches():
    """A's backward runs one fused CD when y and w need gradients, the C or D variant when only one does; every
    operator launches one kernel per merged target class or group (`merged.launch_counts`; here B merges the two groups
    of layer 1, A and CD have one group per class)."""
    triton, _ = spingnn(0, 1, 1)
    src, dst, _ = GRAPH6
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=6)
    counts = merged.launch_counts(launch.get_plan(triton._runner.problem))
    assert counts == {"a": 2, "b": 1, "cd": 2}, counts
    calls = []
    launches = []
    run_cd, run_a, run_b, launch_fn = launch.run_cd, launch.run_a, launch.run_b, launch._launch

    def counting_cd(*args, **kwargs):
        calls.append(("cd", kwargs.get("compute_dy", True), kwargs.get("compute_dw", True)))
        return run_cd(*args, **kwargs)

    def counting_a(*args, **kwargs):
        calls.append(("a",))
        return run_a(*args, **kwargs)

    def counting_b(*args, **kwargs):
        calls.append(("b",))
        return run_b(*args, **kwargs)

    def counting_launch(kernel, *args, **kwargs):
        launches.append(kernel.__name__)
        return launch_fn(kernel, *args, **kwargs)

    launch.run_cd, launch.run_a, launch.run_b, launch._launch = counting_cd, counting_a, counting_b, counting_launch
    try:
        observed = {}
        for requires in ((True, True, True), (False, True, False), (False, False, True), (True, False, False)):
            xs, ys, ws = (t.detach().requires_grad_(r) for t, r in zip((x, y, w), requires))
            calls.clear()
            launches.clear()
            out = triton(xs, ys, ws, src, dst)
            torch.autograd.grad(out.square().sum(), [t for t, r in zip((xs, ys, ws), requires) if r])
            observed["".join(n for n, r in zip("xyw", requires) if r)] = list(calls)
            assert len(launches) == sum(counts[call[0]] for call in calls), (launches, calls, counts)
    finally:
        launch.run_cd, launch.run_a, launch.run_b, launch._launch = run_cd, run_a, run_b, launch_fn
    assert observed["xyw"] == [("a",), ("b",), ("cd", True, True)], observed
    assert observed["y"] == [("a",), ("cd", True, False)], observed
    assert observed["w"] == [("a",), ("cd", False, True)], observed
    assert observed["x"] == [("a",), ("b",)], observed
    return {k: str(v) for k, v in observed.items()}


_TRITON_OPS = ("sform_a_triton", "sform_b_triton", "sform_c_triton", "sform_d_triton", "sform_cd_triton")


class _CountingOp:
    """Stand-in for a ``torch.ops.te3nn`` operator that records its calls (the triton_op path)."""

    def __init__(self, name, op, calls):
        self.name, self.op, self.calls = name, op, calls

    def __call__(self, *args, **kwargs):
        self.calls.append(self.name)
        return self.op(*args, **kwargs)

    def __getattr__(self, attribute):
        return getattr(self.op, attribute)


@check
def check_fast_path_bitwise():
    """The eager fast path (autograd Functions launching the kernels directly) gives bitwise the results of the
    triton_op path: the force chain (forward, derivatives of order 1-3 through every wiring of the closure) in float64 and
    the linear chain in float32, on a problem with merged and per-group launches; eager calls never enter the triton_op
    operators, and with the fast path off every call does (GRAPH2: a repeated edge and a self-loop)."""
    tops = _tops()
    triton, _ = spingnn(0, 1, 1)
    src, dst, _ = GRAPH2
    x, y, w, _ = _inputs(triton, GRAPH2, torch.float64, seed=14)
    calls = []
    originals = {name: getattr(torch.ops.te3nn, name) for name in _TRITON_OPS}
    for name, op in originals.items():
        setattr(torch.ops.te3nn, name, _CountingOp(name, op, calls))
    results = {}
    try:
        for fast in (True, False):
            tops.set_fast_path(fast)
            calls.clear()
            results[fast] = _chain("force", triton, x, y, w, (src, dst))
            results[fast] += _linear_chain(triton, *(t.float() for t in (x, y, w)), (src, dst))
            assert triton.last_impl == "interpreter"
            assert (not calls) if fast else {"sform_a_triton", "sform_b_triton", "sform_cd_triton"} <= set(calls), calls
            results[fast, "ops"] = sorted(set(calls))
    finally:
        tops.set_fast_path(True)
        for name, op in originals.items():
            setattr(torch.ops.te3nn, name, op)
    assert len(results[True]) == len(results[False])
    for n, (a, b) in enumerate(zip(results[True], results[False])):
        assert a.dtype == b.dtype and torch.equal(a, b), f"output {n} differs between the fast path and triton_op"
    return {
        "bitwise equal outputs": len(results[True]),
        "triton_op operators used without the fast path": results[False, "ops"],
    }


def _single_writer_columns(plan, ir, kind):
    """Columns of the target blocks of ``kind`` written by exactly one group."""
    target = {"a": lambda p: p.i_out, "b": lambda p: p.i_in1, "c": lambda p: p.i_in2}[kind]
    blocks = {"a": ir.out, "b": ir.in1, "c": ir.in2}[kind]
    writers = {}
    for group in ir.groups:
        for block in {target(ir.paths[q]) for q in group.paths}:
            writers[block] = writers.get(block, 0) + 1
    return [c for b, n in writers.items() if n == 1 for c in range(blocks[b].offset, blocks[b].offset + blocks[b].size)]


@check
def check_merged_vs_per_group():
    """Merged launches against per-group launches (merging off) and folded, float64: the U = 5 problem in three channel
    blocks (classes of two and three groups sharing targets) and the mixed problem (per-path coefficients, an output
    block without paths); a threshold between the class sizes mixes merged and per-group launches (with zero-fill and
    accumulation) within one operator. Launch counts follow the plan; ``dw`` and every target written by a single group
    are bitwise equal across the policies (same arithmetic)."""
    details = {}
    launched = []
    launch_fn = launch._launch

    def counting_launch(kernel, *args, **kwargs):
        launched.append(kernel.__name__)
        return launch_fn(kernel, *args, **kwargs)

    cases = (
        ("U=5 BU=2", odd_channels()[0], GRAPH3, launch.TritonConfig(block_edges=2, block_channels=2)),
        ("mixed", mixed()[0], GRAPH6, launch.TritonConfig()),
    )
    policies = (
        ("merged", None),
        ("per-group", merged.MergePolicy(enabled=False)),
        ("threshold 4", merged.MergePolicy(True, 4)),
    )
    launch._launch = counting_launch
    try:
        for name, triton, graph, config in cases:
            key = triton._runner.problem
            ir, plan = triton._runner.ir, launch.get_plan(key)
            src, dst, num_nodes = graph
            gt = _graph_tensors(src, dst, num_nodes)
            x, y, w, g = _inputs(triton, graph, torch.float64, seed=15)
            reference = _ops("folded", key, x, y, w, g, gt, num_nodes)
            launch.set_config(config, problem=key)
            results, variants = {}, set()
            try:
                for label, policy in policies:
                    merged.set_merge(policy, problem=key)
                    variants.add(launch.variant(key))
                    counts = merged.launch_counts(plan)
                    launched.clear()
                    results[label] = _ops("triton", key, x, y, w, g, gt, num_nodes)
                    assert len(launched) == counts["a"] + counts["b"] + 3 * counts["cd"], (label, launched, counts)
                    _close64(results[label], reference, f"{name} {label}", details)
                    details[f"{name} {label} launches (a, b, cd)"] = (counts["a"], counts["b"], counts["cd"])
            finally:
                merged.set_merge(None, problem=key)
                launch.set_config(None, problem=key)
            assert len(variants) == len(policies), variants  # the policy is part of the variant
            per_group = merged.launch_counts(plan, merged.MergePolicy(enabled=False))
            assert per_group == {op: len(ir.groups) for op in ("a", "b", "cd")}, per_group
            assert merged.launch_counts(plan) != per_group
            for label in ("merged", "threshold 4"):
                new, old = results[label], results["per-group"]
                assert torch.equal(new[3], old[3]) and torch.equal(new[5], old[5]), f"{name} {label}: dw differs"
                for index, kind in ((0, "a"), (1, "b"), (2, "c"), (4, "c")):
                    columns = _single_writer_columns(plan, ir, kind)
                    assert torch.equal(new[index][:, columns], old[index][:, columns]), (name, label, kind)
    finally:
        launch._launch = launch_fn
    return details


@check
def check_batched_gradients():
    """Legacy-vmap gradients (``is_grads_batched=True``, ``jacobian(vectorize=True)``) through the Triton kernels equal
    the loop, with the fast path on and off (batched gradients take the dispatcher's batching fallback)."""
    tops = _tops()
    triton, _ = spingnn(0, 1, 1)
    src, dst, _ = GRAPH2
    x, y, w, _ = _inputs(triton, GRAPH2, torch.float64, seed=16)
    f = lambda a: triton(a, y, w, src, dst)  # noqa: E731
    try:
        for fast in (True, False):
            tops.set_fast_path(fast)
            xs = x.detach().requires_grad_(True)
            out = f(xs)
            eye = torch.eye(out.numel(), dtype=out.dtype).reshape(out.numel(), *out.shape)[:4]
            loop = torch.stack([torch.autograd.grad(out, xs, e, retain_graph=True)[0] for e in eye])
            batched = torch.autograd.grad(out, xs, eye, is_grads_batched=True)[0]
            assert triton.last_impl == "interpreter"
            assert relerr(batched, loop) <= FP64_TOL, (fast, relerr(batched, loop))
            vectorized = torch.autograd.functional.jacobian(f, x, vectorize=True)
            assert relerr(vectorized, torch.autograd.functional.jacobian(f, x)) <= FP64_TOL, fast
    finally:
        tops.set_fast_path(True)
    return {"fast path on / off": "batched == loop"}


@check
def check_fallback_and_dtypes():
    """A problem outside the kernels' scope (in2 multiplicity 2) runs folded; half/bfloat16 and mixed dtypes are
    rejected; CPU without the interpreter would run folded (``impl_for``)."""
    irreps_in1, irreps_in2, irreps_out, instructions = irregular_problem()
    with default_dtype(torch.float64):
        tp = o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False)
    triton, folded = _pair(tp)
    assert not triton._runner.supported and triton._runner.impl_for("cpu") == "folded"
    src, dst, num_nodes = GRAPH6
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=8)
    assert torch.equal(triton(x, y, w, src, dst), folded(x, y, w, src, dst)) and triton.last_impl == "folded"
    conv, _ = spingnn(0, 1, 1)
    assert conv._runner.impl_for("cpu") == "interpreter" and conv._runner.impl_for("cuda") == "interpreter"
    x, y, w, g = _inputs(conv, GRAPH6, torch.float64, seed=8)
    for dtype in (torch.float16, torch.bfloat16):
        try:
            conv(x.to(dtype), y.to(dtype), w.to(dtype), src, dst)
        except TypeError:
            pass
        else:
            raise AssertionError(f"{dtype} was accepted")
    gt = _graph_tensors(src, dst, num_nodes)
    for bad in ((x, y.float(), w), (x.half(), y.half(), w.half())):
        try:
            _tops().sform_a(*bad, *gt, num_nodes, conv._runner.problem)
        except TypeError:
            pass
        else:
            raise AssertionError("mixed / half dtypes were accepted by sform_a_triton")
    try:  # edge tensors must have one row per edge of the graph (else the kernels would read out of bounds)
        _tops().sform_a(x, y[:-1], w[:-1], *gt, num_nodes, conv._runner.problem)
    except ValueError:
        pass
    else:
        raise AssertionError("edge tensors with fewer rows than edges were accepted by sform_a_triton")
    try:  # B needs the src CSR
        _tops().sform_b(g, y, w, *gt[:4], gt[0].new_empty(0), gt[0].new_empty(0), num_nodes, conv._runner.problem)
    except ValueError:
        pass
    else:
        raise AssertionError("sform_b_triton ran without the src CSR")
    return {"fallback": triton._runner.fallback_reason}


@check
def check_graph_in_place_edit():
    """A reused `Graph` whose edge tensors change in place (a neighbour list refreshed in its buffers): the CSR views
    the Triton kernels launch on are keyed on the version counters of the edge tensors and rebuilt, so the result
    keeps matching the codegen reference (it used to be computed on the stale views); A (dst CSR) and B (src CSR)."""
    triton, _ = spingnn(0, 1, 1)
    codegen = TensorProductConv.from_tensor_product(triton.tp, backend="codegen", edge_scale=triton.edge_scale)
    src, dst, num_nodes = GRAPH6[0].clone(), GRAPH6[1].clone(), GRAPH6[2]
    x, y, w, _ = _inputs(triton, GRAPH6, torch.float64, seed=4)
    graph = Graph(src, dst, num_nodes)
    details = {}

    def compare(label):
        xs, xr = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        out, ref = triton(xs, y, w, graph=graph), codegen(xr, y, w, src.clone(), dst.clone())
        assert triton.last_impl == "interpreter"
        (gx,) = torch.autograd.grad(out.square().sum(), xs)
        (gr,) = torch.autograd.grad(ref.square().sum(), xr)
        details[label] = {"out": relerr(out, ref), "grad_x": relerr(gx, gr)}
        assert max(details[label].values()) <= FP64_TOL, (label, details[label])
        return out.detach()

    first = compare("as built")
    dst.copy_(torch.tensor([3, 3, 1, 0, 0, 2, 4, 1, 0]))
    changed = compare("dst changed in place")
    assert graph.revision == 1 and not torch.equal(first, changed)
    src.copy_(torch.tensor([0, 4, 4, 1, 2, 2, 3, 0, 1]))
    compare("src changed in place")
    assert graph.revision == 2
    return details


# ---------------------------------------------------------------------------------------------------------------------


def run(names):
    results = {}
    for name in names:
        start = time.time()
        try:
            details = CHECKS[name]()
            results[name] = {"ok": True, "details": details}
        except Exception as e:  # report every failure, keep going
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        results[name]["seconds"] = round(time.time() - start, 2)
        print(f"{'PASS' if results[name]['ok'] else 'FAIL'} {name} ({results[name]['seconds']} s)", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="checks to run (default: all)")
    parser.add_argument("--json", help="write the results to this file")
    args = parser.parse_args(argv)
    if os.environ.get("TRITON_INTERPRET") != "1":  # triton reads it when the kernels are decorated (before any import)
        parser.error("run with TRITON_INTERPRET=1 set in the environment")
    names = args.names or list(CHECKS)
    unknown = sorted(set(names) - set(CHECKS))
    if unknown:
        parser.error(f"unknown checks {unknown}; known: {sorted(CHECKS)}")
    torch.set_num_threads(1)
    results = run(names)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1, default=str)
    return 0 if all(r["ok"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

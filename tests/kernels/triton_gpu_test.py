"""Triton S-form kernels on a GPU (skipped without CUDA or triton): SpinGNN layer 2 at the gate size (nf=16, lmax=2,
N=128, E=3408) against the folded and codegen backends in float32 and float64 including the second-order backward,
bitwise determinism, ``torch.export`` (the graph keeps ``te3nn.sform_a_triton``), ``torch.compile(fullgraph=True)``
forward and backward, proof that the Triton kernels ran (profiler, Inductor code), AOTInductor packages (static and
dynamic numbers of nodes and edges), the PATH_COEF / ACCUMULATE / O3xO3 / non-power-of-two U kernel variants, the
compute-capability gate and input validation.

The expected implementation follows from the device: ``"triton"`` on ROCm and on NVIDIA sm_80 or newer, ``"folded"``
on older NVIDIA GPUs (V100 / sm_70, T4 / sm_75) unless ``TE3NN_TRITON_ALLOW_SM70=1``. Tests that need the Triton
kernels themselves (export targets, Inductor, AOTI) are skipped on gated devices.

float64: relative error <= 1e-12. float32: errors w.r.t. the float64 ground truth (the float64 run on the same
float32-rounded inputs); the root mean square over the outputs of the norm-wise relative errors must be at most 1.5x
the folded one, and every output's max-norm error at most 1.5x folded's plus 2 ulp.
"""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph
from te3nn.o3._tensor_product._conv import TensorProductConv

from _problems import default_dtype, derivative_chain, relerr, spingnn_soc_tps

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA (or ROCm) GPU"),
    pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs triton"),
]

DEVICE = "cuda"
ALLOW_SM70 = "TE3NN_TRITON_ALLOW_SM70"


def _expected_impl():
    """The implementation the triton backend must report on this device (derived independently of the library)."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "interpreter"
    if not torch.cuda.is_available():
        return None
    if getattr(torch.version, "hip", None) is not None:
        return "triton"
    major, _ = torch.cuda.get_device_capability(torch.device(DEVICE))
    return "triton" if major >= 8 or (major == 7 and os.environ.get(ALLOW_SM70) == "1") else "folded"


EXPECTED_IMPL = _expected_impl()
TRITON_KERNELS = EXPECTED_IMPL == "triton"
needs_triton_kernels = pytest.mark.skipif(not TRITON_KERNELS, reason="this device runs the folded fallback")
NUM_NODES, NUM_EDGES, NUM_FEATURES, LMAX = 128, 3408, 16, 2
EDGE_SCALE = 0.2
FP64_TOL = 1e-12
FP32_RATIO, FP32_ULPS = 1.5, 2.0**-22


def _float64_session():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("covers float32 and float64 itself (runs in the float64 session)")


_CACHE = {}


def _convs(dtype):
    """(triton, folded, codegen) convolutions of SpinGNN layer 2 on the GPU; the codegen front end is built in ``dtype``
    (its Wigner buffers follow the default dtype)."""
    if dtype not in _CACHE:
        f_in, edge, mid, ins = spingnn_soc_tps(num_features=NUM_FEATURES, lmax=LMAX)[1]
        with default_dtype(dtype):
            tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False).to(DEVICE)
        _CACHE[dtype] = tuple(
            TensorProductConv.from_tensor_product(tp, backend=b, edge_scale=EDGE_SCALE)
            for b in ("triton", "folded", "codegen")
        )
    return _CACHE[dtype]


def _graph(num_nodes=None, num_edges=None, seed=0):
    num_nodes = NUM_NODES if num_nodes is None else num_nodes
    num_edges = NUM_EDGES if num_edges is None else num_edges
    gen = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=gen)
    return src.to(DEVICE), dst.to(DEVICE)


def _inputs(conv, num_nodes=None, num_edges=None, seed=0, dtype=torch.float64):
    num_nodes = NUM_NODES if num_nodes is None else num_nodes
    num_edges = NUM_EDGES if num_edges is None else num_edges
    gen = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(num_nodes, conv.irreps_in1.dim, generator=gen, dtype=torch.float64)
    y = torch.randn(num_edges, conv.irreps_in2.dim, generator=gen, dtype=torch.float64)
    w = torch.randn(num_edges, conv.weight_numel, generator=gen, dtype=torch.float64)
    return tuple(t.to(device=DEVICE, dtype=dtype) for t in (x, y, w))


def _second_order(conv, x, y, w, src, dst):
    """Forward, forces (first derivatives with create_graph) and the force-loss gradients (second order)."""
    x, y, w = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w, src, dst)
    fx, fy = torch.autograd.grad(torch.tanh(out).sum(), (x, y), create_graph=True)
    gw, gx = torch.autograd.grad(fx.square().sum() + fy.square().sum(), (w, x))
    return [out.detach(), fx.detach(), fy.detach(), gw, gx]


def _close64(outputs, reference, label):
    for n, (a, b) in enumerate(zip(outputs, reference)):
        assert a.dtype == torch.float64 and a.shape == b.shape
        assert relerr(a, b) <= FP64_TOL, f"{label} output {n}: rel. err {relerr(a, b):.3e}"


def _normwise(a, t):
    return ((a - t).norm() / t.norm()).item() if t.norm() > 0 else (a - t).norm().item()


def _close32(outputs, reference, truth, label):
    new, ref = [], []
    for n, (a, b, t) in enumerate(zip(outputs, reference, truth)):
        assert a.dtype == torch.float32 and a.shape == t.shape
        err, ref_err = relerr(a.double(), t), relerr(b.double(), t)
        assert err <= FP32_RATIO * ref_err + FP32_ULPS, f"{label} output {n}: fp32 error {err:.3e} vs {ref_err:.3e}"
        new.append(_normwise(a.double(), t))
        ref.append(_normwise(b.double(), t))
    rms_new = (sum(e * e for e in new) / len(new)) ** 0.5
    rms_ref = (sum(e * e for e in ref) / len(ref)) ** 0.5
    assert rms_new <= FP32_RATIO * rms_ref, f"{label}: fp32 rms norm-wise error {rms_new:.3e} vs {rms_ref:.3e}"


def test_spingnn_layer2_float64():
    """Forward and derivatives of order 1-3 against folded; forward and second-order backward against codegen."""
    _float64_session()
    triton, folded, codegen = _convs(torch.float64)
    src, dst = _graph()
    x, y, w = _inputs(triton)
    chain = derivative_chain(lambda a, b, c: triton(a, b, c, src, dst), x, y, w)
    assert triton.last_impl == EXPECTED_IMPL
    _close64(chain, derivative_chain(lambda a, b, c: folded(a, b, c, src, dst), x, y, w), "triton vs folded")
    _close64(_second_order(triton, x, y, w, src, dst), _second_order(codegen, x, y, w, src, dst), "triton vs codegen")


def test_spingnn_layer2_float32():
    """float32 accuracy (w.r.t. the float64 truth) is within 1.5x of folded up to second order; codegen agrees to 1e-5."""
    _float64_session()
    triton, folded, _ = _convs(torch.float64)
    _, _, codegen32 = _convs(torch.float32)
    src, dst = _graph(seed=1)
    x, y, w = _inputs(triton, seed=1, dtype=torch.float32)
    truth = _second_order(folded, x.double(), y.double(), w.double(), src, dst)
    new = _second_order(triton, x, y, w, src, dst)
    assert triton.last_impl == EXPECTED_IMPL
    _close32(new, _second_order(folded, x, y, w, src, dst), truth, "triton vs folded")
    for n, (a, b) in enumerate(zip(new, _second_order(codegen32, x, y, w, src, dst))):  # float32 agreement with codegen
        assert relerr(a, b) <= 1e-5, f"output {n}: triton vs codegen float32 rel. err {relerr(a, b):.3e}"


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_operators_match_folded(dtype):
    """A, B, C, D and the fused CD at the gate size; the C-only / D-only variants equal the fused kernel bitwise."""
    _float64_session()
    from te3nn.kernels import ops as p1
    from te3nn.kernels.backends.triton import ops as tops

    triton, _, _ = _convs(torch.float64)
    key = triton._runner.problem
    src, dst = _graph(seed=2)
    graph = Graph(src, dst, NUM_NODES)
    gt = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    x, y, w = _inputs(triton, seed=2)
    g = torch.randn(NUM_NODES, triton.irreps_out.dim, dtype=torch.float64, device=DEVICE)
    x, y, w, g = (t.to(dtype) for t in (x, y, w, g))
    new = [
        tops.sform_a(x, y, w, *gt, NUM_NODES, key),
        tops.sform_b(g, y, w, *gt, NUM_NODES, key),
        tops.sform_c(g, x, w, *gt, NUM_NODES, key),
        tops.sform_d(g, x, y, *gt, NUM_NODES, key),
    ]
    dy, dw = tops.sform_cd(g, x, y, w, *gt, NUM_NODES, key)
    assert torch.equal(dy, new[2]) and torch.equal(dw, new[3])
    kernels = p1._kernels(key)

    def folded(t):
        return [
            kernels.a(*t[:3], src, dst, NUM_NODES),
            kernels.b(t[3], t[1], t[2], src, dst, NUM_NODES),
            kernels.c(t[3], t[0], t[2], src, dst, NUM_NODES),
            kernels.d(t[3], t[0], t[1], src, dst, NUM_NODES),
        ]

    if dtype == torch.float64:
        _close64(new, folded((x, y, w, g)), "operators")
    else:
        _close32(new, folded((x, y, w, g)), folded(tuple(t.double() for t in (x, y, w, g))), "operators")


def test_determinism():
    """Two runs of forward, forces and second-order gradients are bitwise identical (no atomics)."""
    _float64_session()
    triton, _, _ = _convs(torch.float64)
    src, dst = _graph(seed=3)
    x, y, w = _inputs(triton, seed=3, dtype=torch.float32)
    first = _second_order(triton, x, y, w, src, dst)
    second = _second_order(triton, x, y, w, src, dst)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


class _Forward(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)


def _forward_inputs(seed=4):
    triton, _, _ = _convs(torch.float64)
    src, dst = _graph(seed=seed)
    x, y, w = _inputs(triton, seed=seed, dtype=torch.float32)
    return triton, (x, y, w, src, dst)


def test_export_keeps_the_triton_operator():
    _float64_session()
    triton, args = _forward_inputs()
    eager = triton(*args)
    exported = torch.export.export(_Forward(triton), args)
    targets = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    assert ("te3nn.sform_a_triton.default" if TRITON_KERNELS else "te3nn.sform_a.default") in targets, targets
    assert torch.equal(exported.module()(*args), eager)
    _, args2 = _forward_inputs(seed=5)  # new inputs of the same shapes
    assert torch.equal(exported.module()(*args2), triton(*args2))


def test_export_dynamic_shapes():
    """One exported program for graphs of any size (molecular dynamics)."""
    _float64_session()
    triton, args = _forward_inputs()
    nodes, edges = torch.export.Dim("nodes", min=2), torch.export.Dim("edges", min=2)
    exported = torch.export.export(
        _Forward(triton), args, dynamic_shapes=({0: nodes}, {0: edges}, {0: edges}, {0: edges}, {0: edges})
    )
    for num_nodes, num_edges in ((64, 1000), (7, 30)):
        src, dst = _graph(num_nodes, num_edges, seed=num_edges)
        x, y, w = _inputs(triton, num_nodes, num_edges, seed=num_edges, dtype=torch.float32)
        assert torch.equal(exported.module()(x, y, w, src, dst), triton(x, y, w, src, dst))


def test_compile_fullgraph_forward():
    _float64_session()
    torch._dynamo.reset()
    try:
        triton, args = _forward_inputs()
        compiled = torch.compile(_Forward(triton), fullgraph=True)
        torch.testing.assert_close(compiled(*args), triton(*args))
    finally:
        torch._dynamo.reset()


@needs_triton_kernels
def test_aoti_compile_and_load(tmp_path):
    """AOTInductor packages the Triton kernels: the loaded package needs neither the IR registry nor te3nn."""
    _float64_session()
    triton, args = _forward_inputs()
    exported = torch.export.export(_Forward(triton), args)
    path = torch._inductor.aoti_compile_and_package(exported, package_path=str(tmp_path / "conv.pt2"))
    loaded = torch._inductor.aoti_load_package(path)
    torch.testing.assert_close(loaded(*args), triton(*args))


def test_input_validation():
    _float64_session()
    from te3nn.kernels.backends.triton import ops as tops

    triton, (x, y, w, src, dst) = _forward_inputs()
    key = triton._runner.problem
    graph = Graph(src, dst, NUM_NODES)
    gt = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    with pytest.raises(TypeError):  # float16 / bfloat16 are rejected
        triton(x.half(), y.half(), w.half(), src, dst)
    with pytest.raises(TypeError):
        tops.sform_a(x.bfloat16(), y.bfloat16(), w.bfloat16(), *gt, NUM_NODES, key)
    with pytest.raises(TypeError):  # mixed dtypes
        tops.sform_a(x, y.double(), w, *gt, NUM_NODES, key)
    if torch.device(DEVICE).type != "cpu":
        with pytest.raises(TypeError):  # mixed devices
            tops.sform_a(x.cpu(), y, w, *gt, NUM_NODES, key)
        with pytest.raises(TypeError):  # graph tensors on another device
            tops.sform_a(x, y, w, src.cpu(), *gt[1:], NUM_NODES, key)
    with pytest.raises(ValueError):  # shapes
        tops.sform_a(x[:, :-1], y, w, *gt, NUM_NODES, key)
    with pytest.raises(ValueError):
        tops.sform_a(x, y[:-1], w[:-1], *gt, NUM_NODES, key)
    assert torch.equal(triton(x, y, w, src.int(), dst.int()), triton(x, y, w, src, dst))  # int32: converted once
    with pytest.raises(TypeError):  # non-integer indices
        triton(x, y, w, src.float(), dst)
    if TRITON_KERNELS:  # (the folded fallback indexes on the device: a device-side assert would poison the context)
        with pytest.raises(ValueError):  # out-of-range indices are caught by the Graph validation before any launch
            triton(x, y, w, src, torch.full_like(dst, NUM_NODES))


def _profile_cuda_call(fn):
    """Return device activity and host event names for one warm call."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    fn()  # Compile kernels and populate the device tables before profiling.
    torch.cuda.synchronize()
    # A separate capture primes CUPTI without comparing CPU and CUDA event timestamps.
    with profile(activities=[ProfilerActivity.CUDA]):
        fn()
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = prof.events()
    # Kineto mirrors host annotations as CUDA events, so exclude those from device activity.
    device = [event.name for event in events if event.device_type == DeviceType.CUDA and not event.is_user_annotation]
    return device, {event.name for event in events if event.device_type == DeviceType.CPU}


def _assert_profiled_sform_kernels(fn):
    """Check that the forward and backward launch their generated kernels on the device."""
    names, _ = _profile_cuda_call(fn)
    for op in ("a", "b", "cd"):
        prefixes = (f"sform_{op}_", f"sform_m{op}_")
        if op == "cd":
            prefixes += ("sform_scd_",)
        assert any(name.startswith(prefixes) for name in names), (prefixes, sorted(names))


def _forward_backward(module, x, y, w, src, dst):
    xs, ys, ws = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = module(xs, ys, ws, src, dst)
    return [out.detach()] + list(torch.autograd.grad(torch.tanh(out).sum(), (xs, ys, ws)))


def test_device_gate():
    """``last_impl`` / ``fallback_reason`` follow the device: Triton on sm_80+ and ROCm, folded (with the reason) on
    older NVIDIA GPUs."""
    _float64_session()
    triton, args = _forward_inputs()
    triton(*args)
    assert triton.last_impl == EXPECTED_IMPL
    if EXPECTED_IMPL == "folded":
        assert "sm_80" in triton.fallback_reason and ALLOW_SM70 in triton.fallback_reason
    else:
        assert triton.fallback_reason == ""


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 7,
    reason="sm_7x only",
)
def test_sm70_opt_in(monkeypatch):
    """TE3NN_TRITON_ALLOW_SM70=1 runs the Triton kernels on sm_7x (opt-in, untested by default): same results."""
    _float64_session()
    monkeypatch.setenv(ALLOW_SM70, "1")
    triton, folded, _ = _convs(torch.float64)
    src, dst = _graph(seed=7)
    x, y, w = _inputs(triton, seed=7)
    new = _second_order(triton, x, y, w, src, dst)
    assert triton.last_impl == "triton"
    _close64(new, _second_order(folded, x, y, w, src, dst), "sm_7x opt-in vs folded")


@needs_triton_kernels
def test_the_triton_kernels_ran():
    """Eager forward and backward launch the generated A, B and CD kernels."""
    _float64_session()
    triton, (x, y, w, src, dst) = _forward_inputs()
    _assert_profiled_sform_kernels(lambda: _forward_backward(triton, x, y, w, src, dst))
    assert triton.last_impl == "triton"


def test_compile_backward():
    """torch.compile: forward and first-order backward agree with eager; on Triton devices the compiled run launches
    the generated kernels."""
    _float64_session()
    torch._dynamo.reset()
    try:
        triton, (x, y, w, src, dst) = _forward_inputs()
        compiled = torch.compile(_Forward(triton))
        new = _forward_backward(compiled, x, y, w, src, dst)
        for a, b in zip(new, _forward_backward(triton, x, y, w, src, dst)):
            torch.testing.assert_close(a, b)
        assert triton.last_impl == EXPECTED_IMPL
        if TRITON_KERNELS:
            _assert_profiled_sform_kernels(lambda: _forward_backward(compiled, x, y, w, src, dst))
    finally:
        torch._dynamo.reset()


@needs_triton_kernels
def test_inductor_code_contains_the_triton_kernels():
    """Inductor sees through ``te3nn.sform_a_triton`` (triton_op): its generated code launches the user kernels."""
    from torch._inductor.utils import run_and_get_code

    _float64_session()
    torch._dynamo.reset()
    try:
        triton, args = _forward_inputs()
        compiled = torch.compile(_Forward(triton), fullgraph=True)
        out, codes = run_and_get_code(compiled, *args)
        assert any("sform_a_" in code for code in codes)
        torch.testing.assert_close(out, triton(*args))
    finally:
        torch._dynamo.reset()


@needs_triton_kernels
def test_aoti_dynamic_shapes(tmp_path):
    """One AOTInductor package for graphs of any size (dynamic numbers of nodes and edges)."""
    _float64_session()
    triton, args = _forward_inputs()
    nodes, edges = torch.export.Dim("nodes", min=2), torch.export.Dim("edges", min=2)
    exported = torch.export.export(
        _Forward(triton), args, dynamic_shapes=({0: nodes}, {0: edges}, {0: edges}, {0: edges}, {0: edges})
    )
    path = torch._inductor.aoti_compile_and_package(exported, package_path=str(tmp_path / "dynamic.pt2"))
    loaded = torch._inductor.aoti_load_package(path)
    for num_nodes, num_edges in ((64, 1000), (7, 30), (NUM_NODES, NUM_EDGES)):
        src, dst = _graph(num_nodes, num_edges, seed=num_edges)
        x, y, w = _inputs(triton, num_nodes, num_edges, seed=num_edges, dtype=torch.float32)
        torch.testing.assert_close(loaded(x, y, w, src, dst), triton(x, y, w, src, dst))


@pytest.mark.parametrize("problem", ["mixed", "o3xo3", "odd"])
def test_kernel_variants(problem):
    """PATH_COEF (non-uniform groups), ACCUMULATE (blocks written by several groups), O3xO3 Kronecker bodies and a
    non-power-of-two U split into several channel blocks: operators and derivatives of order 1-3 against folded."""
    import _triton_interpret_checks as checks
    from te3nn.kernels.backends.triton import launch

    _float64_session()
    triton, folded = {"mixed": checks.mixed, "o3xo3": checks.o3xo3, "odd": checks.odd_channels}[problem]()
    key = triton._runner.problem
    plan = launch.get_plan(key)
    if problem == "mixed":
        assert any(g.path_coef for g in plan.groups) and any(g.sections["a"].accumulate for g in plan.groups)
    src, dst, num_nodes = (t.to(DEVICE) if isinstance(t, torch.Tensor) else t for t in checks.GRAPH6)
    gt = (src, dst) + tuple(t.to(DEVICE) for t in checks._graph_tensors(*checks.GRAPH6)[2:])
    inputs = [t.to(DEVICE) for t in checks._inputs(triton, checks.GRAPH6, torch.float64, seed=3)]
    configs = [launch.TritonConfig()] + ([launch.TritonConfig(block_edges=2, block_channels=2)] if problem == "odd" else [])
    for config in configs:
        launch.set_config(config, problem=key)
        try:
            new = checks._ops("triton", key, *inputs, gt, num_nodes)
            _close64(new, checks._ops("folded", key, *inputs, gt, num_nodes), f"{problem} operators {config}")
            x, y, w = inputs[:3]
            chain = derivative_chain(lambda a, b, c: triton(a, b, c, src, dst), x, y, w)
            assert triton.last_impl == EXPECTED_IMPL
            _close64(chain, derivative_chain(lambda a, b, c: folded(a, b, c, src, dst), x, y, w), f"{problem} {config}")
        finally:
            launch.set_config(None, problem=key)


# ---------------------------------------------------------------------------------------------------------------------
# P3a: eager fast path, merged launches and launch counts


def _gate_operators(dtype, seed=8):
    """Graph tensors and operator inputs of the gate-size layer 2."""
    triton, _, _ = _convs(torch.float64)
    src, dst = _graph(seed=seed)
    graph = Graph(src, dst, NUM_NODES)
    gt = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    x, y, w = _inputs(triton, seed=seed, dtype=dtype)
    g = torch.randn(NUM_NODES, triton.irreps_out.dim, dtype=torch.float64, device=DEVICE).to(dtype)
    return triton, src, dst, gt, (x, y, w, g)


def _operators(key, gt, x, y, w, g):
    from te3nn.kernels.backends.triton import ops as tops

    dy, dw = tops.sform_cd(g, x, y, w, *gt, NUM_NODES, key)
    return [
        tops.sform_a(x, y, w, *gt, NUM_NODES, key),
        tops.sform_b(g, y, w, *gt, NUM_NODES, key),
        tops.sform_c(g, x, w, *gt, NUM_NODES, key),
        tops.sform_d(g, x, y, *gt, NUM_NODES, key),
        dy,
        dw,
    ]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fast_path_matches_triton_op(dtype):
    """Both paths agree numerically at orders 0–3 and repeat bitwise at the gate size."""
    from te3nn.kernels.backends.triton import ops as tops

    _float64_session()
    triton, src, dst, gt, (x, y, w, g) = _gate_operators(dtype)
    key = triton._runner.problem
    results = {}

    def evaluate():
        values = _operators(key, gt, x, y, w, g)
        values += derivative_chain(lambda a, b, c: triton(a, b, c, src, dst), x, y, w)
        return values

    try:
        for fast in (True, False):
            tops.set_fast_path(fast)
            results[fast] = evaluate()
            assert all(
                torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for a, b in zip(results[fast], evaluate())
            ), fast
            assert triton.last_impl == EXPECTED_IMPL
    finally:
        tops.set_fast_path(True)
    fast, traced = results[True], results[False]
    # The standalone operators and the first adjoints still invoke the same
    # kernels. The multilinear O2/O3 path factors terms before accumulating.
    for a, b in zip(fast[:9], traced[:9]):
        assert a.dtype == dtype and torch.equal(a, b)
    if dtype == torch.float64:
        _close64(fast[9:], traced[9:], "fused vs composed adjoints")
    else:
        conv64, _, _ = _convs(torch.float64)
        truth = derivative_chain(lambda a, b, c: conv64(a, b, c, src, dst), x.double(), y.double(), w.double())
        _close32(fast[9:], traced[9:], truth[3:], "fused vs composed adjoints")


@needs_triton_kernels
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_merged_matches_per_group(dtype):
    """Static default launches against per-group launches (15): float64 within 1e-12 of each other and of
    folded, float32 within the folded accuracy policy. Each policy is bitwise
    deterministic for the standalone operators and the derivative chain."""
    from te3nn.kernels.backends.triton import launch, merged

    _float64_session()
    triton, src, dst, gt, inputs = _gate_operators(dtype, seed=9)
    _, folded, _ = _convs(torch.float64)
    key = triton._runner.problem
    plan = launch.get_plan(key)
    edge_count = 1 if torch.cuda.get_device_capability() in ((8, 0), (8, 9), (9, 0), (12, 0)) else 3
    assert merged.launch_counts(plan, dtype=dtype, device=inputs[0].device) == {"a": 1, "b": 1, "cd": edge_count}
    results = {}
    try:
        for label, policy in (("merged", None), ("per-group", merged.MergePolicy(enabled=False))):
            merged.set_merge(policy, problem=key)
            first = _operators(key, gt, *inputs)
            assert all(
                torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for a, b in zip(first, _operators(key, gt, *inputs))
            ), label
            chain = derivative_chain(lambda a, b, c: triton(a, b, c, src, dst), *inputs[:3])
            repeated = derivative_chain(lambda a, b, c: triton(a, b, c, src, dst), *inputs[:3])
            assert all(
                torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for a, b in zip(chain, repeated)
            ), label
            results[label] = first + chain
    finally:
        merged.set_merge(None, problem=key)
    new, old = results["merged"], results["per-group"]
    # Static D factors identical coefficient magnitudes across signed
    # products. The static and table schedules individually repeat bitwise.
    reference = derivative_chain(lambda a, b, c: folded(a, b, c, src, dst), *(t.double() for t in inputs[:3]))
    if dtype == torch.float64:
        _close64(new, old, "merged vs per-group")
        _close64(new[6:], reference, "merged vs folded")
    else:
        truth_ops = _operators(key, gt, *(t.double() for t in inputs))
        _close32(new[:6], old[:6], truth_ops, "merged vs per-group")
        truth = [t.double() for t in reference]
        folded32 = derivative_chain(lambda a, b, c: folded(a, b, c, src, dst), *inputs[:3])
        _close32(new[6:], folded32, truth, "merged vs folded")


@needs_triton_kernels
def test_launch_counts_per_operator_call():
    """Check the exact number and names of device kernels and fills, plus the eager host annotation,
    under the default static schedule and the per-group control."""
    _float64_session()
    # CUPTI can report zero kernel timestamps after preceding profiler sessions, including sessions for another
    # launch policy. Isolate each measured operator without weakening the exact device-event assertions.
    script = Path(__file__).resolve()
    python_path = os.pathsep.join(filter(None, (str(script.parents[2]), os.environ.get("PYTHONPATH"))))
    for policy in ("merged", "per-group"):
        for operator in ("a", "b", "cd"):
            subprocess.run(
                [sys.executable, str(script), policy, operator], env=dict(os.environ, PYTHONPATH=python_path), check=True
            )


@needs_triton_kernels
def test_prepared_launch_specialization_and_cuda_graph():
    """The warm launcher honors integer and pointer specialization and launches on the capture stream."""
    _float64_session()
    import triton
    import triton.language as tl

    from te3nn.kernels.backends.triton.eager import prepare

    @triton.jit
    def copy(source, output, rows, BLOCK: tl.constexpr):
        index = tl.arange(0, BLOCK)
        tl.store(output + index, tl.load(source + index, index < rows, other=0))

    source = torch.arange(5, dtype=torch.float32, device=DEVICE)
    out = torch.empty(4, dtype=source.dtype, device=source.device)
    prepared = prepare(copy, source.device, {"BLOCK": 4}, 1)
    if prepared is None:
        pytest.skip("prepared launches require the native NVIDIA Triton runtime")
    for data, rows in ((source, 1), (source, 4), (source[1:], 4), (source, 4)):
        prepared((1,), (data, out, rows))
        assert torch.equal(out, torch.arange(4, device=DEVICE).lt(rows) * data[:4])
    assert len(prepared.runners) == 2

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepared((1,), (source, out, 4))
    source.add_(4)
    graph.replay()
    assert torch.equal(out, source[:4])


def _check_launch_counts_per_operator_call(label, op):
    from te3nn.kernels.backends.triton import launch, merged

    triton, src, dst, gt, (x, y, w, g) = _gate_operators(torch.float32, seed=10)
    key = triton._runner.problem
    from te3nn.kernels.backends.triton import ops as tops

    calls = {
        "a": lambda: tops.sform_a(x, y, w, *gt, NUM_NODES, key),
        "b": lambda: tops.sform_b(g, y, w, *gt, NUM_NODES, key),
        "cd": lambda: tops.sform_cd(g, x, y, w, *gt, NUM_NODES, key),
    }
    policy = None if label == "merged" else merged.MergePolicy(enabled=False)
    static_cd = torch.cuda.get_device_capability() in ((8, 0), (8, 9), (9, 0), (12, 0))
    expected = (1 if op != "cd" or static_cd else 3) if label == "merged" else 15
    try:
        merged.set_merge(policy, problem=key)
        plan = launch.get_plan(key)
        assert merged.launch_counts(plan, dtype=x.dtype, device=x.device)[op] == expected
        kernels, names = _profile_cuda_call(calls[op])
        sform = [n for n in kernels if n.startswith("sform_")]
        other = [n for n in kernels if not n.startswith("sform_")]
        assert len(sform) == expected, (label, op, kernels)
        prefix = f"sform_m{op}_" if label == "merged" else f"sform_{op}_"
        if label == "merged" and op == "cd" and static_cd:
            prefix = "sform_scd_"
        assert all(n.startswith(prefix) for n in sform), sform
        fill = merged.zero_fill(plan, op, merged.get_merge(key))
        assert len(other) == (1 if fill else 0), (label, op, other)
        assert f"te3nn::sform_{op}_triton" in names
        print(f"{label} {op}: {len(sform)} S-form kernels, {len(other)} other CUDA events")
    finally:
        merged.set_merge(None, problem=key)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    _check_launch_counts_per_operator_call(*sys.argv[1:])

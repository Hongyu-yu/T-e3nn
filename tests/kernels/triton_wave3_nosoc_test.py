"""Static NoSOC ownership, scalar specialization and numerical contracts."""

import ast
from collections import Counter
import copy
import importlib.util
import pickle
from types import SimpleNamespace

import pytest
import torch

from te3nn.kernels import Graph
from te3nn.kernels import ops as registry
from te3nn.kernels.backends.triton import eager, factorized_nosoc, launch, nosoc_edge, nosoc_node
from te3nn.o3 import DIrreps, TensorProductConv
from te3nn.o3 import _decoupled

from benchmarks.adapters._o3_problems import conv_nosoc
from decoupled_conv_test import merged_problem, nequip_problem

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="requires Triton")


def _plan(spec, monkeypatch):
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    conv = TensorProductConv(*spec, backend="triton", edge_scale=0.73)
    return conv, factorized_nosoc.get_plan(conv._runner.ir)


def _inspect_source(description):
    tree = ast.parse(description.text)
    (entry,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == description.name]
    flags = next(kw.value for kw in entry.decorator_list[0].keywords if kw.arg == "do_not_specialize")
    assert {"y_stride", "s_stride", "acc_out"} <= set(ast.literal_eval(flags))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not {"TABLE", "COEFF", "BLOCK_L"}.intersection(names)
    assert not any(isinstance(node, ast.Attribute) and node.attr.startswith("atomic") for node in ast.walk(tree))


@pytest.mark.parametrize("lam,truncate", [(1, False), (2, False), (2, True)])
def test_benchmark_forward_cluster_coverage(monkeypatch, lam, truncate):
    _, plan = _plan(conv_nosoc(16, 2, lam, truncate), monkeypatch)
    assert plan.edge_dims("dual") == (9, (lam + 1) ** 2)
    assert plan.dim_expanded == (56 if truncate else 9 * (lam + 1) ** 2)
    clusters = nosoc_node.clusters(plan, 4, True, torch.get_default_dtype())
    owned = Counter(owner for cluster in clusters for owner in cluster.owners)
    assert owned == Counter((i, m) for i, block in enumerate(plan.ir.out) for m in range(2 * block.ir.l + 1))
    assert len(clusters) < len(owned)
    for cluster in clusters:
        paths = [plan.ir.paths[q] for q, _ in cluster.paths]
        assert len({(p.i_in1, plan.ir.in2[p.i_in2].ir.l, plan.ir.out[p.i_out].ir.l) for p in paths}) == 1


@pytest.mark.parametrize("spec", [merged_problem, nequip_problem])
@pytest.mark.parametrize("dual", [False, True])
def test_static_ownership_and_deferred_cg(monkeypatch, spec, dual):
    def forbidden(*args):
        pytest.fail("static code generation or pickle constructed a dense product CG")

    monkeypatch.setattr(_decoupled, "_decoupled_cg", forbidden)
    conv, _ = _plan(spec(), monkeypatch)
    plan = factorized_nosoc.get_plan(pickle.loads(pickle.dumps(conv))._runner.ir)
    dtype = torch.get_default_dtype()
    for slot, blocks, target in ((0, plan.ir.in1, "i_in1"), (4, plan.ir.out, "i_out")):
        clusters = nosoc_node.clusters(plan, slot, dual, dtype)
        if slot == 4 and spec is nequip_problem:
            assert any(len(cluster.owners) > 1 for cluster in clusters)
        owners = [(c.stage, owner) for c in clusters for owner in c.owners]
        assert len(set(owners)) == len(owners)
        assert {owner for _, owner in owners} == {
            (i, m) for i, block in enumerate(blocks) if block.mul for m in range(2 * block.ir.l + 1)
        }
        expected = Counter(
            (q, m)
            for q, path in enumerate(plan.ir.paths)
            if path.weight_numel
            for m in range(2 * blocks[getattr(path, target)].ir.l + 1)
        )
        assert Counter(pair for c in clusters for pair in c.paths) == expected
        for source in nosoc_node.sources(plan, slot, dual, dtype):
            _inspect_source(source)
    for slot in (1, 2, 3, 5) if dual else (1, 3):
        for want_weight in (False, True) if slot == 5 else (False,):
            descriptions = nosoc_edge.sources(plan, slot, dual, dtype, need_weight=want_weight)
            for source in descriptions:
                _inspect_source(source)
                # CTAs within a single launch may never race on an output column.
                columns = [col for pack in source.packs for col in pack.columns]
                assert len(columns) == len(set(columns))


def test_live_stride_and_acc_use_one_compiled_runner():
    calls = []

    class Compiled:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append(("bound", args[1:4]))

    class Kernel:
        arg_names = ("ptr", "y_stride", "s_stride", "acc_out", "BLOCK_U")
        do_not_specialize = ("y_stride", "s_stride", "acc_out")
        do_not_specialize_on_alignment = ("ptr",)
        pre_run_hooks = ()

        def run(self, ptr, *args, **kwargs):
            calls.append(("jit", args))
            return Compiled()

    knobs = SimpleNamespace(runtime=SimpleNamespace(debug=False), compilation=SimpleNamespace(instrumentation_mode=""))
    prepared = eager.CompiledLaunch(Kernel(), {"BLOCK_U": 16}, 1, knobs, direct=False)
    x = torch.zeros(4)
    for offset, args in enumerate(((9, 9, 0), (23, 23, 1), (18, 27, 0))):
        prepared((1,), (x[offset:], *args))
    assert calls == [("jit", (9, 9, 0)), ("bound", (23, 23, 1)), ("bound", (18, 27, 0))]
    assert len(prepared.runners) == 1


def test_unpickle_after_folded_materialized_registry_copy(monkeypatch):
    conv, _ = _plan(_mixed_spec(), monkeypatch)
    canonical = registry.get_problem(conv._runner.problem)
    dense = canonical.bodies
    assert dense and conv._runner.ir._bodies is None
    monkeypatch.setattr(_decoupled, "_decoupled_cg", lambda *args: pytest.fail("materialized a second product CG"))
    clone = pickle.loads(pickle.dumps(conv))
    assert clone._runner.ir._bodies is None
    # A materialized body still has to match. Avoid mutating the process-wide registration.
    wrong = copy.copy(canonical)
    wrong._bodies = (dense[0] + 1.0,) + dense[1:]
    assert not registry._same_bodies(clone._runner.ir, wrong)


def _mixed_spec():
    # The second path spans two channel tiles in FP64. Both paths update the same edge columns.
    return (
        DIrreps("2x1o|1o + 33x1o|1o + 1x0e|1o"),
        DIrreps("1o|1o + 0e|0e"),
        DIrreps("2x1e|1e + 33x1e|1e + 1x0e|0e"),
        [(0, 0, 0, "uvu", True, 0.5), (1, 0, 1, "uvu", True, 1.5)],
    )


def _expand(plan, lattice, spin):
    return torch.cat(
        [
            (lattice[:, lo : lo + 2 * block.ir.l + 1, None] * spin[:, None, so : so + 2 * block.ir.lam + 1]).flatten(1)
            for block, (lo, so) in zip(plan.ir.in2, plan.edge_offsets)
        ],
        dim=1,
    )


@pytest.mark.parametrize("dual", [True, False])
def test_generated_slots_and_fused_adjoint(monkeypatch, dual):
    if not launch.interpret_mode() and not torch.cuda.is_available():
        pytest.skip("run generated kernels with TRITON_INTERPRET=1 or CUDA")
    device = "cpu" if launch.interpret_mode() else "cuda"
    spec = _mixed_spec()
    conv, plan = _plan(spec, monkeypatch)
    reference = TensorProductConv(*spec, backend="codegen", edge_scale=conv.edge_scale).to(device)
    src, dst = (torch.tensor(i, device=device) for i in ([0, 0, 2], [2, 2, 0]))
    graph = Graph(src, dst, 3)
    indices = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    x = torch.randn(3, plan.ir.dim_in1, device=device).requires_grad_()
    w = torch.randn(3, plan.ir.weight_numel, device=device).requires_grad_()
    g = torch.randn(3, plan.ir.dim_out, device=device)
    packed = torch.randn(3, 23, device=device)
    lat = packed[:, 1 : 1 + plan.dim_lattice].detach().requires_grad_()
    spin = packed[:, -plan.dim_spin :].detach().requires_grad_()
    if dual:
        y, s = lat, spin
        forward = reference(x, _expand(plan, lat, spin), w, src, dst)
        dx, dy, ds, dw = torch.autograd.grad(forward, (x, y, s, w), g)
    else:
        y = torch.randn(3, plan.dim_expanded + 7, device=device)[:, 1 : 1 + plan.dim_expanded].requires_grad_()
        s = y
        forward = reference(x, y, w, src, dst)
        dx, dy, dw = torch.autograd.grad(forward, (x, y, w), g)
        ds = None

    tensors = (x.detach(), y.detach(), s.detach(), w.detach(), g)
    strides = y.stride(0), s.stride(0)
    tolerance = (1.3e-6, 1e-5) if x.dtype == torch.float32 else (1e-9, 1e-10)

    def compare(actual, repeated, expected):
        torch.testing.assert_close(actual, expected, rtol=tolerance[0], atol=tolerance[1])
        assert torch.equal(actual.view(torch.uint8), repeated.view(torch.uint8))

    for slot, expected in enumerate((dx, dy, ds, dw, forward.detach())):
        if expected is None:
            continue

        def evaluate():
            if slot in (0, 4):
                return nosoc_node.contract(
                    plan, slot, dual, tensors, indices, 3, strides, torch.empty_like(expected).contiguous(), False
                )
            return nosoc_edge.contract(plan, slot, tensors, src, dst, strides, dual=dual, tracing=False)

        compare(evaluate(), evaluate(), expected)
    if dual:
        expected = torch.cat((dy, ds), dim=1)
        for want_weight in (True, False):
            args = plan, *tensors, src, dst
            de1, dw1 = nosoc_edge.fused_backward(*args, need_weight=want_weight)
            de2, dw2 = nosoc_edge.fused_backward(*args, need_weight=want_weight)
            compare(de1, de2, expected)
            if want_weight:
                compare(dw1, dw2, dw)
            else:
                assert dw1 is dw2 is None


@pytest.mark.parametrize("want_weight", [True, False])
def test_packed_cuda_first_backward_uses_fused_packs(monkeypatch, want_weight):
    if launch.interpret_mode() or not torch.cuda.is_available() or launch.impl_for(torch.device("cuda")) != "triton":
        pytest.skip("requires a compiled CUDA launch")
    conv, plan = _plan(_mixed_spec(), monkeypatch)
    conv = conv.cuda()
    x = torch.randn(3, plan.ir.dim_in1, device="cuda")
    w = torch.randn(3, plan.ir.weight_numel, device="cuda").requires_grad_(want_weight)
    source = torch.arange(3, device="cuda")
    packed = torch.randn(3, 23, device="cuda")
    lat = packed[:, 1 : 1 + plan.dim_lattice].detach().requires_grad_()
    spin = packed[:, -plan.dim_spin :].detach().requires_grad_()
    forward = conv(x, (lat, spin), w, source, source.roll(1))
    grad = torch.randn_like(forward)
    fused = nosoc_edge.fused_backward
    requested = []

    def observe(*args, need_weight):
        requested.append(need_weight)
        return fused(*args, need_weight=need_weight)

    monkeypatch.setattr(nosoc_edge, "fused_backward", observe)
    with monkeypatch.context() as backward:
        backward.setattr(torch, "cat", lambda *args, **kw: pytest.fail("packed first backward allocated a concatenation"))
        targets = (lat, spin, w) if want_weight else (lat, spin)
        actual = torch.autograd.grad(forward, targets, grad)
    assert requested == [want_weight]
    ref = TensorProductConv(*_mixed_spec(), backend="codegen", edge_scale=conv.edge_scale).cuda()
    ref_out = ref(x, _expand(plan, lat, spin), w, source, source.roll(1))
    tolerance = (1.3e-6, 1e-5) if x.dtype == torch.float32 else (1e-9, 1e-10)
    for got, expected in zip(actual, torch.autograd.grad(ref_out, targets, grad)):
        torch.testing.assert_close(got, expected, rtol=tolerance[0], atol=tolerance[1])

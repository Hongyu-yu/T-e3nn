"""Lifetime of the registrations in `te3nn.kernels.ops`: the process-global registries (problems, folded kernels, Triton
plans and variants) follow the live owners instead of growing with every problem a process has ever seen."""
import copy
import gc
import pickle

import pytest
import torch

from te3nn import o3
from te3nn.kernels import ir as kir
from te3nn.kernels import ops
from te3nn.kernels.ir import lower_problem, lower_tensor_product

from _problems import ir_reference, kron_body, kron_key, kron_problem, random_graph, relerr

IRREPS = ("2x0ee + 2x1oe", "0ee + 1oe", "2x0ee + 2x1oe")
PATHS = [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)]


def _conv(backend, edge_scale=1.0):
    return o3.TensorProductConv(*IRREPS, PATHS, backend=backend, edge_scale=edge_scale)


def _inputs(dims, num_nodes=5, num_edges=11, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src, dst = random_graph(num_nodes, num_edges, gen)
    x = torch.randn(num_nodes, dims[0], generator=gen)
    y, w = torch.randn(num_edges, dims[1], generator=gen), torch.randn(num_edges, dims[2], generator=gen)
    return x, y, w, src, dst


def _conv_inputs(conv, **kwargs):
    return _inputs((conv.irreps_in1.dim, conv.irreps_in2.dim, conv.weight_numel), **kwargs)


def _sweep():
    """Collect garbage and let the registry handle the owners that died (it otherwise does at the next registration)."""
    gc.collect()
    ops._sweep()


def _tolerance():
    return 1e-12 if torch.get_default_dtype() == torch.float64 else 2e-5


@pytest.mark.parametrize("backend", ["folded", "triton"])
def test_repeated_edge_scale_keeps_the_registries_bounded(backend):
    """Every value assigned to ``conv.edge_scale`` is a new problem (the scale is part of the key). The problems of the
    replaced runners used to stay registered for good, with their kernels and plans (about 1 MB each for a SpinGNN
    layer); now only the live one does, and the results stay those of the reference."""
    if backend == "triton":
        pytest.importorskip("triton")
    conv, reference = _conv(backend), _conv("codegen")
    x, y, w, src, dst = _conv_inputs(conv)
    conv(x, y, w, src, dst)
    registries = [ops._PROBLEMS, ops._OWNERS]
    uses_folded = backend == "folded" or conv.last_impl == "folded"
    if uses_folded:
        registries.append(ops._KERNELS)
    if backend == "triton":
        from te3nn.kernels.backends.triton import launch

        registries += [launch._PLANS, launch._VARIANTS]
    keys = []
    for i in range(40):
        conv.edge_scale = reference.edge_scale = 1.0 / (10.0 + i)  # e.g. a per-batch 1 / sqrt(average neighbours)
        assert relerr(conv(x, y, w, src, dst), reference(x, y, w, src, dst)) <= _tolerance()
        keys.append(conv._runner.ir.key)
        _sweep()
        for registry in registries:  # the current problem, and nothing of the earlier ones
            assert [key for key in keys if key in registry] == keys[-1:]
        if not uses_folded:
            # Native and interpreted Triton should never retain a folded kernel.
            assert not any(key in ops._KERNELS for key in keys)
        assert not [key for key in keys if key in ops._IDLE]
    assert len(set(keys)) == 40 and len(ops._FORGOTTEN) <= ops.MAX_FORGOTTEN_PROBLEMS
    if backend == "triton":
        from te3nn.kernels.backends.triton import tune

        assert all(plan.key not in keys[:-1] for plan in launch._PLANS.values())  # (also memoized by problem string)
        assert all(memo[0] not in keys[:-1] for memo in list(tune._STRUCTURES) + list(tune._VARIANTS))
    assert relerr(conv(x, y, w, src, dst), reference(x, y, w, src, dst)) <= _tolerance()
    del conv
    _sweep()
    assert not [key for key in keys if key in ops._PROBLEMS or key in ops._KERNELS or key in ops._OWNERS]


def test_a_registration_lives_as_long_as_an_owner():
    """Runners of the same problem share one registration; it is dropped with the last of them (also copies and
    unpickled modules own it), and the problem string, or the bare key, of a dropped problem still resolves."""
    first, second = _conv("folded", 0.3), _conv("folded", 0.3)
    key, problem = first._runner.ir.key, first._runner.problem
    x, y, w, src, dst = _conv_inputs(first)
    expected = first(x, y, w, src, dst)
    assert second._runner.ir.key == key and ops._OWNERS[key] == 2
    kernels = ops._KERNELS[key]
    del first
    _sweep()
    assert ops._OWNERS[key] == 1 and ops._KERNELS[key] is kernels and key not in ops._IDLE
    clones = [copy.deepcopy(second), pickle.loads(pickle.dumps(second))]
    assert ops._OWNERS[key] == 3
    del second
    _sweep()
    assert ops._OWNERS[key] == 2 and all(torch.equal(clone(x, y, w, src, dst), expected) for clone in clones)
    ops.register_problem(clones[0]._runner.ir)  # registering an owner again does not count it twice
    registered = ops.get_problem(problem)
    ops.register_problem(registered)  # nor does the registry's own copy become an owner
    assert ops._OWNERS[key] == 2 and registered is not clones[0]._runner.ir and registered == clones[0]._runner.ir
    del clones, registered
    _sweep()
    assert key not in ops._PROBLEMS and key not in ops._KERNELS and key not in ops._OWNERS and key in ops._FORGOTTEN
    # autograd graphs, compiled and exported programs only hold the string: it rebuilds the problem, without an owner
    assert torch.equal(ops.sform_a(x, y, w, src, dst, x.shape[0], problem, 0), expected)
    assert key in ops._PROBLEMS and key in ops._IDLE and key not in ops._OWNERS and key not in ops._FORGOTTEN
    ops._PROBLEMS.pop(key), ops._KERNELS.pop(key), ops._IDLE.pop(key)
    with pytest.raises(KeyError, match="not registered"):
        ops.get_problem(key)  # a bare key that was never dropped by the registry itself
    ops._FORGOTTEN[key] = problem
    assert ops.get_problem(key).key == key and key in ops._IDLE  # the bare key of a dropped problem
    third = _conv("folded", 0.3)  # a new owner adopts the registration
    assert ops._OWNERS[key] == 1 and key not in ops._IDLE and torch.equal(third(x, y, w, src, dst), expected)


def test_idle_problems_are_bounded(monkeypatch):
    """Problems without an owner (decoded from their strings) are kept ready up to `MAX_IDLE_PROBLEMS`, most recently
    used first; older ones are dropped and rebuilt when their string comes again."""
    monkeypatch.setattr(ops, "MAX_IDLE_PROBLEMS", 3)
    base = lower_tensor_product(_conv("codegen").tp)
    x, y, w, src, dst = _inputs((base.dim_in1, base.dim_in2, base.weight_numel))
    problems = [base.with_scale(2.0 + i).problem for i in range(6)]  # (the IR objects are gone: strings only)
    keys = [ops.problem_key(problem) for problem in problems]
    outputs = [ops.sform_a(x, y, w, src, dst, x.shape[0], problem, 0) for problem in problems]
    assert [key in ops._PROBLEMS for key in keys] == [False] * 3 + [True] * 3
    assert [key in ops._KERNELS for key in keys] == [False] * 3 + [True] * 3 and len(ops._IDLE) == 3
    ops.sform_a(x, y, w, src, dst, x.shape[0], problems[3], 0)  # a use makes it the most recent one
    assert list(ops._IDLE)[-1] == keys[3]
    assert torch.equal(ops.sform_a(x, y, w, src, dst, x.shape[0], problems[0], 0), outputs[0])  # rebuilt
    assert [key in ops._PROBLEMS for key in keys] == [True, False, False, True, False, True]
    for problem, output in zip(problems, outputs):  # more problems in rotation than the limit: slower, still right
        assert torch.equal(ops.sform_a(x, y, w, src, dst, x.shape[0], problem, 0), output)
        assert relerr(output, ir_reference(ops.get_problem(problem), x, y, w, src, dst)) <= _tolerance()
    assert len(ops._IDLE) == 3 and all(key in ops._FORGOTTEN or key in ops._PROBLEMS for key in keys)
    monkeypatch.setattr(ops, "MAX_FORGOTTEN_PROBLEMS", 2)
    ops.sform_a(x, y, w, src, dst, x.shape[0], problems[0], 0)
    assert len(ops._FORGOTTEN) <= 2


def test_problem_with_custom_bodies_stays_registered(monkeypatch):
    """A problem lowered with a custom body function cannot be rebuilt from its string: it stays registered after its
    owner is gone (as before); only its kernels are dropped, and built again when the string is used."""
    monkeypatch.setattr(ops, "MAX_IDLE_PROBLEMS", 2)
    ir = lower_problem(*kron_problem(), kron_body, kron_key).with_scale(0.37)
    key, problem = ir.key, ops.register_problem(ir)
    assert not kir.is_self_describing(ir)
    x, y, w, src, dst = _inputs((ir.dim_in1, ir.dim_in2, ir.weight_numel))
    x, y, w = x.double(), y.double(), w.double()
    expected = ops.sform_a(x, y, w, src, dst, x.shape[0], problem, 0)
    assert relerr(expected, ir_reference(ir, x, y, w, src, dst)) <= 1e-12
    del ir
    _sweep()
    assert key in ops._PROBLEMS and key not in ops._KERNELS and key not in ops._OWNERS and key not in ops._FORGOTTEN
    assert torch.equal(ops.sform_a(x, y, w, src, dst, x.shape[0], problem, 0), expected)
    assert key in ops._KERNELS and key in ops._IDLE
    base = lower_tensor_product(_conv("codegen").tp)
    for i in range(3):  # pushed out of the idle set: the kernels go, the problem stays
        ops.get_problem(base.with_scale(7.0 + i).problem)
    assert key in ops._PROBLEMS and key not in ops._KERNELS and key not in ops._IDLE
    assert torch.equal(ops.sform_a(x, y, w, src, dst, x.shape[0], ops.get_problem(key).problem, 0), expected)


def test_rescaled_problems_share_their_base():
    """Problems that differ by their scale only share the CG bodies (`TPProblemIR.with_scale`) and, in the folded
    kernels, the layout tables and index tensors; only the scaled constants are their own."""
    tp = _conv("codegen").tp
    ir = lower_tensor_product(tp)
    x, y, w, src, dst = _inputs((ir.dim_in1, ir.dim_in2, ir.weight_numel))
    owners = [ir, ir.with_scale(0.5), lower_tensor_product(tp).with_scale(-0.25)]  # the last one lowered again
    kernels = []
    for owner in owners:
        out = ops.sform_a(x, y, w, src, dst, x.shape[0], ops.register_problem(owner), 0)
        assert relerr(out, ir_reference(owner, x, y, w, src, dst)) <= _tolerance()
        kernels.append(ops._KERNELS[owner.key])
    assert all(a is b for a, b in zip(owners[1].bodies, ir.bodies))
    assert len({owner.key for owner in owners}) == 3 and {owner.base_key for owner in owners} == {ir.key}
    for other in kernels[1:]:
        assert other is not kernels[0] and other.plans is kernels[0].plans and other._indices is kernels[0]._indices
        assert other.w_perm is kernels[0].w_perm and other.ir.scale != kernels[0].ir.scale
        assert other._constants is not kernels[0]._constants
    constants = [k.constants(x.device, x.dtype) for k in kernels]
    assert constants[1].out_cols is constants[0].out_cols and not torch.equal(constants[1].cj[0], constants[0].cj[0])
    assert torch.equal(constants[1].cj[0], constants[0].cj[0] * 0.5)
    unrelated = lower_problem(*kron_problem(), kron_body, kron_key)
    assert ops._kernels(ops.register_problem(unrelated)).plans is not kernels[0].plans


@pytest.mark.skipif(not ops.HAS_CUSTOM_OP or not hasattr(torch, "export"), reason="needs torch.library.custom_op")
def test_exported_program_runs_after_its_problem_was_dropped(monkeypatch):
    """An exported program only carries the problem string. When the module it was exported from is gone the problem is
    dropped from the registries; the program rebuilds it at its next call, also after it was pushed out of the idle
    set by other problems."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")

    class Forward(torch.nn.Module):
        def __init__(self, conv):
            super().__init__()
            self.conv = conv

        def forward(self, x, y, w, src, dst):
            return self.conv(x, y, w, src, dst)

    conv = _conv("folded", 0.6)
    key, problem = conv._runner.ir.key, conv._runner.problem
    args = _conv_inputs(conv)
    expected = conv(*args)
    program = torch.export.export(Forward(conv), args)
    module = program.module()
    assert torch.equal(module(*args), expected)
    base = lower_tensor_product(conv.tp)
    del conv
    _sweep()
    assert key not in ops._PROBLEMS and key not in ops._KERNELS and key not in ops._OWNERS
    assert torch.equal(module(*args), expected)  # decoded from the string in the graph
    assert key in ops._PROBLEMS and key in ops._KERNELS and key in ops._IDLE and key not in ops._OWNERS
    monkeypatch.setattr(ops, "MAX_IDLE_PROBLEMS", 2)
    for i in range(3):
        ops.get_problem(base.with_scale(11.0 + i).problem)
    assert key not in ops._PROBLEMS and key not in ops._KERNELS and len(ops._IDLE) == 2
    assert torch.equal(module(*args), expected)
    assert torch.equal(torch.export.export(module, args).module()(*args), expected)  # and exports again
    assert ops.get_problem(problem).key == key


def test_triton_plans_follow_the_registration():
    """The Triton plan and variant of a problem belong to its registration: dropped with the last owner, rebuilt from
    the problem string (on CPU the Triton operator runs the folded kernels)."""
    pytest.importorskip("triton")
    from te3nn.kernels import Graph
    from te3nn.kernels.backends.triton import launch
    from te3nn.kernels.backends.triton import ops as triton_ops

    conv = _conv("triton", 0.45)
    key, problem = conv._runner.ir.key, conv._runner.problem
    x, y, w, src, dst = _conv_inputs(conv)
    expected = conv(x, y, w, src, dst)
    variant = launch.variant(key)
    plan = launch.get_plan(problem)
    assert launch.get_plan(key) is plan and launch.get_plan(conv._runner.ir) is plan
    assert plan.ir is not conv._runner.ir and plan.ir == conv._runner.ir  # the registry's copy: no owner is kept alive
    assert key in launch._PLANS and problem in launch._PLANS and key in launch._VARIANTS
    launch.set_config(launch.TritonConfig(num_warps=2), problem=key)
    try:
        tuned = launch.variant(key)
        assert tuned != variant
        del conv
        _sweep()
        assert key not in ops._PROBLEMS and not [k for k, v in launch._PLANS.items() if v is plan]
        assert key not in launch._VARIANTS and launch.get_config(key).num_warps == 2  # the configuration is kept
        graph = Graph(src, dst, x.shape[0])
        tensors = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
        out = triton_ops.sform_a(x, y, w, *tensors, x.shape[0], problem, tuned)
        assert torch.equal(out, expected) and launch.get_plan(problem) is not plan and key in ops._IDLE
        assert launch.variant(problem) == tuned and launch.variant(key) == tuned
    finally:
        launch.set_config(None, problem=key)
    assert launch.variant(key) == variant
    # a plan asked for with an IR registers it: the plan goes with that owner
    ir = lower_tensor_product(_conv("codegen").tp).with_scale(0.011)
    other = launch.get_plan(ir)
    assert ops._OWNERS[ir.key] == 1 and other.ir is ops.get_problem(ir.key)
    other_key = ir.key
    del ir
    _sweep()
    assert other_key not in launch._PLANS and other_key not in ops._PROBLEMS

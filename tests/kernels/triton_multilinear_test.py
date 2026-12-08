"""Higher-order graph convolutions across the eager S-form and codegen closures."""

import importlib.util
import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.backends.triton import launch, ops
from te3nn.kernels.ir import lower_tensor_product

from _problems import default_dtype, derivative_chain, spingnn_tp


pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or importlib.util.find_spec("triton") is None,
    reason="requires the Triton interpreter",
)


def _problem(name):
    if name == "soc":
        # Two time-odd vector operands admit a time-even scalar path. Scalar
        # identity paths also exercise shared CG operands in the same packs.
        return (
            "16x0ee + 16x1eo",
            "0ee + 1eo",
            "16x0ee + 16x1eo",
            [(0, 0, 0, "uvu", True), (1, 1, 0, "uvu", True), (1, 0, 1, "uvu", True)],
        )
    mul = 16 if name == "uniform" else 32
    return (
        f"16x0e + {mul}x1o",
        "0e + 1o",
        f"16x0e + {mul}x1o",
        [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True)],
    )


@pytest.mark.parametrize("problem", ["uniform", "nonuniform", "soc"])
@pytest.mark.parametrize("force_only", [False, True])
def test_multilinear_adjoint_through_fourth_order(problem, force_only, monkeypatch):
    monkeypatch.setattr(ops, "_BACKWARD_STREAMS", False)
    dtype = torch.get_default_dtype()
    with default_dtype(dtype):
        tp = o3.TensorProduct(*_problem(problem), backend="codegen", shared_weights=False, internal_weights=False)
    ir = lower_tensor_product(tp)
    plan = launch.get_plan(ir)
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120", cd_static=True))
    src, dst = torch.tensor([0, 1, 0]), torch.tensor([1, 0, 0])
    graph = Graph(src, dst, 2)._triton_tensors(True)
    generator = torch.Generator().manual_seed(104)
    args = tuple(
        torch.randn((rows, dim), dtype=dtype, generator=generator) / 8
        for rows, dim in ((2, ir.dim_in1), (3, ir.dim_in2), (3, ir.weight_numel))
    )
    launches = []
    for name in ("run_a_multi", "run_b_multi", "run_cd_multi"):
        launch_multi = getattr(launch, name)

        def observe(*args, _name=name, _launch=launch_multi, **kwargs):
            result = _launch(*args, **kwargs)
            launches.append((_name, len(args[0]), len(args[1]) if _name == "run_cd_multi" else 0, result is not None))
            return result

        monkeypatch.setattr(launch, name, observe)

    def derivatives(forward, native=False):
        inputs = tuple(t.detach().requires_grad_(i != 2 or not force_only) for i, t in enumerate(args))
        wrt = inputs[:2] if force_only else inputs
        out = forward(*inputs)
        values = [out]
        objective = out.sin().sum()
        for order in (1, 2, 3, 4):
            if order == 3:
                # O3 without create_graph must exercise the fused terminal rules.
                values.extend(torch.autograd.grad(objective, wrt, retain_graph=True))
            grads = torch.autograd.grad(objective, wrt, create_graph=order < 4)
            values.extend(grads)
            if native and order == 1 and not force_only:
                dx = launch.run_b(
                    out.cos(),
                    inputs[1],
                    inputs[2],
                    dst,
                    graph[4],
                    graph[5],
                    2,
                    ir.problem,
                    variant,
                    False,
                )
                assert torch.allclose(grads[0], dx, atol=1e-5, rtol=1e-5), (
                    "native B direct",
                    (grads[0] - dx).abs().max().item(),
                    grads[0][0, :6],
                    dx[0, :6],
                    "x requires",
                    inputs[0].requires_grad,
                    "g",
                    out.cos()[0, :6],
                    "y",
                    inputs[1][0, :6],
                    "w",
                    inputs[2][0, :6],
                )
            if native and order == 1:
                assert all(type(grad.grad_fn).__name__ == "_FastBackwardABackward" for grad in grads)
            # At O2 leave one of the outputs of _FastBackwardA unused. At O3
            # leave a different output of _FastDoubleBackwardA unused.
            selected = grads[::2] if order == 1 else grads[1:] if order == 2 else grads
            objective = sum((value.sin().square()).sum() for value in selected)
        return tuple(value.detach() for value in values)

    def reference(x, y, w):
        messages = tp(x.index_select(0, src), y, w)
        return x.new_zeros((x.shape[0], ir.dim_out)).index_add(0, dst, messages)

    expected = derivatives(reference)

    def native(x, y, w):
        return ops.sform_a(x, y, w, *graph, 2, ir.problem, variant)

    actual = derivatives(native, native=True)
    repeated = derivatives(native, native=True)
    assert any(name == "run_a_multi" and used for name, _, _, used in launches)
    if not force_only:
        assert any(name == "run_a_multi" and count > 1 and used for name, count, _, used in launches)
        assert any(name == "run_cd_multi" and max(c, d) > 1 and used for name, c, d, used in launches)
        multi_entries = [
            entry
            for key, entry in launch.get_plan(ir.problem)._launches.items()
            if key[:2] in (("a", "multi"), ("b", "multi"))
        ]
        assert multi_entries and all("acc_out" in entry.kernel.arg_names for entry in multi_entries)
        cd_entries = [found for key, found in plan._static_cd_multi.items() if key[0] == dtype]
        assert bool(cd_entries) == (dtype == torch.float32)
        assert all({"acc_dy", "acc_dw"} <= set(entry.kernel.arg_names) for _, entries, _ in cd_entries for entry in entries)
    for index, (want, got, again) in enumerate(zip(expected, actual, repeated)):
        group = (index - 1) // (2 if force_only else 3)
        order = 0 if index == 0 else (1, 2, 3, 3, 4)[group]
        # The repeated nonlinear objective amplifies rounding at each adjoint.
        tolerance = {"rtol": 2e-5, "atol": 3e-6} if dtype == torch.float32 else {"rtol": 1e-9, "atol": 1e-10}
        if dtype == torch.float32 and order == 4:
            tolerance = {"rtol": 1e-4, "atol": 2e-5}
        torch.testing.assert_close(
            got, want, **tolerance, msg=lambda msg: f"output {index}, shape={tuple(got.shape)}, order {order}\n{msg}"
        )
        assert torch.equal(got.contiguous().view(torch.uint8), again.contiguous().view(torch.uint8))


def test_soc_layer2_force_chain_uses_combined_cd_when_operands_match(monkeypatch):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("exercises the FP64 force chain")
    tp = spingnn_tp(1, 16, lmax=2, backend="codegen")
    plan = launch.get_plan(lower_tensor_product(tp))
    ir = plan.ir
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_120"))
    src, dst = torch.tensor([0]), torch.tensor([1])
    graph = Graph(src, dst, 2)._triton_tensors(True)
    x, y, w = (torch.randn(rows, dim) / 8 for rows, dim in ((2, ir.dim_in1), (1, ir.dim_in2), (1, ir.weight_numel)))
    masks = set()
    submit = launch._launch

    def observe(kernel, grid, args, meta, *options):
        if "acc_dy" in kernel.arg_names:
            masks.add((kernel.fn.__name__, meta["COMPUTE_DY"], meta["COMPUTE_DW"]))
        return submit(kernel, grid, args, meta, *options)

    def reference(x, y, w):
        return x.new_zeros((2, ir.dim_out)).index_add(0, dst, tp(x.index_select(0, src), y, w))

    expected = derivative_chain(reference, x, y, w)
    monkeypatch.setattr(launch, "_launch", observe)
    actual = derivative_chain(lambda a, b, c: ops.sform_a(a, b, c, *graph, 2, ir.problem, variant), x, y, w)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-10)
    assert len({name for name, _, _ in masks}) == 1
    assert {(c, d) for _, c, d in masks} == {(True, True), (True, False), (False, True)}

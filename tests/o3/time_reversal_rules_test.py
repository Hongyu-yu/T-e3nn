"""Regression tests for the time-reversal rules R1-R3 (docs/plans/v2-symmetry-design.md, section 1.3).

Dropping the time-reversal label t inside a numeric kernel is harmless as long as the T-e3nn front end chose the paths
and the output labels: time reversal multiplies every (l, p, t) block by t and the kernel is multilinear. These tests
keep the three ways in which erasure *does* break time reversal (the negative controls of
docs/plans/v2-prototypes/check_time_reversal.py) failing, so that the front-end protections stay in place:

1. a T-forbidden path must be rejected by the front end,
2. paths regenerated from erased labels (what a parity-only library would do) break time reversal,
3. channel mixing (Linear) on erased and simplified labels breaks time reversal,

plus rule R3: activations on T-odd scalars must be even or odd functions.

All errors are measured with T-e3nn's ``equivariance_error(do_parity=True, do_time_reversal=True)`` against the TRUE
(l, p, t) labels. Its single-rotation D matrices are accurate to ~1e-11 only (``torch.matrix_exp`` of one small-angle
matrix), so the positive controls use e3nn's float64 tolerance 1e-9; the negative controls are O(1).
"""
import pytest
import torch

from te3nn import o3
from te3nn.nn import Activation
from te3nn.nn._decoupled_gate import DecoupledGate
from te3nn.o3._decoupled import DecoupledLinear, DecoupledTensorProduct
from te3nn.util.test import equivariance_error

TOL = 1e-9  # te3nn.util.test.FLOAT_TOLERANCE[torch.float64]


@pytest.fixture(autouse=True)
def float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def erase_t(irreps):
    """Same blocks, same order, t forced to +1: what a parity-only library sees."""
    return o3.Irreps([(mul, (ir.l, ir.p, 1)) for mul, ir in irreps])


def max_errors(fn, args, irreps_in, irreps_out):
    """``{(parity_k, time_reversal_k): max error}`` against the given (true) labels."""
    errors = equivariance_error(
        fn, args, irreps_in=irreps_in, irreps_out=irreps_out, do_parity=True, do_time_reversal=True, ntrials=2
    )
    return {(key[0], key[2]): float(err.max()) for key, err in errors.items()}


def soc_layer():
    """Reduced SOC convolution layer: T-even and T-odd scalars and vectors convolved with bond (1oe), spin (1eo),
    r.s (0oo) and r x s (1oo) edge attributes; uvu paths chosen by the T-e3nn selection rules, one output block per
    path, then sorted (the prototype used the full SpinGNN layer: 211 paths, 7991 after erasure)."""
    f_in = o3.Irreps("1x0ee+1x0eo+1x1oe+1x1eo")
    edge = o3.Irreps("1x0ee+1x1oe+1x1eo+1x0oo+1x1oo")
    hidden = list(o3.Irrep.iterator(1))
    mid, ins = [], []
    for i, (mul, ir1) in enumerate(f_in):
        for j, (_, ir2) in enumerate(edge):
            for ir3 in ir1 * ir2:
                if ir3 in hidden:
                    ins.append((i, j, len(mid), "uvu", True))
                    mid.append((mul, ir3))
    mid, p, _ = o3.Irreps(mid).sort()
    ins = [(a, b, p[c], mode, w) for a, b, c, mode, w in ins]
    return f_in, edge, mid, ins


def test_t_forbidden_path_rejected_by_front_end():
    """Control 1 (R1): 1eo x 0ee -> 1ee violates t_out = t1 t2 and must not be constructible."""
    with pytest.raises((AssertionError, ValueError)):
        o3.TensorProduct("1x1eo", "1x0ee", "1x1ee", [(0, 0, 0, "uvw", True)])
    o3.TensorProduct("1x1eo", "1x0ee", "1x1eo", [(0, 0, 0, "uvw", True)])  # the allowed path
    # the decoupled front end applies the same rule to the spin parity
    with pytest.raises(ValueError, match="time-reversal"):
        DecoupledTensorProduct("1x0e|1o", "1x0e|0e", "1x0e|1e", [(0, 0, 0, "uvw", True)])
    DecoupledTensorProduct("1x0e|1o", "1x0e|0e", "1x0e|1o", [(0, 0, 0, "uvw", True)])


def test_front_end_path_table_survives_label_erasure():
    """Positive control (R1 + R2): a kernel that never looks at t but receives the front end's path table computes the
    same numbers, hence stays equivariant against the true labels, time reversal included."""
    f_in, edge, mid, ins = soc_layer()
    tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False)
    erased = o3.TensorProduct(erase_t(f_in), erase_t(edge), erase_t(mid), ins, shared_weights=False, internal_weights=False)
    x1, x2, w = torch.randn(4, f_in.dim), torch.randn(4, edge.dim), torch.randn(4, tp.weight_numel)
    assert torch.allclose(erased(x1, x2, w), tp(x1, x2, w), rtol=0, atol=1e-14)
    errors = max_errors(erased, [x1, x2, w], [f_in, edge, o3.Irreps(f"{tp.weight_numel}x0ee")], [mid])
    assert max(errors.values()) < TOL, errors


def test_paths_regenerated_from_erased_labels_break_time_reversal():
    """Control 2 (R1): a parity-only library regenerating the paths from the erased labels adds T-forbidden paths;
    rotations and inversion remain symmetries, time reversal is broken at O(1)."""
    f_in, edge, mid, ins = soc_layer()
    e_in1, e_in2, e_mid = erase_t(f_in), erase_t(edge), erase_t(mid)
    auto = [
        (i, j, k, "uvu", True)
        for i, (m1, ir1) in enumerate(e_in1)
        for j, (_, ir2) in enumerate(e_in2)
        for k, (m3, ir3) in enumerate(e_mid)
        if m1 == m3 and ir3 in ir1 * ir2
    ]
    forbidden = [ins for ins in auto if f_in[ins[0]].ir.t * edge[ins[1]].ir.t != mid[ins[2]].ir.t]
    assert len(auto) > len(ins) and forbidden
    tp_auto = o3.TensorProduct(
        e_in1, e_in2, e_mid, auto, shared_weights=False, internal_weights=False, _optimize_einsums=False
    )
    x1, x2, w = torch.randn(4, f_in.dim), torch.randn(4, edge.dim), torch.randn(4, tp_auto.weight_numel)
    errors = max_errors(tp_auto, [x1, x2, w], [f_in, edge, o3.Irreps(f"{tp_auto.weight_numel}x0ee")], [mid])
    assert errors[(0, 0)] < TOL and errors[(1, 0)] < TOL, errors  # rotation, rotation + inversion
    assert errors[(0, 1)] > 0.1 and errors[(1, 1)] > 0.1, errors  # rotation + T, rotation + inversion + T
    # on the true labels the front end refuses those paths
    with pytest.raises((AssertionError, ValueError)):
        o3.TensorProduct(f_in, edge, mid, forbidden[:1], shared_weights=False, internal_weights=False)


def test_linear_on_erased_simplified_labels_breaks_time_reversal():
    """Control 3 (R2): Linear 1x0ee+1x0eo -> 1x0ee. With the true labels the T-odd scalar cannot be mixed in; after
    erasing t and simplifying (2x0ee -> 1x0ee) it is, and time reversal is broken."""
    true_in, true_out = o3.Irreps("1x0ee+1x0eo"), o3.Irreps("1x0ee")
    lin_true = o3.Linear(true_in, true_out)
    lin_erased = o3.Linear(erase_t(true_in).simplify(), erase_t(true_out))
    assert lin_true.weight_numel == 1 and lin_erased.weight_numel == 2
    with torch.no_grad():
        lin_true.weight.fill_(1.0)
        lin_erased.weight.fill_(1.0)
    x = torch.randn(8, 2)
    errors = max_errors(lin_true, [x], [true_in], [true_out])
    assert max(errors.values()) < 1e-14, errors
    errors = max_errors(lin_erased, [x], [true_in], [true_out])
    assert errors[(0, 0)] < 1e-14 and errors[(1, 0)] < 1e-14, errors
    assert errors[(0, 1)] > 0.1 and errors[(1, 1)] > 0.1, errors
    # the decoupled Linear does not mix different t either
    lin = DecoupledLinear("1x0e|0e+1x0e|0o", "1x0e|0e")
    assert lin.weight_numel == 1 and [(i.i_in, i.i_out) for i in lin.instructions] == [(0, 0)]


def test_activation_rejects_non_parity_function_on_time_odd_scalar():
    """R3: an activation acting on a T-odd (or P-odd) scalar must be an even or an odd function."""
    with pytest.raises(ValueError, match="the time reversal is violated! The input scalar is odd under time reversal"):
        Activation("4x0eo", [torch.nn.functional.silu])
    with pytest.raises(ValueError, match="the parity is violated"):
        Activation("4x0oe", [torch.nn.functional.silu])
    with pytest.raises(ValueError, match="the parity is violated"):  # P- and T-odd: the parity check comes first
        Activation("4x0oo", [torch.nn.functional.silu])
    assert Activation("4x0eo", [torch.tanh]).irreps_out == o3.Irreps("4x0eo")
    assert Activation("4x0eo", [torch.abs]).irreps_out == o3.Irreps("4x0ee")
    assert Activation("4x0ee", [torch.nn.functional.silu]).irreps_out == o3.Irreps("4x0ee")
    # the decoupled gate applies the same rule to the spin parity, with an explicit message
    with pytest.raises(ValueError, match="odd under time reversal"):
        DecoupledGate("4x0e|0o", [torch.nn.functional.silu], "", [], "")

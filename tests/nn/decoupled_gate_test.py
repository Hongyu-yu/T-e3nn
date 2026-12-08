"""DecoupledGate: labels, equivariance under O(3)_lattice x O(3)_spin, activation parity rules on both p and t,
torch.compile and TorchScript."""
import copy
import itertools
import warnings

import pytest
import torch

from te3nn import o3
from te3nn.nn import Gate
from te3nn.nn._decoupled_gate import DecoupledGate
from te3nn.o3._decoupled import DIrreps
from te3nn.util.jit import compile as jit_compile
from te3nn.util.jit import get_compile_mode

silu = torch.nn.functional.silu


@pytest.fixture(autouse=True)
def float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1.0)).item()


def equivariance_errors(fn, x, irreps_in, irreps_out, ntrials=2):
    """Max error of ``fn(D x)`` against ``D fn(x)`` for independent (R_lattice, R_spin), per (k_inv, k_t)."""
    out = fn(x)
    errors = {}
    for k_inv, k_t in itertools.product((0, 1), (0, 1)):
        worst = 0.0
        for _ in range(ntrials):
            R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
            lhs = fn(x @ irreps_in.D_from_matrices(R_l, R_s, k_inv, k_t).T)
            worst = max(worst, rel_err(lhs, out @ irreps_out.D_from_matrices(R_l, R_s, k_inv, k_t).T))
        errors[(k_inv, k_t)] = worst
    return errors


def gate_input(gate, scalars, gates, gated):
    """Assemble the sorted input expected by `Gate` / `DecoupledGate` from its three parts (as in their _Sortcut)."""
    parts = gate.irreps_scalars + gate.irreps_gates + gate.irreps_gated
    x = torch.cat([scalars, gates, gated], dim=-1)
    slices = parts.slices()
    return torch.cat([x[..., slices[i]] for i in parts.sort().inv], dim=-1)


def test_labels_and_equivariance():
    gate = DecoupledGate(
        "2x0e|0e+2x0e|0o+1x0o|0e+1x0o|0o",
        [silu, torch.tanh, torch.abs, torch.tanh],
        "1x0e|0e+2x0e|0o+1x0o|0o",
        [torch.sigmoid, torch.tanh, torch.abs],
        "1x1o|1o+2x2e|1o+1x0e|1o",
    )
    # even functions make the odd gradings even, odd functions keep them; gated: (l, p p_g | lam, t t_g)
    assert gate.irreps_out == DIrreps("2x0e|0e+2x0e|0o+1x0e|0e+1x0o|0o+1x1o|1o+2x2e|1e+1x0e|1o")
    assert gate.irreps_in == DIrreps("3x0e|0e+4x0e|0o+1x0o|0e+2x0o|0o+1x0e|1o+1x1o|1o+2x2e|1o")
    x = gate.irreps_in.randn(5, -1)
    assert gate(x).shape == (5, gate.irreps_out.dim)
    assert gate(x.reshape(5, 1, -1)).shape == (5, 1, gate.irreps_out.dim)
    errors = equivariance_errors(gate, x, gate.irreps_in, gate.irreps_out)
    assert max(errors.values()) < 1e-12, errors
    assert "DecoupledGate" in repr(gate)


def test_gate_without_gates():
    gate = DecoupledGate("2x0e|0e+1x0e|0o", [silu, torch.tanh], "", [], "")
    assert gate.irreps_out == DIrreps("2x0e|0e+1x0e|0o")
    x = gate.irreps_in.randn(4, -1)
    errors = equivariance_errors(gate, x, gate.irreps_in, gate.irreps_out)
    assert max(errors.values()) < 1e-12, errors


@pytest.mark.parametrize("case", ["lattice", "spin"])
def test_matches_te3nn_gate_in_special_cases(case):
    """With lam = 0 ((l,p|0,t) <-> (l,p,t)) or l = 0 ((0,p|lam,t) <-> (lam,p,t)) the decoupled gate computes exactly
    what T-e3nn's Gate computes (same second-moment normalization, same labels)."""

    def embed(irreps):
        if case == "lattice":
            return DIrreps([(mul, (ir.l, ir.p, 0, ir.t)) for mul, ir in o3.Irreps(irreps)])
        return DIrreps([(mul, (0, ir.p, ir.l, ir.t)) for mul, ir in o3.Irreps(irreps)])

    scalars, gates, gated = "2x0ee+2x0eo+1x0oe+1x0oo", "1x0ee+2x0eo+1x0oo", "1x1oe+2x2eo+1x1eo"
    act_scalars, act_gates = [silu, torch.tanh, torch.abs, torch.tanh], [torch.sigmoid, torch.tanh, torch.abs]
    ref = Gate(scalars, act_scalars, gates, act_gates, gated)
    gate = DecoupledGate(embed(scalars), act_scalars, embed(gates), act_gates, embed(gated))
    assert gate.irreps_out == embed(ref.irreps_out)
    parts = [torch.randn(6, o3.Irreps(irreps).dim) for irreps in (scalars, gates, gated)]
    out_ref = ref(gate_input(ref, *parts))
    out = gate(gate_input(gate, *parts))
    assert out.shape == out_ref.shape and (out - out_ref).abs().max() <= 1e-12


@pytest.mark.parametrize(
    "args, match",
    [
        (("1x0e|0o", [silu], "", [], ""), "odd under time reversal"),
        (("1x0o|0e", [silu], "", [], ""), "odd under lattice inversion"),
        (("1x0o|0o", [silu], "", [], ""), "lattice inversion .* and odd under time reversal"),
        (("", [], "1x0e|0o", [torch.sigmoid], "1x1o|1o"), r"gate block 1x0e\|0o"),
        (("1x0e|1o", [torch.tanh], "", [], ""), "only scalar blocks"),
        (("", [], "1x1o|0e", [torch.tanh], "1x1o|1o"), "only scalar blocks"),
        (("", [], "2x0e|0e", [torch.sigmoid], "1x1o|1o"), "irreps in irreps_gated"),
        (("2x0e|0e+1x0e|0o", [silu], "", [], ""), "activation functions"),
    ],
)
def test_rejects_illegal_inputs(args, match):
    with pytest.raises(ValueError, match=match):
        DecoupledGate(*args)


def test_error_message_names_the_function():
    with pytest.raises(ValueError, match="silu") as info:
        DecoupledGate("4x0e|0o", [silu], "", [], "")
    assert "even or odd" in str(info.value) and "tanh" in str(info.value)


def test_allowed_activations_on_odd_scalars():
    # odd function keeps t = -1, even function makes it +1; both are equivariant
    gate = DecoupledGate("1x0e|0o+1x0e|0o", [torch.tanh, torch.abs], "", [], "")
    assert gate.irreps_out == DIrreps("1x0e|0o+1x0e|0e")
    x = gate.irreps_in.randn(3, -1)
    errors = equivariance_errors(gate, x, gate.irreps_in, gate.irreps_out)
    assert max(errors.values()) < 1e-12, errors


def _gates():
    with_gates = DecoupledGate(
        "2x0e|0e+1x0e|0o", [silu, torch.tanh], "1x0e|0e+2x0e|0o", [torch.sigmoid, torch.tanh], "1x1o|1o+2x2e|1o"
    )
    without_gates = DecoupledGate("2x0e|0e+1x0e|0o", [silu, torch.abs], "", [], "")
    return with_gates, without_gates


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="needs torch.compile")
def test_torch_compile_fullgraph():
    """The forward reads only plain numbers (no DIrreps, no data-dependent branch): fullgraph, bit-identical."""
    for gate in _gates():
        torch._dynamo.reset()
        try:
            compiled = torch.compile(gate, backend="eager", fullgraph=True)
            for n in (3, 5):
                x = gate.irreps_in.randn(n, -1)
                assert torch.equal(compiled(x), gate(x))
        finally:
            torch._dynamo.reset()


def test_e3nn_jit_compile_traces():
    """``@compile_mode("trace")``: te3nn.util.jit.compile traces the gate (the normalized activations first), without
    TracerWarning; the trace accepts other batch sizes."""
    for gate in _gates():
        assert get_compile_mode(gate) == "trace"
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=torch.jit.TracerWarning)
            traced = jit_compile(gate, n_trace_checks=2, in_place=False)
        assert isinstance(traced, torch.jit.ScriptModule)
        x = gate.irreps_in.randn(7, -1)
        assert torch.equal(traced(x), gate(x))


def test_unpickles_gates_of_7e25011():
    """Whole-module pickles of 7e25011 lack the plain-number spans of the gate and its parts; ``__setstate__``
    rebuilds them (as ``torch.load`` does: ``object.__new__`` and ``__setstate__``)."""

    def old_style(module, drop):
        state = {k: v for k, v in module.__dict__.items() if k not in drop}
        old = type(module).__new__(type(module))
        old.__setstate__(state)
        return old

    for gate in _gates():
        old = copy.deepcopy(gate)
        old.sc = old_style(old.sc, ("_in_dim",))
        old.act_scalars = old_style(old.act_scalars, ("_spans",))
        old.act_gates = old_style(old.act_gates, ("_spans",))
        old = old_style(old, ("_has_gates", "_in_dim"))
        x = gate.irreps_in.randn(4, -1)
        assert torch.equal(old(x), gate(x))

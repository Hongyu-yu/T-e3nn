"""torch.compile and TorchScript (``te3nn.util.jit``) of the no-SOC modules, the coupling layer and the bipolar harmonics.

``torch.compile(backend="eager", fullgraph=True)`` must trace every forward without graph break and reproduce eager
bit for bit, also after a change of batch size. ``te3nn.util.jit.compile`` traces the modules (``@compile_mode("trace")``)
without TracerWarning; the traces keep the batch size and the floating dtype dynamic. The tests run in both default
dtypes of the suite (session fixture ``float_tolerance``).
"""
import warnings

import pytest
import torch

from te3nn import o3
from te3nn.nn._decoupled_gate import DecoupledGate
from te3nn.o3._bipolar import BipolarSphericalHarmonics
from te3nn.o3._decoupled import Couple, DecoupledLinear, DecoupledTensorProduct, DIrreps, FullyConnectedDecoupledTensorProduct
from te3nn.util.jit import compile as jit_compile
from te3nn.util.jit import compile_mode, get_compile_mode

requires_compile = pytest.mark.skipif(not hasattr(torch, "compile"), reason="needs torch.compile")


def assert_close(actual, expected):
    """float64: 1e-12; float32: the repository tolerance."""
    tol = dict(rtol=1e-12, atol=1e-12) if expected.dtype == torch.float64 else dict(rtol=1.3e-6, atol=1e-5)
    torch.testing.assert_close(actual, expected, **tol)


def _compiled(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="eager", fullgraph=True)


def _traced(module):
    """``te3nn.util.jit.compile`` of a copy of ``module``, TracerWarnings turned into errors."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=torch.jit.TracerWarning)
        return jit_compile(module, n_trace_checks=2, in_place=False)


def _tp(shared_weights):
    # weighted uvu and uvw paths, an unweighted uvv path with a path weight, and an output block without paths
    ins = [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 2, "uvw", True), (0, 0, 2, "uvv", False, 0.5)]
    return DecoupledTensorProduct(
        "2x0e|0e+2x1o|1o+2x0e|1o", "1x0e|1o+1x1o|0e", "2x0e|1o+2x1o|0e+1x0e|1o+1x1e|1e", ins, shared_weights=shared_weights
    )


def _case(name):
    """``(module, make_args)`` with ``make_args(batch)`` the forward arguments."""
    if name == "tp_per_sample_weights":
        tp = _tp(shared_weights=False)
        return tp, lambda n: (torch.randn(n, tp._in1_dim), torch.randn(n, tp._in2_dim), torch.randn(n, tp.weight_numel))
    if name == "tp_internal_weights":
        tp = _tp(shared_weights=True)
        return tp, lambda n: (torch.randn(n, tp._in1_dim), torch.randn(n, tp._in2_dim))
    if name == "fully_connected_tp":
        tp = FullyConnectedDecoupledTensorProduct("2x0e|0e+1x1o|1o", "1x1o|0e+1x0e|1o", "2x1o|0e+3x1o|1o+1x0e|1o")
        return tp, lambda n: (torch.randn(n, tp._in1_dim), torch.randn(n, tp._in2_dim))
    if name == "linear":
        lin = DecoupledLinear("2x0e|0e+1x0e|0o+3x1o|1o", "3x0e|0e+2x1o|1o+1x0e|0o", biases=True)
        with torch.no_grad():
            lin.bias.normal_()
        return lin, lambda n: (torch.randn(n, lin._in_dim),)
    if name == "linear_external_weights":
        lin = DecoupledLinear("2x0e|0e+3x1o|1o", "3x0e|0e+2x1o|1o", biases=True, shared_weights=False)
        return lin, lambda n: (torch.randn(n, lin._in_dim), torch.randn(n, lin.weight_numel), torch.randn(n, lin.bias_numel))
    if name == "couple":
        couple = Couple("2x1o|1o+1x2e|1o+1x0e|0e+0x1e|1e")
        return couple, lambda n: (torch.randn(n, couple._in_dim),)
    if name == "couple_truncated":
        couple = Couple("2x1o|1o+1x2e|1o", jmax=1)
        return couple, lambda n: (torch.randn(n, couple._in_dim),)
    raise ValueError(name)


CASES = [
    "tp_per_sample_weights",
    "tp_internal_weights",
    "fully_connected_tp",
    "linear",
    "linear_external_weights",
    "couple",
    "couple_truncated",
]


@requires_compile
@pytest.mark.parametrize("name", CASES)
def test_torch_compile_fullgraph_bit_identical(name):
    """The forwards read only plain numbers: no graph break (``Couple`` used to read its ``o3.Irreps``, on which
    dynamo's guards call ``len(o3.Irrep)``, which raises) and the same result as eager."""
    module, make_args = _case(name)
    try:
        compiled = _compiled(module)
        for n in (3, 5):
            args = make_args(n)
            assert torch.equal(compiled(*args), module(*args))
    finally:
        torch._dynamo.reset()


@requires_compile
def test_torch_compile_couple_inverse():
    couple = Couple("2x1o|1o+1x2e|1o+1x0e|0e")
    try:
        inverse = _compiled(couple.inverse)
        for n in (3, 5):
            y = torch.randn(n, couple._out_dim)
            assert torch.equal(inverse(y), couple.inverse(y))
        round_trip = _compiled(lambda x: couple.inverse(couple(x)))
        x = torch.randn(4, couple._in_dim)
        assert_close(round_trip(x), x)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("name", CASES)
def test_e3nn_jit_compile_traces(name):
    """``@compile_mode("trace")``: te3nn.util.jit.compile traces the module (example inputs from
    ``_make_tracing_inputs``, batch 2 and 3), equal to eager at the traced size and valid for other batch sizes (the
    trace fixes the opt_einsum contraction order of the 3- and 4-operand einsums)."""
    module, make_args = _case(name)
    assert get_compile_mode(module) == "trace"
    traced = _traced(module)
    assert isinstance(traced, torch.jit.ScriptModule)
    args = make_args(2)
    assert torch.equal(traced(*args), module(*args))
    for n in (1, 7):
        args = make_args(n)
        assert_close(traced(*args), module(*args))


def test_traced_couple_has_inverse_and_is_dtype_generic():
    """Without truncation ``inverse`` is a traced method too. The float64 buffers are cast with ``type_as``: a module
    traced in float64 (the dtype te3nn.util.jit picks from the buffers) runs float32 inputs in float32."""
    couple = Couple("2x1o|1o+1x2e|1o+1x0e|0e")
    traced = _traced(couple)
    x, y = torch.randn(6, couple._in_dim), torch.randn(6, couple._out_dim)
    assert torch.equal(traced.inverse(y), couple.inverse(y))
    for args, method in (((x,), "forward"), ((y,), "inverse")):
        out = getattr(traced, method)(*(a.float() for a in args))
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, getattr(couple, method)(*(a.float() for a in args)), rtol=1.3e-6, atol=1e-5)
    assert not hasattr(_traced(Couple("2x1o|1o", jmax=1)), "inverse")  # no inverse with truncation

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        tp = _tp(shared_weights=False)  # float32 session: weights in float32, CG bodies in float64
        traced = _traced(tp)
        args = (torch.randn(5, tp._in1_dim), torch.randn(5, tp._in2_dim), torch.randn(5, tp.weight_numel))
        out = traced(*args)
        assert out.dtype == torch.float32 and torch.equal(out, tp(*args))
    finally:
        torch.set_default_dtype(old)


# ---------------------------------------------------------------------------------------------------------------------
# a small model built from every module


def _hybrid_parts():
    """Node features (2x0e|0e + 2x0e|1o) -> DecoupledLinear -> DecoupledTensorProduct with Y(r) (x) Y(s) edge
    attributes into scalars, gates and 1o|1o -> DecoupledGate -> Couple; bipolar bond-spin attributes on the side."""
    lin = DecoupledLinear("2x0e|0e+2x0e|1o", "2x0e|0e+2x0e|1o")
    edge = DIrreps.spherical_harmonics_products(1, 1)  # 0e|0e + 0e|1o + 1o|0e + 1o|1o
    ins = [(0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True), (0, 3, 2, "uvu", True), (1, 2, 2, "uvu", True)]
    tp = DecoupledTensorProduct(lin.irreps_out, edge, "2x0e|0e+2x0e|0e+2x1o|1o", ins, shared_weights=False)
    gate = DecoupledGate("2x0e|0e", [torch.nn.functional.silu], "2x0e|0e", [torch.sigmoid], "2x1o|1o")
    assert gate.irreps_in.dim == tp.irreps_out.dim
    couple = Couple(gate.irreps_out)
    bipolar = BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1, scale_b=0.5)
    return lin, tp, gate, couple, bipolar


def _hybrid_inputs(n):
    lin, tp, _, _, _ = _hybrid_parts()
    r, s = torch.randn(n, 3), torch.randn(n, 3)
    return torch.randn(n, lin._in_dim), torch.randn(n, tp._in2_dim), torch.randn(n, tp.weight_numel), r, s


@compile_mode("script")
class _ScriptedHybrid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin, self.tp, self.gate, self.couple, self.bipolar = _hybrid_parts()
        self.soc = o3.Linear(self.couple.irreps_out, "2x0ee+1x1oo")

    def forward(self, x, y, w, r, s):
        h = self.gate(self.tp(self.lin(x), y, w))
        c = self.couple(h)
        return torch.cat([self.soc(c), self.couple.inverse(c) - h, self.bipolar(r, s)], dim=-1)


def test_e3nn_jit_compile_of_a_scripted_model():
    """A ``compile_mode("script")`` model containing every module: te3nn.util.jit.compile traces the children and
    scripts the parent (it used to fail: the modules were neither scriptable nor marked for tracing)."""
    model = _ScriptedHybrid()
    scripted = jit_compile(model, in_place=False)
    assert isinstance(scripted, torch.jit.RecursiveScriptModule)
    for n in (3, 6):
        args = _hybrid_inputs(n)
        assert_close(scripted(*args), model(*args))


@requires_compile
def test_torch_compile_fullgraph_of_a_model():
    lin, tp, gate, couple, bipolar = _hybrid_parts()

    def model(x, y, w, r, s):
        h = gate(tp(lin(x), y, w))
        c = couple(h)
        return torch.cat([c, couple.inverse(c), bipolar(r, s)], dim=-1)

    try:
        compiled = _compiled(model)
        for n in (3, 6):
            args = _hybrid_inputs(n)
            assert torch.equal(compiled(*args), model(*args))
    finally:
        torch._dynamo.reset()

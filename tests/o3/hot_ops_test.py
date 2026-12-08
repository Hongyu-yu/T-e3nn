"""Numerical, symmetry and compiler contracts for the hot equivariant operators."""

import pytest
import torch

from te3nn import nn, o3
from te3nn.o3._indexed_linear import IndexedLinear
from te3nn.o3._spherical_harmonics import spherical_harmonics_batched
from te3nn.util.jit import compile as compile_jit


TOLERANCES = {torch.float32: (1.3e-6, 1e-5), torch.float64: (1e-9, 1e-10)}


def assert_close(actual, expected):
    rtol, atol = TOLERANCES[expected.dtype]
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("normalization", ("element", "path"))
def test_grouped_linear_preserves_layout_and_derivatives(dtype, normalization):
    args = ("3x1ee + 3x1oe + 3x1eo + 3x1oo + 3x1ee + 0x1oe + 2x0ee", "2x1ee + 2x1eo + 2x1oe + 2x1oo + 4x0ee + 1x2ee")
    kws = dict(biases=True, path_normalization=normalization)
    reference = o3.Linear(*args, **kws, _optimize_einsums=False).to(dtype)
    grouped = o3.Linear(*args, **kws, grouped_gemm=True).to(dtype)
    grouped.load_state_dict(reference.state_dict(), strict=True)
    assert grouped.state_dict().keys() == reference.state_dict().keys()
    assert "bmm" in grouped._compiled_main.code
    x = torch.randn(2, 5, reference.irreps_in.dim, dtype=dtype).requires_grad_()
    expected, actual = reference(x), grouped(x)
    assert_close(actual, expected)
    for op, other in zip(
        torch.autograd.grad(actual.square().sum(), (x, grouped.weight), create_graph=True),
        torch.autograd.grad(expected.square().sum(), (x, reference.weight), create_graph=True),
    ):
        assert_close(op, other)
    assert_close(torch.jit.script(grouped)(x), expected)
    assert_close(grouped(x[:0]), expected[:0])

    # An input occupying one (p, t) sector cannot populate a different sector.
    one_sector = torch.zeros_like(x)
    slot = grouped.irreps_in.slices()[1]
    one_sector[..., slot] = x.detach()[..., slot]
    y = grouped(one_sector)
    for (_, irrep), s in zip(grouped.irreps_out[:4], grouped.irreps_out.slices()[:4]):
        if irrep != o3.Irrep("1oe"):
            assert torch.count_nonzero(y[..., s]) == 0


def test_unshared_biases_use_native_batch_shape():
    layer = o3.Linear("2x0ee + 1x1eo", "3x0ee + 1x1eo + 2x0ee", shared_weights=False, biases=True)
    x = torch.zeros(2, 5, layer.irreps_in.dim)
    weights = torch.randn(2, 5, layer.weight_numel)
    bias = torch.randn(2, 5, layer.bias_numel)
    result = layer(x, weights, bias)
    expected = torch.cat((bias[..., :3], torch.zeros(2, 5, 3), bias[..., 3:]), dim=-1)
    assert torch.equal(result, expected)
    assert torch.equal(torch.jit.script(layer)(x, weights, bias), expected)
    assert torch.equal(layer(x, weights, bias[0, 0]), expected[0, 0].expand_as(expected))


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("leading", ((2, 5), (), (2, 0)))
def test_indexed_linear_matches_fctp_and_is_deterministic(dtype, leading):
    in_irreps = "3x0ee + 2x1eo + 1x1oo + 1x2ee + 2x1eo"
    out_irreps = "2x1eo + 2x1oo + 3x0ee + 2x3eo"
    n = 4
    reference = o3.FullyConnectedTensorProduct(in_irreps, f"{n}x0ee", out_irreps, internal_weights=False).to(dtype)
    indexed = IndexedLinear(in_irreps, out_irreps, n, internal_weights=False).to(dtype)
    species = torch.randint(0, n - 1, leading)
    plan = indexed.prepare(species)
    x = torch.randn(*leading, indexed.irreps_in.dim, dtype=dtype).requires_grad_()
    w = torch.randn(reference.weight_numel, dtype=dtype).requires_grad_()
    one_hot = torch.nn.functional.one_hot(species, n).to(x)
    expected = reference(x, one_hot, w)
    packed = indexed.weight_from_fctp(w)
    actual = indexed(x, plan, packed)
    assert_close(actual, expected)
    assert torch.equal(actual, indexed(x, species.to(torch.int32), packed))
    d1 = torch.autograd.grad(actual.square().sum(), (x, w), create_graph=True)
    e1 = torch.autograd.grad(expected.square().sum(), (x, w), create_graph=True)
    params = (x, w)
    for a, b in zip(d1, e1):
        assert_close(a, b)
    if x.numel():
        for a, b in zip(
            torch.autograd.grad(sum(z.square().sum() for z in d1), params),
            torch.autograd.grad(sum(z.square().sum() for z in e1), params),
        ):
            assert_close(a, b)


def test_indexed_state_and_equivariance():
    transform = IndexedLinear("2x1oo + 2x1eo", "3x1eo + 3x1oo", 5).double()
    clone = IndexedLinear(transform.irreps_in, transform.irreps_out, 5).double()
    clone.load_state_dict(transform.state_dict(), strict=True)
    species = torch.tensor([0, 4, 0, 2, 0, 1], dtype=torch.int32)
    x = transform.irreps_in.randn(6, -1, dtype=torch.float64)
    ref = transform(x, species)
    assert torch.equal(clone(x, clone.prepare(species)), ref)
    angles = o3.rand_angles(dtype=x.dtype)
    for parity, reversal in ((0, 0), (1, 0), (0, 1), (1, 1)):
        k, kt = x.new_tensor(parity), x.new_tensor(reversal)
        r1 = transform.irreps_in.D_from_angles(*angles, k=k, kt=kt)
        r2 = transform.irreps_out.D_from_angles(*angles, k=k, kt=kt)
        assert_close(transform(x @ r1.T, species), ref @ r2.T)
    for invalid in (torch.tensor([-1]), torch.tensor([5]), torch.ones(6)):
        with pytest.raises(ValueError, match="species"):
            transform.prepare(invalid)


@pytest.mark.parametrize("species", ([0, 1, 2, 0, 2, 1], [0, 1, 0, 2, 1, 0], [0, 0, 0, 2, 0, 0]))
def test_indexed_batched_and_segmented_plans_agree(species):
    transform = IndexedLinear("3x1eo+2x0ee", "2x1eo+5x0ee", 3)
    species = torch.tensor(species)
    x = torch.randn(species.numel(), transform.irreps_in.dim, requires_grad=True)
    expected = torch.stack([transform.linear(row, transform.weight[label]) for row, label in zip(x, species)])
    output = transform(x, transform.prepare(species))
    assert_close(output, expected)
    for actual, reference in zip(
        torch.autograd.grad(output.square().sum(), (x, transform.weight)),
        torch.autograd.grad(expected.square().sum(), (x, transform.weight)),
    ):
        assert_close(actual, reference)


def _legacy_gate(gate, x):
    scalars, gates, gated = gate.sc(x)
    scalars = gate.act_scalars(scalars)
    return torch.cat((scalars, gate.mul(gated, gate.act_gates(gates))), dim=-1) if gates.shape[-1] else scalars


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("empty", (True, False))
def test_fused_gate_matches_composed_and_scripts(dtype, empty):
    gate = nn.Gate(
        "3x0ee + 2x0eo",
        [torch.nn.functional.silu, torch.tanh],
        "" if empty else "3x0oe + 2x0eo + 3x0ee",
        [] if empty else [torch.tanh, torch.abs, torch.sigmoid],
        "" if empty else "2x2oe + 2x1oo + 1x2oe + 3x1oo",
    ).to(dtype)
    x = torch.randn(2, 5, gate.irreps_in.dim, dtype=dtype).transpose(0, 1).requires_grad_()
    expected, actual = _legacy_gate(gate, x), gate(x)
    assert_close(actual, expected)
    assert_close(compile_jit(gate, in_place=False)(x), expected)
    first = torch.autograd.grad(actual.square().sum(), x, create_graph=True)[0]
    first_ref = torch.autograd.grad(expected.square().sum(), x, create_graph=True)[0]
    assert_close(first, first_ref)
    assert_close(torch.autograd.grad(first.square().sum(), x)[0], torch.autograd.grad(first_ref.square().sum(), x)[0])


def test_gate_retains_t_odd_activation_guard():
    with pytest.raises(ValueError, match="time reversal"):
        nn.Gate("", [], "3x0eo", [torch.nn.functional.silu], "3x1eo")


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("normalization", ("component", "integral", "norm"))
def test_batched_harmonics_with_broadcast_and_gradients(dtype, normalization):
    vectors = [torch.randn(7, 1, 3, dtype=dtype).requires_grad_(), torch.randn(1, 4, 3, dtype=dtype).requires_grad_()]
    opts = dict(normalize=True, normalization=normalization, parity=False, time_reversal=True)
    degrees = [2, 0, 1, 3, 1]
    sh = o3.SphericalHarmonics(degrees, **opts)
    expected = torch.stack([sh(v.expand(7, 4, 3)) for v in vectors], dim=-2)
    actual = spherical_harmonics_batched(degrees, vectors, **opts)
    assert_close(actual, expected)
    assert_close(torch.jit.script(sh)(torch.stack(torch.broadcast_tensors(*vectors), dim=-2)), expected)
    assert_close(
        spherical_harmonics_batched(degrees, torch.stack(torch.broadcast_tensors(*vectors), dim=-2), **opts), expected
    )
    for a, b in zip(
        torch.autograd.grad(actual.square().sum(), vectors), torch.autograd.grad(expected.square().sum(), vectors)
    ):
        assert_close(a, b)


@pytest.mark.skipif(
    not hasattr(torch, "compile") or not hasattr(torch, "export"), reason="requires torch.compile and torch.export"
)
def test_hot_paths_are_visible_to_compilers():
    gate = nn.Gate("3x0ee", [torch.tanh], "2x0eo", [torch.tanh], "2x1oo")
    sh = o3.SphericalHarmonics([0, 1, 2, 3], normalize=True)
    for module, x in (
        (gate, torch.randn(7, gate.irreps_in.dim)),
        (sh, torch.randn(7, 3, 3)),
    ):
        with torch.no_grad():
            eager = module(x)
            converted = torch.export.export(module, (x,), strict=True)
            assert not any(node.op == "call_module" for node in converted.graph.nodes)
            assert_close(converted.module()(x), eager)
            assert_close(torch.compile(module, fullgraph=True, backend="aot_eager")(x), eager)

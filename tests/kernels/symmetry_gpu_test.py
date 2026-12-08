"""CUDA symmetry and differentiation checks with the front end's physical irrep labels."""

import math
import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.backends.external import is_installed
from te3nn.kernels.ir import lower_tensor_product
from te3nn.nn import Activation, Gate
from te3nn.o3._bipolar import bond_spin, spin_spin
from te3nn.util.test import equivariance_error

from _problems import default_dtype, interaction_tp_spec, relerr


BACKENDS = ("codegen", "folded", "triton", "luna", "oeq")
TOLERANCES = {torch.float32: (1.3e-6, 1e-5), torch.float64: (1e-12, 1e-12)}
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device")


def _backend_available(backend):
    if backend in ("luna", "oeq") and not is_installed(backend) and os.environ.get("TE3NN_REQUIRE_SYMMETRY_ADAPTERS") != "1":
        pytest.skip(f"{backend} requires its external CUDA library")


def _graph(device, nodes=5):
    # The fifth node is isolated. Reciprocal duplicate edges preserve OEq's deterministic backward contract.
    src = torch.tensor((2, 0, 1, 3, 2, 0, 1, 2, 1, 2), device=device)
    dst = torch.tensor((0, 2, 3, 1, 0, 2, 2, 1, 2, 1), device=device)
    return Graph(src, dst, nodes)


def _spec(family):
    if family == "o3":
        edge = o3.Irreps.spherical_harmonics(2)
        features = o3.Irreps([(16, ir) for _, ir in edge])
        return interaction_tp_spec(features, edge, features)
    features = o3.Irreps("2x0ee+2x0eo+2x1oe+2x1eo")
    edge = o3.Irreps("0ee+1oe+1eo+0oo+1oo")
    return interaction_tp_spec(features, edge, o3.Irreps(list(o3.Irrep.iterator(1))))


def _random(shapes, dtype, device, seed, scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(shape, generator=gen, dtype=torch.float64) * scale).to(device, dtype) for shape in shapes)


def _chain(conv, inputs, cotangent, directions, graph):
    return _invariant_chain(lambda *args: conv(*args, graph=graph), inputs, cotangent, directions)


def _invariant_chain(function, inputs, cotangent, directions):
    # Contract the trilinear output with a covariantly transformed cotangent. Each following contraction
    # differentiates a scalar, so the derivative tensors carry precisely the irreps of their corresponding input.
    leaves = tuple(x.detach().requires_grad_(True) for x in inputs)
    out = function(*leaves)
    loss = (out * cotangent).sum()
    result = [out.detach()]
    for order in (1, 2, 3):
        grads = torch.autograd.grad(loss, leaves, create_graph=order < 3)
        result.extend(g.detach() for g in grads)
        if order < 3:
            loss = sum((grad * direction).sum() for grad, direction in zip(grads, directions[order - 1]))
    return result


def _transform(x, representation):
    return (x.double() @ representation.T.to(x.device)).to(x.dtype)


def _signed_action(irreps, matrix_values, parity, time_reversal):
    with default_dtype(torch.float64):
        matrix = torch.tensor(matrix_values, dtype=torch.float64).view(3, 3) * (-1) ** bool(parity or time_reversal)
        return irreps.D_from_matrix(matrix, parity, time_reversal)


def _assert_close(actual, expected, dtype):
    rtol, atol = TOLERANCES[dtype]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _soc_fields(conv, graph, pos, spin, weights):
    pos, spin = (tensor.detach().requires_grad_(True) for tensor in (pos, spin))
    dst, src = graph.edge_dst, graph.edge_src
    bond, moments = pos[src] - pos[dst], spin[dst]
    triple = (spin * torch.linalg.cross(spin.roll(1, 0), spin.roll(2, 0))).sum(-1, keepdim=True)
    node = torch.cat((torch.ones_like(triple).repeat(1, 2), triple.repeat(1, 2), pos.repeat(1, 2), spin.repeat(1, 2)), dim=1)
    edge = torch.cat(
        (
            torch.ones_like(triple[dst]),
            bond,
            moments,
            (bond * moments).sum(-1, keepdim=True),
            torch.linalg.cross(bond, moments),
        ),
        dim=1,
    )
    energy = conv(node, edge, weights, graph=graph).square().sum()
    force, field = torch.autograd.grad(energy, (pos, spin))
    return energy.detach(), -force, -field


def _check_soc_fields(conv, graph, weights, rotation):
    dtype, device = weights.dtype, weights.device
    pos, spin = _random(((graph.num_nodes, 3),) * 2, dtype, device, seed=536, scale=0.35)
    energy, force, field = _soc_fields(conv, graph, pos, spin, weights)
    assert force.norm() > 0 and field.norm() > 0
    rot = rotation.to(device, dtype)
    cases = (
        (pos @ rot.T, spin @ rot.T, force @ rot.T, field @ rot.T),
        (-pos, spin, -force, field),
        (pos, -spin, force, -field),
        (-pos @ rot.T, -spin @ rot.T, -force @ rot.T, -field @ rot.T),
    )
    for pos, spin, expected_force, expected_field in cases:
        actual = _soc_fields(conv, graph, pos, spin, weights)
        for got, expected in zip(actual, (energy, expected_force, expected_field)):
            _assert_close(got, expected, dtype)
            if dtype == torch.float64:
                assert relerr(got, expected) <= 1e-12


@pytest.mark.parametrize("family", ("o3", "soc"))
@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_point_group_and_first_through_third_derivatives(family, backend):
    _backend_available(backend)
    dtype = torch.get_default_dtype()
    device = torch.device("cuda")
    graph = _graph(device)
    spec = _spec(family)
    # Build the reference before converting its Wigner buffers. The external adapters independently verify their
    # GPU instance in FP64 against CPU folded before allowing the explicit calls below.
    with default_dtype(torch.float64):
        ref = o3.TensorProductConv(*spec, backend="codegen").to(device, dtype)
        conv = o3.TensorProductConv(*spec, backend=backend).to(device, dtype)
    result = conv.load_state_dict(ref.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for name, value in conv.state_dict().items():
        assert torch.equal(value, ref.state_dict()[name]), name

    irreps_in = (conv.irreps_in1, conv.irreps_in2)
    inputs = _random(
        (
            (graph.num_nodes, irreps_in[0].dim),
            (len(graph.edge_src), irreps_in[1].dim),
            (len(graph.edge_src), conv.weight_numel),
        ),
        dtype,
        device,
        seed=927,
        scale=0.35,
    )
    shapes = tuple(x.shape for x in inputs)
    directions = tuple(_random(shapes, dtype, device, seed=seed, scale=0.25) for seed in (85, 467))
    (cotangent,) = _random(((graph.num_nodes, conv.irreps_out.dim),), dtype, device, seed=663, scale=0.25)
    want = _chain(ref, inputs, cotangent, directions, graph)
    actual = _chain(conv, inputs, cotangent, directions, graph)
    assert conv.last_impl == backend, conv.fallback_reason
    if backend in ("luna", "oeq"):
        assert conv._runner.max_order == 3
    for a, b in zip(actual, want):
        _assert_close(a, b, dtype)
        if family == "soc" and dtype == torch.float64:
            assert relerr(a, b) <= 1e-12

    # Signed group generators have exact actions. Use the reference SO(3) matrix routine for a generic rotation.
    rotation = torch.tensor(((0, 0, 1), (1, 0, 0), (0, 1, 0)), dtype=torch.float64)
    identity = torch.eye(3, dtype=torch.float64)
    for rot, parity, time_reversal in ((rotation, 0, 0), (identity, 1, 0), (identity, 0, 1), (rotation, 1, 1)):
        values = tuple(rot.flatten().tolist())
        representations = [_signed_action(ir, values, parity, time_reversal) for ir in (*irreps_in, conv.irreps_out)]
        dx, dy, dout = representations

        def moved(values):
            return _transform(values[0], dx), _transform(values[1], dy), values[2]

        new = _chain(conv, moved(inputs), _transform(cotangent, dout), tuple(map(moved, directions)), graph)
        expected = [_transform(actual[0], dout)] + [item for order in range(3) for item in moved(actual[1 + 3 * order :])]
        for a, b in zip(new, expected):
            _assert_close(a, b, dtype)
            if family == "soc" and dtype == torch.float64:
                assert relerr(a, b) <= 1e-12
    with default_dtype(torch.float64):
        errors = equivariance_error(
            lambda x, y, w: conv(x, y, w, graph=graph),
            list(inputs),
            irreps_in=[*irreps_in, None],
            irreps_out=conv.irreps_out,
            do_parity=True,
            do_time_reversal=True,
            do_translation=False,
            ntrials=2,
        )
    _, atol = TOLERANCES[dtype]
    assert len(errors) == 4 and max(float(error.max()) for error in errors.values()) <= atol, errors
    if family == "soc":
        _check_soc_fields(conv, graph, inputs[2], rotation)


def _erase(irreps):
    return o3.Irreps([(mul, (ir.l, ir.p, 1)) for mul, ir in irreps])


def test_time_reversal_rules_and_negative_controls():
    dtype = torch.get_default_dtype()
    # R1: true labels must reject a path that changes T parity.
    with pytest.raises((AssertionError, ValueError)):
        o3.TensorProduct("1x1eo", "1x0ee", "1x1ee", [(0, 0, 0, "uvu", True)])

    a, b, target = map(o3.Irreps, ("1x0ee+1x0eo", "1x0ee", "1x0ee"))
    allowed = [(0, 0, 0, "uvu", True)]
    true = o3.TensorProduct(a, b, target, allowed, internal_weights=False, shared_weights=False).cuda()
    erased = o3.TensorProduct(
        _erase(a), _erase(b), _erase(target), allowed, internal_weights=False, shared_weights=False
    ).cuda()
    auto = [
        (i, j, k, "uvu", True)
        for i, (_, x) in enumerate(_erase(a))
        for j, (_, y) in enumerate(_erase(b))
        for k, (_, z) in enumerate(_erase(target))
        if z in x * y
    ]
    wrong = o3.TensorProduct(_erase(a), _erase(b), _erase(target), auto, internal_weights=False, shared_weights=False).cuda()
    assert len(auto) == 2 and len(allowed) == 1
    x = torch.tensor([[0.0, 1.0]], device="cuda", dtype=dtype)
    y = torch.ones((1, 1), device="cuda", dtype=dtype)
    weight = torch.ones((1, 1), device="cuda", dtype=dtype)
    flips = torch.tensor([1, -1], device="cuda", dtype=dtype)
    # Passing an explicit path through erasure preserves the operation; regenerating the paths does not.
    assert torch.equal(true(x, y, weight), erased(x, y, weight))
    assert torch.equal(true(x, y, weight), true(x * flips, y, weight))
    assert (wrong(x, y, weight.expand(1, 2)) - wrong(x * flips, y, weight.expand(1, 2))).abs().max() > 0.1

    # R2: simplifying erased labels would merge physically distinct channels.
    linear = o3.Linear(a, target).cuda()
    unsafe = o3.Linear(_erase(a).simplify(), target).cuda()
    assert linear.weight_numel == 1 and unsafe.weight_numel == 2
    with torch.no_grad():
        linear.weight.fill_(1.0)
        unsafe.weight.fill_(1.0)
    assert torch.equal(linear(x), linear(x * flips))
    assert (unsafe(x) - unsafe(x * flips)).abs().max() > 0.1
    assert a.simplify() == a and o3.Norm(a).irreps_out == o3.Irreps("2x0ee")
    gate = Gate(a, [torch.tanh, torch.tanh], "", [], "").cuda()
    # Gate sorts its inputs separately from outputs. Apply each side's own true T labels.
    assert gate.irreps_out == a and gate.irreps_in == a.sort().irreps
    gate_input = x[:, [1, 0]]
    in_flips = x.new_tensor([ir.t for _, ir in gate.irreps_in])
    assert torch.equal(gate(gate_input * in_flips), gate(gate_input) * flips)

    # R3: the front end knows the activation labels; permitted activations behave accordingly on CUDA.
    with pytest.raises(ValueError, match="time reversal"):
        Activation("1x0eo", [torch.nn.functional.silu])
    odd = Activation("1x0eo", [torch.tanh]).cuda()
    even = Activation("1x0eo", [torch.abs]).cuda()
    assert torch.equal(odd(-y), -odd(y)) and torch.equal(even(-y), even(y))

    # R4 is exercised with each real backend above. R5 protects canonical identities at the lowering boundary.
    ir = lower_tensor_product(true)
    flipped = o3.TensorProduct("1x0eo+1x0ee", b, "1x0eo", allowed, internal_weights=False, shared_weights=False).cuda()
    changed = lower_tensor_product(flipped)
    assert ir.key != changed.key and ir.body_keys == changed.body_keys
    assert all(torch.equal(x, y) for x, y in zip(ir.bodies, changed.bodies))


def test_bipolar_collinear_values_and_first_two_derivatives():
    dtype = torch.get_default_dtype()
    direction = torch.tensor([[0.0, 0.0, 1.0]], device="cuda")
    perpendicular = torch.tensor([[1.0, 0.0, 0.0]], device="cuda")
    records = []
    for theta in (1e-2, 1e-4, 1e-6, 0.0):
        spin = math.cos(theta) * direction + math.sin(theta) * perpendicular
        for fn in (spin_spin, bond_spin):

            def basis(x):
                degrees = (2,) if fn is spin_spin else (2, 2)
                return fn(direction, x, *degrees)[1]

            value = basis(spin)

            # Reverse-mode Jacobians use ordinary differentiable CUDA tensors. Forward AD through the scripted
            # spherical-harmonic closure fails because the TorchScript CUDA executor expects tensor storage.
            def jacobian_fn(x):
                return torch.autograd.functional.jacobian(basis, x, create_graph=True)

            jacobian = jacobian_fn(spin)
            hessian = torch.autograd.functional.jacobian(jacobian_fn, spin)
            assert all(torch.isfinite(t).all() and t.abs().max() < 20 for t in (value, jacobian, hessian))
            records.append((value, jacobian, hessian))
    for offset in (0, 1):
        exact = records[6 + offset]
        for index, theta in enumerate((1e-2, 1e-4, 1e-6)):
            assert all(
                (a - b).abs().max() <= 20 * theta + 2 * torch.finfo(dtype).eps
                for a, b in zip(records[2 * index + offset], exact)
            )


def _decoupled_conv_spec(lmax, lammax):
    edge = o3.DIrreps.spherical_harmonics_products(lmax, lammax)
    node = o3.DIrreps([(2, ir) for _, ir in edge])
    target = {ir for _, ir in node}
    out, paths = [], []
    for a, (mul, left) in enumerate(node):
        for b, (_, right) in enumerate(edge):
            for ir in left * right:
                if ir in target:
                    paths.append((a, b, len(out), "uvu", True))
                    out.append((mul, ir))
    return node, edge, o3.DIrreps(out), paths


def _expansion(edge, lattice, spin):
    return torch.cat(
        [
            torch.einsum(
                "ei,ej->eij", lattice[:, ir.l**2 : (ir.l + 1) ** 2], spin[:, ir.lam**2 : (ir.lam + 1) ** 2]
            ).flatten(1)
            for _, ir in edge
        ],
        dim=1,
    )


def _factor_action(edge, axis, rotation, inversion):
    degree_name, parity_name = ("l", "p") if axis == "lattice" else ("lam", "t")
    irreps = sorted({(getattr(ir, degree_name), getattr(ir, parity_name)) for _, ir in edge})
    return o3.Irreps([(1, (degree, parity, 1)) for degree, parity in irreps]).D_from_matrix(rotation * (-1) ** inversion)


def _decoupled_forwards(conv, folded, graph, mode):
    if mode == "expanded":
        return (lambda x, y, w: conv(x, y, w, graph=graph)), (lambda x, y, w: folded(x, y, w, graph=graph))

    def actual(x, lattice, spin, w):
        return conv(x, (lattice, spin), w, graph=graph)

    def reference(x, lattice, spin, w):
        return folded(x, _expansion(conv.irreps_in2, lattice, spin), w, graph=graph)

    return actual, reference


@pytest.mark.parametrize("mode", ("expanded", "dual"))
def test_nosoc_factorized_independent_symmetries_and_derivatives(monkeypatch, mode):
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    dtype = torch.get_default_dtype()
    graph = _graph("cuda")
    spec = _decoupled_conv_spec(1, 1)
    with default_dtype(torch.float64):
        conv = o3.TensorProductConv(*spec, backend="triton").to("cuda", dtype)
        folded = o3.TensorProductConv(*spec, backend="folded").to("cuda", dtype)
    conv.load_state_dict(folded.state_dict(), strict=True)
    actual, reference = _decoupled_forwards(conv, folded, graph, mode)
    n, e = graph.num_nodes, graph.edge_src.numel()
    edge_shapes = ((e, conv.irreps_in2.dim),) if mode == "expanded" else ((e, 4), (e, 4))
    # Expanded input is arbitrary and has no rank-one constraint.
    shapes = ((n, conv.irreps_in1.dim), *edge_shapes, (e, conv.weight_numel))
    inputs = _random(shapes, dtype, "cuda", seed=971, scale=0.4)
    directions = tuple(_random(shapes, dtype, "cuda", seed=seed, scale=0.25) for seed in (45, 67))
    (cotangent,) = _random(((n, conv.irreps_out.dim),), dtype, "cuda", seed=69, scale=0.3)
    truth = _invariant_chain(reference, inputs, cotangent, directions)
    base = _invariant_chain(actual, inputs, cotangent, directions)
    assert conv.last_impl == "triton", conv.fallback_reason
    assert conv._runner.last_nosoc_variant == "factorized" and conv._runner.last_nosoc_layout == mode
    for got, expected in zip(base, truth):
        _assert_close(got, expected, dtype)

    identity = torch.eye(3, dtype=torch.float64)
    lattice = torch.tensor(((0, 0, 1), (1, 0, 0), (0, 1, 0)), dtype=torch.float64)
    spin = torch.diag(torch.tensor((-1.0, -1, 1), dtype=torch.float64))
    for case in (
        (lattice, identity, 0, 0),
        (identity, spin, 0, 0),
        (lattice, spin, 0, 0),
        (identity, identity, 1, 0),
        (identity, identity, 0, 1),
        (lattice, spin, 1, 1),
    ):
        out_action = conv.irreps_out.D_from_matrices(*case)
        actions = [conv.irreps_in1.D_from_matrices(*case)]
        if mode == "dual":
            actions.extend(
                _factor_action(conv.irreps_in2, axis, case[i], case[i + 2]) for i, axis in enumerate(("lattice", "spin"))
            )
        else:
            actions.append(conv.irreps_in2.D_from_matrices(*case))

        def moved(tensors):
            return (*(_transform(tensor, matrix) for tensor, matrix in zip(tensors, actions)), tensors[-1])

        transformed = _invariant_chain(actual, moved(inputs), _transform(cotangent, out_action), tuple(map(moved, directions)))
        width = len(inputs)
        want = [_transform(base[0], out_action)] + [
            tensor for order in range(3) for tensor in moved(base[1 + order * width : 1 + (order + 1) * width])
        ]
        for got, expected in zip(transformed, want):
            _assert_close(got, expected, dtype)


@pytest.mark.parametrize("degenerate", ("lattice", "spin"))
def test_nosoc_degree_zero_matches_o3t_elementwise(monkeypatch, degenerate):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("FP64 elementwise degeneration bound")
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    lmax, lammax = (0, 2) if degenerate == "lattice" else (2, 0)
    a, edge, out, paths = _decoupled_conv_spec(lmax, lammax)

    def projected(irreps):
        return o3.Irreps([(mul, (ir.lam if lmax == 0 else ir.l, ir.p, ir.t)) for mul, ir in irreps])

    decoupled = o3.TensorProductConv(a, edge, out, paths, backend="triton").cuda()
    reference = o3.TensorProductConv(projected(a), projected(edge), projected(out), paths, backend="triton").cuda()
    graph = _graph("cuda")
    n, e = graph.num_nodes, graph.edge_src.numel()
    shapes = ((n, a.dim), (e, (lmax + 1) ** 2), (e, (lammax + 1) ** 2), (e, decoupled.weight_numel))
    inputs = _random(shapes, torch.float64, "cuda", seed=21, scale=0.3)
    tangents = tuple(_random(shapes, torch.float64, "cuda", seed=seed, scale=0.25) for seed in (29, 79))
    (cotangent,) = _random(((n, out.dim),), torch.float64, "cuda", seed=41, scale=0.3)

    def dual(x, lattice, spin, weight):
        return decoupled(x, (lattice, spin), weight, graph=graph)

    def o3t(x, lattice, spin, weight):
        return reference(x, _expansion(edge, lattice, spin), weight, graph=graph)

    def expanded(x, lattice, spin, weight):
        return decoupled(x, _expansion(edge, lattice, spin), weight, graph=graph)

    expected = _invariant_chain(o3t, inputs, cotangent, tangents)
    for actual in (dual, expanded):
        for got, wanted in zip(_invariant_chain(actual, inputs, cotangent, tangents), expected):
            torch.testing.assert_close(got, wanted, rtol=0, atol=1e-14)
        assert decoupled._runner.last_nosoc_variant == "factorized" and decoupled._runner.last_nosoc_layout == actual.__name__
    assert decoupled.last_impl == reference.last_impl == "triton"

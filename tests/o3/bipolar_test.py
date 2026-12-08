"""Bipolar spherical harmonics (SOC edge attributes): labels, SOC equivariance, completeness, smoothness, spin scale,
cached functional forms, torch.compile and TorchScript."""
import copy
import itertools
import math
import warnings

import pytest
import torch

from te3nn import o3
from te3nn.o3 import _bipolar
from te3nn.o3._bipolar import BipolarSphericalHarmonics, bipolar_spherical_harmonics, bond_spin, spin_spin
from te3nn.util.jit import compile as jit_compile

requires_compile = pytest.mark.skipif(not hasattr(torch, "compile"), reason="needs torch.compile")


@pytest.fixture(autouse=True)
def float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rel_err(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1.0)).item()


def soc_D(irreps, R, k_inv, k_t):
    """T-e3nn ``Irreps.D_from_angles(..., k, kt)``, evaluated on a batch of two identical rotations (``torch.matrix_exp``
    of a single small-angle matrix loses ~1e-12 in float64, the batched kernel does not)."""
    angles = o3.matrix_to_angles(torch.stack([R, R]))
    return irreps.D_from_angles(*angles, torch.tensor(float(k_inv)), torch.tensor(float(k_t)))[0]


def sh(l, v, normalize, normalization="component"):
    return o3.spherical_harmonics(l, v, normalize=normalize, normalization=normalization)


def expected_irreps(lmax_a, lmax_b, pa, pb, ta, tb, jmax=None):
    return o3.Irreps(
        [
            (1, (J, pa**l * pb**lam, ta**l * tb**lam))
            for l in range(lmax_a + 1)
            for lam in range(lmax_b + 1)
            for J in range(abs(l - lam), l + lam + 1)
            if jmax is None or J <= jmax
        ]
    )


def test_labels_and_values():
    r, s, s2 = torch.randn(7, 3), torch.randn(7, 3), torch.randn(7, 3)
    irreps, val = bond_spin(r, s, 2, 2, jmax=2)
    assert irreps == expected_irreps(2, 2, -1, 1, 1, -1, jmax=2) and val.shape == (7, irreps.dim)
    irreps, _ = spin_spin(s, s2, 2)
    assert irreps == expected_irreps(2, 2, 1, 1, -1, -1)
    # every block is the coupled product sqrt(2J+1) * w3j(l, lam, J) . (Y^l(a) (x) Y^lam(b))
    irreps, val = bipolar_spherical_harmonics(2, 3, r, s, -1, 1, 1, -1, normalize_a=True, normalize_b=False, jmax=3)
    pieces = []
    for l in range(3):
        for lam in range(4):
            for J in range(abs(l - lam), min(l + lam, 3) + 1):
                C = math.sqrt(2 * J + 1) * o3.wigner_3j(l, lam, J)
                pieces.append(torch.einsum("zm,zn,mnM->zM", sh(l, r, True), sh(lam, s, False), C))
    assert rel_err(val, torch.cat(pieces, dim=1)) < 1e-14
    # the module fixes irreps_out at construction and computes the same values
    module = BipolarSphericalHarmonics(2, 3, -1, 1, 1, -1, jmax=3)
    assert module.irreps_out == irreps and rel_err(module(r, s), val) < 1e-15
    assert "lmax_a=2" in repr(module)


def test_physical_components_match_spingnn_conventions():
    """(l, lam) = (1, 1): J = 0 and J = 1 are r.s (0oo) and r x s (1oo) for a bond and a spin, si.sj (0ee) and
    si x sj (1ee) for two spins (component normalization: sqrt(3) and 3 / sqrt(2) prefactors)."""
    r, s, s2 = torch.randn(6, 3), torch.randn(6, 3), torch.randn(6, 3)
    r_hat = r / r.norm(dim=1, keepdim=True)
    cases = [(bond_spin(r, s, 1, 1), r_hat, s, ["0ee", "1eo", "1oe", "0oo", "1oo", "2oo"])]
    cases += [(spin_spin(s, s2, 1), s, s2, ["0ee", "1eo", "1eo", "0ee", "1ee", "2ee"])]
    for (irreps, val), a, b, labels in cases:
        # order: (0,0) J0 | (0,1) J1 | (1,0) J1 | (1,1) J0, J1, J2
        assert [str(ir) for _, ir in irreps] == labels
        dot, cross = (a * b).sum(1), torch.cross(a, b, dim=1)
        assert any(torch.allclose(val[:, 7], sign * math.sqrt(3) * dot, rtol=0, atol=1e-12) for sign in (1, -1))
        assert any(torch.allclose(val[:, 8:11], sign * 3 / math.sqrt(2) * cross, rtol=0, atol=1e-12) for sign in (1, -1))


@pytest.mark.parametrize(
    "pa, pb, ta, tb, normalize_a, normalize_b, jmax",
    [
        (-1, 1, 1, -1, True, False, 2),  # bond, spin (SpinGNN)
        (1, 1, -1, -1, False, False, None),  # spin, spin
        (-1, -1, 1, 1, True, True, 1),  # two bonds
        (1, -1, -1, 1, False, True, None),  # spin, bond
    ],
)
def test_soc_equivariance(pa, pb, ta, tb, normalize_a, normalize_b, jmax):
    """Joint rotation x inversion x time reversal, checked with T-e3nn's (J, p, t) D-matrices. A vector with labels
    (1, p, t) transforms as p^k t^kt R v (e3nn's D^1(R) = R)."""
    a, b = torch.randn(5, 3), torch.randn(5, 3)

    def fn(a, b):
        return bipolar_spherical_harmonics(2, 2, a, b, pa, pb, ta, tb, normalize_a, normalize_b, jmax=jmax)

    irreps, val = fn(a, b)
    for k_inv, k_t in itertools.product((0, 1), (0, 1)):
        R = o3.rand_matrix()
        a2 = pa**k_inv * ta**k_t * a @ R.T
        b2 = pb**k_inv * tb**k_t * b @ R.T
        assert rel_err(fn(a2, b2)[1], val @ soc_D(irreps, R, k_inv, k_t).T) < 1e-12, (k_inv, k_t)


def test_completeness():
    """With all J the bipolar basis is an orthogonal transform of the products Y^l(r) Y^lam(s): per-edge norms and
    all inner products between edges agree."""
    r, s = torch.randn(9, 3), torch.randn(9, 3)
    irreps, val = bond_spin(r, s, 2, 2)
    prods = torch.cat(
        [torch.einsum("zm,zn->zmn", sh(l, r, True), sh(lam, s, False)).flatten(1) for l in range(3) for lam in range(3)],
        dim=1,
    )
    assert irreps.dim == prods.shape[1] == 81
    assert rel_err(val.norm(dim=1), prods.norm(dim=1)) < 1e-14
    assert rel_err(val @ val.T, prods @ prods.T) < 1e-13
    # truncation keeps exactly the J <= jmax blocks
    irreps2, val2 = bond_spin(r, s, 2, 2, jmax=2)
    keep = torch.cat([torch.arange(sl.start, sl.stop) for (_, ir), sl in zip(irreps, irreps.slices()) if ir.l <= 2])
    assert irreps2 == o3.Irreps([mul_ir for mul_ir in irreps if mul_ir.ir.l <= 2])
    assert rel_err(val2, val[:, keep]) < 1e-15


def test_collinear_spins_continuous_with_bounded_derivative():
    """At si || sj (collinear magnetic order) the basis is continuous and its derivative bounded: B^1_11 = 3/sqrt(2)
    si x sj -> 0 smoothly, unlike spherical harmonics of the normalised cross product."""
    si = torch.tensor([[0.0, 0.0, 1.0]])
    perp = torch.tensor([[1.0, 0.0, 0.0]])
    jacobians = []
    for theta in (1e-2, 1e-4, 1e-6, 0.0):
        sj = math.cos(theta) * si + math.sin(theta) * perp
        irreps, val = spin_spin(si, sj, 1)
        assert str(irreps[4].ir) == "1ee"  # J = 1 of (1, 1)
        assert abs(val[:, 8:11].norm().item() - 3 / math.sqrt(2) * math.sin(theta)) < 1e-14
        jac = torch.autograd.functional.jacobian(lambda v: spin_spin(si, v, 1)[1], sj)
        # derivative of the J = 1 block is the cross-product map [si]_x scaled by 3 / sqrt(2), for every angle
        assert abs(jac[0, 8:11].abs().max().item() - 3 / math.sqrt(2)) < 1e-12
        # all of lam <= 2 (Y^2(sj) is quadratic): finite, bounded
        jac = torch.autograd.functional.jacobian(lambda v: spin_spin(si, v, 2)[1], sj)
        assert torch.isfinite(jac).all() and jac.abs().max() < 20
        jacobians.append(jac)
    assert rel_err(jacobians[2], jacobians[3]) < 1e-5  # continuous derivative at theta = 0
    # bond-spin: spin parallel to the bond and vanishing spin are regular points too
    r = torch.tensor([[0.3, -0.2, 0.9]])
    for s in (2.0 * r, torch.zeros(1, 3)):
        jac = torch.autograd.functional.jacobian(lambda v: bond_spin(r, v, 2, 2)[1], s)
        assert torch.isfinite(jac).all() and jac.abs().max() < 20


def test_normalization_options_and_broadcasting():
    a, b = torch.randn(5, 3), torch.randn(5, 3)
    irreps, comp = bipolar_spherical_harmonics(1, 2, a, b, -1, 1, 1, -1, normalization="component")
    _, norm = bipolar_spherical_harmonics(1, 2, a, b, -1, 1, 1, -1, normalization="norm")
    _, integral = bipolar_spherical_harmonics(1, 2, a, b, -1, 1, 1, -1, normalization="integral")
    scale = torch.cat(
        [
            torch.full((2 * J + 1,), 1 / math.sqrt((2 * l + 1) * (2 * lam + 1)))
            for l in range(2)
            for lam in range(3)
            for J in range(abs(l - lam), l + lam + 1)
        ]
    )
    assert rel_err(norm, comp * scale) < 1e-14
    assert rel_err(integral, comp / (4 * math.pi)) < 1e-14
    # unit vectors and component normalization: unit second moment per component
    many = torch.randn(20000, 3)
    _, big = bipolar_spherical_harmonics(1, 1, many, torch.randn(20000, 3), -1, 1, 1, -1, normalize_b=True)
    assert (big.square().mean(0) - 1).abs().max() < 0.1
    # broadcasting a single b against a batch of a
    _, val = bipolar_spherical_harmonics(1, 2, a, b[0], -1, 1, 1, -1)
    assert val.shape == comp.shape and rel_err(val[0], comp[0]) < 1e-15


def test_float32_module():
    a, b = torch.randn(4, 3), torch.randn(4, 3)
    _, ref = bond_spin(a, b, 2, 2)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        module = BipolarSphericalHarmonics(2, 2, -1, 1, 1, -1)
        out = module(a.float(), b.float())
    finally:
        torch.set_default_dtype(old)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), ref, rtol=1.3e-6, atol=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(parity_a=0),
        dict(time_reversal_b=2),
        dict(normalization="foo"),
        dict(lmax_a=-1),
        dict(jmax=-1),
    ],
)
def test_invalid_arguments(kwargs):
    args = dict(lmax_a=1, lmax_b=1, parity_a=-1, parity_b=1, time_reversal_a=1, time_reversal_b=-1)
    args.update(kwargs)
    with pytest.raises(ValueError):
        BipolarSphericalHarmonics(**args)


# ---------------------------------------------------------------------------------------------------------------------
# spin scale


def block_factors(lmax_a, lmax_b, ca, cb, jmax=None):
    """``ca**l * cb**lam`` for every component, in the order of the irreps."""
    return torch.cat(
        [
            torch.full((2 * J + 1,), ca**l * cb**lam)
            for l in range(lmax_a + 1)
            for lam in range(lmax_b + 1)
            for J in range(abs(l - lam), l + lam + 1)
            if jmax is None or J <= jmax
        ]
    )


def test_spin_scale_multiplies_the_unnormalised_vectors():
    """``Y^lam(c s) = c^lam Y^lam(s)``: the scale is applied to the input (bit-identical to scaling it beforehand), the
    block (l, lam) gets ``c**lam``; ignored for a normalised vector; 1.0 is the unscaled basis."""
    r, s, s2 = torch.randn(6, 3), torch.randn(6, 3), torch.randn(6, 3)
    c = 0.37
    irreps, ref = bond_spin(r, s, 2, 2)
    irreps_c, val = bond_spin(r, s, 2, 2, spin_scale=c)
    assert irreps_c == irreps and torch.equal(val, bond_spin(r, c * s, 2, 2)[1])
    assert rel_err(val, ref * block_factors(2, 2, 1.0, c)) < 1e-14
    assert torch.equal(bond_spin(r, s, 2, 2, spin_scale=1)[1], ref)
    # two spins: both scaled, block (lam_i, lam_j) gets c**(lam_i + lam_j)
    _, val = spin_spin(s, s2, 2, jmax=3, spin_scale=c)
    assert torch.equal(val, spin_spin(c * s, c * s2, 2, jmax=3)[1])
    assert rel_err(val, spin_spin(s, s2, 2, jmax=3)[1] * block_factors(2, 2, c, c, jmax=3)) < 1e-14
    # a normalised vector ignores its factor (the direction does not change)
    _, val = bipolar_spherical_harmonics(1, 2, r, s, -1, 1, 1, -1, scale_a=5.0, scale_b=c)
    assert torch.equal(val, bond_spin(r, s, 1, 2, spin_scale=c)[1])
    # module form
    module = BipolarSphericalHarmonics(2, 2, -1, 1, 1, -1, scale_b=c)
    assert torch.equal(module(r, s), bond_spin(r, s, 2, 2, spin_scale=c)[1])
    assert (
        module.scale_b == c
        and "scale_b=0.37" in repr(module)
        and "scale" not in repr(BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1))
    )


def test_spin_scale_conditions_physical_moments():
    """Unscaled, the blocks of two spins of magnitude 5 span a factor 5**4 in RMS (lam_i = lam_j = 2); with
    ``spin_scale = 1 / 5`` they are the attributes of unit spins, every block with unit RMS."""
    u, v = torch.randn(4000, 3), torch.randn(4000, 3)
    u, v = u / u.norm(dim=1, keepdim=True), v / v.norm(dim=1, keepdim=True)
    irreps, unit = spin_spin(u, v, 2)

    def rms(val):
        return torch.stack([val[:, sl].square().mean().sqrt() for sl in irreps.slices()])

    _, big = spin_spin(5 * u, 5 * v, 2)
    _, scaled = spin_spin(5 * u, 5 * v, 2, spin_scale=0.2)
    assert rms(big).max() / rms(big).min() > 500
    assert rel_err(scaled, unit) < 1e-12
    assert (rms(scaled) - 1).abs().max() < 0.15


@pytest.mark.parametrize("scale", [0.2, 3.0])
def test_spin_scale_keeps_equivariance_and_smoothness(scale):
    r, s, s2 = torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 3)
    cases = [
        (lambda a, b: bond_spin(a, b, 2, 2, jmax=2, spin_scale=scale), (-1, 1), (1, -1)),  # bond: 1oe, spin: 1eo
        (lambda a, b: spin_spin(a, b, 2, spin_scale=scale), (1, -1), (1, -1)),
    ]
    for (fn, (pa, ta), (pb, tb)), b in zip(cases, (s, s2)):
        a = r if pa == -1 else s
        irreps, val = fn(a, b)
        for k_inv, k_t in itertools.product((0, 1), (0, 1)):
            R = o3.rand_matrix()
            moved = fn(pa**k_inv * ta**k_t * a @ R.T, pb**k_inv * tb**k_t * b @ R.T)[1]
            assert rel_err(moved, val @ soc_D(irreps, R, k_inv, k_t).T) < 1e-12, (k_inv, k_t)
    # polynomial in the spin: regular at s = 0 (only lam = 1 has a nonzero derivative there, scaled by `scale`) ...
    r1, zero = torch.tensor([[0.3, -0.2, 0.9]]), torch.zeros(1, 3)
    jac = torch.autograd.functional.jacobian(lambda v: bond_spin(r1, v, 2, 2, spin_scale=scale)[1], zero)
    jac_ref = torch.autograd.functional.jacobian(lambda v: bond_spin(r1, v, 2, 2)[1], zero)
    assert jac_ref.abs().max() > 0.1 and rel_err(jac, scale * jac_ref) < 1e-14
    # ... and at collinear spins (continuous derivative)
    si, perp = torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    jacs = [
        torch.autograd.functional.jacobian(
            lambda v: spin_spin(si, v, 2, spin_scale=scale)[1], math.cos(t) * si + math.sin(t) * perp
        )
        for t in (1e-6, 0.0)
    ]
    assert all(torch.isfinite(j).all() for j in jacs) and rel_err(jacs[0], jacs[1]) < 1e-5


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan"), True, "1", None])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="positive finite number"):
        BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1, scale_b=scale)
    with pytest.raises(ValueError, match="positive finite number"):
        bond_spin(torch.randn(2, 3), torch.randn(2, 3), 1, 1, spin_scale=scale)
    with pytest.raises(ValueError, match="positive finite number"):
        spin_spin(torch.randn(2, 3), torch.randn(2, 3), 1, spin_scale=scale)


# ---------------------------------------------------------------------------------------------------------------------
# functional forms: cache, argument order


def test_functional_forms_cache_their_module():
    """Repeated calls with the same static arguments reuse one module (no Wigner matrices rebuilt); the values are
    those of `BipolarSphericalHarmonics`."""
    _bipolar._cached_module.cache_clear()
    r, s = torch.randn(4, 3), torch.randn(4, 3)
    irreps, v1 = bond_spin(r, s, 2, 1, jmax=2)
    _, v2 = bond_spin(r, s, 2, 1, jmax=2)
    _, v3 = bipolar_spherical_harmonics(2, 1, r, s, -1, 1, 1, -1, normalize_a=True, normalize_b=False, jmax=2)
    info = _bipolar._cached_module.cache_info()
    assert (info.misses, info.hits) == (1, 2)
    module = BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1, jmax=2)
    assert irreps == module.irreps_out and torch.equal(v1, module(r, s)) and torch.equal(v2, v1) and torch.equal(v3, v1)
    bond_spin(r, s, 2, 1, jmax=2, spin_scale=0.5)  # other static arguments, other module
    spin_spin(r, s, 1)
    assert _bipolar._cached_module.cache_info().misses == 3
    # modules hold copies of the process-wide coupling matrices: modifying one changes nothing else
    with torch.no_grad():
        module._couple_1_1.zero_()
    assert torch.equal(BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1, jmax=2)(r, s), v1)
    assert torch.equal(bond_spin(r, s, 2, 1, jmax=2)[1], v1)


def test_argument_order():
    """`bipolar_spherical_harmonics` takes the degrees first, `bond_spin` / `spin_spin` the vectors first; swapping
    them is reported as such."""
    r, s = torch.randn(3, 3), torch.randn(3, 3)
    assert torch.equal(bond_spin(r, s, lmax_r=1, lmax_s=2)[1], bipolar_spherical_harmonics(1, 2, r, s, -1, 1, 1, -1)[1])
    assert torch.equal(spin_spin(r, s, lmax=1)[1], bipolar_spherical_harmonics(1, 1, r, s, 1, 1, -1, -1, False, False)[1])
    for call in (
        lambda: bond_spin(1, 2, r, s),
        lambda: spin_spin(2, r, s),
        lambda: bipolar_spherical_harmonics(r, s, 1, 1, -1, 1, 1, -1),
    ):
        with pytest.raises(ValueError, match="argument order"):
            call()


# ---------------------------------------------------------------------------------------------------------------------
# torch.compile and TorchScript


def _compiled(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="eager", fullgraph=True)


@pytest.fixture
def once(float_tolerance):
    """This file runs in float64 in both sessions of the suite: run the slow compile tests in one of them only."""
    if float_tolerance.dtype != torch.float64:
        pytest.skip("identical run in the float64 session")


@requires_compile
def test_module_torch_compile_fullgraph(once):
    module = BipolarSphericalHarmonics(2, 2, -1, 1, 1, -1, jmax=2, scale_b=0.5)
    try:
        compiled = _compiled(module)
        for n in (3, 5):
            a, b = torch.randn(n, 3), torch.randn(n, 3)
            assert torch.equal(compiled(a, b), module(a, b))
    finally:
        torch._dynamo.reset()


@requires_compile
def test_functional_forms_compile_fullgraph_with_cold_caches(once):
    """Inside torch.compile the functional forms are traced without building a module (building one there fails: the
    Wigner matrices need ``(-1j)**l`` of SymInts); the coupling matrices become graph constants. Bit-identical to
    eager, with empty caches, and the irreps may leave the compiled region."""
    _bipolar._cached_module.cache_clear()
    _bipolar._COUPLINGS.clear()

    def edge_attrs(r, s, si, sj):
        return torch.cat([bond_spin(r, s, 2, 2, jmax=2, spin_scale=0.4)[1], spin_spin(si, sj, 1)[1]], dim=1)

    try:
        compiled = _compiled(edge_attrs)
        args = [torch.randn(4, 3) for _ in range(4)]
        out = compiled(*args)
        assert _bipolar._cached_module.cache_info().currsize == 0 and len(_bipolar._COUPLINGS) > 0
        assert torch.equal(out, edge_attrs(*args))
        args = [torch.randn(6, 3) for _ in range(4)]
        assert torch.equal(compiled(*args), edge_attrs(*args))

        r, s = torch.randn(5, 3), torch.randn(5, 3)
        irreps, val = _compiled(lambda a, b: bipolar_spherical_harmonics(1, 2, a, b, -1, 1, 1, -1, jmax=2))(r, s)
        ref_irreps, ref = bipolar_spherical_harmonics(1, 2, r, s, -1, 1, 1, -1, jmax=2)
        assert irreps == ref_irreps and torch.equal(val, ref)
    finally:
        torch._dynamo.reset()


@requires_compile
def test_functional_forms_compile_with_aot_autograd(once):
    """With AOT autograd (``aot_eager``, the front end of inductor) the coupling constants of several calls in one
    graph stay distinct, and the field -dE/ds of the compiled energy matches eager."""
    _bipolar._cached_module.cache_clear()
    _bipolar._COUPLINGS.clear()

    def energy(r, s, s2):
        return bond_spin(r, s, 2, 2, jmax=2, spin_scale=0.5)[1].square().sum() + spin_spin(s, s2, 2)[1].square().sum()

    r, s, s2 = torch.randn(6, 3), torch.randn(6, 3, requires_grad=True), torch.randn(6, 3)
    try:
        torch._dynamo.reset()
        e = torch.compile(energy, backend="aot_eager", fullgraph=True)(r, s, s2)
        (field,) = torch.autograd.grad(-e, s)
        e_ref = energy(r, s, s2)
        (field_ref,) = torch.autograd.grad(-e_ref, s)
        assert rel_err(e, e_ref) < 1e-13 and rel_err(field, field_ref) < 1e-12
    finally:
        torch._dynamo.reset()


def test_e3nn_jit_compile_traces_the_module(once):
    """``@compile_mode("trace")``: te3nn.util.jit.compile scripts the SphericalHarmonics children and traces the module
    (no TracerWarning); the trace accepts other batch sizes and, traced in float64, float32 inputs."""
    module = BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1, jmax=2, scale_b=0.5)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=torch.jit.TracerWarning)
        traced = jit_compile(module, n_trace_checks=2, in_place=False)
    assert isinstance(traced, torch.jit.ScriptModule)
    a, b = torch.randn(7, 3), torch.randn(7, 3)
    assert torch.equal(traced(a, b), module(a, b))
    out = traced(a.float(), b.float())
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, module(a.float(), b.float()), rtol=1.3e-6, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# the process-wide caches cannot be poisoned by the state of the first call


def _fresh_caches():
    _bipolar._cached_module.cache_clear()
    _bipolar._COUPLINGS.clear()


def _key_bond_spin(lmax_r, lmax_s):
    return _bipolar._check_arguments(lmax_r, lmax_s, -1, 1, 1, -1, True, False, "component", None, 1.0, 1.0)


def _key_spin_spin(lmax):
    return _bipolar._check_arguments(lmax, lmax, 1, 1, -1, -1, False, False, "component", None, 1.0, 1.0)


def _assert_ordinary_caches(*keys):
    """Every cached coupling matrix and the buffers of the cached modules of ``keys`` (cache hits, not new modules):
    ordinary CPU float64 tensors."""
    tensors = list(_bipolar._COUPLINGS.values())
    assert tensors
    misses = _bipolar._cached_module.cache_info().misses
    for key in keys:
        tensors += list(_bipolar._cached_module(*key).buffers())
    assert _bipolar._cached_module.cache_info().misses == misses
    for t in tensors:
        assert type(t) is torch.Tensor and t.device.type == "cpu" and t.dtype == torch.float64 and not t.requires_grad
        assert not torch.is_inference(t)


def test_first_call_under_inference_mode_does_not_poison_the_caches():
    """A first call under ``torch.inference_mode`` (preprocessing, an evaluation pass) used to cache inference tensors:
    every later differentiable float64 call failed with "Inference tensors cannot be saved for backward"."""
    _fresh_caches()
    r, s = torch.randn(5, 3), torch.randn(5, 3)
    with torch.inference_mode():
        _, ref = bond_spin(r, s, 2, 2)
        spin_spin(r, s, 1)
    _assert_ordinary_caches(_key_bond_spin(2, 2), _key_spin_spin(1))
    s = s.clone().requires_grad_(True)
    out = bond_spin(r, s, 2, 2)[1]
    (field,) = torch.autograd.grad(out.square().sum(), s)
    assert torch.equal(out.detach(), ref) and torch.isfinite(field).all()
    (field2,) = torch.autograd.grad(spin_spin(r, s, 1)[1].square().sum(), s)  # module built under inference mode
    module = BipolarSphericalHarmonics(2, 2, -1, 1, 1, -1)  # built later from the process-wide matrices
    assert torch.equal(torch.autograd.grad(module(r, s).square().sum(), s)[0], field) and torch.isfinite(field2).all()


def test_first_call_under_a_device_context_does_not_poison_the_caches():
    """A first call inside ``with torch.device("meta")`` used to cache a module with meta buffers: every later eager
    call failed with "Cannot copy out of meta tensor"."""
    _fresh_caches()
    with torch.device("meta"):
        irreps, out = spin_spin(torch.randn(4, 3), torch.randn(4, 3), 1)
        _, out2 = bond_spin(torch.randn(4, 3), torch.randn(4, 3), 2, 1)
    assert out.device.type == "meta" and out2.device.type == "meta"
    _assert_ordinary_caches(_key_spin_spin(1), _key_bond_spin(2, 1))
    r, s = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.equal(spin_spin(r, s, 1)[1], BipolarSphericalHarmonics(1, 1, 1, 1, -1, -1, False, False)(r, s))
    assert torch.equal(bond_spin(r, s, 2, 1)[1], BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1)(r, s))
    # a module held by the caller follows the device context (standard for deferred initialisation)
    with torch.device("meta"):
        assert all(b.device.type == "meta" for b in BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1).buffers())


def test_first_call_under_fake_tensor_mode_does_not_poison_the_caches():
    fake_tensor = pytest.importorskip("torch._subclasses.fake_tensor")
    _fresh_caches()
    with fake_tensor.FakeTensorMode(allow_non_fake_inputs=True):
        _, out = bond_spin(torch.randn(4, 3), torch.randn(4, 3), 2, 1)
    assert isinstance(out, fake_tensor.FakeTensor)
    _assert_ordinary_caches(_key_bond_spin(2, 1))
    r, s = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.equal(bond_spin(r, s, 2, 1)[1], BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1)(r, s))


@requires_compile
def test_compiled_path_does_not_poison_and_is_not_poisoned(once):
    """The compiled path takes its constants from the same cache: after an inference-mode first call, a compiled
    energy is differentiable (it used to fail); traced first under inference mode or in a meta device context, the
    constants are ordinary too."""

    def energy(r, s):
        return bond_spin(r, s, 1, 1)[1].square().sum()

    r, s = torch.randn(5, 3), torch.randn(5, 3)
    try:
        _fresh_caches()
        with torch.inference_mode():
            spin_spin(r, s, 1)
        torch._dynamo.reset()
        compiled = torch.compile(energy, backend="aot_eager", fullgraph=True)
        s1 = s.clone().requires_grad_(True)
        (field,) = torch.autograd.grad(compiled(r, s1), s1)
        (field_ref,) = torch.autograd.grad(energy(r, s1), s1)
        assert rel_err(field, field_ref) < 1e-12

        for context in (torch.inference_mode, lambda: torch.device("meta")):
            _fresh_caches()
            torch._dynamo.reset()
            compiled = torch.compile(lambda a, b: bond_spin(a, b, 1, 2)[1], backend="eager", fullgraph=True)
            with context():
                compiled(torch.randn(4, 3), torch.randn(4, 3))  # traced first here: the constants are built now
            _assert_ordinary_caches()
            s1 = s.clone().requires_grad_(True)
            out = compiled(r, s1)
            assert torch.equal(out, bond_spin(r, s1, 1, 2)[1])
            assert torch.isfinite(torch.autograd.grad(out.square().sum(), s1)[0]).all()
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not hasattr(torch, "export"), reason="needs torch.export")
def test_export_with_cold_caches(once):
    """Non-strict export with empty caches used to build the matrices under export's fake mode and fail."""

    class EdgeAttrs(torch.nn.Module):
        def forward(self, r, s):
            return bond_spin(r, s, 1, 1, spin_scale=0.5)[1]

    r, s = torch.randn(4, 3), torch.randn(4, 3)
    for strict in (False, True):
        _fresh_caches()
        exported = torch.export.export(EdgeAttrs(), (r, s), strict=strict)
        assert torch.equal(exported.module()(r, s), EdgeAttrs()(r, s))
        _assert_ordinary_caches()


def test_unpickles_modules_of_7e25011():
    """A whole-module pickle of 7e25011 has no scale attributes; unpickling (``__setstate__``) restores the unscaled
    module."""
    module = BipolarSphericalHarmonics(2, 1, -1, 1, 1, -1, jmax=2)
    state = {
        k: v for k, v in copy.deepcopy(module).__dict__.items() if k not in ("scale_a", "scale_b", "_factor_a", "_factor_b")
    }
    old = BipolarSphericalHarmonics.__new__(BipolarSphericalHarmonics)
    old.__setstate__(state)
    r, s = torch.randn(4, 3), torch.randn(4, 3)
    assert torch.equal(old(r, s), module(r, s)) and old.scale_b == 1.0


def test_zero_size_batch():
    """A graph without edges: every entry point returns an empty ``[0, dim]`` tensor (like `o3.spherical_harmonics`)."""
    empty = torch.zeros(0, 3)
    irreps, values = bond_spin(empty, empty, 2, 2, jmax=2)
    assert values.shape == (0, irreps.dim)
    irreps, values = spin_spin(empty, empty, 1)
    assert values.shape == (0, irreps.dim)
    module = BipolarSphericalHarmonics(1, 2, -1, 1, 1, -1)
    assert module(empty, empty).shape == (0, module.irreps_out.dim)
    irreps, values = bipolar_spherical_harmonics(1, 1, empty, empty, -1, 1, 1, -1)
    assert values.shape == (0, irreps.dim)
    # batch dimensions other than the last one may be empty too
    assert module(torch.zeros(2, 0, 3), torch.zeros(2, 0, 3)).shape == (2, 0, module.irreps_out.dim)

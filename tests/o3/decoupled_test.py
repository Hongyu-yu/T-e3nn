"""Decoupled (no-SOC) representations of O(3)_lattice x O(3)_spin: DIrrep/DIrreps, CG bodies, tensor products,
Linear and the SOC coupling layer.

Exact comparisons run in float64: the default dtype is set to float64 before any module is built (T-e3nn builds its
Wigner buffers in the construction-time default dtype) and restored afterwards.
"""
import copy
import itertools
import math

import pytest
import torch

from te3nn import o3
from te3nn.o3 import _decoupled, _wigner
from te3nn.o3._decoupled import (
    Couple,
    DecoupledLinear,
    DecoupledTensorProduct,
    DIrrep,
    DIrreps,
    FullyConnectedDecoupledTensorProduct,
    decoupled_body_key,
    decoupled_clebsch_gordan,
)

MODES = ("uvw", "uvu", "uvv", "uuw", "uuu")


@pytest.fixture(autouse=True)
def float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rel_err(a, b):
    """Max abs difference relative to max(1, max|b|)."""
    return ((a - b).abs().max() / b.abs().max().clamp_min(1.0)).item()


def abs_err(a, b):
    """Element-wise max abs difference (shapes must agree)."""
    assert a.shape == b.shape
    return (a - b).abs().max().item()


def lattice_only(irreps):
    """T-e3nn (l, p, t) -> (l, p | 0, t)."""
    return DIrreps([(mul, (ir.l, ir.p, 0, ir.t)) for mul, ir in o3.Irreps(irreps)])


def spin_only(irreps):
    """T-e3nn (lam, p, t) -> (0, p | lam, t)."""
    return DIrreps([(mul, (0, ir.p, ir.l, ir.t)) for mul, ir in o3.Irreps(irreps)])


EMBED = {"lattice": lattice_only, "spin": spin_only}


def soc_D(irreps, R, k_inv, k_t):
    """T-e3nn ``Irreps.D_from_angles(..., k, kt)`` of the SOC group.

    Evaluated on a batch of two identical rotations: ``torch.matrix_exp`` of a single small-angle matrix loses ~1e-12
    in float64 (the batched kernel does not), which would swamp the 1e-12 comparisons below.
    """
    angles = o3.matrix_to_angles(torch.stack([R, R]))
    return irreps.D_from_angles(*angles, torch.tensor(float(k_inv)), torch.tensor(float(k_t)))[0]


def equivariance_errors(fn, args, irreps_in, irreps_out, ntrials=2):
    """Max error of ``fn(D x)`` against ``D fn(x)`` for independent random (R_lattice, R_spin), per (k_inv, k_t).

    ``irreps_in`` entries are `DIrreps` or ``None`` (argument not transformed, e.g. invariant weights).
    """
    out = fn(*args)
    errors = {}
    for k_inv, k_t in itertools.product((0, 1), (0, 1)):
        worst = 0.0
        for _ in range(ntrials):
            R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
            moved = [a if ir is None else a @ ir.D_from_matrices(R_l, R_s, k_inv, k_t).T for a, ir in zip(args, irreps_in)]
            expected = out @ irreps_out.D_from_matrices(R_l, R_s, k_inv, k_t).T
            worst = max(worst, rel_err(fn(*moved), expected))
        errors[(k_inv, k_t)] = worst
    return errors


def mode_allowed(mode, m1, m2, m3):
    return {"uvw": True, "uvu": m1 == m3, "uvv": m2 == m3, "uuw": m1 == m2, "uuu": m1 == m2 == m3}[mode]


def mixed_instructions(in1, in2, out, modes=MODES):
    """Deterministic path table cycling through the modes allowed by the multiplicities, with some unweighted paths
    and some explicit path weights. Works for `o3.Irreps` and `DIrreps` alike."""
    ins = []
    for i1, (m1, ir1) in enumerate(in1):
        for i2, (m2, ir2) in enumerate(in2):
            for i3, (m3, ir3) in enumerate(out):
                if ir3 not in ir1 * ir2:
                    continue
                allowed = [mode for mode in modes if mode_allowed(mode, m1, m2, m3)]
                if not allowed:
                    continue
                n = len(ins)
                mode = allowed[n % len(allowed)]
                has_weight = mode in ("uvw", "uuw") or n % 3 != 1
                if n % 4 == 3:
                    ins.append((i1, i2, i3, mode, has_weight, 0.5 + n % 3))
                else:
                    ins.append((i1, i2, i3, mode, has_weight))
    return ins


# ---------------------------------------------------------------------------------------------------------------------
# DIrrep / DIrreps


def test_dirrep_parse_and_dim():
    ir = DIrrep("1o|1o")
    assert ir == (1, -1, 1, -1) and (ir.l, ir.p, ir.lam, ir.t) == (1, -1, 1, -1)
    assert ir.dim == 9 and DIrrep("2e|1o").dim == 15 and DIrrep("0e|0e").dim == 1
    assert DIrrep(ir) is ir
    assert DIrrep((2, 1, 1, -1)) == DIrrep(2, 1, 1, -1) == DIrrep(" 2e | 1o ")
    assert DIrrep("1y|2y") == DIrrep(1, -1, 2, 1)
    assert DIrrep("0e|0e").is_scalar() and not DIrrep("0e|0o").is_scalar() and not DIrrep("0o|0e").is_scalar()
    for l, p, lam, t in itertools.product(range(3), (1, -1), range(3), (1, -1)):
        ir = DIrrep(l, p, lam, t)
        assert DIrrep(str(ir)) == ir and DIrrep(repr(ir)) == ir
        assert ir.dim == (2 * l + 1) * (2 * lam + 1)
    assert {DIrrep("1o|1o"): 1}[DIrrep(1, -1, 1, -1)] == 1  # hashable, equal to its tuple form


@pytest.mark.parametrize("bad", ["1o", "1o|", "|1o", "1x|1o", "-1o|0e", "1o|1q", "1.5o|0e", "", "1oe|1o", "1o|1o|1o"])
def test_dirrep_rejects_bad_strings(bad):
    with pytest.raises(ValueError):
        DIrrep(bad)


@pytest.mark.parametrize(
    "args", [(1, 0, 1, 1), (1, 1, 1, 2), (-1, 1, 0, 1), (1.0, 1, 0, 1), (1, 1, -2, 1), (1, 1, 1), (o3.Irrep("1o"),)]
)
def test_dirrep_rejects_bad_values(args):
    with pytest.raises(ValueError):
        DIrrep(*args)


def test_dirrep_is_a_plain_tuple():
    """Documented differences from o3.Irrep: len / in / count / index act on the four numbers, equal to the plain tuple
    (never to an o3.Irrep), own order between DIrrep (natural parities first; plain tuple order against other types),
    unlike o3.Irrep's tuple order (odd first)."""
    ir = DIrrep("1o|2e")
    assert len(ir) == 4 and tuple(ir) == (1, -1, 2, 1) and 2 in ir and ir.count(1) == 2 and ir.index(2) == 2
    assert ir == (1, -1, 2, 1) and hash(ir) == hash((1, -1, 2, 1)) and DIrrep("1o|0e") != o3.Irrep("1oe")
    with pytest.raises(NotImplementedError):
        len(o3.Irrep("1oe"))
    assert sorted([DIrrep("0o|0e"), DIrrep("0e|0e")]) == [DIrrep("0e|0e"), DIrrep("0o|0e")]  # natural parity first
    assert (0, -1, 0, 1) < DIrrep("0e|0e") and not DIrrep("0e|0e") < (0, -1, 0, 1)  # vs a tuple: tuple order
    assert o3.Irreps("1x0ee+1x0oe").sort().irreps == o3.Irreps("1x0oe+1x0ee")  # o3: odd first
    assert DIrreps("") == o3.Irreps("") and DIrreps("1x0e|0e") != o3.Irreps("1x0ee")


def test_dirreps_parse_dim_slices():
    irreps = DIrreps("16x1o|1o + 8x0e|0e + 2x2e|1o")
    assert irreps.dim == 16 * 9 + 8 + 2 * 15 and irreps.num_irreps == 26
    assert str(irreps) == "16x1o|1o+8x0e|0e+2x2e|1o" and DIrreps(str(irreps)) == irreps
    assert irreps.slices() == [slice(0, 144), slice(144, 152), slice(152, 182)]
    assert [(mul_ir.mul, mul_ir.ir, mul_ir.dim) for mul_ir in irreps] == [
        (16, DIrrep("1o|1o"), 144),
        (8, DIrrep("0e|0e"), 8),
        (2, DIrrep("2e|1o"), 30),
    ]
    assert irreps.lmax == 2 and irreps.lammax == 1
    assert irreps.ls == [1] * 16 + [0] * 8 + [2] * 2 and irreps.lams == [1] * 16 + [0] * 8 + [1] * 2
    assert DIrreps([(16, (1, -1, 1, -1)), (8, "0e|0e"), (2, DIrrep(2, 1, 1, -1))]) == irreps
    assert DIrreps(DIrrep("1o|1o")) == DIrreps("1x1o|1o") == 1 * DIrrep("1o|1o") == DIrreps(["1o|1o"])
    assert DIrreps("") == DIrreps() and DIrreps().dim == 0 and len(DIrreps()) == 0
    assert DIrreps("1x0e|0e") + "2x1o|1o" == DIrreps("1x0e|0e+2x1o|1o")
    assert DIrrep("0e|0e") + DIrrep("1o|1o") == DIrreps("0e|0e+1o|1o")
    assert DIrreps("1x0e|0e") * 2 == 2 * DIrreps("1x0e|0e") == DIrreps("1x0e|0e+1x0e|0e")
    assert isinstance(irreps[1:], DIrreps) and irreps[1:] == DIrreps("8x0e|0e+2x2e|1o")
    assert "1o|1o" in irreps and DIrrep("1o|1e") not in irreps
    assert DIrreps("2x1o|1o+0e|0e+3x1o|1o").count("1o|1o") == 5
    x = DIrreps("3x1o|1o+2x2e|1o").randn(4, -1, normalization="norm")
    assert x.shape == (4, 57)
    assert torch.allclose(x[:, :27].reshape(4, 3, 9).norm(dim=-1), torch.ones(4, 3))
    with pytest.raises(NotImplementedError):
        DIrreps("1o|1o") * DIrreps("1o|1o")


@pytest.mark.parametrize("bad", ["2x1o", "x1o|1o", "-1x0e|0e", "1x0e|0e+", "2x1oe", [(1, (1, -1, 1))], [(1, -1, 1, -1)]])
def test_dirreps_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        DIrreps(bad)


def test_selection_rule():
    out = list(DIrrep("1o|1o") * DIrrep("1o|1o"))
    assert out == [DIrrep(l, 1, lam, 1) for l in range(3) for lam in range(3)]  # l major
    out = list(DIrrep("2e|1o") * DIrrep("1o|2e"))
    assert out == [DIrrep(l, -1, lam, -1) for l in (1, 2, 3) for lam in (1, 2, 3)]
    assert list(DIrrep("0e|1o") * DIrrep("1o|0e")) == [DIrrep("1o|1o")]
    assert DIrrep("1o|1e") not in DIrrep("0e|1o") * DIrrep("1o|0e")  # time reversal: t3 = t1 t2
    assert DIrrep("1e|1o") not in DIrrep("0e|1o") * DIrrep("1o|0e")  # parity: p3 = p1 p2
    # each factor follows the O(3) rule of T-e3nn
    for a, b in itertools.product(o3.Irrep.iterator(2), repeat=2):
        assert [(ir.l, ir.p, ir.t) for ir in DIrrep(a.l, a.p, 0, a.t) * DIrrep(b.l, b.p, 0, b.t)] == list(a * b)
        assert [(ir.lam, ir.p, ir.t) for ir in DIrrep(0, a.p, a.l, a.t) * DIrrep(0, b.p, b.l, b.t)] == list(a * b)


def test_sort_order_natural_parity_first():
    expected = [
        "0e|0e",
        "0e|0o",
        "0o|0e",
        "0o|0o",
        "0e|1o",
        "0e|1e",
        "0o|1o",
        "1o|0e",
        "1e|0e",
        "1o|1o",
        "1o|1e",
        "1e|1o",
        "2e|0e",
        "2o|0o",
    ]
    irs = [DIrrep(s) for s in expected]
    shuffled = [irs[i] for i in (5, 0, 13, 2, 9, 7, 11, 1, 3, 12, 4, 10, 6, 8)]
    assert sorted(shuffled) == irs
    assert DIrrep("0e|0e") < DIrrep("0e|0o") <= DIrrep("0e|0o") and DIrrep("2e|0e") > DIrrep("1e|1o") >= DIrrep("1e|1o")


def test_sort_and_simplify_semantics():
    irreps = DIrreps("1x1o|1o+2x0e|0e+1x0e|1o+3x0e|0e+1x0o|0e")
    s = irreps.sort()
    assert s.irreps == DIrreps("2x0e|0e+3x0e|0e+1x0o|0e+1x0e|1o+1x1o|1o")  # stable for equal irreps
    assert all(s.irreps[s.p[i]] == irreps[i] for i in range(len(irreps)))
    assert all(irreps[s.inv[j]] == s.irreps[j] for j in range(len(irreps)))
    assert s.irreps.simplify() == DIrreps("5x0e|0e+1x0o|0e+1x0e|1o+1x1o|1o")
    # same permutation conventions as e3nn when both orders agree (distinct l, natural parities)
    o3_irreps = o3.Irreps("1x2ee+1x0ee+1x1oe+2x0ee")
    assert tuple(lattice_only(o3_irreps).sort()[1:]) == tuple(o3_irreps.sort()[1:])
    # simplify: same semantics as e3nn (merge neighbours only, drop zero multiplicities)
    for text in ("1x1oe+1x1oe+0x0ee+1x1oe", "1x1oe+1x0ee+1x1oe", "0x0ee+2x1oe+0x2ee", "3x0eo+0x0eo+1x0eo"):
        assert lattice_only(text).simplify() == lattice_only(o3.Irreps(text).simplify())
        assert spin_only(text).simplify() == spin_only(o3.Irreps(text).simplify())
    assert DIrreps("0x0e|0e+2x1o|1o+0x2e|2e").remove_zero_multiplicities() == DIrreps("2x1o|1o")


# ---------------------------------------------------------------------------------------------------------------------
# D matrices


def test_D_from_matrices_layout_and_signs():
    R, S = o3.rand_matrix(), o3.rand_matrix()
    eye = torch.eye(3)
    ir = DIrrep("1o|1o")  # D^1(R) = R in e3nn's basis
    assert rel_err(ir.D_from_matrices(R, eye), torch.kron(R, eye)) < 1e-14  # lattice index major
    assert rel_err(ir.D_from_matrices(eye, S), torch.kron(eye, S)) < 1e-14
    assert rel_err(ir.D_from_matrices(R, S), torch.kron(R, S)) < 1e-14
    for l, p, lam, t in [(1, -1, 1, -1), (2, 1, 1, -1), (0, -1, 2, 1), (2, -1, 0, -1)]:
        ir = DIrrep(l, p, lam, t)
        identity = torch.eye(ir.dim)
        for k_inv, k_t in itertools.product((0, 1), (0, 1)):
            sign = p**k_inv * t**k_t
            assert torch.allclose(ir.D_from_matrices(eye, eye, k_inv, k_t), sign * identity, atol=1e-14)
            assert torch.equal(
                ir.D_from_matrices(R, S, torch.tensor(k_inv), torch.tensor(k_t)), ir.D_from_matrices(R, S, k_inv, k_t)
            )
    # representation of the product group, orthogonal
    irreps = DIrreps("2x0e|0e+1x1o|1o+1x2e|1o+1x1e|2o")
    R1, R2, S1, S2 = o3.rand_matrix(4)
    D = irreps.D_from_matrices(R1 @ R2, S1 @ S2, 1, 1)
    assert rel_err(D, irreps.D_from_matrices(R1, S1, 1, 0) @ irreps.D_from_matrices(R2, S2, 0, 1)) < 1e-13
    assert rel_err(D @ D.T, torch.eye(irreps.dim)) < 1e-13
    # batched rotations and parities
    Rb, Sb = o3.rand_matrix(3), o3.rand_matrix(3)
    kb = torch.tensor([0.0, 1.0, 1.0])
    Db = irreps.D_from_matrices(Rb, Sb, kb, 1 - kb)
    assert Db.shape == (3, irreps.dim, irreps.dim)
    for i in range(3):
        assert rel_err(Db[i], irreps.D_from_matrices(Rb[i], Sb[i], int(kb[i]), int(1 - kb[i]))) < 1e-14
    assert DIrreps("").D_from_matrices(R, S).shape == (0, 0)
    with pytest.raises(ValueError):
        ir.D_from_matrices(-R, S)  # improper: use k_inv instead


@pytest.mark.parametrize("case", ["lattice", "spin"])
def test_D_matches_te3nn_in_special_cases(case):
    """(l, p | 0, t) transforms like T-e3nn's (l, p, t) under R_lattice, and (0, p | lam, t) like (lam, p, t) under
    R_spin: the labels follow T-e3nn's ``D_from_angles(k, kt)`` conventions."""
    irreps = o3.Irreps([(1, ir) for ir in o3.Irrep.iterator(3)])
    dirreps = EMBED[case](irreps)
    for k_inv, k_t in itertools.product((0, 1), (0, 1)):
        R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
        expected = soc_D(irreps, R_l if case == "lattice" else R_s, k_inv, k_t)
        assert rel_err(dirreps.D_from_matrices(R_l, R_s, k_inv, k_t), expected) < 1e-13


# ---------------------------------------------------------------------------------------------------------------------
# CG body


def test_decoupled_clebsch_gordan():
    cases = [
        ("1o|1o", "1o|0e", "0e|1o"),
        ("2e|2e", "1o|1o", "1o|2o"),
        ("1e|2o", "2o|1e", "3e|2e"),
        ("0e|1o", "0e|1o", "0e|0e"),
    ]
    for a, b, c in cases:
        ir1, ir2, ir3 = DIrrep(a), DIrrep(b), DIrrep(c)
        C = decoupled_clebsch_gordan(ir1, ir2, ir3)
        assert C.dtype == torch.float64 and C.shape == (ir1.dim, ir2.dim, ir3.dim)
        c_l = o3.wigner_3j(ir1.l, ir2.l, ir3.l)
        c_s = o3.wigner_3j(ir1.lam, ir2.lam, ir3.lam)
        kron = torch.einsum("ikm,jln->ijklmn", c_l, c_s).reshape(C.shape)  # lattice index major in every slot
        assert torch.equal(C, kron)
        assert abs(C.norm().item() - 1) < 1e-14
        # intertwiner of O(3) x O(3): invariant under independent rotations of lattice and spins
        R, S = o3.rand_matrix(), o3.rand_matrix()
        D1, D2, D3 = (ir.D_from_matrices(R, S) for ir in (ir1, ir2, ir3))
        assert rel_err(torch.einsum("ijk,ia,jb,kc->abc", C, D1, D2, D3), C) < 1e-13
        assert decoupled_body_key(a, b, c) == ("o3xo3", (ir1.l, ir2.l, ir3.l), (ir1.lam, ir2.lam, ir3.lam))
    # special cases reduce to e3nn's wigner_3j
    assert torch.equal(decoupled_clebsch_gordan("1o|0e", "2e|0o", "3o|0o"), o3.wigner_3j(1, 2, 3))
    assert torch.equal(decoupled_clebsch_gordan("0e|1o", "0o|2e", "0o|3o"), o3.wigner_3j(1, 2, 3))
    # p, t are labels only: same key <=> same body
    k1 = decoupled_body_key("1o|1o", "1o|1o", "2e|0e")
    assert k1 == decoupled_body_key("1e|1e", "1o|1e", "2o|0o")
    assert torch.equal(
        decoupled_clebsch_gordan("1o|1o", "1o|1o", "2e|0e"), decoupled_clebsch_gordan("1e|1e", "1o|1e", "2o|0o")
    )
    assert k1 != decoupled_body_key("1o|1o", "1o|1o", "0e|2e")
    # a fresh copy of the cached value
    C = decoupled_clebsch_gordan("1o|1o", "1o|0e", "0e|1o")
    C.zero_()
    assert decoupled_clebsch_gordan("1o|1o", "1o|0e", "0e|1o").abs().max() > 0
    with pytest.raises(ValueError):
        decoupled_clebsch_gordan("1o|1o", "1o|0e", "3e|1o")  # lattice triangle
    with pytest.raises(ValueError):
        decoupled_clebsch_gordan("1o|1o", "1o|0e", "0e|2o")  # spin triangle


def sh(l, v, normalize):
    return o3.spherical_harmonics(l, v, normalize=normalize, normalization="component")


def edge_attrs(irreps, r, s):
    """Y^l(r_hat) (x) Y^lam(s) for every block of ``irreps`` (bond normalised, spin not)."""
    return torch.cat([torch.einsum("bi,bj->bij", sh(ir.l, r, True), sh(ir.lam, s, False)).flatten(1) for _, ir in irreps], 1)


def test_spherical_harmonics_products_labels():
    irreps = DIrreps.spherical_harmonics_products(2, 2)
    assert irreps == DIrreps([(1, (l, (-1) ** l, lam, (-1) ** lam)) for l in range(3) for lam in range(3)])
    r, s = torch.randn(5, 3), torch.randn(5, 3)
    y = edge_attrs(irreps, r, s)
    R, S = o3.rand_matrix(), o3.rand_matrix()
    assert rel_err(edge_attrs(irreps, r @ R.T, s @ S.T), y @ irreps.D_from_matrices(R, S).T) < 1e-13
    eye = torch.eye(3)
    assert rel_err(edge_attrs(irreps, -r, s), y @ irreps.D_from_matrices(eye, eye, 1, 0).T) < 1e-14  # r -> -r
    assert rel_err(edge_attrs(irreps, r, -s), y @ irreps.D_from_matrices(eye, eye, 0, 1).T) < 1e-14  # s -> -s (T)
    assert DIrreps.spherical_harmonics_products(1, 1, p=1, t=1) == DIrreps("0e|0e+0e|1e+1e|0e+1e|1e")


# ---------------------------------------------------------------------------------------------------------------------
# DecoupledTensorProduct


def full_paths(in1, in2, mode, lmax=2, lammax=2, mul_out=2):
    """Every allowed path into one output block per distinct DIrrep (paths accumulate)."""
    pairs = [
        (a, b) for a, (m1, _) in enumerate(in1) for b, (m2, _) in enumerate(in2) if mode not in ("uuw", "uuu") or m1 == m2
    ]
    out = sorted({ir3 for a, b in pairs for ir3 in in1[a].ir * in2[b].ir if ir3.l <= lmax and ir3.lam <= lammax})
    out = DIrreps([(mul_out, ir) for ir in out])
    ins = []
    for a, b in pairs:
        for k, (_, ir3) in enumerate(out):
            if ir3 in in1[a].ir * in2[b].ir:
                has_weight = mode in ("uvw", "uuw") or len(ins) % 2 == 0
                ins.append((a, b, k, mode, has_weight))
    return out, ins


@pytest.mark.parametrize("mode", MODES)
def test_tp_equivariance_independent_rotations(mode):
    in1 = DIrreps("2x0e|0e+2x1o|1o+2x0e|1o+2x2e|1o")
    in2 = DIrreps("2x1o|0e+2x0e|1o+2x1o|1o+2x0e|2e")
    out, ins = full_paths(in1, in2, mode)
    tp = DecoupledTensorProduct(in1, in2, out, ins, shared_weights=False)
    assert {i.connection_mode for i in tp.instructions} == {mode} and len(tp.instructions) > 20
    x1, x2, w = in1.randn(3, -1), in2.randn(3, -1), torch.randn(3, tp.weight_numel)
    errors = equivariance_errors(tp, [x1, x2, w], [in1, in2, None], out)
    assert max(errors.values()) < 1e-12, errors


def test_tp_matches_naive_kron_reference():
    """Independent re-implementation of the uvu convolution path: kron(w3j, w3j) body, component/element normalization
    sqrt(dim_out / sum(mul_in2)), both lattice and spin degrees nontrivial."""
    in1 = DIrreps("2x0e|0e+2x1o|1o+2x0e|2e+2x2e|1o")
    in2 = DIrreps.spherical_harmonics_products(2, 2)
    out, ins = [], []
    for a, (m1, ir1) in enumerate(in1):
        for b, (_, ir2) in enumerate(in2):
            for ir3 in ir1 * ir2:
                if ir3.l <= 2 and ir3.lam <= 2:
                    ins.append((a, b, len(out), "uvu", True))
                    out.append((m1, ir3))
    out = DIrreps(out)
    tp = DecoupledTensorProduct(in1, in2, out, ins, shared_weights=False, internal_weights=False)
    B = 4
    x1, x2, w = in1.randn(B, -1), in2.randn(B, -1), torch.randn(B, tp.weight_numel)

    fan_in = {}
    for _, b, k, _, _ in ins:
        fan_in[k] = fan_in.get(k, 0) + in2[b].mul
    s1, s2, so = in1.slices(), in2.slices(), out.slices()
    expected = torch.zeros(B, out.dim)
    offset = 0
    for (a, b, k, _, _), ins_tp in zip(ins, tp.instructions):
        (m1, ir1), (m2, ir2), (_, ir3) = in1[a], in2[b], out[k]
        weight = math.sqrt(ir3.dim / fan_in[k])
        assert abs(ins_tp.path_weight - weight) < 1e-15
        C = torch.einsum(
            "ikm,jln->ijklmn", o3.wigner_3j(ir1.l, ir2.l, ir3.l), o3.wigner_3j(ir1.lam, ir2.lam, ir3.lam)
        ).reshape(ir1.dim, ir2.dim, ir3.dim)
        wb = w[:, offset : offset + m1 * m2].reshape(B, m1, m2)
        offset += m1 * m2
        xa, yb = x1[:, s1[a]].reshape(B, m1, -1), x2[:, s2[b]].reshape(B, m2, -1)
        expected[:, so[k]] += weight * torch.einsum("buv,bui,bvj,ijk->buk", wb, xa, yb, C).reshape(B, -1)
    assert tp.weight_numel == offset
    assert rel_err(tp(x1, x2, w), expected) < 1e-13


SPECIAL_IN1 = o3.Irreps("2x0ee+2x1oe+3x1eo+2x2oo")
SPECIAL_IN2 = o3.Irreps("2x0ee+3x1oe+2x1eo+3x2ee")
SPECIAL_OUT = o3.Irreps("2x0ee+3x0oo+2x1oe+3x1eo+2x1ee+3x2oo+2x2ee+2x2eo")


@pytest.mark.parametrize("case", ["lattice", "spin"])
@pytest.mark.parametrize("irrep_normalization", ["component", "norm", "none"])
@pytest.mark.parametrize("path_normalization", ["element", "path", "none"])
def test_tp_matches_te3nn_special_cases(case, irrep_normalization, path_normalization):
    """All lam = 0 ((l,p|0,t) <-> (l,p,t)) or all l = 0 ((0,p|lam,t) <-> (lam,p,t)): element-wise equal to T-e3nn's
    TensorProduct, with every connection mode, unweighted paths, explicit path weights and in/out variances."""
    in1, in2, out = SPECIAL_IN1, SPECIAL_IN2, SPECIAL_OUT
    ins = mixed_instructions(in1, in2, out)
    assert {i[3] for i in ins} == set(MODES)
    kwargs = dict(
        irrep_normalization=irrep_normalization,
        path_normalization=path_normalization,
        in1_var=[0.5 + 0.25 * i for i in range(len(in1))],
        in2_var=[1.5 - 0.25 * i for i in range(len(in2))],
        out_var=[0.75 + 0.125 * i for i in range(len(out))],
        shared_weights=False,
        internal_weights=False,
    )
    ref = o3.TensorProduct(in1, in2, out, ins, **kwargs)
    embed = EMBED[case]
    tp = DecoupledTensorProduct(embed(in1), embed(in2), embed(out), ins, **kwargs)

    assert tp.weight_numel == ref.weight_numel
    for a, b in zip(tp.instructions, ref.instructions):
        assert a[:5] == b[:5] and a.path_shape == b.path_shape
        assert a.path_weight == pytest.approx(b.path_weight, rel=1e-15, abs=0)
    x1, x2, w = torch.randn(5, in1.dim), torch.randn(5, in2.dim), torch.randn(5, ref.weight_numel)
    assert abs_err(tp(x1, x2, w), ref(x1, x2, w)) <= 1e-12


@pytest.mark.parametrize("case", ["lattice", "spin"])
def test_tp_matches_te3nn_weight_options(case):
    in1, in2, out = SPECIAL_IN1, SPECIAL_IN2, SPECIAL_OUT
    ins = mixed_instructions(in1, in2, out, modes=("uvw", "uvu", "uuu"))
    embed = EMBED[case]
    x1, x2 = torch.randn(2, 1, in1.dim), torch.randn(3, in2.dim)  # broadcast batch dimensions

    ref = o3.TensorProduct(in1, in2, out, ins)  # shared, internal weights
    tp = DecoupledTensorProduct(embed(in1), embed(in2), embed(out), ins)
    assert tp.shared_weights and tp.internal_weights and isinstance(tp.weight, torch.nn.Parameter)
    assert tp.weight.shape == (tp.weight_numel,)
    with torch.no_grad():
        tp.weight.copy_(ref.weight)
    assert tp(x1, x2).shape == (2, 3, out.dim)
    assert abs_err(tp(x1, x2), ref(x1, x2)) <= 1e-12

    ref = o3.TensorProduct(in1, in2, out, ins, internal_weights=False)  # shared, external weights
    tp = DecoupledTensorProduct(embed(in1), embed(in2), embed(out), ins, internal_weights=False)
    w = torch.randn(ref.weight_numel)
    assert abs_err(tp(x1, x2, w), ref(x1, x2, w)) <= 1e-12

    ref = o3.TensorProduct(in1, in2, out, ins, shared_weights=False)  # one weight vector per sample
    tp = DecoupledTensorProduct(embed(in1), embed(in2), embed(out), ins, shared_weights=False)
    w = torch.randn(2, 3, ref.weight_numel)
    assert abs_err(tp(x1, x2, w), ref(x1, x2, w)) <= 1e-12


def test_tp_matches_te3nn_float32():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        in1, in2, out = SPECIAL_IN1, SPECIAL_IN2, SPECIAL_OUT
        ins = mixed_instructions(in1, in2, out)
        ref = o3.TensorProduct(in1, in2, out, ins, shared_weights=False)
        tp = DecoupledTensorProduct(lattice_only(in1), lattice_only(in2), lattice_only(out), ins, shared_weights=False)
        x1, x2, w = torch.randn(6, in1.dim), torch.randn(6, in2.dim), torch.randn(6, ref.weight_numel)
        out_tp = tp(x1, x2, w)
        assert out_tp.dtype == torch.float32
        torch.testing.assert_close(out_tp, ref(x1, x2, w), rtol=1.3e-6, atol=1e-5)
    finally:
        torch.set_default_dtype(old)


def test_fully_connected():
    in1, in2, out = DIrreps("2x0e|0e+1x1o|1o"), DIrreps("1x1o|0e+1x0e|1o"), DIrreps("2x1o|0e+3x1o|1o+1x0e|1o+2x1e|1e")
    tp = FullyConnectedDecoupledTensorProduct(in1, in2, out)
    expected = [
        (i1, i2, i3)
        for i1, (_, a) in enumerate(in1)
        for i2, (_, b) in enumerate(in2)
        for i3, (_, c) in enumerate(out)
        if c in a * b
    ]
    assert [(i.i_in1, i.i_in2, i.i_out) for i in tp.instructions] == expected
    assert all(i.connection_mode == "uvw" and i.has_weight for i in tp.instructions)
    # special case: identical to T-e3nn's FullyConnectedTensorProduct
    o_in1, o_in2, o_out = o3.Irreps("2x0ee+2x1oe+1x1eo"), o3.Irreps("1x0ee+1x1oe+1x1eo"), o3.Irreps("2x0ee+3x1eo+2x1oe+2x0oo")
    ref = o3.FullyConnectedTensorProduct(o_in1, o_in2, o_out, path_normalization="path")
    tp = FullyConnectedDecoupledTensorProduct(spin_only(o_in1), spin_only(o_in2), spin_only(o_out), path_normalization="path")
    with torch.no_grad():
        tp.weight.copy_(ref.weight)
    x1, x2 = torch.randn(4, o_in1.dim), torch.randn(4, o_in2.dim)
    assert abs_err(tp(x1, x2), ref(x1, x2)) <= 1e-12


def test_tp_weight_semantics():
    in1, in2, out = DIrreps("2x1o|1o"), DIrreps("1x0e|1o"), DIrreps("2x1o|0e+2x1o|2e")
    ins = [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", False)]
    tp = DecoupledTensorProduct(in1, in2, out, ins)
    assert tp.weight_numel == 2 and tp.instructions[0].path_shape == (2, 1) and tp.internal_weights
    tp = DecoupledTensorProduct(in1, in2, out, ins, shared_weights=False)
    assert not tp.internal_weights and tp.weight.numel() == 0
    x1, x2 = in1.randn(3, -1), in2.randn(3, -1)
    with pytest.raises(RuntimeError):
        tp(x1, x2)
    with pytest.raises(ValueError):
        tp(x1, x2, torch.randn(3, 5))
    with pytest.raises(ValueError):
        tp(x1[:, :-1], x2, torch.randn(3, 2))
    with pytest.raises(ValueError):
        DecoupledTensorProduct(in1, in2, out, ins, shared_weights=False, internal_weights=True)
    unweighted = DecoupledTensorProduct(in1, in2, out, [(0, 0, 1, "uvu", False)])
    assert unweighted.weight_numel == 0 and unweighted(x1, x2).shape == (3, out.dim)
    assert torch.equal(unweighted(x1, x2)[:, :6], torch.zeros(3, 6))  # block without paths is zero
    assert "2 weights" in repr(DecoupledTensorProduct(in1, in2, out, ins))


@pytest.mark.parametrize(
    "in1, in2, out, ins, error",
    [
        ("1x0e|1o", "1x0e|0e", "1x0e|1e", (0, 0, 0, "uvw", True), ValueError),  # time reversal t3 != t1 t2
        ("1x1o|0e", "1x0e|0e", "1x1e|0e", (0, 0, 0, "uvw", True), ValueError),  # lattice parity
        ("1x1o|0e", "1x0e|0e", "1x2o|0e", (0, 0, 0, "uvw", True), ValueError),  # lattice triangle
        ("1x0e|1o", "1x0e|1o", "1x0e|3e", (0, 0, 0, "uvw", True), ValueError),  # spin triangle
        ("2x1o|1o", "1x0e|0e", "1x1o|1o", (0, 0, 0, "uvu", True), ValueError),  # uvu needs mul1 == mul_out
        ("2x1o|1o", "1x0e|0e", "1x1o|1o", (0, 0, 0, "uvw", False), ValueError),  # uvw needs weights
        ("2x1o|1o", "1x0e|0e", "2x1o|1o", (0, 0, 0, "uuu", True), ValueError),  # uuu needs equal multiplicities
        ("2x1o|1o", "1x0e|0e", "2x1o|1o", (0, 0, 0, "uvuv", True), NotImplementedError),
        ("2x1o|1o", "1x0e|0e", "2x1o|1o", (0, 0, 0, "xyz", True), ValueError),
        ("2x1o|1o", "1x0e|0e", "2x1o|1o", (0, 1, 0, "uvu", True), IndexError),
        ("2x1o|1o", "1x0e|0e", "2x1o|1o", (0, 0, 0, "uvu"), ValueError),
    ],
)
def test_tp_rejects_invalid_paths(in1, in2, out, ins, error):
    with pytest.raises(error):
        DecoupledTensorProduct(in1, in2, out, [ins])


def test_instruction_indices_accept_integer_types():
    """Like o3.TensorProduct, any integer type (numpy, ...) is accepted as an instruction index and stored as int
    (it used to be rejected with a misleading 'not a valid index'); bool and float are rejected."""
    np = pytest.importorskip("numpy")
    in1, in2, out = "2x1o|1o+1x0e|0e", "1x0e|1o", "2x1o|0e+2x1o|2e+1x0e|1o"
    ins = [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", False, 0.5), (1, 0, 2, "uvw", True)]
    ins_np = [
        (np.int64(a), np.int32(b), np.int16(c), mode, np.bool_(w)) + tuple(np.float64(x) for x in rest)
        for a, b, c, mode, w, *rest in ins
    ]
    tp = DecoupledTensorProduct(in1, in2, out, ins, shared_weights=False)
    tp_np = DecoupledTensorProduct(in1, in2, out, ins_np, shared_weights=False)
    assert tp_np.instructions == tp.instructions
    assert all(type(v) is int for i in tp_np.instructions for v in i[:3])
    assert all(type(i.has_weight) is bool and type(i.path_weight) is float for i in tp_np.instructions)
    x1, x2, w = DIrreps(in1).randn(3, -1), DIrreps(in2).randn(3, -1), torch.randn(3, tp.weight_numel)
    assert torch.equal(tp_np(x1, x2, w), tp(x1, x2, w))
    for bad, name in (
        ((0.0, 0, 0, "uvu", True), "i_in1"),
        ((0, 0, True, "uvu", True), "i_out"),
        ((0, "0", 0, "uvu", True), "i_in2"),
    ):
        with pytest.raises(TypeError, match=f"{name} must be an integer index"):
            DecoupledTensorProduct(in1, in2, out, [bad])
    lin = DecoupledLinear("2x0e|0e+1x1o|1o", "1x0e|0e+2x1o|1o", instructions=[(np.int64(0), np.int64(0)), (np.int8(1), 1)])
    assert [(i.i_in, i.i_out) for i in lin.instructions] == [(0, 0), (1, 1)]
    assert all(type(i.i_in) is int and type(i.i_out) is int for i in lin.instructions)
    with pytest.raises(TypeError, match="i_in must be an integer index"):
        DecoupledLinear("1x0e|0e", "1x0e|0e", instructions=[(0.0, 0)])
    with pytest.raises(ValueError, match="pair"):
        DecoupledLinear("1x0e|0e", "1x0e|0e", instructions=[(0, 0, 0)])


def test_tp_rejects_bad_options():
    args = ("2x1o|1o", "1x0e|0e", "2x1o|1o", [(0, 0, 0, "uvu", True)])
    with pytest.raises(ValueError):
        DecoupledTensorProduct(*args, irrep_normalization="integral")
    with pytest.raises(ValueError):
        DecoupledTensorProduct(*args, path_normalization="foo")
    with pytest.raises(ValueError):
        DecoupledTensorProduct(*args, in1_var=[1.0, 2.0])


def test_tp_zero_multiplicities_and_empty_batch():
    in1, in2 = o3.Irreps("0x1oe+2x0ee+1x1eo"), o3.Irreps("1x0ee+0x1oe+1x1eo")
    out = o3.Irreps("0x1oe+2x0ee+2x1oe+1x0ee+2x1eo")
    ins = [
        (0, 0, 0, "uvu", True),
        (1, 0, 1, "uvu", True),
        (2, 2, 3, "uvw", True),
        (1, 1, 2, "uvw", True),
        (1, 2, 4, "uvw", True),
    ]
    ref = o3.TensorProduct(in1, in2, out, ins, shared_weights=False)
    tp = DecoupledTensorProduct(lattice_only(in1), lattice_only(in2), lattice_only(out), ins, shared_weights=False)
    assert tp.weight_numel == ref.weight_numel
    for batch in (3, 0):
        x1, x2, w = torch.randn(batch, in1.dim), torch.randn(batch, in2.dim), torch.randn(batch, ref.weight_numel)
        assert tp(x1, x2, w).shape == (batch, out.dim)
        if batch:
            assert abs_err(tp(x1, x2, w), ref(x1, x2, w)) <= 1e-12
    empty = DecoupledTensorProduct("", "1x0e|0e", "", [])
    assert empty(torch.randn(2, 0), torch.randn(2, 1)).shape == (2, 0)


# ---------------------------------------------------------------------------------------------------------------------
# DecoupledLinear


def test_linear_equivariance_and_channel_mixing():
    irreps_in = DIrreps("2x0e|0e+1x0e|0o+3x1o|1o+2x1o|1e+1x0e|0e")
    irreps_out = DIrreps("3x0e|0e+2x1o|1o+1x0e|0o+1x2e|2e")
    lin = DecoupledLinear(irreps_in, irreps_out, biases=True)
    # only identical DIrreps are connected: (0e|0e) never mixes with (0e|0o), (1o|1o) never with (1o|1e)
    assert [(i.i_in, i.i_out) for i in lin.instructions] == [(0, 0), (1, 2), (2, 1), (4, 0), (-1, 0)]
    assert lin.weight_numel == 2 * 3 + 1 * 1 + 3 * 2 + 1 * 3 and lin.bias_numel == 3
    with torch.no_grad():
        lin.bias.normal_()
    x = irreps_in.randn(4, -1)
    out = lin(x)
    assert torch.equal(out[:, -25:], torch.zeros(4, 25))  # no input for 2e|2e
    errors = equivariance_errors(lin, [x], [irreps_in], irreps_out)  # biases only on invariant 0e|0e blocks
    assert max(errors.values()) < 1e-12, errors


@pytest.mark.parametrize("path_normalization", ["element", "path"])
def test_linear_matches_te3nn_special_case(path_normalization):
    o_in, o_out = o3.Irreps("2x0ee+1x0eo+3x1oe+2x1eo+1x0ee"), o3.Irreps("3x0ee+2x1oe+1x0eo+2x1eo")
    ref = o3.Linear(o_in, o_out, biases=True, path_normalization=path_normalization)
    lin = DecoupledLinear(lattice_only(o_in), lattice_only(o_out), biases=True, path_normalization=path_normalization)
    assert [i.path_weight for i in lin.instructions] == pytest.approx([i.path_weight for i in ref.instructions], rel=1e-15)
    with torch.no_grad():
        lin.weight.copy_(ref.weight)
        ref.bias.normal_()
        lin.bias.copy_(ref.bias)
    x = torch.randn(5, o_in.dim)
    assert abs_err(lin(x), ref(x)) <= 1e-12
    # external per-sample weights
    ext = DecoupledLinear(lattice_only(o_in), lattice_only(o_out), shared_weights=False, path_normalization=path_normalization)
    w = torch.randn(5, ext.weight_numel)
    shared = o3.Linear(o_in, o_out, path_normalization=path_normalization)
    expected = torch.stack([shared(x[i], w[i]) for i in range(5)])
    assert abs_err(ext(x, w), expected) <= 1e-12
    with pytest.raises(RuntimeError):
        ext(x)


def test_linear_rejects_invalid():
    with pytest.raises(ValueError):
        DecoupledLinear("1x0e|0e+1x0e|0o", "1x0e|0e", instructions=[(1, 0)])  # would mix T-even and T-odd
    with pytest.raises(ValueError):
        DecoupledLinear("1x1o|1o", "1x1o|1o", biases=[True])  # bias only on invariant blocks
    with pytest.raises(ValueError):
        DecoupledLinear("1x0e|0o", "1x0e|0o", biases=[True])
    with pytest.raises(IndexError):
        DecoupledLinear("1x0e|0e", "1x0e|0e", instructions=[(0, 1)])
    assert DecoupledLinear("1x0e|0e+1x0e|0o", "1x0e|0e").weight_numel == 1


# ---------------------------------------------------------------------------------------------------------------------
# Couple


COUPLE_IRREPS = DIrreps("2x1o|1o+1x2e|1o+1x0e|1o+1x1o|0e+2x0e|0e+1x2o|2e+1x1e|1e")


def test_couple_labels_and_orthogonality():
    couple = Couple(COUPLE_IRREPS)
    assert couple.irreps_out == o3.Irreps(
        "2x0oo+2x1oo+2x2oo+1x1eo+1x2eo+1x3eo+1x1eo+1x1oe+2x0ee+1x0oe+1x1oe+1x2oe+1x3oe+1x4oe+1x0ee+1x1ee+1x2ee"
    )
    assert not couple.truncated and couple.irreps_out.dim == COUPLE_IRREPS.dim
    # design-doc table: r (x) s = 0oo + 1oo + 2oo, s = 1eo, r = 1oe, s_i x s_j = 1ee, s_i . s_j = 0ee
    for text, expected in [("1o|1o", "0oo+1oo+2oo"), ("0e|1o", "1eo"), ("1o|0e", "1oe"), ("0e|1e", "1ee"), ("0e|0e", "0ee")]:
        assert Couple(text).irreps_out == o3.Irreps(expected)
    # orthogonal matrix
    M = couple(torch.eye(COUPLE_IRREPS.dim))
    assert rel_err(M @ M.T, torch.eye(COUPLE_IRREPS.dim)) < 1e-14
    x = COUPLE_IRREPS.randn(2, 3, -1)
    assert couple(x).shape == (2, 3, COUPLE_IRREPS.dim)
    assert rel_err(couple(x).norm(dim=-1), x.norm(dim=-1)) < 1e-14


def test_couple_equivariant_under_soc_subgroup_only():
    couple = Couple(COUPLE_IRREPS)
    x = COUPLE_IRREPS.randn(4, -1)
    cx = couple(x)
    for k_inv, k_t in itertools.product((0, 1), (0, 1)):
        R = o3.rand_matrix()  # SOC subgroup: spins rotate with the lattice
        lhs = couple(x @ COUPLE_IRREPS.D_from_matrices(R, R, k_inv, k_t).T)
        assert rel_err(lhs, cx @ soc_D(couple.irreps_out, R, k_inv, k_t).T) < 1e-12
    # negative test: independent lattice and spin rotations are not a symmetry of the coupled features
    R_l, R_s = o3.rand_matrix(), o3.rand_matrix()
    lhs = couple(x @ COUPLE_IRREPS.D_from_matrices(R_l, R_s).T)
    for R in (R_l, R_s):
        assert rel_err(lhs, cx @ soc_D(couple.irreps_out, R, 0, 0).T) > 1e-2
    # lattice-only and spin-only rotations as well
    eye = torch.eye(3)
    for R_l, R_s in ((o3.rand_matrix(), eye), (eye, o3.rand_matrix())):
        lhs = couple(x @ COUPLE_IRREPS.D_from_matrices(R_l, R_s).T)
        assert min(rel_err(lhs, cx @ soc_D(couple.irreps_out, R, 0, 0).T) for R in (R_l, R_s)) > 1e-2


def test_couple_inverse_and_truncation():
    couple = Couple(COUPLE_IRREPS)
    x = COUPLE_IRREPS.randn(5, -1)
    y = couple.irreps_out.randn(5, -1)
    assert rel_err(couple.inverse(couple(x)), x) < 1e-14
    assert rel_err(couple(couple.inverse(y)), y) < 1e-14

    truncated = Couple(COUPLE_IRREPS, jmax=2)
    assert truncated.truncated
    assert truncated.irreps_out == o3.Irreps([mul_ir for mul_ir in couple.irreps_out if mul_ir.ir.l <= 2])
    keep = torch.cat(
        [torch.arange(s.start, s.stop) for (_, ir), s in zip(couple.irreps_out, couple.irreps_out.slices()) if ir.l <= 2]
    )
    assert rel_err(truncated(x), couple(x)[:, keep]) < 1e-14
    with pytest.raises(RuntimeError):
        truncated.inverse(truncated(x))
    R = o3.rand_matrix()
    lhs = truncated(x @ COUPLE_IRREPS.D_from_matrices(R, R, 1, 1).T)
    assert rel_err(lhs, truncated(x) @ soc_D(truncated.irreps_out, R, 1, 1).T) < 1e-12
    assert not Couple(COUPLE_IRREPS, jmax=4).truncated
    with pytest.raises(ValueError):
        Couple(COUPLE_IRREPS, jmax=-1)


def test_couple_physical_components():
    """Coupling Y^1(r_hat) (x) Y^1(s): J = 0 is proportional to r_hat . s and J = 1 to r_hat x s."""
    r, s = torch.randn(6, 3), torch.randn(6, 3)
    x = torch.einsum("bi,bj->bij", sh(1, r, True), sh(1, s, False)).flatten(1)
    c = Couple("1o|1o")(x)
    r_hat = r / r.norm(dim=1, keepdim=True)
    dot = (r_hat * s).sum(1)
    cross = torch.cross(r_hat, s, dim=1)
    assert any(torch.allclose(c[:, 0], sign * math.sqrt(3) * dot, rtol=0, atol=1e-12) for sign in (1, -1))
    assert any(torch.allclose(c[:, 1:4], sign * 3 / math.sqrt(2) * cross, rtol=0, atol=1e-12) for sign in (1, -1))


def test_toy_energies_no_soc_vs_soc():
    """One decoupled message-passing layer: (0e|0e) energies and |A|^2 of (1o|1o) features are invariant under
    independent lattice/spin rotations, inversion and T; the J = 0 part of the coupled (1o|1o) features (SOC) is
    invariant only under the SOC group."""
    N = 4
    pos, spin = torch.randn(N, 3), torch.randn(N, 3)
    src, dst = (t.reshape(-1) for t in torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij"))
    src, dst = src[src != dst], dst[src != dst]
    irreps1 = DIrreps("2x0e|0e+2x0e|1o")  # [1, Y^1(s_j)] per channel
    irreps2 = DIrreps.spherical_harmonics_products(2, 1)
    out, ins = [], []
    for a, (m1, ir1) in enumerate(irreps1):
        for b, (_, ir2) in enumerate(irreps2):
            for ir3 in ir1 * ir2:
                ins.append((a, b, len(out), "uvu", True))
                out.append((m1, ir3))
    out = DIrreps(out)
    tp = DecoupledTensorProduct(irreps1, irreps2, out, ins, shared_weights=False)
    w = torch.randn(tp.weight_numel)
    scalar = [s for (_, ir), s in zip(out, out.slices()) if ir == DIrrep("0e|0e")]
    vector = [i for i, (_, ir) in enumerate(out) if ir == DIrrep("1o|1o")]
    couple = Couple(out[vector[0] : vector[0] + 1])
    j0 = [s for (_, ir), s in zip(couple.irreps_out, couple.irreps_out.slices()) if ir.l == 0][0]

    def energies(pos, spin):
        rij = pos[src] - pos[dst]
        node = torch.cat([torch.ones(N, 2), sh(1, spin, False).repeat(1, 2)], dim=1)
        msg = tp(node[src], edge_attrs(irreps2, rij, spin[dst]), torch.exp(-rij.norm(dim=1, keepdim=True)) * w)
        feat = torch.zeros(N, out.dim).index_add(0, dst, msg)
        a = feat[:, out.slices()[vector[0]]]
        return sum(feat[:, s].square().sum() for s in scalar), a.square().sum(), couple(a)[:, j0].square().sum()

    e0 = energies(pos, spin)
    R1, R2 = o3.rand_matrix(), o3.rand_matrix()
    cases = {
        "lattice-only rotation": ((pos @ R1.T, spin), False),
        "spin-only rotation": ((pos, spin @ R2.T), False),
        "joint rotation": ((pos @ R1.T, spin @ R1.T), True),
        "lattice inversion": ((-pos, spin), True),
        "time reversal": ((pos, -spin), True),
    }
    for name, (args, soc_invariant) in cases.items():
        e1 = energies(*args)
        changes = [abs(a - b).item() / abs(b).item() for a, b in zip(e1, e0)]
        assert changes[0] < 1e-12 and changes[1] < 1e-12, (name, changes)
        assert (changes[2] < 1e-12) == soc_invariant, (name, changes)


# ---------------------------------------------------------------------------------------------------------------------
# process-wide caches and old pickles


def test_cached_bodies_are_ordinary_tensors_whatever_the_first_call():
    """The isometries of the D-matrix recursion and the CG bodies are cached per process: filled under inference mode
    or inside ``with torch.device("meta")`` they must still be ordinary CPU tensors (an inference tensor in the cache
    breaks every later differentiable call)."""
    _decoupled._raising_isometry.cache_clear()
    _decoupled._decoupled_cg.cache_clear()
    _wigner._so3_clebsch_gordan.cache_clear()  # also cold below: built inside the same context
    R = o3.rand_matrix()
    with torch.inference_mode():
        DIrrep("2e|1o").D_from_matrices(R, R)
        decoupled_clebsch_gordan("1o|1o", "1o|0e", "0e|1o")
    with torch.device("meta"):
        _decoupled._raising_isometry(3)  # (D_from_matrices itself does not run there: R.new_tensor goes to meta)
        C = decoupled_clebsch_gordan("2e|1o", "1o|1o", "1o|0e")
    assert C.device.type == "cpu" and torch.equal(C, decoupled_clebsch_gordan("2e|1o", "1o|1o", "1o|0e"))
    cached = [_decoupled._raising_isometry(l) for l in (2, 3)] + [_decoupled._decoupled_cg(1, 1, 0, 1, 0, 1)]
    assert all(t.device.type == "cpu" and not torch.is_inference(t) for t in cached)
    R = R.clone().requires_grad_(True)
    D = DIrreps("1x2e|1o+1x3o|0e").D_from_matrices(R, R)
    (grad,) = torch.autograd.grad(D.square().sum(), R)
    assert torch.isfinite(grad).all()
    tp = DecoupledTensorProduct("1x1o|1o", "1x1o|0e", "1x0e|1o", [(0, 0, 0, "uvw", True)])
    x = torch.randn(3, 9, requires_grad=True)
    assert torch.isfinite(torch.autograd.grad(tp(x, torch.randn(3, 3)).square().sum(), x)[0]).all()


def as_pickled_by_7e25011(module, drop, plan=None):
    """``module`` as ``torch.load`` restores a whole-module pickle of 7e25011: ``object.__new__`` and ``__setstate__``
    with the state of that version (without the attributes added since, ``plan`` replacing ``_plan``)."""
    state = {k: v for k, v in copy.deepcopy(module).__dict__.items() if k not in drop}
    if plan is not None:
        state["_plan"] = plan
    old = type(module).__new__(type(module))
    old.__setstate__(state)
    return old


def test_unpickles_modules_of_7e25011():
    """Whole-module pickles of 7e25011 lack the plain-number forward plans; ``__setstate__`` rebuilds them."""
    plan_keys = ("_in1_dim", "_in2_dim", "_out_dim", "_in1_blocks", "_in2_blocks", "_out_block_dims", "_paths")
    for shared in (False, True):
        tp = DecoupledTensorProduct(
            "2x0e|0e+2x1o|1o",
            "1x0e|1o",
            "2x0e|1o+2x1o|0e",
            [(0, 0, 0, "uvu", True), (1, 0, 1, "uvu", False)],
            shared_weights=shared,
        )
        old = as_pickled_by_7e25011(tp, plan_keys)
        args = (torch.randn(3, 20), torch.randn(3, 3)) + (() if shared else (torch.randn(3, tp.weight_numel),))
        assert torch.equal(old(*args), tp(*args))
    lin = DecoupledLinear("2x0e|0e+2x1o|1o", "3x0e|0e+1x1o|1o", biases=True)
    old = as_pickled_by_7e25011(lin, ("_in_dim", "_out_dim", "_in_blocks", "_out_block_dims", "_paths"))
    x = torch.randn(3, 20)
    assert torch.equal(old(x), lin(x))
    couple = Couple("2x1o|1o+1x2e|1o+1x0e|0e")
    plan = [
        (start, mul, dim, name, list(widths), offset, width)
        for start, mul, dim, name, widths, _, offset, width in couple._plan
    ]
    old = as_pickled_by_7e25011(couple, ("_in_dim", "_out_dim"), plan=plan)
    x, y = torch.randn(3, couple._in_dim), torch.randn(3, couple._out_dim)
    assert torch.equal(old(x), couple(x)) and torch.equal(old.inverse(y), couple.inverse(y))


@pytest.mark.parametrize("shared", [True, False])
def test_linear_rejects_wrong_external_weight_and_bias_shapes(shared):
    """External weights and biases are validated like `o3.Linear` does (extra trailing entries were once ignored)."""
    linear = o3.DecoupledLinear(
        "2x0e|0e+1x1o|1o", "3x0e|0e+2x1o|1o", biases=True, internal_weights=False, shared_weights=shared
    )
    x = torch.randn(4, linear.irreps_in.dim)
    lead = () if shared else (4,)
    weight, bias = torch.randn(lead + (linear.weight_numel,)), torch.randn(lead + (linear.bias_numel,))
    assert linear(x, weight, bias).shape == (4, linear.irreps_out.dim)
    with pytest.raises(ValueError, match="Invalid weight shape"):
        linear(x, torch.randn(lead + (linear.weight_numel + 5,)), bias)
    with pytest.raises(ValueError, match="Invalid bias shape"):
        linear(x, weight, torch.randn(lead + (linear.bias_numel + 1,)))
    if not shared:
        with pytest.raises(ValueError, match="Invalid weight shape"):
            linear(x, torch.randn(linear.weight_numel), bias)

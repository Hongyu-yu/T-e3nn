"""Shared problem builders for the kernel-layer tests.

`spingnn_soc_tps` rebuilds the SpinGNN NequIP-SOC convolution tensor products from T-e3nn primitives (same irreps
logic as ``docs/plans/v2-prototypes/build_tp.py``, which mirrors spin_nequip's SimpleIrrepsConfig /
SphericalHarmonicEdgeAttrs_spin_soc / ConvNetLayer / InteractionBlock), without importing nequip or the prototypes.
"""
import contextlib

import torch

from te3nn import o3


def tp_path_exists(irreps_in1, irreps_in2, ir_out) -> bool:
    irreps_in1 = o3.Irreps(irreps_in1).simplify()
    irreps_in2 = o3.Irreps(irreps_in2).simplify()
    ir_out = o3.Irrep(ir_out)
    return any(ir_out in ir1 * ir2 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2)


def edge_attr_irreps_soc(lmax: int, parity: bool = True, time_reversal: bool = True) -> o3.Irreps:
    sh = o3.Irreps.spherical_harmonics
    i00, i10, i01, i11 = sh(lmax, 1, 1), sh(lmax, -1, 1), sh(lmax, 1, -1), sh(lmax, -1, -1)
    rij = i10 if parity else i00
    si_sj = i00
    si = i01 if time_reversal else i00
    if time_reversal:
        rij_si = i11 if parity else i01
    else:
        rij_si = i10 if parity else i00
    rij_si_sj_vec = i10 if parity else i00
    rij_si_sj_scalar = o3.Irreps([(1, (0, (1 - 2 * parity), 1))])
    rij_si_dot = o3.Irreps([(1, (0, -1, -1))])
    irreps = rij + si_sj + si + rij_si + rij_si_dot + rij_si_sj_vec + rij_si_sj_scalar
    irreps, _, _, _ = irreps.sort_array()
    irreps = list(irreps)
    tmp = irreps[:2]
    tmp.reverse()
    irreps[:5] = irreps[2:7]
    irreps[5:7] = tmp
    return o3.Irreps(irreps)


def hidden_irreps(num_features: int, lmax: int, parity: bool = True, time_reversal: bool = True) -> o3.Irreps:
    return o3.Irreps(
        [
            (num_features, (l, p, t))
            for p in ((1, -1) if parity else (1,))
            for t in ((1, -1) if time_reversal else (1,))
            for l in range(lmax + 1)
        ]
    )


def conv_irreps(prev, edge, hidden):
    """(conv irreps_out, layer irreps_out) following ConvNetLayer with the gate nonlinearity."""
    scalars = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l == 0 and tp_path_exists(prev, edge, ir)])
    gated = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l > 0 and tp_path_exists(prev, edge, ir)])
    ir = "0e" if tp_path_exists(prev, edge, "0e") else "0o"
    gates = o3.Irreps([(mul, ir) for mul, _ in gated])
    scal_s, gates_s, gated_s = (o3.Irreps(x).simplify() for x in (scalars, gates, gated))
    irreps_in = (scal_s + gates_s + gated_s).sort().irreps.simplify()
    return irreps_in, scal_s + gated_s


def interaction_tp_spec(feature_in, edge, feature_out):
    irreps_mid, instructions = [], []
    for i, (mul, ir_in) in enumerate(feature_in):
        for j, (_, ir_edge) in enumerate(edge):
            for ir_out in ir_in * ir_edge:
                if ir_out in feature_out:
                    k = len(irreps_mid)
                    irreps_mid.append((mul, ir_out))
                    instructions.append((i, j, k, "uvu", True))
    irreps_mid = o3.Irreps(irreps_mid)
    irreps_mid, p, _ = irreps_mid.sort()
    instructions = [(a, b, p[c], mode, train) for a, b, c, mode, train in instructions]
    return feature_in, edge, irreps_mid, instructions


def spingnn_soc_tps(num_features: int = 16, lmax: int = 2, num_layers: int = 2):
    """``[(irreps_in1, irreps_in2, irreps_out, instructions)]`` of the SpinGNN NequIP-SOC convolutions, one per layer."""
    edge = edge_attr_irreps_soc(lmax)
    hidden = hidden_irreps(num_features, lmax)
    prev = o3.Irreps([(num_features, (0, 1))])
    specs = []
    for _ in range(num_layers):
        conv_out, layer_out = conv_irreps(prev, edge, hidden)
        specs.append(interaction_tp_spec(prev, edge, conv_out))
        prev = layer_out
    return specs


@contextlib.contextmanager
def default_dtype(dtype):
    """Temporarily set the default dtype (T-e3nn builds its Wigner buffers in the default dtype)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def spingnn_tp(layer: int, num_features: int, lmax: int = 2, dtype=torch.float64, **kwargs) -> o3.TensorProduct:
    """SpinGNN convolution TensorProduct (per-edge weights) built under ``dtype`` as default dtype."""
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=num_features, lmax=lmax)[layer]
    kwargs.setdefault("shared_weights", False)
    kwargs.setdefault("internal_weights", False)
    with default_dtype(dtype):
        return o3.TensorProduct(f_in, edge, mid, ins, **kwargs)


def random_graph(num_nodes: int, num_edges: int, generator=None):
    src = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    return src, dst


def reference_conv(tp, x, y, w, src, dst, edge_scale: float = 1.0):
    """gather -> TensorProduct -> index_add (differentiable reference)."""
    edge = tp(x.index_select(0, src), y, w)
    out = x.new_zeros((x.shape[0], edge.shape[1])).index_add(0, dst, edge)
    return out * edge_scale if edge_scale != 1.0 else out


def relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| / max |b| (0 if both vanish)."""
    scale = b.abs().max().item() if b.numel() else 0.0
    diff = (a - b).abs().max().item() if a.numel() else 0.0
    return diff / scale if scale > 0 else diff


def derivative_chain(conv, x, y, w):
    """Forward and 1st/2nd/3rd derivatives, the force-training pattern of the prototype (``check_sform.py``)."""
    x, y, w = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w)
    energy = torch.tanh(out).sum()
    fx, fy = torch.autograd.grad(energy, (x, y), create_graph=True)
    loss = fx.square().sum() + fy.square().sum()
    gw, gx2 = torch.autograd.grad(loss, (w, x), create_graph=True)
    meta = gw.square().sum() + gx2.square().sum()
    third = torch.autograd.grad(meta, (x, y, w))
    return [out.detach(), fx.detach(), fy.detach(), gw.detach(), gx2.detach()] + list(third)


def irregular_problem():
    """A problem exercising every non-SpinGNN case of the IR: non-grid groups, a repeated (in1, in2) pair, several paths
    into one output block, explicit path weights (non-uniform coefficients), mul2 > 1, mixed (mul1, mul2), a
    zero-multiplicity path and an output block without paths. Returns ``(irreps_in1, irreps_in2, irreps_out, paths)``
    with e3nn-style instructions (normalized by `o3.TensorProduct`)."""
    irreps_in1 = o3.Irreps("3x1oe + 3x1eo + 2x0ee + 0x2ee")
    irreps_in2 = o3.Irreps("2x1oe + 2x1eo + 1x0ee")
    irreps_out = o3.Irreps("3x1ee + 3x1oo + 3x0oo + 3x0oe + 3x1ee + 2x1oe + 0x2oe")
    instructions = [
        (0, 0, 0, "uvu", True, 1.0),
        (1, 1, 0, "uvu", True, 2.0),
        (0, 1, 1, "uvu", True, 1.0),
        (0, 0, 4, "uvu", True, 0.5),
        (2, 0, 5, "uvu", True, 1.0),
        (1, 0, 2, "uvu", True, 1.0),
        (0, 1, 2, "uvu", True, 3.0),
        (3, 0, 6, "uvu", True, 1.0),
    ]
    return irreps_in1, irreps_in2, irreps_out, instructions


class KronIrrep(tuple):
    """Minimal decoupled irrep ``(l, p | lam, t)`` for the generic CG-body protocol: ``dim = (2l+1)(2lam+1)``,
    components ordered lattice-major."""

    def __new__(cls, l, p, lam, t):
        return super().__new__(cls, (l, p, lam, t))

    @property
    def dim(self):
        return (2 * self[0] + 1) * (2 * self[2] + 1)

    def __repr__(self):
        e = {1: "e", -1: "o"}
        return f"{self[0]}{e[self[1]]}|{self[2]}{e[self[3]]}"


def kron_body(ir1, ir2, ir3):
    lattice = o3.wigner_3j(ir1[0], ir2[0], ir3[0], dtype=torch.float64)
    spin = o3.wigner_3j(ir1[2], ir2[2], ir3[2], dtype=torch.float64)
    return torch.einsum("ijk,abc->iajbkc", lattice, spin).reshape(ir1.dim, ir2.dim, ir3.dim)


def kron_key(ir1, ir2, ir3):
    return ("o3xo3", (ir1[0], ir2[0], ir3[0]), (ir1[2], ir2[2], ir3[2]))


def kron_problem():
    """Small decoupled (O3 x O3) uvu problem with Kronecker CG bodies: a non-grid group of three paths sharing one body
    (two of them feeding the same output block, with different path weights) and in2 multiplicity 2."""
    K = KronIrrep
    irreps_in1 = [(2, K(1, -1, 1, -1)), (2, K(1, 1, 1, -1)), (2, K(0, 1, 1, -1))]
    irreps_in2 = [(1, K(1, -1, 0, 1)), (1, K(1, 1, 0, 1)), (2, K(0, 1, 1, -1))]
    irreps_out = [(2, K(1, 1, 1, -1)), (2, K(1, -1, 1, -1)), (2, K(0, 1, 0, 1)), (2, K(1, -1, 1, 1))]
    paths = [
        (0, 0, 0, "uvu", True, 1.0),
        (1, 0, 1, "uvu", True, 1.0),
        (0, 1, 1, "uvu", True, 0.7),
        (2, 2, 2, "uvu", True, 1.0),
        (0, 2, 3, "uvu", True, 0.3),
    ]
    return irreps_in1, irreps_in2, irreps_out, paths


def ir_reference(ir, x, y, w, src, dst):
    """Path-by-path einsum evaluation of a `TPProblemIR` convolution (differentiable to any order)."""
    num_edges = y.shape[0]
    xs = x.index_select(0, src)
    blocks = [None] * len(ir.out)
    for q, p in enumerate(ir.paths):
        if p.weight_numel == 0:
            continue
        b1, b2 = ir.in1[p.i_in1], ir.in2[p.i_in2]
        body = ir.bodies[p.body].to(dtype=x.dtype)
        xa = xs[:, b1.offset : b1.offset + b1.size].reshape(num_edges, b1.mul, b1.dim)
        yb = y[:, b2.offset : b2.offset + b2.size].reshape(num_edges, b2.mul, b2.dim)
        wp = w[:, p.weight_offset : p.weight_offset + p.weight_numel].reshape(num_edges, b1.mul, b2.mul)
        term = ir.coefficient(q) * torch.einsum("ijk,zui,zvj,zuv->zuk", body, xa, yb, wp).reshape(num_edges, -1)
        blocks[p.i_out] = term if blocks[p.i_out] is None else blocks[p.i_out] + term
    edge = torch.cat([x.new_zeros(num_edges, b.size) if t is None else t for t, b in zip(blocks, ir.out)], dim=1)
    return x.new_zeros((x.shape[0], ir.dim_out)).index_add(0, dst, edge)

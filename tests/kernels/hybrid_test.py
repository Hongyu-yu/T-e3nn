"""Hybrid structure of docs/plans/v2-symmetry-design.md section 5.4, built from library classes only.

no-SOC backbone (`TensorProductConv` on `DIrreps`, lam <= 2, folded) -> `Couple` (keep J <= 2) -> `o3.Linear` (thin
(J, p, t) features) -> SOC read-out `TensorProductConv` with bipolar `bond_spin` edge attributes, producing 0ee
scalars -> zero-initialised head.  E = E_noSOC + E_SOC: at initialisation the model is exactly invariant under spin-only
rotations (no-SOC group), yet the head gets a gradient, so training can switch SOC on; afterwards only the SOC group
(joint rotations, lattice inversion, time reversal) remains a symmetry.  Runs in the float64 session of the suite.
"""
import pytest
import torch

import te3nn
from te3nn import o3
from te3nn.o3._bipolar import bond_spin


def _sh(l, v):
    return o3.spherical_harmonics(l, v, normalize=True, normalization="component")


class Hybrid(torch.nn.Module):
    def __init__(self, num_atoms, soc_mul=4, backend="folded", dual=False):
        super().__init__()
        pairs = [(i, j) for i in range(num_atoms) for j in range(num_atoms) if i != j]
        self.register_buffer("src", torch.tensor([i for i, _ in pairs]))
        self.register_buffer("dst", torch.tensor([j for _, j in pairs]))
        self.num_atoms = num_atoms
        self.dual = dual

        # no-SOC backbone: node features [1, Y^1(s), Y^2(s)], edge attributes Y^l(r_ij) (x) Y^lam(s_j), l, lam <= 2;
        # every uvu path with l, lam <= 2 gets its own output block (NequIP style)
        node = o3.DIrreps("2x0e|0e + 2x0e|1o + 2x0e|2e")
        self.edge_irreps = o3.DIrreps.spherical_harmonics_products(2, 2)
        out, ins = [], []
        for i1, (mul, ir1) in enumerate(node):
            for i2, (_, ir2) in enumerate(self.edge_irreps):
                for ir3 in ir1 * ir2:
                    if ir3.l <= 2 and ir3.lam <= 2:
                        ins.append((i1, i2, len(out), "uvu", True))
                        out.append((mul, ir3))
        self.backbone = o3.TensorProductConv(node, self.edge_irreps, o3.DIrreps(out), ins, backend=backend)
        self.w = torch.nn.Parameter(torch.randn(self.backbone.weight_numel))
        irreps = self.backbone.irreps_out
        self.scalars = [s for s, (_, ir) in zip(irreps.slices(), irreps) if ir == o3.DIrrep("0e|0e")]

        # coupling layer (switches SOC on, no parameters), keeping J <= 2, then thin (J, p, t) features
        self.couple = o3.Couple(irreps, jmax=2)
        kept = self.couple.irreps_out
        thin = o3.Irreps([(soc_mul, ir) for ir in dict.fromkeys(ir for _, ir in kept)])
        self.to_thin = o3.Linear(kept, thin)

        # SOC read-out: thin[src] x bipolar(bond, spin) -> 0ee scalars, with per-edge (radial) weights
        edge_soc, _ = bond_spin(torch.ones(1, 3), torch.ones(1, 3), 2, 2, jmax=2)
        ins_soc = [
            (i, j, 0, "uvu", True)
            for i, (_, ir1) in enumerate(thin)
            for j, (_, ir2) in enumerate(edge_soc)
            if o3.Irrep("0ee") in ir1 * ir2
        ]
        self.readout = o3.TensorProductConv(thin, edge_soc, f"{soc_mul}x0ee", ins_soc, backend=backend)
        self.w_soc = torch.nn.Parameter(torch.randn(self.readout.weight_numel))
        self.head = torch.nn.Parameter(torch.zeros(soc_mul))  # zero-initialised SOC read-out

    def forward(self, pos, spin):
        src, dst = self.src, self.dst
        rij = pos[src] - pos[dst]
        radial = torch.exp(-rij.norm(dim=1, keepdim=True))
        node = torch.cat([pos.new_ones(self.num_atoms, 2), _sh(1, spin).repeat(1, 2), _sh(2, spin).repeat(1, 2)], dim=1)
        if self.dual:
            y = _sh(list(range(3)), rij), _sh(list(range(3)), spin[dst])
        else:
            y = torch.cat(
                [
                    torch.einsum("zi,zj->zij", _sh(ir.l, rij), _sh(ir.lam, spin[dst])).reshape(src.shape[0], -1)
                    for _, ir in self.edge_irreps
                ],
                dim=1,
            )
        feat = self.backbone(node, y, radial * self.w, src, dst)
        e_nosoc = sum(feat[:, s].square().sum() for s in self.scalars)
        thin = self.to_thin(self.couple(feat))
        _, e_attr = bond_spin(rij, spin[dst], 2, 2, jmax=2)
        soc = self.readout(thin, e_attr, radial * self.w_soc, src, dst)
        e_soc = (soc @ self.head).sum()
        return e_nosoc, e_soc


def _energy(model, pos, spin):
    e_nosoc, e_soc = model(pos, spin)
    return e_nosoc + e_soc


def _relative_changes(model, pos, spin, R_lattice, R_spin):
    e0 = _energy(model, pos, spin)
    cases = {
        "spin-only rotation": (pos, spin @ R_spin.T),
        "lattice-only rotation": (pos @ R_lattice.T, spin),
        "joint rotation": (pos @ R_lattice.T, spin @ R_lattice.T),
        "lattice inversion": (-pos, spin),
        "time reversal": (pos, -spin),
    }
    return {k: (abs(_energy(model, p, s) - e0) / abs(e0)).item() for k, (p, s) in cases.items()}


def test_hybrid_starts_spin_rotation_invariant_and_learns_soc():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("float64 check (runs in the float64 session)")
    torch.manual_seed(0)
    model = Hybrid(num_atoms=6)
    assert model.backbone.backend == "folded" and model.readout.backend == "folded"
    assert len(model.backbone.instructions) == 45 and model.couple.truncated
    assert all(ir.l <= 2 for _, ir in model.couple.irreps_out) and model.readout.irreps_out == o3.Irreps("4x0ee")
    assert len(model.readout.instructions) == 15
    pos, spin = torch.randn(6, 3), torch.randn(6, 3)
    R_lattice, R_spin = o3.rand_matrix(), o3.rand_matrix()

    # SOC head = 0 (initialisation): E_SOC vanishes, E is invariant under the whole no-SOC group
    at_init = _relative_changes(model, pos, spin, R_lattice, R_spin)
    assert at_init["spin-only rotation"] <= 1e-12, at_init
    assert max(at_init.values()) <= 1e-12, at_init
    e_nosoc, e_soc = model(pos, spin)
    assert e_soc.item() == 0.0 and e_nosoc.item() > 0.0
    # ... and not trivially so: E_noSOC depends on the relative orientation of the spins and on the geometry
    one_spin, one_atom = spin.clone(), pos.clone()
    one_spin[0], one_atom[0] = spin[0] @ R_spin.T, pos[0] @ R_lattice.T
    assert abs(model(pos, one_spin)[0].item() / e_nosoc.item() - 1) > 1e-4
    assert abs(model(one_atom, spin)[0].item() / e_nosoc.item() - 1) > 1e-4
    (grad,) = torch.autograd.grad(e_soc, model.head)
    assert grad.norm().item() > 1e-3, grad  # training can switch SOC on

    # the same energies with the reference backend (front ends between gather and index_add)
    reference = Hybrid(num_atoms=6, backend="codegen")
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        model.head.normal_()
        reference.head.copy_(model.head)
    for a, b in zip(model(pos, spin), reference(pos, spin)):
        assert abs(a.item() - b.item()) <= 1e-12 * abs(b.item()), (a, b)

    # random SOC head: spin-only and lattice-only rotations change E, the SOC group remains a symmetry
    trained = _relative_changes(model, pos, spin, R_lattice, R_spin)
    assert trained["spin-only rotation"] > 1e-3 and trained["lattice-only rotation"] > 1e-3, trained
    for k in ("joint rotation", "lattice inversion", "time reversal"):
        assert trained[k] <= 1e-10, trained

    # the effective field -dE/ds (1eo) is SOC-equivariant through all derivative kernels: rotates jointly, flips under T
    def field(p, s):
        s = s.clone().requires_grad_(True)
        return -torch.autograd.grad(_energy(model, p, s), s)[0]

    f0 = field(pos, spin)
    scale = f0.abs().max().item()
    assert (field(pos @ R_lattice.T, spin @ R_lattice.T) - f0 @ R_lattice.T).abs().max().item() <= 1e-10 * scale
    assert (field(-pos, spin) - f0).abs().max().item() <= 1e-10 * scale
    assert (field(pos, -spin) + f0).abs().max().item() <= 1e-10 * scale


@pytest.mark.parametrize("constants", ["as is", "per tensor"])
def test_hybrid_compiles_with_the_folded_backend(constants, monkeypatch):
    """torch.compile (dynamo, default automatic dynamic shapes) of the folded hybrid model: the energies and their
    gradients w.r.t. positions and spins equal eager.

    ``"per tensor"``: every coupling matrix of the bipolar edge attributes is its own dynamo constant (an earlier form of
    `te3nn.o3._bipolar`). Dynamo then gives the constants' sizes symbols that no graph input binds, and the width of the
    edge attributes is their sum. ``TensorProductConv.forward`` validated that width with a plain comparison, i.e. a
    guard; with the folded kernels (which, unlike the front end's slicing, never specialize the width) guard generation
    then failed with "sources must not be empty for symbol ...". Widths are now compared without guarding on symbols."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("float64 check (runs in the float64 session)")
    if constants == "per tensor":
        from te3nn.o3 import _bipolar

        if not hasattr(_bipolar, "_coupling") or not hasattr(_bipolar, "_coupling_matrices"):
            pytest.skip("te3nn.o3._bipolar no longer has the coupling helpers this scenario patches")
        monkeypatch.setattr(_bipolar._coupling, "_dynamo_marked_constant", True, raising=False)
        if hasattr(_bipolar._coupling_matrices, "_dynamo_marked_constant"):
            monkeypatch.delattr(_bipolar._coupling_matrices, "_dynamo_marked_constant")
    torch.manual_seed(1)
    model = Hybrid(num_atoms=4)
    with torch.no_grad():
        model.head.normal_()
    torch._dynamo.reset()
    try:
        compiled = torch.compile(model, backend="eager")
        for _ in range(2):  # a second call reuses the compiled frame
            pos, spin = torch.randn(4, 3), torch.randn(4, 3)
            results = []
            for module in (compiled, model):
                p, s = pos.clone().requires_grad_(True), spin.clone().requires_grad_(True)
                energies = module(p, s)
                results.append([e.detach() for e in energies] + list(torch.autograd.grad(sum(energies), (p, s))))
            for a, b in zip(*results):
                assert (a - b).abs().max().item() <= 1e-12 * max(1.0, b.abs().max().item())
    finally:
        torch._dynamo.reset()


def _relative_vector_error(actual, expected):
    return (actual - expected).abs().max() / expected.abs().max().clamp_min(1e-30)


def _hybrid_fields(model, pos, spin, *, create_graph=False):
    pos, spin = (tensor.detach().requires_grad_(True) for tensor in (pos, spin))
    energy = _energy(model, pos, spin)
    position_grad, spin_grad = torch.autograd.grad(energy, (pos, spin), create_graph=create_graph)
    return energy, -position_grad, -spin_grad


def _rotation_tangent(spin):
    axis = spin.new_tensor([0.3, -0.4, 0.5])
    return torch.linalg.cross(axis.expand_as(spin), spin)


def _force_torque_loss(model, pos, spin):
    _, force, field = _hybrid_fields(model, pos, spin, create_graph=True)
    torque = torch.linalg.cross(spin, field)
    return force.square().mean() + torque.square().mean()


def _hybrid_tolerances(dtype):
    if dtype == torch.float64:
        return 1e-9, 1e-10, 1e-12
    return 1.3e-6, 1e-5, 1.3e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native CUDA kernels")
def test_cuda_hybrid_zero_head_and_force_torque_training(monkeypatch):
    dtype = torch.get_default_dtype()
    rtol, atol, symmetry_tol = _hybrid_tolerances(dtype)
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    torch.manual_seed(0)
    eager = Hybrid(num_atoms=6, backend="triton", dual=True).cuda()
    ref = Hybrid(num_atoms=6, backend="folded").cuda()
    ref.load_state_dict(eager.state_dict(), strict=True)
    assert isinstance(eager.couple, o3.Couple) and eager.couple.truncated
    pos, spin = (torch.randn(6, 3).cuda() for _ in range(2))
    lattice_rot, spin_rot = (o3.rand_matrix(dtype=torch.float64).to("cuda", dtype) for _ in range(2))
    tangent = _rotation_tangent(spin)
    (no_soc, soc) = eager(pos, spin)
    assert eager.backbone.last_impl == eager.readout.last_impl == "triton"
    assert eager.backbone._runner.last_nosoc_variant == "factorized" and eager.backbone._runner.last_nosoc_layout == "dual"
    assert soc == 0 and no_soc > 0
    for actual, wanted in zip((no_soc, soc), ref(pos, spin)):
        torch.testing.assert_close(actual, wanted, rtol=rtol, atol=atol)
    assert max(_relative_changes(eager, pos, spin, lattice_rot, spin_rot).values()) <= symmetry_tol
    energy, _, field = _hybrid_fields(eager, pos, spin)
    directional = (field * tangent).sum().abs()
    assert directional <= symmetry_tol * energy.abs()
    (head_grad,) = torch.autograd.grad(soc, eager.head)
    assert torch.isfinite(head_grad).all() and head_grad.norm() > 1e-3

    # Turn on SOC deterministically; the same retained head is used in the force/torque step below.
    with torch.no_grad():
        eager.head.normal_()
    rotated = _relative_changes(eager, pos, spin, lattice_rot, spin_rot)
    assert rotated["spin-only rotation"] > 1e-3 and rotated["lattice-only rotation"] > 1e-3, rotated
    assert max(rotated[name] for name in ("joint rotation", "lattice inversion", "time reversal")) <= symmetry_tol, rotated
    energy, force, field = _hybrid_fields(eager, pos, spin)
    for p, s, expected_force, expected_field in (
        (pos @ lattice_rot.T, spin @ lattice_rot.T, force @ lattice_rot.T, field @ lattice_rot.T),
        (-pos, spin, -force, field),
        (pos, -spin, force, -field),
        (-pos @ lattice_rot.T, -spin @ lattice_rot.T, -force @ lattice_rot.T, -field @ lattice_rot.T),
    ):
        e, f, h = _hybrid_fields(eager, p, s)
        for a, b in ((e, energy), (f, expected_force), (h, expected_field)):
            torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
            if dtype == torch.float64:
                assert _relative_vector_error(a, b) <= 1e-10

    optimizer = torch.optim.SGD(eager.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    ref.load_state_dict(eager.state_dict(), strict=True)
    reference_loss = _force_torque_loss(ref, pos, spin)
    reference_loss.backward()
    loss = _force_torque_loss(eager, pos, spin)
    loss.backward()
    torch.testing.assert_close(loss, reference_loss, rtol=rtol, atol=atol)
    before = {name: value.detach().clone() for name, value in eager.named_parameters()}
    reference_parameters = dict(ref.named_parameters())
    for name, value in eager.named_parameters():
        assert value.grad is not None and torch.isfinite(value.grad).all(), name
        assert value.grad.norm() > 0, name
        torch.testing.assert_close(value.grad, reference_parameters[name].grad, rtol=rtol, atol=atol)
    optimizer.step()
    assert all(not torch.equal(value, before[name]) for name, value in eager.named_parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native CUDA kernels")
def test_cuda_hybrid_compile_export_and_aoti(monkeypatch, tmp_path):
    dtype = torch.get_default_dtype()
    rtol, atol, _ = _hybrid_tolerances(dtype)
    monkeypatch.setenv("TE3NN_TRITON_NOSOC", "factorized")
    torch.manual_seed(19)
    defaults = te3nn.get_optimization_defaults()
    try:
        # Export cannot inline a TorchScript Linear. The public setting keeps the same generated FX forward.
        te3nn.set_optimization_defaults(jit_script_fx=False)
        model = Hybrid(num_atoms=4, backend="triton", dual=True).cuda().eval()
    finally:
        te3nn.set_optimization_defaults(**defaults)
    with torch.no_grad():
        model.head.normal_()
    args = tuple(torch.randn(4, 3, device="cuda") for _ in range(2))
    eager = _hybrid_fields(model, *args)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(model, fullgraph=True)
        for actual, expected in zip(_hybrid_fields(compiled, *args), eager):
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

        exported = torch.export.export(model, args)
        package = torch._inductor.aoti_compile_and_package(exported, package_path=str(tmp_path / "hybrid.pt2"))
        aoti = torch._inductor.aoti_load_package(package)
        rotated = o3.rand_matrix(dtype=torch.float64).to("cuda", dtype)
        for inputs in (args, (args[0] @ rotated.T, args[1] @ rotated.T)):
            with torch.no_grad():
                reference = model(*inputs)
                for run in (exported.module(), aoti):
                    for actual, expected in zip(run(*inputs), reference):
                        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    finally:
        torch._dynamo.reset()

#!/usr/bin/env python3
"""Official CPC Program Library Verification & Test-Run Script for T-e3nn.

Runs a self-contained, deterministic verification suite (~2.5 min cold including
first-run FP64 Triton JIT compilation across O(3), G_SOC, and G_noSOC, ~11 s
warm cache on a single H100 CUDA GPU; also supports automatic CPU folded fallback)
checking:
  1. Unified equivariance across O(3), spin-orbit O(3) x Z2^T (G_SOC), and
     decoupled O(3)_lat x O(3)_spin (G_noSOC), plus orthogonal Couple bridge.
  2. Smoothness & exact gradients of BipolarSphericalHarmonics at the
     collinear spin limit (theta = 0 and theta = 1e-8 rad).
  3. S-form graph convolution accuracy (o0, o1, o2 vs. folded FP64 reference)
     and exact 0-byte uint8 bitwise determinism across O(3), SOC, and
     factorized dual Non-SOC convolutions.
  4. Conservative energy, atomic forces, virial stress, and magnetic spin
     torques verified against central finite differences (delta = 5e-6) on a
     16-atom periodic magnetic BCC supercell, including Newton's 3rd law and
     zero net torque under decoupled spin-rotation symmetry.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
import warnings
from pathlib import Path
import torch

warnings.filterwarnings("ignore", message="The TorchScript type system doesn't support")

import te3nn
from te3nn import o3
from te3nn.kernels import Graph


def _build_uvu(irreps_in1, irreps_in2, lmax_out=None, lammax_out=None):
    is_dec = isinstance(irreps_in1, o3.DIrreps)
    out_blocks = []
    raw_ins = []
    for i1, (mul1, ir1) in enumerate(irreps_in1):
        for i2, (_, ir2) in enumerate(irreps_in2):
            for ir3 in ir1 * ir2:
                if is_dec:
                    if (lmax_out is not None and ir3.l > lmax_out) or (
                        lammax_out is not None and ir3.lam > lammax_out
                    ):
                        continue
                else:
                    if lmax_out is not None and ir3.l > lmax_out:
                        continue
                raw_ins.append((i1, i2, len(out_blocks), "uvu", True))
                out_blocks.append((mul1, ir3))
    cls = o3.DIrreps if is_dec else o3.Irreps
    out_sorted, perm, _ = cls(out_blocks).sort()
    ins_sorted = [(a, b, perm[c], mode, hw) for a, b, c, mode, hw in raw_ins]
    return out_sorted, ins_sorted


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach(), b.detach()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _kron_edge(y_lat: torch.Tensor, y_spin: torch.Tensor, lat_ir: o3.Irreps, spin_ir: o3.Irreps) -> torch.Tensor:
    parts = [
        (y_lat[..., sl_l, None] * y_spin[..., None, sl_s]).flatten(-2)
        for sl_l in lat_ir.slices()
        for sl_s in spin_ir.slices()
    ]
    return torch.cat(parts, dim=-1)


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ba = a.contiguous().view(torch.uint8)
    bb = b.contiguous().view(torch.uint8)
    return int((ba != bb).sum().item())


def _periodic_bcc_supercell(a: float = 2.8665):
    """2x2x2 periodic BCC supercell (16 atoms, 128 1st-NN directed edges)."""
    cells = list(itertools.product(range(2), repeat=3))
    a_sites = torch.tensor(cells, dtype=torch.float64) * a
    b_sites = (torch.tensor(cells, dtype=torch.float64) + 0.5) * a
    pos = torch.cat((a_sites, b_sites), dim=0)
    box = torch.eye(3, dtype=torch.float64) * (2.0 * a)
    src, dst, imgs = [], [], []
    for cell in cells:
        i_a = cells.index(cell)
        for off in itertools.product((-1, 0), repeat=3):
            raw = [idx + delta for idx, delta in zip(cell, off)]
            wrapped = [idx % 2 for idx in raw]
            i_b = len(cells) + cells.index(tuple(wrapped))
            img = [(idx - red) // 2 for idx, red in zip(raw, wrapped)]
            src.extend([i_a, i_b])
            dst.extend([i_b, i_a])
            imgs.extend([img, [-v for v in img]])
    return (
        pos,
        box,
        torch.tensor(src, dtype=torch.int64),
        torch.tensor(dst, dtype=torch.int64),
        torch.tensor(imgs, dtype=torch.float64),
    )


def test_1_symmetry_and_couple(device: torch.device) -> None:
    print("\n[Test 1] Unified Symmetry Equivariance (O(3), G_SOC, G_noSOC) & Orthogonal Couple")
    gen = torch.Generator(device="cpu").manual_seed(42)

    # 1a. Non-magnetic O(3) (with spatial inversion k=1)
    ir1 = o3.Irreps("4x0e + 4x1o + 4x2e")
    ir2 = o3.Irreps("1x0e + 1x1o + 1x2e")
    ir_out = o3.Irreps("4x0e + 4x1o + 4x2e")
    tp_o3 = o3.FullyConnectedTensorProduct(ir1, ir2, ir_out).to(device=device, dtype=torch.float64)
    x = torch.randn(32, ir1.dim, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(32, ir2.dim, generator=gen, dtype=torch.float64).to(device)
    torch.manual_seed(42)
    angles = o3.rand_angles(dtype=torch.float64)
    k_inv = torch.tensor(1)
    d1 = ir1.D_from_angles(*angles, k=k_inv).to(device=device, dtype=torch.float64)
    d2 = ir2.D_from_angles(*angles, k=k_inv).to(device=device, dtype=torch.float64)
    do = ir_out.D_from_angles(*angles, k=k_inv).to(device=device, dtype=torch.float64)
    err_o3 = _rel_l2(tp_o3(x @ d1.T, y @ d2.T), tp_o3(x, y) @ do.T)
    assert err_o3 < 1e-13, f"O(3) equivariance failed: {err_o3}"

    # 1b. Spin-Orbit Coupled G_SOC = O(3) x Z2^T (with inversion k=1 and time reversal kt=1)
    ir_soc1 = o3.Irreps("4x0ee + 4x1oe + 4x1eo + 4x2ee")
    ir_soc2 = o3.Irreps("1x0ee + 1x1oe + 1x1eo")
    ir_soc_o = o3.Irreps("4x0ee + 4x1oe + 4x1eo + 4x2ee")
    tp_soc = o3.FullyConnectedTensorProduct(ir_soc1, ir_soc2, ir_soc_o).to(device=device, dtype=torch.float64)
    xs = torch.randn(32, ir_soc1.dim, generator=gen, dtype=torch.float64).to(device)
    ys = torch.randn(32, ir_soc2.dim, generator=gen, dtype=torch.float64).to(device)
    t_rev = torch.tensor(1)
    ds1 = ir_soc1.D_from_angles(*angles, k=k_inv, kt=t_rev).to(device=device, dtype=torch.float64)
    ds2 = ir_soc2.D_from_angles(*angles, k=k_inv, kt=t_rev).to(device=device, dtype=torch.float64)
    dso = ir_soc_o.D_from_angles(*angles, k=k_inv, kt=t_rev).to(device=device, dtype=torch.float64)
    err_soc = _rel_l2(tp_soc(xs @ ds1.T, ys @ ds2.T), tp_soc(xs, ys) @ dso.T)
    assert err_soc < 1e-13, f"G_SOC equivariance failed: {err_soc}"

    # 1c. Decoupled G_noSOC = O(3)_lat x O(3)_spin (independent R_lat, R_spin)
    dir1 = o3.DIrreps("2x0e|0e + 2x1o|0e + 2x0e|1o + 2x1o|1o")
    dir2 = o3.DIrreps("1x0e|0e + 1x1o|0e + 1x0e|1o + 1x1o|1o")
    dir_o = o3.DIrreps("2x0e|0e + 2x1o|0e + 2x0e|1o + 2x1o|1o")
    tp_dec = o3.FullyConnectedDecoupledTensorProduct(dir1, dir2, dir_o).to(device=device, dtype=torch.float64)
    xd = torch.randn(32, dir1.dim, generator=gen, dtype=torch.float64).to(device)
    yd = torch.randn(32, dir2.dim, generator=gen, dtype=torch.float64).to(device)
    ang_lat = o3.rand_angles(dtype=torch.float64)
    ang_spin = o3.rand_angles(dtype=torch.float64)
    r_lat = o3.angles_to_matrix(*ang_lat)
    r_spin = o3.angles_to_matrix(*ang_spin)
    dd1 = dir1.D_from_matrices(r_lat, r_spin, k_inv=1, k_t=1).to(device=device, dtype=torch.float64)
    dd2 = dir2.D_from_matrices(r_lat, r_spin, k_inv=1, k_t=1).to(device=device, dtype=torch.float64)
    ddo = dir_o.D_from_matrices(r_lat, r_spin, k_inv=1, k_t=1).to(device=device, dtype=torch.float64)
    err_nosoc = _rel_l2(tp_dec(xd @ dd1.T, yd @ dd2.T), tp_dec(xd, yd) @ ddo.T)
    assert err_nosoc < 1e-13, f"G_noSOC equivariance failed: {err_nosoc}"

    # 1d. Orthogonal Couple bridge: ||Couple(x)|| == ||x|| and intertwines diagonal R_lat = R_spin
    couple = o3.Couple(dir1).to(device=device, dtype=torch.float64)
    norm_err = float(((couple(xd).norm(dim=-1) - xd.norm(dim=-1)).abs() / xd.norm(dim=-1)).max())
    d_diag_in = dir1.D_from_matrices(r_lat, r_lat, k_inv=1, k_t=1).to(device=device, dtype=torch.float64)
    d_diag_out = couple.irreps_out.D_from_angles(*ang_lat, k=torch.tensor(1), kt=torch.tensor(1)).to(
        device=device, dtype=torch.float64
    )
    couple_err = _rel_l2(couple(xd @ d_diag_in.T), couple(xd) @ d_diag_out.T)
    assert norm_err < 1e-13 and couple_err < 1e-13

    print(f"  O(3)     inversion+rotation rel_l2 : {err_o3:.3e}  [PASS]")
    print(f"  G_SOC    O(3)xZ2^T          rel_l2 : {err_soc:.3e}  [PASS]")
    print(f"  G_noSOC  O(3)lat x O(3)spin rel_l2 : {err_nosoc:.3e}  [PASS]")
    print(f"  Couple   norm / intertwine  rel_l2 : {norm_err:.3e} / {couple_err:.3e}  [PASS]")


def test_2_collinear_bipolar_sh(device: torch.device) -> None:
    print("\n[Test 2] Smooth BipolarSphericalHarmonics at Collinear Spin Singularity")
    bsh = o3.BipolarSphericalHarmonics(
        lmax_a=1, lmax_b=1, parity_a=1, parity_b=1, time_reversal_a=-1, time_reversal_b=-1, normalize_a=False, normalize_b=False
    ).to(device=device, dtype=torch.float64)
    si_col = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float64, requires_grad=True)
    sj_col = torch.tensor([[0.0, 0.0, 1.0], [1e-8, 0.0, math.sqrt(1.0 - 1e-16)]], device=device, dtype=torch.float64, requires_grad=True)
    out = bsh(si_col, sj_col)
    assert torch.isfinite(out).all(), "Non-finite BipolarSH output at collinear limit"
    weights = torch.linspace(0.5, 1.5, out.numel(), device=device, dtype=torch.float64).reshape_as(out)
    loss = (out * weights).sum()
    g_si, g_sj = torch.autograd.grad(loss, (si_col, sj_col), create_graph=True)
    assert torch.isfinite(g_si).all() and torch.isfinite(g_sj).all(), "Non-finite BipolarSH gradient"

    # Central finite-difference check at theta = 0 (exact collinearity!)
    eps = 1e-6
    fd_si = torch.zeros_like(si_col)
    with torch.no_grad():
        for row in range(si_col.shape[0]):
            for col in range(3):
                p = si_col.detach().clone()
                m = si_col.detach().clone()
                p[row, col] += eps
                m[row, col] -= eps
                fd_si[row, col] = ((bsh(p, sj_col.detach()) - bsh(m, sj_col.detach())) * weights).sum() / (2.0 * eps)
    fd_err = _rel_l2(g_si.detach(), fd_si)
    assert fd_err < 1e-10, f"BipolarSH collinear FD mismatch: {fd_err}"
    print(f"  Collinear (theta=0, 1e-8 rad) finite values & grads : YES")
    print(f"  Analytical vs central FD gradient rel_l2            : {fd_err:.3e}  [PASS]")


def test_3_sform_conv_parity_and_determinism(device: torch.device, require_native: bool = False) -> None:
    print("\n[Test 3] S-Form Graph Convolution Parity (O(3)/G_SOC o0-o2; G_noSOC o0-o1) & Bitwise Determinism")
    gen = torch.Generator(device="cpu").manual_seed(123)
    num_nodes, num_edges = 64, 512
    src = torch.randint(0, num_nodes, (num_edges,), generator=gen).to(device)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=gen).to(device)
    graph = Graph(src, dst, num_nodes)

    # 3a. Non-magnetic O(3) (lmax=2, U=64) o0, o1, o2
    in1 = o3.Irreps("64x0e + 64x1o + 64x2e")
    in2 = o3.Irreps("1x0e + 1x1o + 1x2e")
    out_ir, ins = _build_uvu(in1, in2, lmax_out=2)
    conv_auto = o3.TensorProductConv(in1, in2, out_ir, ins, shared_weights=False, backend="auto").to(
        device=device, dtype=torch.float64
    )
    conv_ref = o3.TensorProductConv(in1, in2, out_ir, ins, shared_weights=False, backend="folded").to(
        device=device, dtype=torch.float64
    )
    x = torch.randn(num_nodes, in1.dim, generator=gen, dtype=torch.float64).to(device)
    y = torch.randn(num_edges, in2.dim, generator=gen, dtype=torch.float64).to(device)
    w = torch.randn(num_edges, conv_auto.weight_numel, generator=gen, dtype=torch.float64).to(device)
    g0 = torch.randn(num_nodes, out_ir.dim, generator=gen, dtype=torch.float64).to(device)
    rx = torch.randn_like(x)
    ry = torch.randn_like(y)
    rw = torch.randn_like(w)

    def run_o012(conv):
        xa, ya, wa = x.clone().requires_grad_(True), y.clone().requires_grad_(True), w.clone().requires_grad_(True)
        o0 = conv(xa, ya, wa, graph=graph)
        o1 = torch.autograd.grad((o0 * g0).sum(), (xa, ya, wa), create_graph=True)
        o2 = torch.autograd.grad(
            (o1[0] * rx).sum() + (o1[1] * ry).sum() + (o1[2] * rw).sum(),
            (xa, ya, wa),
        )
        return o0.detach(), tuple(t.detach() for t in o1), tuple(t.detach() for t in o2)

    a0, a1, a2 = run_o012(conv_auto)
    b0, b1, b2 = run_o012(conv_auto)
    r0, r1, r2 = run_o012(conv_ref)
    e0 = _rel_l2(a0, r0)
    e1 = max(_rel_l2(u, v) for u, v in zip(a1, r1))
    e2 = max(_rel_l2(u, v) for u, v in zip(a2, r2))
    diff_o3 = _diff_bytes(a0, b0) + sum(_diff_bytes(u, v) for u, v in zip(a1 + a2, b1 + b2))
    assert max(e0, e1, e2) < 1e-13 and diff_o3 == 0
    if require_native:
        assert conv_auto.last_impl == "triton", f"Expected native triton for O(3), got {conv_auto.last_impl!r}"
    print(
        f"  O(3)    (backend={conv_auto.last_impl:<6s}) rel_l2 o0={e0:.2e}, o1={e1:.2e}, o2={e2:.2e} | diff_bytes={diff_o3}  [PASS]"
    )

    # 3b. Magnetic SOC O(3) x Z2^T (lmax=2, U=16) o0, o1, o2
    soc1 = o3.Irreps("16x0ee + 16x1oe + 16x1eo + 16x2ee")
    soc2 = o3.Irreps("1x0ee + 1x1oe + 1x1eo")
    soc_out, soc_ins = _build_uvu(soc1, soc2, lmax_out=2)
    sconv_auto = o3.TensorProductConv(soc1, soc2, soc_out, soc_ins, shared_weights=False, backend="auto").to(
        device=device, dtype=torch.float64
    )
    sconv_ref = o3.TensorProductConv(soc1, soc2, soc_out, soc_ins, shared_weights=False, backend="folded").to(
        device=device, dtype=torch.float64
    )
    xs = torch.randn(num_nodes, soc1.dim, generator=gen, dtype=torch.float64).to(device)
    ys = torch.randn(num_edges, soc2.dim, generator=gen, dtype=torch.float64).to(device)
    ws = torch.randn(num_edges, sconv_auto.weight_numel, generator=gen, dtype=torch.float64).to(device)
    gs = torch.randn(num_nodes, soc_out.dim, generator=gen, dtype=torch.float64).to(device)
    rxs, rys, rws = torch.randn_like(xs), torch.randn_like(ys), torch.randn_like(ws)

    def run_soc(conv):
        xa, ya, wa = xs.clone().requires_grad_(True), ys.clone().requires_grad_(True), ws.clone().requires_grad_(True)
        o0 = conv(xa, ya, wa, graph=graph)
        o1 = torch.autograd.grad((o0 * gs).sum(), (xa, ya, wa), create_graph=True)
        o2 = torch.autograd.grad((o1[0] * rxs).sum() + (o1[1] * rys).sum() + (o1[2] * rws).sum(), (xa, ya, wa))
        return o0.detach(), tuple(t.detach() for t in o1), tuple(t.detach() for t in o2)

    sa0, sa1, sa2 = run_soc(sconv_auto)
    sb0, sb1, sb2 = run_soc(sconv_auto)
    sr0, sr1, sr2 = run_soc(sconv_ref)
    se0 = _rel_l2(sa0, sr0)
    se1 = max(_rel_l2(u, v) for u, v in zip(sa1, sr1))
    se2 = max(_rel_l2(u, v) for u, v in zip(sa2, sr2))
    diff_soc = _diff_bytes(sa0, sb0) + sum(_diff_bytes(u, v) for u, v in zip(sa1 + sa2, sb1 + sb2))
    assert max(se0, se1, se2) < 1e-13 and diff_soc == 0
    if require_native:
        assert sconv_auto.last_impl == "triton", f"Expected native triton for G_SOC, got {sconv_auto.last_impl!r}"
    print(
        f"  G_SOC   (backend={sconv_auto.last_impl:<6s}) rel_l2 o0={se0:.2e}, o1={se1:.2e}, o2={se2:.2e} | diff_bytes={diff_soc}  [PASS]"
    )

    # 3c. Decoupled Non-SOC Factorized Dual Conv (lmax=2, lam_max=2, U=16) o0, o1
    d1 = o3.DIrreps("16x0e|0e + 16x1o|0e + 16x0e|1e + 16x1o|1e + 16x2e|0e + 16x0e|2e")
    d_lat = o3.Irreps("1x0e + 1x1o + 1x2e")
    d_spin = o3.Irreps("1x0e + 1x1e + 1x2e")
    d2 = o3.DIrreps([(1, o3.DIrrep(ir_l.l, ir_l.p, ir_s.l, ir_s.p)) for _, ir_l in d_lat for _, ir_s in d_spin])
    d_out, d_ins = _build_uvu(d1, d2, lmax_out=2, lammax_out=2)
    dconv_auto = o3.TensorProductConv(d1, d2, d_out, d_ins, shared_weights=False, backend="auto").to(
        device=device, dtype=torch.float64
    )
    dconv_ref = o3.TensorProductConv(d1, d2, d_out, d_ins, shared_weights=False, backend="folded").to(
        device=device, dtype=torch.float64
    )
    xd = torch.randn(num_nodes, d1.dim, generator=gen, dtype=torch.float64).to(device)
    yl = torch.randn(num_edges, d_lat.dim, generator=gen, dtype=torch.float64).to(device)
    ysp = torch.randn(num_edges, d_spin.dim, generator=gen, dtype=torch.float64).to(device)
    wd = torch.randn(num_edges, dconv_auto.weight_numel, generator=gen, dtype=torch.float64).to(device)
    gd = torch.randn(num_nodes, d_out.dim, generator=gen, dtype=torch.float64).to(device)

    def run_nosoc(conv, use_dual: bool):
        xa = xd.clone().requires_grad_(True)
        yla = yl.clone().requires_grad_(True)
        ysa = ysp.clone().requires_grad_(True)
        wa = wd.clone().requires_grad_(True)
        edge_arg = (yla, ysa) if use_dual else _kron_edge(yla, ysa, d_lat, d_spin)
        o0 = conv(xa, edge_arg, wa, graph=graph)
        o1 = torch.autograd.grad((o0 * gd).sum(), (xa, yla, ysa, wa))
        return o0.detach(), tuple(t.detach() for t in o1)

    use_dual_auto = device.type == "cuda"
    da0, da1 = run_nosoc(dconv_auto, use_dual=use_dual_auto)
    db0, db1 = run_nosoc(dconv_auto, use_dual=use_dual_auto)
    dr0, dr1 = run_nosoc(dconv_ref, use_dual=False)
    de0 = _rel_l2(da0, dr0)
    de1 = max(_rel_l2(u, v) for u, v in zip(da1, dr1))
    diff_nosoc = _diff_bytes(da0, db0) + sum(_diff_bytes(u, v) for u, v in zip(da1, db1))
    assert max(de0, de1) < 1e-13 and diff_nosoc == 0
    if require_native:
        assert dconv_auto.last_impl == "triton", f"Expected native triton for G_noSOC, got {dconv_auto.last_impl!r}"
    mode_tag = "factorized-dual" if use_dual_auto else "kron-folded"
    print(
        f"  G_noSOC (backend={dconv_auto.last_impl:<6s}, {mode_tag}) rel_l2 o0={de0:.2e}, o1={de1:.2e} | diff_bytes={diff_nosoc}  [PASS]"
    )


def test_4_conservative_forces_stress_torques(device: torch.device, require_native: bool = False) -> None:
    print("\n[Test 4] Conservative Energy, Forces, Virial Stress & Spin Torques (16-Atom BCC)")
    gen = torch.Generator(device="cpu").manual_seed(7)
    pos0, box0, src, dst, imgs = _periodic_bcc_supercell()
    pos0 = (pos0 + 0.04 * torch.randn(pos0.shape, generator=gen, dtype=torch.float64)).to(device)
    box0 = box0.to(device)
    src, dst, imgs = src.to(device), dst.to(device), imgs.to(device)
    graph = Graph(src, dst, pos0.shape[0])
    spin0 = torch.randn(pos0.shape, generator=gen, dtype=torch.float64).to(device)
    spin0 = spin0 / spin0.norm(dim=-1, keepdim=True)

    # Decoupled G_noSOC spin-lattice energy model (exact total force=0 and total spin torque=0)
    in1 = o3.DIrreps("8x0e|0e + 4x1o|0e + 4x0e|1o")
    lat_ir = o3.Irreps("1x0e + 1x1o + 1x2e")
    spin_ir = o3.Irreps("1x0e + 1x1e + 1x2e")
    edge_ir = o3.DIrreps([(1, o3.DIrrep(il.l, il.p, is_.l, is_.p)) for _, il in lat_ir for _, is_ in spin_ir])
    out_ir, ins = _build_uvu(in1, edge_ir, lmax_out=1, lammax_out=1)
    conv = o3.TensorProductConv(in1, edge_ir, out_ir, ins, shared_weights=False, backend="auto").to(
        device=device, dtype=torch.float64
    )
    sh_lat = o3.SphericalHarmonics(lat_ir, normalize=True, normalization="component").to(device=device, dtype=torch.float64)
    bsh = o3.BipolarSphericalHarmonics(
        lmax_a=1, lmax_b=1, parity_a=1, parity_b=1, time_reversal_a=-1, time_reversal_b=-1, normalize_a=False, normalize_b=False
    ).to(device=device, dtype=torch.float64)
    node_scalar = torch.randn(pos0.shape[0], 8, generator=gen, dtype=torch.float64).to(device)
    w_lin = torch.randn(1, conv.weight_numel, generator=gen, dtype=torch.float64).to(device) * 0.1
    readout = torch.randn(out_ir.dim, generator=gen, dtype=torch.float64).to(device)
    # Mask readout strictly to invariant 0e|0e scalars
    inv_mask = torch.zeros(out_ir.dim, device=device, dtype=torch.float64)
    for sl, (_, ir) in zip(out_ir.slices(), out_ir):
        if ir == o3.DIrrep("0e|0e"):
            inv_mask[sl] = 1.0
    readout = readout * inv_mask

    def energy_fn(pos: torch.Tensor, strain: torch.Tensor, spin: torch.Tensor) -> torch.Tensor:
        def_grad = torch.eye(3, device=device, dtype=torch.float64) + strain
        p_def = pos @ def_grad.T
        b_def = box0 @ def_grad.T
        r_vec = p_def.index_select(0, dst) - p_def.index_select(0, src) + imgs @ b_def
        dist = r_vec.norm(dim=-1)
        env = 0.5 * (1.0 + torch.cos(math.pi * (dist / 4.2).clamp(max=1.0)))
        yl = sh_lat(r_vec)
        # Take the (l=1, lam=1) -> J=0e+1e+2e bilinear spin-pair block (dim=9, exact O(3)_spin equivariant)
        ysp = bsh(spin.index_select(0, src), spin.index_select(0, dst))[..., -9:]
        # Build G_noSOC node features: 8x(0e|0e), 4x(1o|0e)=0, 4x(0e|1o)=spin repeated
        x_lat = torch.zeros(pos.shape[0], 12, device=device, dtype=torch.float64)
        x_spin = spin.unsqueeze(1).expand(-1, 4, -1).reshape(pos.shape[0], 12)
        x_node = torch.cat((node_scalar, x_lat, x_spin), dim=-1)
        w_edge = env.unsqueeze(-1) * w_lin
        edge_arg = (yl, ysp) if device.type == "cuda" else _kron_edge(yl, ysp, lat_ir, spin_ir)
        h = conv(x_node, edge_arg, w_edge, graph=graph)
        return (h @ readout).sum()

    pos = pos0.clone().requires_grad_(True)
    strain = torch.zeros(3, 3, device=device, dtype=torch.float64, requires_grad=True)
    spin = spin0.clone().requires_grad_(True)
    energy = energy_fn(pos, strain, spin)
    g_pos, g_strain, g_spin = torch.autograd.grad(energy, (pos, strain, spin))
    forces = -g_pos
    vol = torch.det(box0).abs()
    stress = 0.5 * (g_strain + g_strain.T) / vol
    torques = torch.cross(spin, -g_spin, dim=-1)

    eps = 5e-6
    fd_forces = torch.zeros_like(forces)
    fd_stress = torch.zeros_like(stress)
    fd_gspin = torch.zeros_like(g_spin)
    z_strain = torch.zeros(3, 3, device=device, dtype=torch.float64)
    with torch.no_grad():
        for i in range(pos0.shape[0]):
            for c in range(3):
                pp, pm = pos0.clone(), pos0.clone()
                pp[i, c] += eps
                pm[i, c] -= eps
                fd_forces[i, c] = -(energy_fn(pp, z_strain, spin0) - energy_fn(pm, z_strain, spin0)) / (2.0 * eps)
                sp, sm = spin0.clone(), spin0.clone()
                sp[i, c] += eps
                sm[i, c] -= eps
                fd_gspin[i, c] = (energy_fn(pos0, z_strain, sp) - energy_fn(pos0, z_strain, sm)) / (2.0 * eps)
        for a in range(3):
            for b in range(3):
                ep, em = z_strain.clone(), z_strain.clone()
                ep[a, b] += eps
                em[a, b] -= eps
                fd_stress[a, b] = (energy_fn(pos0, ep, spin0) - energy_fn(pos0, em, spin0)) / (2.0 * eps * vol)
        fd_stress = 0.5 * (fd_stress + fd_stress.T)
    fd_torques = torch.cross(spin0, -fd_gspin, dim=-1)

    f_err = _rel_l2(forces.detach(), fd_forces)
    s_err = _rel_l2(stress.detach(), fd_stress)
    t_err = _rel_l2(torques.detach(), fd_torques)
    net_f = float(forces.detach().sum(dim=0).norm())
    net_t = float(torques.detach().sum(dim=0).norm())
    assert f_err < 1e-8 and s_err < 1e-8 and t_err < 1e-8, f"FD err: f={f_err}, s={s_err}, t={t_err}"
    assert net_f < 1e-13 and net_t < 1e-13, f"Conservation err: F={net_f}, T={net_t}"
    if require_native:
        assert conv.last_impl == "triton", f"Expected native triton in Test 4, got {conv.last_impl!r}"

    print(f"  Total energy E                                      : {energy.item():+.8f}")
    print(f"  Force  autograd vs central FD rel_l2                : {f_err:.3e}  [PASS]")
    print(f"  Stress autograd vs central FD rel_l2                : {s_err:.3e}  [PASS]")
    print(f"  Torque autograd vs central FD rel_l2                : {t_err:.3e}  [PASS]")
    print(f"  Conservation ||sum F_i|| / ||sum tau_i||            : {net_f:.2e} / {net_t:.2e}  [PASS]")


def main() -> None:
    parser = argparse.ArgumentParser(description="T-e3nn verification and test-run script.")
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="Assert that the candidate convolutions in Tests 3 and 4 execute on the native Triton CUDA backend (Test 3 also runs folded reference convolutions).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_native and device.type != "cuda":
        raise RuntimeError("--require-native requires a CUDA GPU (sm >= 80).")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (folded fallback)"
    mode_label = "native-triton (asserted)" if args.require_native else "auto (native Triton on sm>=80, folded fallback otherwise)"
    te3nn_ver = getattr(te3nn, "__version__", "unknown")
    te3nn_pkg = Path(getattr(te3nn, "__file__", "")).resolve().parent
    assert te3nn_pkg.name == "te3nn", f"Expected te3nn package directory, got {te3nn_pkg}"
    assert "e3nn" not in sys.modules, "Importing te3nn unexpectedly populated sys.modules['e3nn']"

    print("=" * 78)
    print("T-e3nn Official CPC Program Library Verification & Test Run")
    print("=" * 78)
    print(f"  te3nn version : {te3nn_ver} ({te3nn_pkg})")
    print(f"  Namespace     : te3nn isolated (e3nn in sys.modules: {'e3nn' in sys.modules})")
    print(f"  PyTorch       : {torch.__version__}")
    print(f"  Device        : {dev_name}")
    print(f"  Backend mode  : {mode_label}")
    print("  IEEE / Det    : allow_tf32=False, deterministic_algorithms=True")

    test_1_symmetry_and_couple(device)
    test_2_collinear_bipolar_sh(device)
    test_3_sform_conv_parity_and_determinism(device, require_native=args.require_native)
    test_4_conservative_forces_stress_torques(device, require_native=args.require_native)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"ALL CPC TEST RUN CHECKS PASSED (wall time: {elapsed:.2f} s)")
    print("=" * 78)


if __name__ == "__main__":
    main()

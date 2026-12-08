#!/usr/bin/env python3
"""JCTC Round-1 Upgraded Supplemental Physics Validation (Exp 7: V1 & V2).

Runs on a real CUDA GPU with the native Triton backend (`last_impl == 'triton'`
asserted on every convolution), TF32 disabled, and deterministic algorithms on.

V1: Complete FP64 analytical S-form autograd vs. central finite-difference audit
    (delta = 1e-6) across all 6 regimes:
    - Standard O(3): Forces, Virial Stress, Force-Constant Hessian
    - SOC BipolarSH (canted & strictly collinear theta=0): Forces, Effective Field,
      Magnetic Torque, Virial Stress, Force-Constant Hessian, Spin Hessian
    - Decoupled Non-SOC DIrreps: Forces, Effective Field, Torque, Force-Constant Hessian
    - Hybrid Couple (Non-SOC + SOC): Forces, Effective Field, Torque, Force-Constant Hessian
    - M5 StreamingConvolution (multi-tile): Forces
    Plus physical observables directly from FP64 S-form Hessians:
    - Gamma-point harmonic phonon spectrum of the trained 100%-MLIP alpha-Fe BCC
      supercell (verifying 3 zero acoustic modes + real positive optical modes)
    - Collinear (theta = 0) spin-Hessian / magnon stiffness spectrum contrasting
      smooth BipolarSH against 1/theta^2 divergence in LegacyCross.

V2-A: Genuine 100%-MLIP (morse_scale = 0.0, nn_force_fraction = 1.000) O(3) NVE MD
    (Velocity-Verlet, 10,000 steps, dt = 0.5 fs, 5.0 ps, exact T0 = 300.0 K) in FP64
    vs. FP32 with exact bitwise determinism (max |r1 - r2| = 0.0).

V2-B: Equilibrated crystal + 100%-neural-torque & 100%-neural-force coupled
    spin-lattice symplectic dynamics (Strang Velocity-Verlet + adaptive implicit-
    midpoint Cayley Landau-Lifshitz with physical gamma = 1/hbar = 1.51926745 eV^-1 fs^-1,
    10,000 steps, dt = 0.5 fs, 5.0 ps) crossing near-collinear alignment (theta_min ~ 1e-4 rad)
    in BipolarSH (FP64), BipolarSH (FP32), and matched LegacyCross (FP64).
"""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

import torch
from torch import nn
import torch.nn.functional as F

from te3nn import nn as e3nn_nn
from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.streaming import StreamingConvolution

# Physical constants in MD units (eV, Angstrom, fs, amu)
AMU_A2_PER_FS2_TO_EV = 103.64269656262174
KB_EV_PER_K = 8.617333262145179e-5
HBAR_EV_FS = 0.6582119569509067
GAMMA_LLG = 1.0 / HBAR_EV_FS  # 1.519267447878626 eV^-1 fs^-1 (exact 1/hbar)
FE_MASS_AMU = 55.845
FE_MASS_EFF = FE_MASS_AMU * AMU_A2_PER_FS2_TO_EV  # eV * fs^2 / A^2
LATTICE_A = 2.8665  # Angstrom (alpha-Fe BCC)
R0_EQ = 0.5 * math.sqrt(3.0) * LATTICE_A  # ~2.48246 A
R_CUT = 4.2  # Angstrom


def unit_vec(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def legacy_cross(si: torch.Tensor, sj: torch.Tensor) -> torch.Tensor:
    """Legacy Y^1 of normalized spin cross product (singular as sin(theta) -> 0)."""
    cross = torch.cross(si, sj, dim=-1)
    norm = cross.norm(dim=-1, keepdim=True)
    return math.sqrt(3.0) * cross / torch.where(norm == 0, torch.ones_like(norm), norm)


def axial_slice(module: o3.BipolarSphericalHarmonics) -> slice:
    return next(s for s, (_, ir) in zip(module.irreps_out.slices(), module.irreps_out) if ir == o3.Irrep("1ee"))


def periodic_bcc_supercell(a: float = LATTICE_A, polar: bool = False):
    """2x2x2 periodic BCC supercell (16 atoms, 224 directed bonds: 8 1st-NN + 6 2nd-NN per atom)."""
    cells = list(itertools.product(range(2), repeat=3))
    a_sites = torch.tensor(cells, dtype=torch.float64) * a
    polar_off = torch.tensor([0.045, -0.038, 0.052], dtype=torch.float64) if polar else torch.zeros(3, dtype=torch.float64)
    b_sites = (torch.tensor(cells, dtype=torch.float64) + 0.5 + polar_off) * a
    pos = torch.cat((a_sites, b_sites), dim=0)  # [16, 3]
    box = torch.eye(3, dtype=torch.float64) * (2.0 * a)

    src, dst, images = [], [], []
    # 1st nearest neighbors (8 per atom: A <-> B at r1 = sqrt(3)/2 * a = 2.4825 A)
    for cell in cells:
        i_a = cells.index(cell)
        for off in itertools.product((-1, 0), repeat=3):
            raw = [idx + delta for idx, delta in zip(cell, off)]
            wrapped = [idx % 2 for idx in raw]
            i_b = len(cells) + cells.index(tuple(wrapped))
            img = [(idx - red) // 2 for idx, red in zip(raw, wrapped)]
            src.append(i_a)
            dst.append(i_b)
            images.append(img)
            src.append(i_b)
            dst.append(i_a)
            images.append([-v for v in img])

    # 2nd nearest neighbors (6 per atom: A <-> A and B <-> B along +/-x, +/-y, +/-z at r2 = a = 2.8665 A)
    nn2_offs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for sub_offset in (0, len(cells)):
        for cell in cells:
            i_src = sub_offset + cells.index(cell)
            for off in nn2_offs:
                raw = [idx + delta for idx, delta in zip(cell, off)]
                wrapped = [idx % 2 for idx in raw]
                i_dst = sub_offset + cells.index(tuple(wrapped))
                img = [(idx - red) // 2 for idx, red in zip(raw, wrapped)]
                src.append(i_src)
                dst.append(i_dst)
                images.append(img)

    src_t = torch.tensor(src, dtype=torch.int64)
    dst_t = torch.tensor(dst, dtype=torch.int64)
    img_t = torch.tensor(images, dtype=torch.float64)  # [224, 3]
    shifts = img_t @ box
    species = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64)
    return pos, box, src_t, dst_t, img_t, shifts, species


def gpu_info():
    if not torch.cuda.is_available():
        return {"name": None, "uuid": None, "pci_bus_id": None, "capability": None}
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    torch_uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
    output = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,pci.bus_id", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    if torch_uuid:
        row = next(line for line in output if line.split(",")[0].removeprefix("GPU-").lower() == torch_uuid)
    elif mask.startswith("GPU-"):
        row = next(line for line in output if line.startswith(mask))
    elif len(output) == 1:
        row = output[0]
    else:
        row = output[int(mask)]
    uuid, _, pci_bus_id = (val.strip() for val in row.split(","))
    return {"name": name, "uuid": uuid, "pci_bus_id": pci_bus_id, "capability": f"sm_{cap[0]}{cap[1]}"}


def uvu_instructions(irreps_in1, irreps_in2, lmax_out=None, lammax_out=None):
    """Build standard NequIP/SpinGNN UVU instructions and sorted output irreps."""
    is_dec = isinstance(irreps_in1, o3.DIrreps)
    out_blocks = []
    raw_ins = []
    for i1, (mul1, ir1) in enumerate(irreps_in1):
        for i2, (_, ir2) in enumerate(irreps_in2):
            for ir3 in ir1 * ir2:
                if is_dec:
                    if (lmax_out is not None and ir3.l > lmax_out) or (lammax_out is not None and ir3.lam > lammax_out):
                        continue
                else:
                    if lmax_out is not None and ir3.l > lmax_out:
                        continue
                raw_ins.append((i1, i2, len(out_blocks), "uvu", True))
                out_blocks.append((mul1, ir3))
    cls = o3.DIrreps if is_dec else o3.Irreps
    out_unsorted = cls(out_blocks)
    out_sorted, perm, _ = out_unsorted.sort()
    ins_sorted = [(a, b, perm[c], mode, hw) for a, b, c, mode, hw in raw_ins]
    return out_sorted, ins_sorted


def radial_mlp(n_rbf: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_rbf, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class SmoothRBF(nn.Module):
    """Smooth Gaussian RBFs multiplied by a C^infty cosine envelope."""

    def __init__(self, r_min: float = 1.6, r_max: float = 3.4, n_rbf: int = 10, r_cut: float = R_CUT):
        super().__init__()
        self.register_buffer("centers", torch.linspace(r_min, r_max, n_rbf))
        self.width = 0.30
        self.r_cut = r_cut

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        env = 0.5 * (1.0 + torch.cos(math.pi * (dist / self.r_cut).clamp(max=1.0)))
        rbf = torch.exp(-((dist.unsqueeze(-1) - self.centers) / self.width).square())
        return rbf * env.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Reference Physical Potentials (for Training V2-A & V2-B Neural Models)
# ---------------------------------------------------------------------------


def fe_bcc_reference_energy(pos: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Realistic alpha-Fe BCC reference PES: 1st+2nd-NN Girifalco-Weizer Morse + 3-body angular term."""
    r_vec = pos.index_select(0, dst) - pos.index_select(0, src) + shifts  # [E, 3]
    dist = r_vec.norm(dim=-1)
    # Girifalco-Weizer alpha-Fe Morse (De=0.4174 eV, alpha=1.3885 A^-1, r0=2.62 A balances 1st & 2nd NN)
    de, alpha, r0_morse = 0.4174, 1.3885, 2.62
    e_pair = 0.5 * de * ((1.0 - torch.exp(-alpha * (dist - r0_morse))).square() - 1.0).sum()

    # Smooth 3-body angular term grouped per central atom (every atom has 14 neighbors -> [N, 14, 3])
    n_atoms = pos.shape[0]
    deg = r_vec.shape[0] // n_atoms
    order = torch.argsort(src, stable=True)
    r_nbr = r_vec.index_select(0, order).reshape(n_atoms, deg, 3)
    d_nbr = dist.index_select(0, order).reshape(n_atoms, deg)
    r_hat = r_nbr / d_nbr.unsqueeze(-1)
    env = 0.5 * (1.0 + torch.cos(math.pi * (d_nbr / R_CUT).clamp(max=1.0)))
    cos_theta = torch.einsum("nid,njd->nij", r_hat, r_hat)
    mask = torch.triu(torch.ones(deg, deg, dtype=pos.dtype, device=pos.device), diagonal=1)
    env_pair = env.unsqueeze(2) * env.unsqueeze(1) * mask.unsqueeze(0)
    e_3body = 0.035 * (env_pair * (cos_theta + 1.0 / 3.0).square()).sum()
    return e_pair + e_3body


def magnetic_reference_energy(
    pos: torch.Tensor,
    spin: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    shifts: torch.Tensor,
    polar_axis: torch.Tensor,
) -> torch.Tensor:
    """Realistic FM Heisenberg + biquadratic + polar DMI + easy-axis MAE spin Hamiltonian."""
    r_vec = pos.index_select(0, dst) - pos.index_select(0, src) + shifts
    dist = r_vec.norm(dim=-1)
    r_hat = r_vec / dist.unsqueeze(-1)
    si = spin.index_select(0, src)
    sj = spin.index_select(0, dst)

    j_r = -0.028 * torch.exp(-((dist - R0_EQ) / 0.55).square())
    k_r = 0.005 * torch.exp(-((dist - R0_EQ) / 0.55).square())
    d_r = 0.006 * torch.exp(-((dist - R0_EQ) / 0.50).square())

    sdot = (si * sj).sum(dim=-1)
    d_vec = d_r.unsqueeze(-1) * torch.cross(polar_axis.expand_as(r_hat), r_hat, dim=-1)
    e_dmi = (d_vec * torch.cross(si, sj, dim=-1)).sum(dim=-1)
    e_bond = 0.5 * (j_r * sdot + k_r * sdot.square() + e_dmi).sum()
    e_mae = -0.004 * (spin * polar_axis).sum(dim=-1).square().sum()
    return e_bond + e_mae


# ---------------------------------------------------------------------------
# Model 1: 100%-MLIP Standard O(3) Multi-Layer Triton MLIP (V1-a & V2-A)
# ---------------------------------------------------------------------------


class O3TritonMLIP(nn.Module):
    """Pure 2-layer native-Triton O(3) MLIP (zero analytical pair baseline)."""

    def __init__(self, width: int = 8, n_rbf: int = 10, backend: str = "triton"):
        super().__init__()
        self.rbf = SmoothRBF(n_rbf=n_rbf)
        self.sh = o3.SphericalHarmonics("1x0e + 1x1o + 1x2e", normalize=True, normalization="component")
        ir_edge = o3.Irreps("1x0e + 1x1o + 1x2e")
        ir_in0 = o3.Irreps(f"{width}x0e")

        self.embed = nn.Embedding(2, width)

        # Layer 1
        mid1, ins1 = uvu_instructions(ir_in0, ir_edge, lmax_out=2)
        self.conv1 = o3.TensorProductConv(ir_in0, ir_edge, mid1, ins1, backend=backend, edge_scale=1.0 / math.sqrt(8.0))
        self.rad1 = radial_mlp(n_rbf, 24, self.conv1.weight_numel)
        self.gate1 = e3nn_nn.Gate(
            f"{width}x0e",
            [F.silu],
            f"{2 * width}x0e",
            [torch.sigmoid],
            f"{width}x1o + {width}x2e",
        )
        self.lin1 = o3.Linear(mid1, self.gate1.irreps_in, biases=True)

        # Layer 2
        mid2, ins2 = uvu_instructions(self.gate1.irreps_out, ir_edge, lmax_out=2)
        self.conv2 = o3.TensorProductConv(
            self.gate1.irreps_out, ir_edge, mid2, ins2, backend=backend, edge_scale=1.0 / math.sqrt(8.0)
        )
        self.rad2 = radial_mlp(n_rbf, 24, self.conv2.weight_numel)
        self.gate2 = e3nn_nn.Gate(
            f"{width}x0e",
            [F.silu],
            f"{width}x0e",
            [torch.sigmoid],
            f"{width}x1o",
        )
        self.lin2 = o3.Linear(mid2, self.gate2.irreps_in, biases=True)
        self.readout = o3.Linear(self.gate2.irreps_out, "1x0e", biases=True)

    def forward(self, pos: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor) -> torch.Tensor:
        r_vec = pos.index_select(0, graph.edge_dst) - pos.index_select(0, graph.edge_src) + shifts
        dist = r_vec.norm(dim=-1)
        rbf = self.rbf(dist)
        sh = self.sh(r_vec)

        h = self.embed(species)
        h = self.conv1(h, sh, self.rad1(rbf), graph=graph)
        h = self.gate1(self.lin1(h))
        h = self.conv2(h, sh, self.rad2(rbf), graph=graph)
        h = self.gate2(self.lin2(h))
        return self.readout(h).sum()


# ---------------------------------------------------------------------------
# Model 2: SOC BipolarSH (or LegacyCross) Triton MLIP (V1-b & V2-B)
# ---------------------------------------------------------------------------


class SOCTritonMLIP(nn.Module):
    """SOC O(3) x Z_2^T native-Triton potential ('bipolar' or 'legacy_cross')."""

    def __init__(self, variant: str = "bipolar", width: int = 4, n_rbf: int = 10, layers: int = 2, backend: str = "triton"):
        super().__init__()
        assert variant in ("bipolar", "legacy_cross")
        self.variant = variant
        self.layers = layers

        self.rbf = SmoothRBF(n_rbf=n_rbf)
        self.bond_spin_bsh = o3.BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1, normalize_a=True, normalize_b=False)
        self.spin_pair_bsh = o3.BipolarSphericalHarmonics(1, 1, 1, 1, -1, -1, normalize_a=False, normalize_b=False)
        self.dmi_tp = o3.FullTensorProduct("1oe", "1ee", filter_ir_out=["1oe"])
        self.pair_axial = axial_slice(self.spin_pair_bsh)
        self.pair_dot = [
            s
            for s, (_, ir) in zip(self.spin_pair_bsh.irreps_out.slices(), self.spin_pair_bsh.irreps_out)
            if ir == o3.Irrep("0ee")
        ][-1]

        # Edge irreps: bond_spin_bsh + spin_pair dot (0ee) + spin_pair axial (1ee) + DMI polar (1oe) — all mul2 == 1
        ir_edge = self.bond_spin_bsh.irreps_out + o3.Irreps("1x0ee + 1x1ee + 1x1oe")
        ir_in0 = o3.Irreps(f"{width}x0ee + {width}x1eo")

        self.embed = nn.Embedding(2, width)
        self.spin_proj = o3.Linear("1x1eo", f"{width}x1eo", biases=False)

        # Layer 1 (Triton SOC)
        mid1, ins1 = uvu_instructions(ir_in0, ir_edge, lmax_out=2)
        self.conv1 = o3.TensorProductConv(ir_in0, ir_edge, mid1, ins1, backend=backend, edge_scale=1.0 / math.sqrt(14.0))
        self.rad1 = radial_mlp(n_rbf, 20, self.conv1.weight_numel)
        self.gate1 = e3nn_nn.Gate(
            f"{width}x0ee + {width}x0eo",
            [F.silu, torch.tanh],
            f"{3 * width}x0ee",
            [torch.sigmoid],
            f"{width}x1oe + {width}x1eo + {width}x1ee",
        )
        self.lin1 = o3.Linear(mid1, self.gate1.irreps_in)

        if layers == 2:
            mid2, ins2 = uvu_instructions(self.gate1.irreps_out, ir_edge, lmax_out=1)
            self.conv2 = o3.TensorProductConv(
                self.gate1.irreps_out, ir_edge, mid2, ins2, backend=backend, edge_scale=1.0 / math.sqrt(14.0)
            )
            self.rad2 = radial_mlp(n_rbf, 20, self.conv2.weight_numel)
            self.gate2 = e3nn_nn.Gate(
                f"{width}x0ee + {width}x0eo",
                [F.silu, torch.tanh],
                f"{width}x0ee",
                [torch.sigmoid],
                f"{width}x1eo",
            )
            self.lin2 = o3.Linear(mid2, self.gate2.irreps_in)
            self.inv_tp = None
            self.readout = o3.Linear(self.gate2.irreps_out, "1x0ee")
            self.inv_head = None
        else:
            self.conv2 = None
            # Equivariant bilinear invariant contraction (0ee*0ee + 0eo*0eo + 1oe*1oe + 1eo*1eo + 1ee*1ee -> 0ee)
            # so axial spin-pair & DMI vectors directly enter the scalar 0ee energy!
            self.inv_tp = o3.FullyConnectedTensorProduct(self.gate1.irreps_out, self.gate1.irreps_out, f"{width}x0ee")
            self.readout = o3.Linear(self.gate1.irreps_out, "1x0ee", biases=True)
            self.inv_head = nn.Linear(width, 1, bias=False)

    def precompute_geom(self, pos: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor):
        """Precompute position-only quantities (constant during fixed-lattice spin midpoint sub-steps)."""
        r_vec = pos.index_select(0, graph.edge_dst) - pos.index_select(0, graph.edge_src) + shifts
        dist = r_vec.norm(dim=-1)
        r_hat = r_vec / dist.unsqueeze(-1)
        rbf = self.rbf(dist)
        rad1_w = self.rad1(rbf)
        rad2_w = self.rad2(rbf) if self.conv2 is not None else None
        h_emb = self.embed(species)
        return r_vec, r_hat, rad1_w, rad2_w, h_emb

    def node_energies_from_geom(self, geom, spin: torch.Tensor, graph: Graph) -> torch.Tensor:
        r_vec, r_hat, rad1_w, rad2_w, h_emb = geom
        si = spin.index_select(0, graph.edge_src)
        sj = spin.index_select(0, graph.edge_dst)

        bs_feat = self.bond_spin_bsh(r_vec, sj)
        sp_all = self.spin_pair_bsh(si, sj)
        sp_dot = sp_all[..., self.pair_dot]
        sp_axial = sp_all[..., self.pair_axial] if self.variant == "bipolar" else legacy_cross(si, sj)
        dmi_polar = self.dmi_tp(r_hat, sp_axial)
        edge_attr = torch.cat((bs_feat, sp_dot, sp_axial, dmi_polar), dim=-1)

        h = torch.cat((h_emb, self.spin_proj(spin)), dim=-1)
        h = self.conv1(h, edge_attr, rad1_w, graph=graph)
        h = self.gate1(self.lin1(h))
        if self.conv2 is not None:
            h = self.conv2(h, edge_attr, rad2_w, graph=graph)
            h = self.gate2(self.lin2(h))
            return self.readout(h).squeeze(-1)
        inv = self.inv_head(F.silu(self.inv_tp(h, h))).squeeze(-1)
        return self.readout(h).squeeze(-1) + inv

    def node_energies(
        self, pos: torch.Tensor, spin: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor
    ) -> torch.Tensor:
        geom = self.precompute_geom(pos, species, graph, shifts)
        return self.node_energies_from_geom(geom, spin, graph)

    def forward(
        self, pos: torch.Tensor, spin: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor
    ) -> torch.Tensor:
        return self.node_energies(pos, spin, species, graph, shifts).sum()


class CoupledSpinLatticeMLIP(nn.Module):
    """100%-neural coupled spin-lattice MLIP: trained O(3) lattice network + trained SOC magnetic network."""

    def __init__(self, lattice_mlip: O3TritonMLIP, soc_mlip: SOCTritonMLIP):
        super().__init__()
        self.lattice = lattice_mlip
        self.magnetic = soc_mlip

    def precompute_magnetic_geom(self, pos, species, graph, shifts):
        return self.magnetic.precompute_geom(pos, species, graph, shifts)

    def magnetic_energy_from_geom(self, geom, spin, graph) -> torch.Tensor:
        return self.magnetic.node_energies_from_geom(geom, spin, graph).sum()

    def magnetic_energy(self, pos, spin, species, graph, shifts) -> torch.Tensor:
        return self.magnetic(pos, spin, species, graph, shifts)

    def forward(self, pos, spin, species, graph, shifts) -> torch.Tensor:
        return self.lattice(pos, species, graph, shifts) + self.magnetic(pos, spin, species, graph, shifts)


# ---------------------------------------------------------------------------
# Model 3: Decoupled Non-SOC DIrreps Triton MLIP (V1-c)
# ---------------------------------------------------------------------------


class DecoupledNonSOCTritonMLIP(nn.Module):
    def __init__(self, width: int = 4, n_rbf: int = 10, backend: str = "triton"):
        super().__init__()
        self.rbf = SmoothRBF(n_rbf=n_rbf)
        self.lat_sh = o3.SphericalHarmonics("1x0e + 1x1o", normalize=True, normalization="component")
        self.spin_sh = o3.SphericalHarmonics("1x0e + 1x1o", normalize=False, normalization="component")
        self.ir_edge = o3.DIrreps.spherical_harmonics_products(1, 1)
        ir_in0 = o3.DIrreps(f"{width}x0e|0e + {width}x0e|1o")

        self.embed = nn.Embedding(2, width)
        self.spin_proj = o3.DecoupledLinear("1x0e|1o", f"{width}x0e|1o", biases=False)

        mid1, ins1 = uvu_instructions(ir_in0, self.ir_edge, lmax_out=1, lammax_out=1)
        self.conv1 = o3.TensorProductConv(ir_in0, self.ir_edge, mid1, ins1, backend=backend, edge_scale=1.0 / math.sqrt(8.0))
        self.rad1 = radial_mlp(n_rbf, 16, self.conv1.weight_numel)
        self.gate1 = e3nn_nn.DecoupledGate(
            f"{width}x0e|0e",
            [F.silu],
            f"{2 * width}x0e|0e",
            [torch.sigmoid],
            f"{width}x1o|0e + {width}x1o|1o",
        )
        self.lin1 = o3.DecoupledLinear(mid1, self.gate1.irreps_in)
        self.readout = o3.DecoupledLinear(self.gate1.irreps_out, "1x0e|0e")

    def _edge_products(self, r_vec: torch.Tensor, sj: torch.Tensor) -> torch.Tensor:
        y_lat = self.lat_sh(r_vec)
        y_spin = self.spin_sh(sj)
        parts = [
            (lb[:, :, None] * sb[:, None, :]).flatten(1)
            for lb in (y_lat[:, 0:1], y_lat[:, 1:4])
            for sb in (y_spin[:, 0:1], y_spin[:, 1:4])
        ]
        return torch.cat(parts, dim=-1)

    def forward(
        self, pos: torch.Tensor, spin: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor
    ) -> torch.Tensor:
        r_vec = pos.index_select(0, graph.edge_dst) - pos.index_select(0, graph.edge_src) + shifts
        rbf = self.rbf(r_vec.norm(dim=-1))
        sj = spin.index_select(0, graph.edge_dst)
        edge_attr = self._edge_products(r_vec, sj)

        h = torch.cat((self.embed(species), self.spin_proj(spin)), dim=-1)
        h = self.conv1(h, edge_attr, self.rad1(rbf), graph=graph)
        h = self.gate1(self.lin1(h))
        return self.readout(h).sum()


# ---------------------------------------------------------------------------
# Model 4: Hybrid Couple (Non-SOC -> Couple -> SOC) Triton MLIP (V1-d)
# ---------------------------------------------------------------------------


class HybridCoupleTritonMLIP(nn.Module):
    def __init__(self, width: int = 4, n_rbf: int = 10, backend: str = "triton"):
        super().__init__()
        self.rbf = SmoothRBF(n_rbf=n_rbf)
        self.lat_sh = o3.SphericalHarmonics("1x0e + 1x1o", normalize=True, normalization="component")
        self.spin_sh = o3.SphericalHarmonics("1x0e + 1x1o", normalize=False, normalization="component")
        ir_edge_dec = o3.DIrreps.spherical_harmonics_products(1, 1)
        ir_in0 = o3.DIrreps(f"{width}x0e|0e + {width}x0e|1o")

        self.embed = nn.Embedding(2, width)
        self.spin_proj = o3.DecoupledLinear("1x0e|1o", f"{width}x0e|1o", biases=False)

        mid_dec, ins_dec = uvu_instructions(ir_in0, ir_edge_dec, lmax_out=1, lammax_out=1)
        self.conv_dec = o3.TensorProductConv(
            ir_in0, ir_edge_dec, mid_dec, ins_dec, backend=backend, edge_scale=1.0 / math.sqrt(8.0)
        )
        self.rad_dec = radial_mlp(n_rbf, 16, self.conv_dec.weight_numel)
        self.lin_dec = o3.DecoupledLinear(mid_dec, f"{width}x0e|0e + {width}x1o|1o")
        self.iso_readout = o3.DecoupledLinear(f"{width}x0e|0e + {width}x1o|1o", "1x0e|0e")

        self.couple = o3.Couple(f"{width}x0e|0e + {width}x1o|1o")

        self.bsh = o3.BipolarSphericalHarmonics(1, 1, -1, 1, 1, -1, normalize_a=True, normalize_b=False)
        mid_soc, ins_soc = uvu_instructions(self.couple.irreps_out, self.bsh.irreps_out, lmax_out=1)
        self.conv_soc = o3.TensorProductConv(
            self.couple.irreps_out, self.bsh.irreps_out, mid_soc, ins_soc, backend=backend, edge_scale=1.0 / math.sqrt(8.0)
        )
        self.rad_soc = radial_mlp(n_rbf, 16, self.conv_soc.weight_numel)
        self.gate_soc = e3nn_nn.Gate(
            f"{width}x0ee",
            [F.silu],
            f"{width}x0ee",
            [torch.sigmoid],
            f"{width}x1eo",
        )
        self.lin_soc = o3.Linear(mid_soc, self.gate_soc.irreps_in)
        self.soc_readout = o3.Linear(self.gate_soc.irreps_out, "1x0ee")

    def forward(
        self, pos: torch.Tensor, spin: torch.Tensor, species: torch.Tensor, graph: Graph, shifts: torch.Tensor
    ) -> torch.Tensor:
        r_vec = pos.index_select(0, graph.edge_dst) - pos.index_select(0, graph.edge_src) + shifts
        rbf = self.rbf(r_vec.norm(dim=-1))
        sj = spin.index_select(0, graph.edge_dst)

        y_lat = self.lat_sh(r_vec)
        y_spin = self.spin_sh(sj)
        parts = [
            (lb[:, :, None] * sb[:, None, :]).flatten(1)
            for lb in (y_lat[:, 0:1], y_lat[:, 1:4])
            for sb in (y_spin[:, 0:1], y_spin[:, 1:4])
        ]
        edge_dec = torch.cat(parts, dim=-1)

        h0 = torch.cat((self.embed(species), self.spin_proj(spin)), dim=-1)
        h_dec = self.lin_dec(self.conv_dec(h0, edge_dec, self.rad_dec(rbf), graph=graph))
        e_iso = self.iso_readout(h_dec).sum()

        h_coupled = self.couple(h_dec)
        edge_soc = self.bsh(r_vec, sj)
        h_soc = self.gate_soc(self.lin_soc(self.conv_soc(h_coupled, edge_soc, self.rad_soc(rbf), graph=graph)))
        e_soc = self.soc_readout(h_soc).sum()
        return e_iso + e_soc


# ---------------------------------------------------------------------------
# Generic Derivative / Finite-Difference Audit Helpers
# ---------------------------------------------------------------------------


def error_stats(analytic: torch.Tensor, fd: torch.Tensor):
    diff = (analytic - fd).abs()
    max_abs = float(diff.max().item())
    l2_num = float(diff.square().sum().sqrt().item())
    l2_den = float(fd.square().sum().sqrt().item())
    rel_l2 = l2_num / l2_den if l2_den > 1e-15 else l2_num
    return {
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "analytic_norm": float(analytic.norm().item()),
        "fd_norm": l2_den,
        "all_finite": bool(torch.isfinite(analytic).all() and torch.isfinite(fd).all()),
        "pass": bool(torch.isfinite(analytic).all() and max_abs < 1e-8 and (rel_l2 < 1e-7 or max_abs < 5e-10)),
    }


def central_fd_grad(energy_fn, x: torch.Tensor, delta: float = 1e-6) -> torch.Tensor:
    flat_n = x.numel()
    grad_fd = torch.empty_like(x)
    x_base = x.detach().clone()
    with torch.no_grad():
        for idx in range(flat_n):
            xp = x_base.clone()
            xp.view(-1)[idx] += delta
            xm = x_base.clone()
            xm.view(-1)[idx] -= delta
            grad_fd.view(-1)[idx] = (energy_fn(xp).item() - energy_fn(xm).item()) / (2.0 * delta)
    return grad_fd


def hessian_audit(energy_fn, var: torch.Tensor, delta: float = 1e-6):
    """Compare analytical 2nd-order S-form Hessian d^2E/d(var)_i d(var)_j vs central FD of analytical grad."""
    n_dof = var.numel()
    v = var.detach().clone().requires_grad_(True)
    e = energy_fn(v)
    grad_v = torch.autograd.grad(e, v, create_graph=True)[0]
    rows = []
    for idx in range(n_dof):
        h_row = torch.autograd.grad(grad_v.view(-1)[idx], v, retain_graph=idx < n_dof - 1)[0]
        rows.append(h_row.detach().reshape(-1))
    hess_analytic = torch.stack(rows, dim=0)

    hess_fd = torch.empty_like(hess_analytic)
    v_base = var.detach().clone()
    for idx in range(n_dof):
        vp = v_base.clone()
        vp.view(-1)[idx] += delta
        vp.requires_grad_(True)
        gp = torch.autograd.grad(energy_fn(vp), vp)[0].detach().reshape(-1)

        vm = v_base.clone()
        vm.view(-1)[idx] -= delta
        vm.requires_grad_(True)
        gm = torch.autograd.grad(energy_fn(vm), vm)[0].detach().reshape(-1)

        hess_fd[:, idx] = (gp - gm) / (2.0 * delta)

    stats = error_stats(hess_analytic, hess_fd)
    stats["symmetry_err"] = float((hess_analytic - hess_analytic.T).abs().max().item())
    stats["shape"] = list(hess_analytic.shape)
    return stats, hess_analytic


def virial_stress_audit(energy_from_strain, volume: float, device: torch.device, delta: float = 1e-6):
    """Compare analytical virial stress sigma = (1/V) dE/deps against central FD over 3x3 strain tensor."""
    eps = torch.zeros(3, 3, dtype=torch.float64, device=device, requires_grad=True)
    e = energy_from_strain(eps)
    sigma_an = torch.autograd.grad(e, eps)[0].detach() / volume
    sigma_fd = central_fd_grad(energy_from_strain, torch.zeros(3, 3, dtype=torch.float64, device=device), delta) / volume
    stats = error_stats(sigma_an, sigma_fd)
    stats["symmetry_err"] = float((sigma_an - sigma_an.T).abs().max().item())
    stats["volume_A3"] = float(volume)
    return stats


# ---------------------------------------------------------------------------
# Training: 100%-MLIP O(3) Potential & 100%-Neural SOC Magnetic Potential
# ---------------------------------------------------------------------------


def train_o3_mlip(device: torch.device):
    """Train compact 2-layer native-Triton O(3) MLIP to fit alpha-Fe BCC reference PES (morse_scale = 0.0)."""
    print("\n=== Training 100%-MLIP O(3) Potential on alpha-Fe BCC Reference PES ===", flush=True)
    t0 = time.perf_counter()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(202610)

    pos0, box0, src, dst, images, _, species = periodic_bcc_supercell(LATTICE_A, polar=False)
    gen = torch.Generator().manual_seed(31415)

    n_train, n_val = 80, 20
    frames_pos, frames_shifts, frames_e, frames_f = [], [], [], []
    for i in range(n_train + n_val):
        # Cover 0..500 K displacements + mild +/-1.5% lattice strain, plus exact equilibrium at i=0
        if i == 0:
            strain = torch.eye(3, dtype=torch.float64)
            disp = torch.zeros_like(pos0)
        else:
            strain = torch.eye(3, dtype=torch.float64) + 0.015 * torch.randn(3, 3, generator=gen, dtype=torch.float64)
            strain = 0.5 * (strain + strain.T)
            amp = 0.015 + 0.095 * torch.rand(1, generator=gen, dtype=torch.float64).item()
            disp = amp * torch.randn(pos0.shape, generator=gen, dtype=torch.float64)
            disp = disp - disp.mean(dim=0, keepdim=True)
        p = (pos0 + disp) @ strain.T
        sh = images @ (box0 @ strain.T)
        p_req = p.detach().requires_grad_(True)
        e_ref = fe_bcc_reference_energy(p_req, src, dst, sh)
        f_ref = -torch.autograd.grad(e_ref, p_req)[0].detach()
        frames_pos.append(p)
        frames_shifts.append(sh)
        frames_e.append(e_ref.detach())
        frames_f.append(f_ref)

    def pack_batch(indices):
        n_f = len(indices)
        n_a = pos0.shape[0]
        p_b = torch.cat([frames_pos[k] for k in indices], dim=0).to(device)
        sh_b = torch.cat([frames_shifts[k] for k in indices], dim=0).to(device)
        sp_b = species.repeat(n_f).to(device)
        src_b = torch.cat([src + idx * n_a for idx in range(n_f)], dim=0).to(device)
        dst_b = torch.cat([dst + idx * n_a for idx in range(n_f)], dim=0).to(device)
        g_b = Graph(src_b, dst_b, n_f * n_a)
        e_b = torch.stack([frames_e[k] for k in indices]).to(device)
        f_b = torch.cat([frames_f[k] for k in indices], dim=0).to(device)
        return p_b, sh_b, sp_b, g_b, e_b, f_b, n_f, n_a

    # Single disjoint-union batch for train (80 frames = 1280 atoms, 10240 edges) & val (20 frames)
    tr_p, tr_sh, tr_sp, tr_g, tr_e, tr_f, tr_nf, n_a = pack_batch(list(range(n_train)))
    va_p, va_sh, va_sp, va_g, va_e, va_f, va_nf, _ = pack_batch(list(range(n_train, n_train + n_val)))

    model = O3TritonMLIP(width=8, n_rbf=10, backend="triton").to(device)

    def eval_batch_ef(p_b, sh_b, sp_b, g_b, n_f, create_graph=False):
        p_req = p_b.detach().requires_grad_(True)
        # Per-frame energies: sum node readouts grouped by frame
        r_vec = p_req.index_select(0, g_b.edge_dst) - p_req.index_select(0, g_b.edge_src) + sh_b
        dist = r_vec.norm(dim=-1)
        rbf = model.rbf(dist)
        sh = model.sh(r_vec)
        h = model.embed(sp_b)
        h = model.conv1(h, sh, model.rad1(rbf), graph=g_b)
        h = model.gate1(model.lin1(h))
        h = model.conv2(h, sh, model.rad2(rbf), graph=g_b)
        h = model.gate2(model.lin2(h))
        node_e = model.readout(h).squeeze(-1)
        e_frames = node_e.reshape(n_f, n_a).sum(dim=-1)
        f_pred = -torch.autograd.grad(e_frames.sum(), p_req, create_graph=create_graph)[0]
        return e_frames, f_pred

    # Initialize readout bias near mean per-atom energy for fast convergence
    with torch.no_grad():
        mean_e_atom = float(tr_e.mean().item()) / n_a
        if model.readout.bias is not None and model.readout.bias.numel() > 0:
            model.readout.bias.fill_(mean_e_atom)

    opt = torch.optim.Adam(model.parameters(), lr=8e-3, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=5e-4)
    for epoch in range(220):
        opt.zero_grad(set_to_none=True)
        ep, fp = eval_batch_ef(tr_p, tr_sh, tr_sp, tr_g, tr_nf, create_graph=True)
        loss_e = ((ep - tr_e) / n_a).square().mean()
        loss_f = (fp - tr_f).square().mean()
        loss = 20.0 * loss_e + 1.0 * loss_f
        loss.backward()
        opt.step()
        sched.step()

    # L-BFGS polish on full training set for ultra-tight force & curvature accuracy
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.8, max_iter=80, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        ep, fp = eval_batch_ef(tr_p, tr_sh, tr_sp, tr_g, tr_nf, create_graph=True)
        loss = 50.0 * ((ep - tr_e) / n_a).square().mean() + (fp - tr_f).square().mean()
        loss.backward()
        return loss

    lbfgs.step(closure)
    model.eval()
    assert model.conv1.last_impl == "triton" and model.conv2.last_impl == "triton"

    ep_tr, fp_tr = eval_batch_ef(tr_p, tr_sh, tr_sp, tr_g, tr_nf, create_graph=False)
    ep_va, fp_va = eval_batch_ef(va_p, va_sh, va_sp, va_g, va_nf, create_graph=False)
    metrics = {
        "n_train": n_train,
        "n_val": n_val,
        "num_params": sum(p.numel() for p in model.parameters()),
        "train_energy_mae_meV_per_atom": float(((ep_tr - tr_e).abs() / n_a).mean().item() * 1e3),
        "train_force_mae_meV_per_A": float((fp_tr - tr_f).abs().mean().item() * 1e3),
        "val_energy_mae_meV_per_atom": float(((ep_va - va_e).abs() / n_a).mean().item() * 1e3),
        "val_energy_rmse_meV_per_atom": float(((ep_va - va_e) / n_a).square().mean().sqrt().item() * 1e3),
        "val_force_mae_meV_per_A": float((fp_va - va_f).abs().mean().item() * 1e3),
        "val_force_rmse_meV_per_A": float((fp_va - va_f).square().mean().sqrt().item() * 1e3),
        "train_wall_s": time.perf_counter() - t0,
    }
    print(
        f"  Trained O(3) 100%-MLIP ({metrics['num_params']} params) in {metrics['train_wall_s']:.1f}s: "
        f"val E_MAE={metrics['val_energy_mae_meV_per_atom']:.3f} meV/atom, "
        f"val F_MAE={metrics['val_force_mae_meV_per_A']:.3f} meV/A",
        flush=True,
    )
    return model, metrics


def train_soc_magnetic_mlip(device: torch.device):
    """Train compact 1-layer native-Triton SOC BipolarSH magnetic MLIP on FM Heisenberg + DMI + MAE."""
    print("\n=== Training 100%-Neural SOC BipolarSH Magnetic Potential ===", flush=True)
    t0 = time.perf_counter()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(202611)

    pos0, box0, src, dst, images, shifts0, species = periodic_bcc_supercell(LATTICE_A, polar=True)
    polar_axis = unit_vec(torch.tensor([0.045, -0.038, 0.052], dtype=torch.float64))
    gen = torch.Generator().manual_seed(27182)

    n_train, n_val = 64, 16
    frames_p, frames_s, frames_e, frames_h = [], [], [], []
    for i in range(n_train + n_val):
        disp = 0.05 * torch.randn(pos0.shape, generator=gen, dtype=torch.float64)
        disp = disp - disp.mean(dim=0, keepdim=True)
        p = pos0 + disp
        # Mix near-collinear FM canted states and general canted states
        if i % 2 == 0:
            ang = 0.02 + 0.25 * torch.rand(16, 1, generator=gen, dtype=torch.float64)
            phi = 2.0 * math.pi * torch.rand(16, 1, generator=gen, dtype=torch.float64)
            sp = torch.cat((ang.sin() * phi.cos(), ang.sin() * phi.sin(), ang.cos()), dim=-1)
        else:
            sp = unit_vec(torch.randn(16, 3, generator=gen, dtype=torch.float64))
        s_req = sp.detach().requires_grad_(True)
        e_ref = magnetic_reference_energy(p, s_req, src, dst, shifts0, polar_axis)
        h_ref = -torch.autograd.grad(e_ref, s_req)[0].detach()
        frames_p.append(p)
        frames_s.append(sp)
        frames_e.append(e_ref.detach())
        frames_h.append(h_ref)

    def pack_mag(indices):
        n_f = len(indices)
        n_a = pos0.shape[0]
        p_b = torch.cat([frames_p[k] for k in indices], dim=0).to(device)
        s_b = torch.cat([frames_s[k] for k in indices], dim=0).to(device)
        sh_b = shifts0.repeat(n_f, 1).to(device)
        sp_b = species.repeat(n_f).to(device)
        src_b = torch.cat([src + idx * n_a for idx in range(n_f)], dim=0).to(device)
        dst_b = torch.cat([dst + idx * n_a for idx in range(n_f)], dim=0).to(device)
        g_b = Graph(src_b, dst_b, n_f * n_a)
        e_b = torch.stack([frames_e[k] for k in indices]).to(device)
        h_b = torch.cat([frames_h[k] for k in indices], dim=0).to(device)
        return p_b, s_b, sh_b, sp_b, g_b, e_b, h_b, n_f, n_a

    tr_p, tr_s, tr_sh, tr_sp, tr_g, tr_e, tr_h, tr_nf, n_a = pack_mag(list(range(n_train)))
    va_p, va_s, va_sh, va_sp, va_g, va_e, va_h, va_nf, _ = pack_mag(list(range(n_train, n_train + n_val)))

    model = SOCTritonMLIP(variant="bipolar", width=4, n_rbf=10, layers=1, backend="triton").to(device)

    def eval_batch_eh(p_b, s_b, sh_b, sp_b, g_b, n_f, create_graph=False):
        s_req = s_b.detach().requires_grad_(True)
        node_e = model.node_energies(p_b, s_req, sp_b, g_b, sh_b)
        e_frames = node_e.reshape(n_f, n_a).sum(dim=-1)
        h_pred = -torch.autograd.grad(e_frames.sum(), s_req, create_graph=create_graph)[0]
        return e_frames, h_pred

    opt = torch.optim.Adam(model.parameters(), lr=6e-3, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160, eta_min=5e-4)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        ep, hp = eval_batch_eh(tr_p, tr_s, tr_sh, tr_sp, tr_g, tr_nf, create_graph=True)
        loss = 20.0 * ((ep - tr_e) / n_a).square().mean() + (hp - tr_h).square().mean()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    assert model.conv1.last_impl == "triton"
    ep_va, hp_va = eval_batch_eh(va_p, va_s, va_sh, va_sp, va_g, va_nf, create_graph=False)
    tau_va_pred = torch.cross(va_s, hp_va, dim=-1)
    tau_va_ref = torch.cross(va_s, va_h, dim=-1)
    metrics = {
        "n_train": n_train,
        "n_val": n_val,
        "num_params": sum(p.numel() for p in model.parameters()),
        "val_energy_mae_meV_per_atom": float(((ep_va - va_e).abs() / n_a).mean().item() * 1e3),
        "val_field_mae_meV": float((hp_va - va_h).abs().mean().item() * 1e3),
        "val_torque_mae_meV": float((tau_va_pred - tau_va_ref).abs().mean().item() * 1e3),
        "train_wall_s": time.perf_counter() - t0,
    }
    print(
        f"  Trained SOC BipolarSH magnetic MLIP ({metrics['num_params']} params) in {metrics['train_wall_s']:.1f}s: "
        f"val E_MAE={metrics['val_energy_mae_meV_per_atom']:.3f} meV/atom, "
        f"val Tau_MAE={metrics['val_torque_mae_meV']:.3f} meV",
        flush=True,
    )
    return model, metrics


def relax_positions(energy_of_pos, pos_init: torch.Tensor, max_steps: int = 80):
    """Relax atomic positions via L-BFGS to equilibrium (max |F| < 1e-11 eV/A)."""
    p = pos_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [p], lr=0.5, max_iter=max_steps, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        e = energy_of_pos(p)
        e.backward()
        return e

    opt.step(closure)
    p_eq = p.detach().clone().requires_grad_(True)
    f_eq = -torch.autograd.grad(energy_of_pos(p_eq), p_eq)[0].detach()
    max_f = float(f_eq.abs().max().item())
    return p.detach().clone(), max_f


# ---------------------------------------------------------------------------
# Validation V1: Complete Derivative Matrix + Phonons & Collinear Magnons
# ---------------------------------------------------------------------------


def run_v1(device: torch.device, o3_trained: O3TritonMLIP, soc_trained: SOCTritonMLIP, delta: float = 1e-6):
    print("\n=== Running Validation V1 (Complete FP64 FD Audit + Phonons + Collinear Magnons) ===", flush=True)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(202601)

    pos0, box0, src, dst, images, shifts, species = periodic_bcc_supercell(LATTICE_A, polar=True)
    gen = torch.Generator().manual_seed(42)
    pos = (pos0 + 0.14 * torch.randn(pos0.shape, generator=gen, dtype=torch.float64)).to(device)
    box_d = box0.to(device)
    vol = float(torch.det(box_d).abs().item())
    img_d = images.to(device)
    shifts_d = shifts.to(device)
    species_d = species.to(device)
    graph = Graph(src.to(device), dst.to(device), 16)

    spin_canted = unit_vec(torch.randn(16, 3, generator=gen, dtype=torch.float64)).to(device)
    axis_col = unit_vec(torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64, device=device))
    spin_collinear = torch.empty(16, 3, dtype=torch.float64, device=device)
    spin_collinear[:8] = axis_col
    spin_collinear[8:] = -axis_col

    eye3 = torch.eye(3, dtype=torch.float64, device=device)
    results = {"delta": delta, "num_atoms": 16, "num_edges": int(src.numel()), "regimes": {}}

    # (a) Standard O(3): Forces + Virial Stress + Force-Constant Hessian
    o3_model = o3_trained.eval()
    p = pos.detach().clone().requires_grad_(True)
    e_o3 = o3_model(p, species_d, graph, shifts_d)
    f_o3 = -torch.autograd.grad(e_o3, p)[0].detach()
    assert o3_model.conv1.last_impl == "triton" and o3_model.conv2.last_impl == "triton"
    f_o3_fd = -central_fd_grad(lambda x: o3_model(x, species_d, graph, shifts_d), pos, delta)
    stress_o3 = virial_stress_audit(
        lambda eps: o3_model(pos @ (eye3 + eps).T, species_d, graph, img_d @ (box_d @ (eye3 + eps).T)),
        vol,
        device,
        delta,
    )
    h_o3, _ = hessian_audit(lambda x: o3_model(x, species_d, graph, shifts_d), pos, delta)
    results["regimes"]["o3"] = {
        "backend_impl": [o3_model.conv1.last_impl, o3_model.conv2.last_impl],
        "forces": error_stats(f_o3, f_o3_fd),
        "virial_stress": stress_o3,
        "hessian": h_o3,
    }
    print(
        f"  [V1-a O(3)]         F={results['regimes']['o3']['forces']['max_abs_err']:.2e} "
        f"Stress={stress_o3['max_abs_err']:.2e} (sym={stress_o3['symmetry_err']:.1e}) "
        f"Hess={h_o3['max_abs_err']:.2e} (sym={h_o3['symmetry_err']:.1e})",
        flush=True,
    )

    # (b1 & b2) SOC BipolarSH (canted & strictly collinear theta=0):
    # Forces, Field, Torque, Virial Stress, Force-Constant Hessian, AND Spin Hessian!
    soc_model = SOCTritonMLIP(variant="bipolar", width=4, n_rbf=10, layers=2, backend="triton").to(device).eval()
    for tag, sp in (("soc_bipolar_canted", spin_canted), ("soc_bipolar_collinear", spin_collinear)):
        p = pos.detach().clone().requires_grad_(True)
        s = sp.detach().clone().requires_grad_(True)
        e_soc = soc_model(p, s, species_d, graph, shifts_d)
        gp, gs = torch.autograd.grad(e_soc, (p, s))
        assert soc_model.conv1.last_impl == "triton" and soc_model.conv2.last_impl == "triton"
        f_an, h_an = -gp.detach(), -gs.detach()
        tau_an = torch.cross(sp, h_an, dim=-1)

        f_fd = -central_fd_grad(lambda x: soc_model(x, sp, species_d, graph, shifts_d), pos, delta)
        h_fd = -central_fd_grad(lambda y: soc_model(pos, y, species_d, graph, shifts_d), sp, delta)
        tau_fd = torch.cross(sp, h_fd, dim=-1)
        stress_soc = virial_stress_audit(
            lambda eps: soc_model(pos @ (eye3 + eps).T, sp, species_d, graph, img_d @ (box_d @ (eye3 + eps).T)),
            vol,
            device,
            delta,
        )
        hess_r, _ = hessian_audit(lambda x: soc_model(x, sp, species_d, graph, shifts_d), pos, delta)
        hess_s, _ = hessian_audit(lambda y: soc_model(pos, y, species_d, graph, shifts_d), sp, delta)

        results["regimes"][tag] = {
            "backend_impl": [soc_model.conv1.last_impl, soc_model.conv2.last_impl],
            "forces": error_stats(f_an, f_fd),
            "effective_field": error_stats(h_an, h_fd),
            "torque": error_stats(tau_an, tau_fd),
            "virial_stress": stress_soc,
            "hessian": hess_r,
            "spin_hessian": hess_s,
        }
        print(
            f"  [V1-b {tag:21s}] F={results['regimes'][tag]['forces']['max_abs_err']:.2e} "
            f"H={results['regimes'][tag]['effective_field']['max_abs_err']:.2e} "
            f"Tau={results['regimes'][tag]['torque']['max_abs_err']:.2e} "
            f"Str={stress_soc['max_abs_err']:.2e} Hr={hess_r['max_abs_err']:.2e} Hs={hess_s['max_abs_err']:.2e}",
            flush=True,
        )

    # (c) Decoupled Non-SOC DIrreps: Forces, Field, Torque, AND Force-Constant Hessian!
    dec_model = DecoupledNonSOCTritonMLIP(width=4, n_rbf=10, backend="triton").to(device).eval()
    p = pos.detach().clone().requires_grad_(True)
    s = spin_canted.detach().clone().requires_grad_(True)
    e_dec = dec_model(p, s, species_d, graph, shifts_d)
    gp, gs = torch.autograd.grad(e_dec, (p, s))
    assert dec_model.conv1.last_impl == "triton"
    f_an, h_an = -gp.detach(), -gs.detach()
    tau_an = torch.cross(spin_canted, h_an, dim=-1)
    f_fd = -central_fd_grad(lambda x: dec_model(x, spin_canted, species_d, graph, shifts_d), pos, delta)
    h_fd = -central_fd_grad(lambda y: dec_model(pos, y, species_d, graph, shifts_d), spin_canted, delta)
    tau_fd = torch.cross(spin_canted, h_fd, dim=-1)
    hess_dec, _ = hessian_audit(lambda x: dec_model(x, spin_canted, species_d, graph, shifts_d), pos, delta)
    results["regimes"]["nosoc_dirreps"] = {
        "backend_impl": [dec_model.conv1.last_impl],
        "nosoc_variant": dec_model.conv1.nosoc_variant,
        "forces": error_stats(f_an, f_fd),
        "effective_field": error_stats(h_an, h_fd),
        "torque": error_stats(tau_an, tau_fd),
        "hessian": hess_dec,
    }
    print(
        f"  [V1-c nosoc_dirreps] F={results['regimes']['nosoc_dirreps']['forces']['max_abs_err']:.2e} "
        f"H={results['regimes']['nosoc_dirreps']['effective_field']['max_abs_err']:.2e} "
        f"Tau={results['regimes']['nosoc_dirreps']['torque']['max_abs_err']:.2e} "
        f"Hr={hess_dec['max_abs_err']:.2e} (sym={hess_dec['symmetry_err']:.1e})",
        flush=True,
    )

    # (d) Hybrid Couple (Non-SOC -> Couple -> SOC): Forces, Field, Torque, AND Force-Constant Hessian!
    hyb_model = HybridCoupleTritonMLIP(width=4, n_rbf=10, backend="triton").to(device).eval()
    p = pos.detach().clone().requires_grad_(True)
    s = spin_canted.detach().clone().requires_grad_(True)
    e_hyb = hyb_model(p, s, species_d, graph, shifts_d)
    gp, gs = torch.autograd.grad(e_hyb, (p, s))
    assert hyb_model.conv_dec.last_impl == "triton" and hyb_model.conv_soc.last_impl == "triton"
    f_an, h_an = -gp.detach(), -gs.detach()
    tau_an = torch.cross(spin_canted, h_an, dim=-1)
    f_fd = -central_fd_grad(lambda x: hyb_model(x, spin_canted, species_d, graph, shifts_d), pos, delta)
    h_fd = -central_fd_grad(lambda y: hyb_model(pos, y, species_d, graph, shifts_d), spin_canted, delta)
    tau_fd = torch.cross(spin_canted, h_fd, dim=-1)
    hess_hyb, _ = hessian_audit(lambda x: hyb_model(x, spin_canted, species_d, graph, shifts_d), pos, delta)
    results["regimes"]["hybrid_couple"] = {
        "backend_impl": [hyb_model.conv_dec.last_impl, hyb_model.conv_soc.last_impl],
        "forces": error_stats(f_an, f_fd),
        "effective_field": error_stats(h_an, h_fd),
        "torque": error_stats(tau_an, tau_fd),
        "hessian": hess_hyb,
    }
    print(
        f"  [V1-d hybrid_couple] F={results['regimes']['hybrid_couple']['forces']['max_abs_err']:.2e} "
        f"H={results['regimes']['hybrid_couple']['effective_field']['max_abs_err']:.2e} "
        f"Tau={results['regimes']['hybrid_couple']['torque']['max_abs_err']:.2e} "
        f"Hr={hess_hyb['max_abs_err']:.2e} (sym={hess_hyb['symmetry_err']:.1e})",
        flush=True,
    )

    # (e) M5 StreamingConvolution.energy_and_forces
    ir_in_m5 = o3.Irreps("8x0e")
    ir_edge_m5 = o3.Irreps("1x0e + 1x1o + 1x2e")
    mid_m5, ins_m5 = uvu_instructions(ir_in_m5, ir_edge_m5, lmax_out=2)
    conv_m5 = o3.TensorProductConv(ir_in_m5, ir_edge_m5, mid_m5, ins_m5, backend="triton", edge_scale=1.0 / math.sqrt(8.0)).to(
        device
    )
    sh_m5 = o3.SphericalHarmonics(ir_edge_m5, normalize=True, normalization="component").to(device)
    rbf_m5 = SmoothRBF(n_rbf=10).to(device)
    rad_m5 = radial_mlp(10, 16, conv_m5.weight_numel).to(device)
    head_m5 = nn.Sequential(o3.Linear(mid_m5, "8x0e"), nn.SiLU(), nn.Linear(8, 1, bias=False)).to(device)
    x_frozen = torch.randn(16, 8, generator=gen, dtype=torch.float64).to(device)
    shifts_m5 = -shifts_d

    def edge_features_m5(disp, _edge_ids):
        return sh_m5(disp), rbf_m5(disp.norm(dim=-1))

    streaming = StreamingConvolution(conv_m5, edge_features_m5, rad_m5, max_edges=32, max_nodes=8)
    _, f_m5 = streaming.energy_and_forces(x_frozen, pos, graph, lambda out: head_m5(out).squeeze(-1), shifts=shifts_m5)
    assert conv_m5.last_impl == "triton"
    f_m5_fd = -central_fd_grad(
        lambda x: streaming.energy_and_forces(x_frozen, x, graph, lambda out: head_m5(out).squeeze(-1), shifts=shifts_m5)[0],
        pos,
        delta,
    )
    results["regimes"]["m5_streaming"] = {
        "backend_impl": [conv_m5.last_impl],
        "max_edges": 32,
        "max_nodes": 8,
        "forces": error_stats(f_m5, f_m5_fd),
    }
    print(f"  [V1-e m5_streaming]  F={results['regimes']['m5_streaming']['forces']['max_abs_err']:.2e}", flush=True)

    # Assert every FD check passed!
    for name, block in results["regimes"].items():
        for k in ("forces", "effective_field", "torque", "virial_stress", "hessian", "spin_hessian"):
            if k in block and not block[k]["pass"]:
                raise AssertionError(f"V1 check failed for {name}.{k}: {block[k]}")

    # --- Physical Observable (d): Gamma-point Harmonic Phonons of Trained 100%-MLIP alpha-Fe BCC ---
    pos_bcc, _, src_b, dst_b, _, shifts_b, sp_b = periodic_bcc_supercell(LATTICE_A, polar=False)
    g_bcc = Graph(src_b.to(device), dst_b.to(device), 16)
    shifts_bd = shifts_b.to(device)
    sp_bd = sp_b.to(device)
    pos_eq, max_f_eq = relax_positions(lambda x: o3_trained(x, sp_bd, g_bcc, shifts_bd), pos_bcc.to(device))

    # Compute exact 48x48 FP64 Hessian via 2nd-order S-form autograd
    p_eq = pos_eq.detach().clone().requires_grad_(True)
    g_eq = torch.autograd.grad(o3_trained(p_eq, sp_bd, g_bcc, shifts_bd), p_eq, create_graph=True)[0]
    h_ph = torch.stack(
        [torch.autograd.grad(g_eq.view(-1)[k], p_eq, retain_graph=k < 47)[0].detach().reshape(-1) for k in range(48)], dim=0
    )
    h_ph_sym_err = float((h_ph - h_ph.T).abs().max().item())
    dyn = 0.5 * (h_ph + h_ph.T) / FE_MASS_EFF  # fs^-2
    eigvals = torch.linalg.eigvalsh(dyn)
    # Frequency in THz: sign(lam) * sqrt(|lam|) / (2*pi) * 1000
    freqs_thz = (torch.sign(eigvals) * eigvals.abs().sqrt() / (2.0 * math.pi) * 1000.0).cpu().tolist()
    acoustic_modes = sorted(freqs_thz, key=abs)[:3]
    optical_modes = sorted(f for f in freqs_thz if f not in acoustic_modes)
    results["gamma_phonons_fe_bcc"] = {
        "relaxed_max_force_eV_per_A": max_f_eq,
        "hessian_symmetry_err": h_ph_sym_err,
        "acoustic_modes_THz": acoustic_modes,
        "max_abs_acoustic_THz": max(abs(x) for x in acoustic_modes),
        "optical_min_THz": min(optical_modes),
        "optical_max_THz": max(optical_modes),
        "num_imaginary_optical": sum(1 for x in optical_modes if x < 0.0),
        "all_frequencies_THz": freqs_thz,
    }
    print(
        f"  [V1-d Gamma Phonons] max|F_eq|={max_f_eq:.2e} eV/A, H_sym={h_ph_sym_err:.2e}, "
        f"acoustic_max={results['gamma_phonons_fe_bcc']['max_abs_acoustic_THz']:.2e} THz, "
        f"optical=[{min(optical_modes):.2f}, {max(optical_modes):.2f}] THz",
        flush=True,
    )

    # --- Physical Observable (e): Collinear (theta = 0) Spin-Hessian / Magnon Spectrum ---
    soc_leg = SOCTritonMLIP(variant="legacy_cross", width=4, n_rbf=10, layers=1, backend="triton").to(device).eval()
    soc_leg.load_state_dict(soc_trained.state_dict(), strict=True)
    pos_mag0, _, _, _, _, shifts_m0, sp_m0 = periodic_bcc_supercell(LATTICE_A, polar=True)
    p_m = pos_mag0.to(device)
    sh_m = shifts_m0.to(device)
    sp_md = sp_m0.to(device)

    def spin_hessian_tensor(model, spin_t):
        s_in = spin_t.detach().clone().requires_grad_(True)
        g_s = torch.autograd.grad(model(p_m, s_in, sp_md, g_bcc, sh_m), s_in, create_graph=True)[0]
        rows = [torch.autograd.grad(g_s.view(-1)[k], s_in, retain_graph=k < 47)[0].detach().reshape(-1) for k in range(48)]
        return torch.stack(rows, dim=0), (-g_s).detach()

    # Exact FM collinear state s_i = +z (theta = 0)
    s_fm = torch.zeros(16, 3, dtype=torch.float64, device=device)
    s_fm[:, 2] = 1.0
    hs_bsh, h_eff_bsh = spin_hessian_tensor(soc_trained, s_fm)
    # Tangent-space (transverse x, y) Riemannian spin stiffness Hessian: H_tan - diag(s_i . H_eff_i)
    xy_idx = [3 * i + c for i in range(16) for c in (0, 1)]
    h_tan = hs_bsh[xy_idx][:, xy_idx]
    shift_diag = torch.tensor(
        [float((s_fm[i] * h_eff_bsh[i]).sum().item()) for i in range(16) for _ in range(2)],
        dtype=torch.float64,
        device=device,
    )
    h_riem = 0.5 * (h_tan + h_tan.T) + torch.diag(shift_diag)
    mag_eigs = torch.linalg.eigvalsh(h_riem).cpu().tolist()

    # Probe LegacyCross Spin Hessian blowup as cone half-angle theta -> 0 (distinct azimuths per atom)
    legacy_probe = []
    for theta in (1e-2, 1e-4, 1e-6, 1e-8, 0.0):
        s_th = torch.zeros(16, 3, dtype=torch.float64, device=device)
        if theta == 0.0:
            s_th[:, 2] = 1.0
        else:
            for i in range(16):
                phi = 2.0 * math.pi * (i + 0.37) / 16.0
                s_th[i, 0] = math.sin(theta) * math.cos(phi)
                s_th[i, 1] = math.sin(theta) * math.sin(phi)
                s_th[i, 2] = math.cos(theta)
        hs_l, _ = spin_hessian_tensor(soc_leg, s_th)
        hs_b, _ = spin_hessian_tensor(soc_trained, s_th)
        finite_l = bool(torch.isfinite(hs_l).all().item())
        legacy_probe.append(
            {
                "theta_rad": theta,
                "bipolar_frobenius_norm": float(hs_b.norm().item()),
                "bipolar_all_finite": bool(torch.isfinite(hs_b).all().item()),
                "legacy_frobenius_norm": float(hs_l.norm().item()) if finite_l else None,
                "legacy_max_abs": float(hs_l.abs().max().item()) if finite_l else None,
                "legacy_all_finite": finite_l,
            }
        )

    results["collinear_spin_hessian_magnons"] = {
        "bipolar_theta0_hessian_symmetry_err": float((hs_bsh - hs_bsh.T).abs().max().item()),
        "bipolar_theta0_frobenius_norm": float(hs_bsh.norm().item()),
        "bipolar_theta0_all_finite": bool(torch.isfinite(hs_bsh).all().item()),
        "bipolar_theta0_riemannian_eig_min_eV": min(mag_eigs),
        "bipolar_theta0_riemannian_eig_max_eV": max(mag_eigs),
        "bipolar_theta0_riemannian_eigs_eV": mag_eigs,
        "theta_sweep_bipolar_vs_legacy": legacy_probe,
    }

    def _fmt(v):
        return f"{v:.2e}" if v is not None else "NaN"

    print(
        f"  [V1-e Collinear Spin-Hessian] BipolarSH(theta=0) ||H_s||_F={hs_bsh.norm():.3e} "
        f"(sym={results['collinear_spin_hessian_magnons']['bipolar_theta0_hessian_symmetry_err']:.1e}) | "
        f"LegacyCross(1e-6)={_fmt(legacy_probe[2]['legacy_frobenius_norm'])}, "
        f"(1e-8)={_fmt(legacy_probe[3]['legacy_frobenius_norm'])}, "
        f"(0.0) finite={legacy_probe[4]['legacy_all_finite']}",
        flush=True,
    )
    return results


# ---------------------------------------------------------------------------
# Validation V2-A: 100%-MLIP O(3) NVE MD (10,000 steps, 5.0 ps, exact T0=300K)
# ---------------------------------------------------------------------------


def run_o3_nve(model: O3TritonMLIP, pos0, vel0, species, graph, shifts, n_steps: int, dt: float, record_every: int = 50):
    pos = pos0.clone()
    vel = vel0.clone()
    n_atoms = pos.shape[0]
    m_eff = FE_MASS_EFF

    def eval_ef(r):
        r_req = r.detach().requires_grad_(True)
        e = model(r_req, species, graph, shifts)
        f = -torch.autograd.grad(e, r_req)[0].detach()
        return e.detach(), f

    e_pot, forces = eval_ef(pos)
    assert model.conv1.last_impl == "triton" and model.conv2.last_impl == "triton"
    e_kin = 0.5 * m_eff * vel.square().sum()
    e_tot0 = float((e_kin + e_pot).item())

    series = []
    all_de = []
    all_temp = []
    max_abs_drift = 0.0

    def record(step, ek, ep):
        nonlocal max_abs_drift
        et = float((ek + ep).item())
        de = (et - e_tot0) / n_atoms
        temp_k = 2.0 * float(ek.item()) / ((3 * n_atoms - 3) * KB_EV_PER_K)
        all_de.append(de)
        all_temp.append(temp_k)
        if abs(de) > max_abs_drift:
            max_abs_drift = abs(de)
        if step % record_every == 0:
            series.append(
                {
                    "step": step,
                    "time_fs": round(step * dt, 6),
                    "delta_E_per_atom_eV": de,
                    "E_kin_per_atom_eV": float(ek.item()) / n_atoms,
                    "E_pot_per_atom_eV": float(ep.item()) / n_atoms,
                    "temperature_K": temp_k,
                }
            )

    record(0, e_kin, e_pot)
    for step in range(1, n_steps + 1):
        vel = vel + (0.5 * dt / m_eff) * forces
        pos = pos + dt * vel
        e_pot, forces = eval_ef(pos)
        vel = vel + (0.5 * dt / m_eff) * forces
        e_kin = 0.5 * m_eff * vel.square().sum()
        record(step, e_kin, e_pot)

    de_t = torch.tensor(all_de, dtype=torch.float64)
    temp_t = torch.tensor(all_temp, dtype=torch.float64)
    t_ps = torch.arange(n_steps + 1, dtype=torch.float64) * (dt / 1000.0)
    t_c = t_ps - t_ps.mean()
    slope_per_ps = float(((t_c * (de_t - de_t.mean())).sum() / t_c.square().sum()).item())

    summary = {
        "n_steps": n_steps,
        "dt_fs": dt,
        "total_time_ps": n_steps * dt / 1000.0,
        "E_tot0_per_atom_eV": e_tot0 / n_atoms,
        "final_delta_E_per_atom_eV": all_de[-1],
        "max_abs_delta_E_per_atom_eV": max_abs_drift,
        "rms_delta_E_per_atom_eV": float(de_t.std(unbiased=False).item()),
        "linear_drift_eV_per_atom_per_ps": slope_per_ps,
        "T0_K": all_temp[0],
        "temp_mean_K": float(temp_t.mean().item()),
        "temp_std_K": float(temp_t.std(unbiased=False).item()),
        "temp_min_K": float(temp_t.min().item()),
        "temp_max_K": float(temp_t.max().item()),
        "backend_impl": [model.conv1.last_impl, model.conv2.last_impl],
        "series": series,
    }
    return summary, pos.detach(), vel.detach(), float((e_kin + e_pot).item())


def make_exact_temp_velocities(n_atoms: int, target_temp_k: float, seed: int) -> torch.Tensor:
    """Zero-COM-momentum velocities rescaled to exact kinetic temperature target_temp_k (3N-3 DOFs)."""
    gen = torch.Generator().manual_seed(seed)
    vel = torch.randn(n_atoms, 3, generator=gen, dtype=torch.float64)
    vel = vel - vel.mean(dim=0, keepdim=True)
    ek = 0.5 * FE_MASS_EFF * vel.square().sum().item()
    ek_target = 0.5 * (3 * n_atoms - 3) * KB_EV_PER_K * target_temp_k
    return vel * math.sqrt(ek_target / ek)


def run_v2a(device: torch.device, model_fp64: O3TritonMLIP, train_metrics: dict, n_steps: int = 10000, dt: float = 0.5):
    print(f"\n=== Running Validation V2-A (100%-MLIP O(3) NVE MD, {n_steps} steps = {n_steps*dt/1000:.1f} ps) ===", flush=True)
    torch.set_default_dtype(torch.float64)

    pos0, _, src, dst, _, shifts, species = periodic_bcc_supercell(LATTICE_A, polar=False)
    graph = Graph(src.to(device), dst.to(device), 16)
    species_d = species.to(device)
    shifts_d = shifts.to(device)

    # Relax equilibrium lattice positions under the trained 100%-MLIP
    pos_eq, max_f_eq = relax_positions(lambda x: model_fp64(x, species_d, graph, shifts_d), pos0.to(device))
    # Rescale initial velocities to EXACT T0 = 300.0 K (zero COM momentum)
    vel_init = make_exact_temp_velocities(16, 300.0, seed=77)
    record_every = max(1, n_steps // 200)

    # FP64 Run 1 + Run 2 (full bitwise determinism check over all n_steps!)
    t0 = time.perf_counter()
    sum64_1, pos64_1, vel64_1, e64_1 = run_o3_nve(
        model_fp64, pos_eq, vel_init.to(device), species_d, graph, shifts_d, n_steps, dt, record_every
    )
    sum64_1["wall_s"] = time.perf_counter() - t0
    _, pos64_2, vel64_2, e64_2 = run_o3_nve(
        model_fp64, pos_eq, vel_init.to(device), species_d, graph, shifts_d, n_steps, dt, record_every
    )
    sum64_1["bitwise_pos_max_diff"] = float((pos64_1 - pos64_2).abs().max().item())
    sum64_1["bitwise_vel_max_diff"] = float((vel64_1 - vel64_2).abs().max().item())
    sum64_1["bitwise_E_diff"] = abs(e64_1 - e64_2)
    sum64_1["bitwise_deterministic"] = bool(torch.equal(pos64_1, pos64_2) and torch.equal(vel64_1, vel64_2))
    assert sum64_1["bitwise_deterministic"], "FP64 O(3) NVE was not bitwise deterministic!"

    # Identical trained weights cast to FP32
    torch.set_default_dtype(torch.float32)
    model_fp32 = O3TritonMLIP(width=8, n_rbf=10, backend="triton").to(device=device, dtype=torch.float32).eval()
    model_fp32.load_state_dict({k: v.float() for k, v in model_fp64.state_dict().items()}, strict=True)
    t0 = time.perf_counter()
    sum32_1, pos32_1, vel32_1, e32_1 = run_o3_nve(
        model_fp32,
        pos_eq.float(),
        vel_init.to(device=device, dtype=torch.float32),
        species_d,
        graph,
        shifts_d.float(),
        n_steps,
        dt,
        record_every,
    )
    sum32_1["wall_s"] = time.perf_counter() - t0
    _, pos32_2, vel32_2, e32_2 = run_o3_nve(
        model_fp32,
        pos_eq.float(),
        vel_init.to(device=device, dtype=torch.float32),
        species_d,
        graph,
        shifts_d.float(),
        n_steps,
        dt,
        record_every,
    )
    sum32_1["bitwise_pos_max_diff"] = float((pos32_1 - pos32_2).abs().max().item())
    sum32_1["bitwise_vel_max_diff"] = float((vel32_1 - vel32_2).abs().max().item())
    sum32_1["bitwise_E_diff"] = abs(e32_1 - e32_2)
    sum32_1["bitwise_deterministic"] = bool(torch.equal(pos32_1, pos32_2) and torch.equal(vel32_1, vel32_2))
    assert sum32_1["bitwise_deterministic"], "FP32 O(3) NVE was not bitwise deterministic!"

    print(
        f"  [V2-A FP64] max|dE|/N={sum64_1['max_abs_delta_E_per_atom_eV']:.3e}, "
        f"rms={sum64_1['rms_delta_E_per_atom_eV']:.3e}, "
        f"drift={sum64_1['linear_drift_eV_per_atom_per_ps']:+.3e} eV/at/ps, "
        f"T={sum64_1['temp_mean_K']:.1f}+/-{sum64_1['temp_std_K']:.1f} K, "
        f"bitwise={sum64_1['bitwise_pos_max_diff']:.1e}",
        flush=True,
    )
    print(
        f"  [V2-A FP32] max|dE|/N={sum32_1['max_abs_delta_E_per_atom_eV']:.3e}, "
        f"rms={sum32_1['rms_delta_E_per_atom_eV']:.3e}, "
        f"drift={sum32_1['linear_drift_eV_per_atom_per_ps']:+.3e} eV/at/ps, "
        f"T={sum32_1['temp_mean_K']:.1f}+/-{sum32_1['temp_std_K']:.1f} K, "
        f"bitwise={sum32_1['bitwise_pos_max_diff']:.1e}",
        flush=True,
    )
    return {
        "num_atoms": 16,
        "num_edges": int(src.numel()),
        "nn_force_fraction": 1.0,
        "morse_scale": 0.0,
        "relaxed_max_force_eV_per_A": max_f_eq,
        "training": train_metrics,
        "fp64": sum64_1,
        "fp32": sum32_1,
    }


# ---------------------------------------------------------------------------
# Validation V2-B: Equilibrated 100%-Neural Coupled Spin-Lattice Dynamics
# ---------------------------------------------------------------------------


def cayley_spin_step(s: torch.Tensor, h_eff: torch.Tensor, gamma_dt_half: float) -> torch.Tensor:
    """Exact norm-preserving Cayley update for s' - s = -((s' + s)/2) x (gamma * dt * H)."""
    w = gamma_dt_half * h_eff
    w2 = (w * w).sum(dim=-1, keepdim=True)
    s_dot_w = (s * w).sum(dim=-1, keepdim=True)
    s_cross_w = torch.cross(s, w, dim=-1)
    return ((1.0 - w2) * s - 2.0 * s_cross_w + 2.0 * s_dot_w * w) / (1.0 + w2)


def min_pair_angle_rad(spin: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> float:
    si = spin.index_select(0, edge_src)
    sj = spin.index_select(0, edge_dst)
    cross_norm = torch.cross(si, sj, dim=-1).norm(dim=-1)
    dot_abs = (si * sj).sum(dim=-1).abs()
    return float(torch.atan2(cross_norm, dot_abs).min().item())


def run_spin_lattice_nve(
    model: CoupledSpinLatticeMLIP,
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    spin0: torch.Tensor,
    species: torch.Tensor,
    graph: Graph,
    shifts: torch.Tensor,
    n_steps: int = 10000,
    dt: float = 0.5,
    gamma: float = GAMMA_LLG,
    max_midpoint_iters: int = 6,
    record_every: int = 50,
):
    """Symmetric Strang-split Velocity-Verlet + adaptive implicit-midpoint Cayley LLG integrator."""
    pos = pos0.clone()
    vel = vel0.clone()
    spin = spin0.clone()
    n_atoms = pos.shape[0]
    m_eff = FE_MASS_EFF
    tol = 1e-9 if pos0.dtype == torch.float64 else 1e-6

    def eval_ef(r, s):
        r_in = r.detach().requires_grad_(True)
        e = model(r_in, s.detach(), species, graph, shifts)
        f = -torch.autograd.grad(e, r_in)[0].detach()
        return e.detach(), f

    def eval_h_mag_geom(geom, s):
        # Position is fixed during the Strang spin sub-step: reuse precomputed geometry/radial weights!
        s_in = s.detach().requires_grad_(True)
        e_m = model.magnetic_energy_from_geom(geom, s_in, graph)
        return -torch.autograd.grad(e_m, s_in)[0].detach()

    e_pot, forces = eval_ef(pos, spin)
    assert model.lattice.conv1.last_impl == "triton" and model.magnetic.conv1.last_impl == "triton"
    e_kin = 0.5 * m_eff * vel.square().sum()
    e_tot0 = float((e_kin + e_pot).item())

    series = []
    all_de = []
    all_temp = []
    max_abs_drift = 0.0
    max_norm_err = 0.0
    min_angle_overall = float("inf")
    total_mid_iters = 0
    diverged = False
    divergence_step = None
    divergence_angle_rad = None
    divergence_reason = None

    def record(step, ek, ep, sp):
        nonlocal max_abs_drift, max_norm_err, min_angle_overall
        et = float((ek + ep).item())
        de = (et - e_tot0) / n_atoms
        norm_err = float((sp.norm(dim=-1) - 1.0).abs().max().item())
        theta_min = min_pair_angle_rad(sp, graph.edge_src, graph.edge_dst)
        temp_k = 2.0 * float(ek.item()) / ((3 * n_atoms - 3) * KB_EV_PER_K)
        if not (math.isfinite(de) and math.isfinite(norm_err) and math.isfinite(theta_min)):
            return False, theta_min, de
        all_de.append(de)
        all_temp.append(temp_k)
        if abs(de) > max_abs_drift:
            max_abs_drift = abs(de)
        if norm_err > max_norm_err:
            max_norm_err = norm_err
        if theta_min < min_angle_overall:
            min_angle_overall = theta_min
        if step % record_every == 0:
            series.append(
                {
                    "step": step,
                    "time_fs": round(step * dt, 6),
                    "delta_E_per_atom_eV": de,
                    "max_spin_norm_err": norm_err,
                    "min_pair_angle_rad": theta_min,
                    "temperature_K": temp_k,
                }
            )
        return True, theta_min, de

    _, last_theta, _ = record(0, e_kin, e_pot, spin)
    gamma_dt_half = 0.5 * gamma * dt
    h_prev = None

    for step in range(1, n_steps + 1):
        vel = vel + (0.5 * dt / m_eff) * forces
        pos = pos + (0.5 * dt) * vel

        with torch.no_grad():
            geom = model.precompute_magnetic_geom(pos, species, graph, shifts)
        s_next = cayley_spin_step(spin, h_prev, gamma_dt_half) if h_prev is not None else spin
        prev_theta = last_theta
        h_mid_last = None
        for it in range(1, max_midpoint_iters + 1):
            s_mid = 0.5 * (spin + s_next)
            h_mid = eval_h_mag_geom(geom, s_mid)
            if not torch.isfinite(h_mid).all():
                diverged = True
                divergence_step = step
                divergence_angle_rad = prev_theta
                divergence_reason = "non-finite effective magnetic field H_eff"
                break
            h_mid_last = h_mid
            s_new = cayley_spin_step(spin, h_mid, gamma_dt_half)
            delta_s = float((s_new - s_next).abs().max().item())
            s_next = s_new
            if delta_s < tol and (it >= 2 or h_prev is not None):
                total_mid_iters += it
                break
        else:
            total_mid_iters += max_midpoint_iters
        if diverged:
            break
        spin = s_next
        h_prev = h_mid_last

        pos = pos + (0.5 * dt) * vel
        e_pot, forces = eval_ef(pos, spin)
        if not (torch.isfinite(e_pot).all() and torch.isfinite(forces).all()):
            diverged = True
            divergence_step = step
            divergence_angle_rad = min_pair_angle_rad(spin, graph.edge_src, graph.edge_dst)
            divergence_reason = "non-finite energy or force"
            break
        vel = vel + (0.5 * dt / m_eff) * forces
        e_kin = 0.5 * m_eff * vel.square().sum()

        ok, theta_min, de = record(step, e_kin, e_pot, spin)
        if not ok:
            diverged = True
            divergence_step = step
            divergence_angle_rad = prev_theta
            divergence_reason = "non-finite observable"
            break
        last_theta = theta_min
        if divergence_step is None and abs(de) > 1.0:
            divergence_step = step
            divergence_angle_rad = theta_min
            divergence_reason = f"|dE|/N exceeded 1.0 eV/atom ({de:.3e} eV/atom at theta_min={theta_min:.3e} rad)"

    de_t = torch.tensor(all_de, dtype=torch.float64)
    temp_t = torch.tensor(all_temp, dtype=torch.float64)
    n_done = len(all_de) - 1
    if n_done >= 2:
        t_ps = torch.arange(n_done + 1, dtype=torch.float64) * (dt / 1000.0)
        t_c = t_ps - t_ps.mean()
        slope_per_ps = float(((t_c * (de_t - de_t.mean())).sum() / t_c.square().sum()).item())
    else:
        slope_per_ps = 0.0

    summary = {
        "variant": model.magnetic.variant,
        "dtype": str(pos0.dtype).replace("torch.", ""),
        "n_steps_requested": n_steps,
        "n_steps_completed": n_done,
        "dt_fs": dt,
        "gamma_eV_inv_fs_inv": gamma,
        "total_time_ps": n_done * dt / 1000.0,
        "avg_midpoint_iters": total_mid_iters / max(1, n_done),
        "E_tot0_per_atom_eV": e_tot0 / n_atoms,
        "final_delta_E_per_atom_eV": all_de[-1],
        "max_abs_delta_E_per_atom_eV": max_abs_drift,
        "rms_delta_E_per_atom_eV": float(de_t.std(unbiased=False).item()),
        "linear_drift_eV_per_atom_per_ps": slope_per_ps,
        "T0_K": all_temp[0],
        "temp_mean_K": float(temp_t.mean().item()),
        "temp_std_K": float(temp_t.std(unbiased=False).item()),
        "temp_min_K": float(temp_t.min().item()),
        "temp_max_K": float(temp_t.max().item()),
        "max_spin_norm_err": max_norm_err,
        "min_pair_angle_rad": min_angle_overall,
        "diverged": diverged or (divergence_step is not None),
        "divergence_step": divergence_step,
        "divergence_angle_rad": divergence_angle_rad,
        "divergence_reason": divergence_reason,
        "backend_impl": [model.lattice.conv1.last_impl, model.magnetic.conv1.last_impl],
        "series": series,
    }
    return summary, pos.detach(), spin.detach()


def run_v2b(
    device: torch.device,
    o3_trained: O3TritonMLIP,
    soc_trained: SOCTritonMLIP,
    soc_metrics: dict,
    n_steps: int = 10000,
    dt: float = 0.5,
):
    print(
        f"\n=== Running Validation V2-B (Equilibrated 100%-Neural Spin-Lattice Dynamics, "
        f"{n_steps} steps = {n_steps*dt/1000:.1f} ps, gamma={GAMMA_LLG:.5f} eV^-1 fs^-1) ===",
        flush=True,
    )
    torch.set_default_dtype(torch.float64)

    pos0, _, src, dst, _, shifts, species = periodic_bcc_supercell(LATTICE_A, polar=False)
    graph = Graph(src.to(device), dst.to(device), 16)
    species_d = species.to(device)
    shifts_d = shifts.to(device)

    # Near-collinear canted spin texture around +z so bonded pairs smoothly cross theta -> 0
    tilt = torch.zeros(16, 3, dtype=torch.float64)
    for i in range(16):
        ang = 0.015 + 0.06 * ((i % 4) / 3.0)
        phi = 0.45 * i + (0.04 if i >= 8 else 0.0)
        tilt[i, 0] = math.sin(ang) * math.cos(phi)
        tilt[i, 1] = math.sin(ang) * math.sin(phi)
        tilt[i, 2] = math.cos(ang)
    tilt[0] = torch.tensor([0.008, 0.002, math.sqrt(1.0 - 0.008**2 - 0.002**2)], dtype=torch.float64)
    tilt[8] = torch.tensor([0.005, -0.003, math.sqrt(1.0 - 0.005**2 - 0.003**2)], dtype=torch.float64)
    spin_init = unit_vec(tilt).to(device)

    # Build 100%-neural coupled models (BipolarSH FP64, BipolarSH FP32, matched LegacyCross FP64)
    soc_leg_fp64 = SOCTritonMLIP(variant="legacy_cross", width=4, n_rbf=10, layers=1, backend="triton").to(device).eval()
    soc_leg_fp64.load_state_dict(soc_trained.state_dict(), strict=True)

    coupled_bsh_fp64 = CoupledSpinLatticeMLIP(o3_trained, soc_trained).eval()
    coupled_leg_fp64 = CoupledSpinLatticeMLIP(o3_trained, soc_leg_fp64).eval()

    torch.set_default_dtype(torch.float32)
    o3_fp32 = O3TritonMLIP(width=8, n_rbf=10, backend="triton").to(device=device, dtype=torch.float32).eval()
    o3_fp32.load_state_dict({k: v.float() for k, v in o3_trained.state_dict().items()}, strict=True)
    soc_bsh_fp32 = (
        SOCTritonMLIP(variant="bipolar", width=4, n_rbf=10, layers=1, backend="triton")
        .to(device=device, dtype=torch.float32)
        .eval()
    )
    soc_bsh_fp32.load_state_dict({k: v.float() for k, v in soc_trained.state_dict().items()}, strict=True)
    coupled_bsh_fp32 = CoupledSpinLatticeMLIP(o3_fp32, soc_bsh_fp32).eval()

    torch.set_default_dtype(torch.float64)
    # Relax equilibrium crystal geometry under the full coupled BipolarSH potential!
    pos_eq, max_f_eq = relax_positions(lambda x: coupled_bsh_fp64(x, spin_init, species_d, graph, shifts_d), pos0.to(device))
    vel_init = make_exact_temp_velocities(16, 300.0, seed=123).to(device)
    init_min_ang = min_pair_angle_rad(spin_init, graph.edge_src, graph.edge_dst)
    print(f"  Relaxed equilibrium max|F|={max_f_eq:.2e} eV/A, initial theta_min={init_min_ang:.3e} rad", flush=True)

    record_every = max(1, n_steps // 200)

    # 1. BipolarSH SOC (FP64) + full 10,000-step bitwise determinism repeat
    t0 = time.perf_counter()
    sum_bsh64, pos_b1, spin_b1 = run_spin_lattice_nve(
        coupled_bsh_fp64, pos_eq, vel_init, spin_init, species_d, graph, shifts_d, n_steps, dt, GAMMA_LLG, 4, record_every
    )
    sum_bsh64["wall_s"] = time.perf_counter() - t0
    print(
        f"  [V2-B bipolar_fp64 run1] steps={sum_bsh64['n_steps_completed']}/{n_steps} "
        f"max|dE|/N={sum_bsh64['max_abs_delta_E_per_atom_eV']:.3e} rms={sum_bsh64['rms_delta_E_per_atom_eV']:.3e} "
        f"drift={sum_bsh64['linear_drift_eV_per_atom_per_ps']:+.3e} "
        f"T={sum_bsh64['temp_mean_K']:.1f}+/-{sum_bsh64['temp_std_K']:.1f}K "
        f"norm={sum_bsh64['max_spin_norm_err']:.2e} th_min={sum_bsh64['min_pair_angle_rad']:.2e} "
        f"avg_it={sum_bsh64['avg_midpoint_iters']:.2f} ({sum_bsh64['wall_s']:.1f}s)",
        flush=True,
    )
    _, pos_b2, spin_b2 = run_spin_lattice_nve(
        coupled_bsh_fp64, pos_eq, vel_init, spin_init, species_d, graph, shifts_d, n_steps, dt, GAMMA_LLG, 4, record_every
    )
    sum_bsh64["bitwise_pos_max_diff"] = float((pos_b1 - pos_b2).abs().max().item())
    sum_bsh64["bitwise_spin_max_diff"] = float((spin_b1 - spin_b2).abs().max().item())
    sum_bsh64["bitwise_deterministic"] = bool(torch.equal(pos_b1, pos_b2) and torch.equal(spin_b1, spin_b2))
    assert sum_bsh64["bitwise_deterministic"], "BipolarSH FP64 spin-lattice trajectory was not bitwise deterministic!"
    print(
        f"  [V2-B bipolar_fp64 det ] bitwise_pos={sum_bsh64['bitwise_pos_max_diff']:.1e} "
        f"bitwise_spin={sum_bsh64['bitwise_spin_max_diff']:.1e}",
        flush=True,
    )

    # 2. BipolarSH SOC (FP32)
    t0 = time.perf_counter()
    sum_bsh32, _, _ = run_spin_lattice_nve(
        coupled_bsh_fp32,
        pos_eq.float(),
        vel_init.float(),
        spin_init.float(),
        species_d,
        graph,
        shifts_d.float(),
        n_steps,
        dt,
        GAMMA_LLG,
        4,
        record_every,
    )
    sum_bsh32["wall_s"] = time.perf_counter() - t0
    print(
        f"  [V2-B bipolar_fp32     ] steps={sum_bsh32['n_steps_completed']}/{n_steps} "
        f"max|dE|/N={sum_bsh32['max_abs_delta_E_per_atom_eV']:.3e} rms={sum_bsh32['rms_delta_E_per_atom_eV']:.3e} "
        f"drift={sum_bsh32['linear_drift_eV_per_atom_per_ps']:+.3e} "
        f"T={sum_bsh32['temp_mean_K']:.1f}+/-{sum_bsh32['temp_std_K']:.1f}K "
        f"norm={sum_bsh32['max_spin_norm_err']:.2e} th_min={sum_bsh32['min_pair_angle_rad']:.2e} "
        f"avg_it={sum_bsh32['avg_midpoint_iters']:.2f} ({sum_bsh32['wall_s']:.1f}s)",
        flush=True,
    )

    # 3. Legacy normalized cross-product SOC (FP64, identical weights!)
    t0 = time.perf_counter()
    sum_leg64, _, _ = run_spin_lattice_nve(
        coupled_leg_fp64, pos_eq, vel_init, spin_init, species_d, graph, shifts_d, n_steps, dt, GAMMA_LLG, 4, record_every
    )
    sum_leg64["wall_s"] = time.perf_counter() - t0
    print(
        f"  [V2-B legacy_cross_fp64] steps={sum_leg64['n_steps_completed']}/{n_steps} "
        f"max|dE|/N={sum_leg64['max_abs_delta_E_per_atom_eV']:.3e} rms={sum_leg64['rms_delta_E_per_atom_eV']:.3e} "
        f"drift={sum_leg64['linear_drift_eV_per_atom_per_ps']:+.3e} "
        f"T={sum_leg64['temp_mean_K']:.1f}+/-{sum_leg64['temp_std_K']:.1f}K "
        f"norm={sum_leg64['max_spin_norm_err']:.2e} th_min={sum_leg64['min_pair_angle_rad']:.2e} "
        f"div={sum_leg64['diverged']} ({sum_leg64['wall_s']:.1f}s)",
        flush=True,
    )

    return {
        "num_atoms": 16,
        "num_edges": int(src.numel()),
        "neural_force_fraction": 1.0,
        "neural_torque_fraction": 1.0,
        "gamma_eV_inv_fs_inv": GAMMA_LLG,
        "gamma_definition": "1 / hbar (exact natural atomic/MD units)",
        "relaxed_max_force_eV_per_A": max_f_eq,
        "initial_min_pair_angle_rad": init_min_ang,
        "soc_training": soc_metrics,
        "bipolar_fp64": sum_bsh64,
        "bipolar_fp32": sum_bsh32,
        "legacy_cross_fp64": sum_leg64,
    }


def write_markdown(report: dict, md_path: Path):
    gpu = report["gpu"]
    v1 = report["v1_finite_difference"]
    v2a = report["v2a_o3_nve"]
    v2b = report["v2b_spin_lattice"]
    ph = v1["gamma_phonons_fe_bcc"]
    mg = v1["collinear_spin_hessian_magnons"]

    lines = [
        "# JCTC Round-1 Supplemental Physics Validation (Exp 7: V1 Complete Audit & V2 5.0 ps Dynamics)",
        "",
        f"- **GPU:** `{gpu['name']}` (`{gpu['capability']}`, UUID `{gpu['uuid']}`)",
        f"- **Host / Slurm Job:** `{report['hostname']}` / `{report['job_id']}`",
        (
            f"- **Software:** PyTorch `{report['torch_version']}`, Triton `{report['triton_version']}`, "
            f"commit `{report['source_commit']}`"
        ),
        (
            "- **Precision / Determinism:** TF32 disabled, `torch.use_deterministic_algorithms(True)`, "
            "native Triton backend (`last_impl == 'triton'` asserted on all convolutions)."
        ),
        "",
        "---",
        "",
        "## V1: Complete FP64 Analytical S-Form Autograd vs. Central Finite-Difference Audit ($\\delta = 10^{-6}$)",
        "",
        f"Periodic $2\\times 2\\times 2$ BCC supercell ({v1['num_atoms']} atoms, {v1['num_edges']} directed bonds).",
        "",
        "| Symmetry Regime | Observable | Max Abs Error | Rel $L_2$ Error | Extra | Status |",
        "|---|---|---:|---:|---|---|",
    ]
    labels = {
        "o3": "Standard $\\mathrm{O}(3)$",
        "soc_bipolar_canted": "SOC `BipolarSH` (canted)",
        "soc_bipolar_collinear": "SOC `BipolarSH` ($\\theta = 0$ collinear)",
        "nosoc_dirreps": "Decoupled Non-SOC `DIrreps`",
        "hybrid_couple": "Hybrid `Couple` (Non-SOC + SOC)",
        "m5_streaming": "M5 `StreamingConvolution` (tiled)",
    }
    obs_names = {
        "forces": "Forces $\\mathbf{F}_i$ (eV/Å)",
        "effective_field": "Effective field $\\mathbf{H}_i$ (eV)",
        "torque": "Torque $\\boldsymbol{\\tau}_i$ (eV)",
        "virial_stress": "Virial stress $\\boldsymbol{\\sigma}$ (eV/Å$^3$)",
        "hessian": "Force Hessian $\\partial^2 E/\\partial r_i \\partial r_j$ (eV/Å$^2$)",
        "spin_hessian": "Spin Hessian $\\partial^2 E/\\partial s_i \\partial s_j$ (eV)",
    }
    for key, label in labels.items():
        reg = v1["regimes"][key]
        for obs_key in ("forces", "effective_field", "torque", "virial_stress", "hessian", "spin_hessian"):
            if obs_key not in reg:
                continue
            st = reg[obs_key]
            extra = f"sym err `{st['symmetry_err']:.2e}`" if "symmetry_err" in st else "`triton`"
            status = "PASS" if st["pass"] else "FAIL"
            lines.append(
                f"| {label} | {obs_names[obs_key]} | `{st['max_abs_err']:.3e}` | "
                f"`{st['rel_l2_err']:.3e}` | {extra} | **{status}** |"
            )

    lines += [
        "",
        "### V1 Physical Observables from FP64 S-Form Hessians",
        "",
        (
            f"- **$\\Gamma$-Point Harmonic Phonons (trained 100%-MLIP $\\alpha$-Fe BCC):** "
            f"relaxed `max|F| = {ph['relaxed_max_force_eV_per_A']:.2e}` eV/Å, "
            f"Hessian symmetry err `{ph['hessian_symmetry_err']:.2e}`, "
            f"3 acoustic modes `max |omega_ac| = {ph['max_abs_acoustic_THz']:.2e}` THz (`≈ 0`), "
            f"45 optical/zone-folded modes `[{ph['optical_min_THz']:.2f}, {ph['optical_max_THz']:.2f}]` THz "
            f"(imaginary optical modes: `{ph['num_imaginary_optical']}`)."
        ),
        (
            f"- **Collinear ($\\theta = 0$) Spin-Hessian / Magnon Spectrum:** "
            f"`BipolarSH` yields finite, symmetric (`{mg['bipolar_theta0_hessian_symmetry_err']:.2e}`) Spin Hessian "
            f"(`||H_s||_F = {mg['bipolar_theta0_frobenius_norm']:.3e}` eV, Riemannian eigenvalues "
            f"`[{mg['bipolar_theta0_riemannian_eig_min_eV']:.3e}, {mg['bipolar_theta0_riemannian_eig_max_eV']:.3e}]` eV), "
            "whereas `LegacyCross` diverges as $\\propto 1/\\theta^2$:"
        ),
        "",
        "| $\\theta$ (rad) | `BipolarSH` $\\|H_s\\|_F$ (eV) | `LegacyCross` $\\|H_s\\|_F$ (eV) | `LegacyCross` Finite? |",
        "|---:|---:|---:|---|",
    ]
    for row in mg["theta_sweep_bipolar_vs_legacy"]:
        leg_str = f"`{row['legacy_frobenius_norm']:.3e}`" if row["legacy_all_finite"] else "**NaN / Singular**"
        lines.append(
            f"| `{row['theta_rad']:.1e}` | `{row['bipolar_frobenius_norm']:.3e}` | {leg_str} | "
            f"`{row['legacy_all_finite']}` |"
        )

    f64, f32 = v2a["fp64"], v2a["fp32"]
    tr = v2a["training"]
    lines += [
        "",
        "---",
        "",
        "## V2-A: Genuine 100%-MLIP $\\mathrm{O}(3)$ NVE Molecular Dynamics (Velocity-Verlet, 10,000 steps, 5.0 ps)",
        "",
        (
            f"Periodic 16-atom $\\alpha$-Fe BCC supercell (`morse_scale = 0.0`, **`nn_force_fraction = 1.000`**; "
            f"trained 2-layer Triton $\\mathrm{{O}}(3)$ MLIP val `E_MAE = {tr['val_energy_mae_meV_per_atom']:.3f}` meV/atom, "
            f"`F_MAE = {tr['val_force_mae_meV_per_A']:.3f}` meV/Å; exact $T_0 = {f64['T0_K']:.1f}$ K, $\\Delta t = 0.5$ fs)."
        ),
        "",
        (
            "| Precision | Max $|\\Delta E|/N$ (eV/atom) | RMS $\\sigma_E/N$ (eV/atom) | "
            "Linear Drift (eV/atom/ps) | $T$ Mean $\\pm$ Std (K) | Bitwise $\\max|\\mathbf{r}_1 - \\mathbf{r}_2|$ | Wall (s) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| **FP64 (Triton)** | `{f64['max_abs_delta_E_per_atom_eV']:.3e}` | "
            f"`{f64['rms_delta_E_per_atom_eV']:.3e}` | `{f64['linear_drift_eV_per_atom_per_ps']:+.3e}` | "
            f"`{f64['temp_mean_K']:.1f} ± {f64['temp_std_K']:.1f}` | "
            f"`{f64['bitwise_pos_max_diff']:.1e}` (exact) | `{f64['wall_s']:.1f}` |"
        ),
        (
            f"| **FP32 (Triton)** | `{f32['max_abs_delta_E_per_atom_eV']:.3e}` | "
            f"`{f32['rms_delta_E_per_atom_eV']:.3e}` | `{f32['linear_drift_eV_per_atom_per_ps']:+.3e}` | "
            f"`{f32['temp_mean_K']:.1f} ± {f32['temp_std_K']:.1f}` | "
            f"`{f32['bitwise_pos_max_diff']:.1e}` (exact) | `{f32['wall_s']:.1f}` |"
        ),
        "",
        "---",
        "",
        "## V2-B: Equilibrated 100%-Neural Coupled Spin–Lattice Symplectic Dynamics (10,000 steps, 5.0 ps)",
        "",
        (
            "Symmetric Strang-split Velocity-Verlet + adaptive implicit-midpoint Cayley LLG "
            f"($\\gamma = 1/\\hbar = {v2b['gamma_eV_inv_fs_inv']:.5f}\\,\\mathrm{{eV}}^{{-1}}\\mathrm{{fs}}^{{-1}}$, "
            f"$\\Delta t = 0.5$ fs, **`neural_force_fraction = 1.000`**, **`neural_torque_fraction = 1.000`**, "
            f"relaxed `max|F| = {v2b['relaxed_max_force_eV_per_A']:.2e}` eV/Å, "
            f"initial $\\theta_{{\\min}} = {v2b['initial_min_pair_angle_rad']:.3e}$ rad)."
        ),
        "",
        (
            "| Model & Precision | Steps | Max $|\\Delta E|/N$ (eV/atom) | RMS $\\sigma_E/N$ (eV/atom) | "
            "Linear Drift (eV/atom/ps) | $T$ Mean $\\pm$ Std (K) | $\\max_i |\\|\\mathbf{s}_i\\|-1|$ | "
            "$\\min_t \\theta_{\\min}(t)$ (rad) | Status |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    bsh64 = v2b["bipolar_fp64"]
    for k, name in (
        ("bipolar_fp64", "**`BipolarSH` SOC (FP64)**"),
        ("bipolar_fp32", "`BipolarSH` SOC (FP32)"),
        ("legacy_cross_fp64", "Legacy Cross-Product SOC (FP64)"),
    ):
        b = v2b[k]
        if b["diverged"]:
            st = f"**DIVERGED** (step {b['divergence_step']}, $\\theta={b['divergence_angle_rad']:.2e}$ rad)"
        elif b["max_abs_delta_E_per_atom_eV"] > 1e-3:
            r_max = b["max_abs_delta_E_per_atom_eV"] / max(bsh64["max_abs_delta_E_per_atom_eV"], 1e-18)
            r_dr = abs(b["linear_drift_eV_per_atom_per_ps"]) / max(abs(bsh64["linear_drift_eV_per_atom_per_ps"]), 1e-18)
            st = f"**SEVERE DRIFT** (`{r_max:.0f}×` max $|\\Delta E|/N$, `{r_dr:.2e}×` drift)"
        else:
            extra = " (bitwise `0.0`)" if b.get("bitwise_deterministic") else ""
            st = f"**CONSERVED**{extra}"
        lines.append(
            f"| {name} | {b['n_steps_completed']}/{b['n_steps_requested']} | "
            f"`{b['max_abs_delta_E_per_atom_eV']:.3e}` | `{b['rms_delta_E_per_atom_eV']:.3e}` | "
            f"`{b['linear_drift_eV_per_atom_per_ps']:+.3e}` | `{b['temp_mean_K']:.1f} ± {b['temp_std_K']:.1f}` | "
            f"`{b['max_spin_norm_err']:.2e}` | `{b['min_pair_angle_rad']:.3e}` | {st} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--md", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--delta", type=float, default=1e-6)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(), "exp7_jctc_validation.py requires a CUDA GPU!"
    device = torch.device("cuda:0")
    gpu = gpu_info()

    try:
        import triton

        triton_ver = triton.__version__
    except Exception:
        triton_ver = None

    started = time.perf_counter()
    o3_trained, o3_train_metrics = train_o3_mlip(device)
    soc_trained, soc_train_metrics = train_soc_magnetic_mlip(device)
    v1 = run_v1(device, o3_trained, soc_trained, delta=args.delta)
    v2a = run_v2a(device, o3_trained, o3_train_metrics, n_steps=args.steps, dt=args.dt)
    v2b = run_v2b(device, o3_trained, soc_trained, soc_train_metrics, n_steps=args.steps, dt=args.dt)

    report = {
        "experiment": "exp7_jctc_validation",
        "revision": "jctc_round1",
        "status": "ok",
        "source_commit": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": socket.gethostname(),
        "gpu": gpu,
        "torch_version": torch.__version__,
        "triton_version": triton_ver,
        "total_wall_s": time.perf_counter() - started,
        "v1_finite_difference": v1,
        "v2a_o3_nve": v2a,
        "v2b_spin_lattice": v2b,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_markdown(report, args.md)
    print(f"\nWrote {args.out} and {args.md} in {report['total_wall_s']:.2f} s", flush=True)


if __name__ == "__main__":
    main()

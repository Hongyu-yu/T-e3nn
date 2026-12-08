#!/usr/bin/env python3
"""Train matched magnetic potentials on forces and torques of a periodic synthetic crystal."""

import argparse
from dataclasses import dataclass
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

from te3nn import o3
from exp3_collinear_bipolar import axial_slice, legacy_cross


VARIANTS = ("hybrid", "pure_soc", "bipolar", "legacy_cross")
CONFIGURATIONS = {"train": 96, "validation": 32}


@dataclass
class Crystal:
    pos: torch.Tensor
    spin: torch.Tensor
    box: torch.Tensor
    axis: torch.Tensor

    def slice(self, indices):
        return Crystal(self.pos[indices], self.spin[indices], self.box[indices], self.axis[indices])

    def to(self, device, dtype):
        return Crystal(*(item.to(device, dtype) for item in (self.pos, self.spin, self.box, self.axis)))


def periodic_bcc_edges():
    # Each A site has one bond to B in its own cell and to B in its seven adjacent cells.
    cells = list(itertools.product(range(2), repeat=3))
    src, dst, images = [], [], []
    for cell in cells:
        for off in itertools.product((-1, 0), repeat=3):
            raw = [index + delta for index, delta in zip(cell, off)]
            wrapped = [index % 2 for index in raw]
            src.append(cells.index(cell))
            dst.append(len(cells) + cells.index(tuple(wrapped)))
            images.append([(index - reduced) // 2 for index, reduced in zip(raw, wrapped)])
    return torch.tensor(cells), torch.tensor(src), torch.tensor(dst), torch.tensor(images)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


class PeriodicGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        _, src, dst, images = periodic_bcc_edges()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("images", images)

    def forward(self, pos, spin, box):
        r = pos[:, self.dst] - pos[:, self.src] + self.images.to(pos.dtype) @ box
        return r, spin[:, self.src], spin[:, self.dst]


def exact_energy(data, geometry):
    r, si, sj = geometry(data.pos, data.spin, data.box)
    radius = r.norm(dim=-1)
    n = data.axis[:, None, :].expand_as(r)
    j = -0.55 * torch.exp(-((radius - 0.84) / 0.34).square())
    k = 0.16 * torch.exp(-((radius - 0.90) / 0.30).square())
    d = 0.045 * torch.exp(-((radius - 0.83) / 0.28).square())
    spin_dot = (si * sj).sum(-1)
    # The chemically distinct A/B motif supplies a polar axis. D changes sign on edge reversal.
    d_vec = d[..., None] * torch.cross(n, unit(r), dim=-1)
    dmi = (d_vec * torch.cross(si, sj, dim=-1)).sum(-1)
    onsite = 0.05 * (data.spin * data.axis[:, None, :]).sum(-1).square()
    return (j * spin_dot + k * spin_dot.square() + dmi).sum(-1) + onsite.sum(-1)


def observables(fn, data, create_graph=False):
    p = data.pos.detach().requires_grad_()
    s = data.spin.detach().requires_grad_()
    energies = fn(Crystal(p, s, data.box, data.axis))
    dpos, dspin = torch.autograd.grad(energies.sum(), (p, s), create_graph=create_graph)
    return energies / s.shape[-2], -dpos, torch.cross(s, -dspin, dim=-1)


def make_crystals(size, near, seed):
    # Generate on the host in FP64 so both precisions use the same samples and reference labels.
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.rand(*shape, generator=gen, dtype=torch.float64)
    normal = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    cells, _, _, _ = periodic_bcc_edges()
    polar_offset = torch.tensor([.055, -.046, .062], dtype=torch.float64)
    sites = torch.cat((cells, cells + .5 + polar_offset))
    strain = torch.eye(3, dtype=torch.float64) + .035 * normal(size, 3, 3)
    pos = (sites + .035 * normal(size, 16, 3)) @ strain
    box = 2 * strain
    axis = unit(polar_offset @ strain)
    direction = unit(normal(size, 1, 3))
    tangent = normal(size, 8, 3)
    tangent = unit(tangent - (tangent * direction).sum(-1, keepdim=True) * direction)
    if near:
        theta = torch.exp(math.log(1e-6) + rand(size) * math.log(0.2 / 1e-6))
        # Include both endpoints in a held-out diagnostic grid as well as in stochastic batches.
        theta[:2] = torch.tensor([1e-6, 0.2], dtype=torch.float64)
    else:
        theta = torch.acos(1 - 2 * rand(size))
    sign = torch.where(torch.arange(size) % 2 == 0, 1., -1.) if near else torch.ones(size)
    spin_b = (sign * theta.cos())[:, None, None] * direction + theta.sin()[:, None, None] * tangent
    spin = torch.cat((direction.expand(-1, 8, -1), spin_b), dim=1)
    geometry = PeriodicGeometry()
    data = Crystal(pos, spin, box, axis)
    ref = observables(lambda x: exact_energy(x, geometry), data)
    return data, tuple(x.detach() for x in ref), theta


def scalar_mlp(inputs, width, zero=False):
    result = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, 1, bias=False))
    if zero:
        nn.init.zeros_(result[-1].weight)
    return result


class MagneticPotential(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.geometry = PeriodicGeometry()
        self.spin_pair = o3.BipolarSphericalHarmonics(1, 1, 1, 1, -1, -1, normalize_a=False)
        self.pair_axial = axial_slice(self.spin_pair)
        self.spin_quadrupole = o3.SphericalHarmonics(2, False, "component")
        self.register_buffer("centers", torch.linspace(.46, 1.26, 9))
        self.radial = nn.Sequential(nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 6))
        if variant == "hybrid":
            self.decoupled = o3.DIrreps("3x0e|0e + 3x1o|1e + 3x0e|2e")
            self.backbone = o3.DecoupledLinear(self.decoupled, self.decoupled)
            self.couple = o3.Couple(self.decoupled)
            self.ordinary = self.couple.irreps_out
            self.iso_head = scalar_mlp(3, 11)
            self.soc_head = scalar_mlp(9, 8, zero=True)
        else:
            self.bond_spin_tp = o3.FullTensorProduct("1oe", "1ee", filter_ir_out=["1oe"])
            self.ordinary = o3.Irreps("3x0ee + 3x1oe + 3x2ee")
            self.backbone = o3.Linear(self.ordinary, self.ordinary)
            self.soc_head = scalar_mlp(9, 13)
        self.scalar, self.polar, self.quadrupole = [
            next(sl for sl, (_, ir) in zip(self.ordinary.slices(), self.ordinary) if ir == o3.Irrep(label))
            for label in ("0ee", "1oe", "2ee")
        ]

    def parts(self, data):
        r, si, sj = self.geometry(data.pos, data.spin, data.box)
        rhat = unit(r)
        distance = r.norm(dim=-1)
        coefficients = self.radial(torch.exp(-((distance[..., None] - self.centers) / .135).square()))
        spin_dot = (si * sj).sum(-1)
        scalars = coefficients[..., :3] * torch.stack((torch.ones_like(spin_dot), spin_dot, spin_dot.square()), dim=-1)
        cross = legacy_cross(si, sj) if self.variant == "legacy_cross" else self.spin_pair(si, sj)[..., self.pair_axial]
        # Eight bonds meet each site, so each edge carries one eighth of each site's spin quadrupole.
        anisotropy = (self.spin_quadrupole(si) + self.spin_quadrupole(sj)) / 8
        quadrupole = coefficients[..., 3:, None] * anisotropy[..., None, :]
        if self.variant == "hybrid":
            outer = (rhat[..., :, None] * cross[..., None, :]).flatten(-2)
            bond_spin = coefficients[..., 3:, None] * outer[..., None, :]
            feat = self.backbone(torch.cat((scalars, bond_spin.flatten(-2), quadrupole.flatten(-2)), -1))
            iso = feat[..., self.decoupled.slices()[0]]
            feat = self.couple(feat)
        else:
            polar = self.bond_spin_tp(rhat, cross)
            bond_spin = coefficients[..., 3:, None] * polar[..., None, :]
            feat = self.backbone(torch.cat((scalars, bond_spin.flatten(-2), quadrupole.flatten(-2)), -1))
            iso = feat[..., self.scalar]
        dmi = (feat[..., self.polar].unflatten(-1, (3, 3)) * data.axis[:, None, None, :]).sum(-1)
        quad_axis = self.spin_quadrupole(data.axis)
        ani = (feat[..., self.quadrupole].unflatten(-1, (3, 5)) * quad_axis[:, None, None, :]).sum(-1)
        soc = self.soc_head(torch.cat((iso, dmi, ani), dim=-1)).squeeze(-1).sum(-1)
        iso = self.iso_head(iso).squeeze(-1).sum(-1) if self.variant == "hybrid" else torch.zeros_like(soc)
        return iso, soc

    def forward(self, data):
        return sum(self.parts(data))


def validate_oracle(data, geometry):
    case = data.slice(slice(1, 2))
    p, s = case.pos.detach().requires_grad_(), case.spin.detach().requires_grad_()
    fn = lambda x, y: exact_energy(Crystal(x, y, case.box, case.axis), geometry)
    # A five-point finite-difference check independently tests the force/field directional derivative.
    dp, ds = torch.autograd.grad(fn(p, s).sum(), (p, s))
    direction_p = torch.cos(torch.arange(p.numel(), dtype=p.dtype)).reshape_as(p)
    direction_s = torch.sin(torch.arange(s.numel(), dtype=s.dtype)).reshape_as(s)
    h = 1e-4
    fd = sum(weight * fn(p + k * h * direction_p, s + k * h * direction_s) for k, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1))) / (12 * h)
    analytic = (dp * direction_p).sum() + (ds * direction_s).sum()
    torch.testing.assert_close(fd[0], analytic, rtol=1e-9, atol=1e-10)
    return float((fd[0] - analytic).detach().abs())


def symmetry_check(model, data, rtol, atol, *, initial=True):
    base = observables(model, data)
    spin_rotation = o3.rand_matrix(dtype=torch.float64).to(data.pos)
    lattice_rotation = o3.rand_matrix(dtype=torch.float64).to(data.pos)
    cases = {
        "joint_rotation": (data.pos @ lattice_rotation.T, data.spin @ lattice_rotation.T,
                           data.box @ lattice_rotation.T, data.axis @ lattice_rotation.T,
                           base[1] @ lattice_rotation.T, base[2] @ lattice_rotation.T),
        "lattice_inversion": (-data.pos, data.spin, -data.box, -data.axis, -base[1], base[2]),
        "time_reversal": (data.pos, -data.spin, data.box, data.axis, base[1], base[2]),
        "spin_only_rotation": (data.pos, data.spin @ spin_rotation.T, data.box, data.axis,
                               base[1], base[2] @ spin_rotation.T),
        "lattice_only_rotation": (data.pos @ lattice_rotation.T, data.spin,
                                  data.box @ lattice_rotation.T, data.axis @ lattice_rotation.T,
                                  base[1] @ lattice_rotation.T, base[2]),
    }
    errors = {}
    for name, (*items, force, torque) in cases.items():
        actual = observables(model, Crystal(*items))
        expected = (base[0], force, torque)
        if name in ("joint_rotation", "lattice_inversion", "time_reversal") or (initial and model.variant == "hybrid"):
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
        errors[name] = {key: (a - b).abs().max().item() for key, a, b in zip(("energy", "force", "torque"), actual, expected)}
    _, soc = model.parts(data)
    errors["soc_max_absolute_energy"] = soc.abs().max().item()
    if initial and model.variant == "hybrid":
        _, rotated_soc = model.parts(Crystal(*cases["spin_only_rotation"][:4]))
        leakage = (rotated_soc - soc).abs().max().item()
        assert leakage == 0.0 and errors["soc_max_absolute_energy"] == 0.0, errors
        errors["soc_induced_spin_rotation_leakage"] = leakage
        head_gradient = torch.autograd.grad(soc.sum(), model.soc_head[-1].weight)[0].norm().item()
        assert head_gradient > 0
        errors["soc_readout_gradient_norm"] = head_gradient
    return errors


def batch_metrics(pred, refs, scales):
    delta = tuple(a - b for a, b in zip(pred, refs))
    loss = sum((a / scale).square().mean() for a, scale in zip(delta, scales)) / len(delta)
    return loss, [float(a.detach().abs().mean()) for a in delta]


def gpu_info():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,name,pci.bus_id", "--format=csv,noheader",
    ], text=True).strip().splitlines()
    name = torch.cuda.get_device_name(0)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    props = torch.cuda.get_device_properties(0)
    torch_uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
    if torch_uuid:
        row = next(line for line in output if line.split(",")[0].removeprefix("GPU-").lower() == torch_uuid)
    elif mask.startswith("GPU-"):
        row = next(line for line in output if line.startswith(mask))
    elif len(output) == 1:
        row = output[0]
    else:
        row = output[int(mask)]
    uuid, reported_name, pci_bus_id = (value.strip() for value in row.split(","))
    assert name in reported_name or reported_name in name, (name, row)
    return {"uuid": uuid, "name": name, "pci_bus_id": pci_bus_id}


def train(args):
    near = args.variant in ("bipolar", "legacy_cross")
    dtype = {"fp32": torch.float32, "fp64": torch.float64}[args.dtype]
    rtol, atol = (1.3e-6, 1e-5) if dtype == torch.float32 else (1e-9, 1e-10)
    torch.set_default_dtype(dtype)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device(args.device)
    gpu = gpu_info() if dev.type == "cuda" else {"name": None, "uuid": None, "pci_bus_id": None}
    train_h, refs_h, _ = make_crystals(CONFIGURATIONS["train"], near, 156093)
    val_h, vrefs_h, theta = make_crystals(CONFIGURATIONS["validation"], near, 156094)
    oracle_error = validate_oracle(val_h, PeriodicGeometry())
    train_data, val_data = (d.to(dev, dtype) for d in (train_h, val_h))
    train_refs, val_refs = (tuple(t.to(dev, dtype) for t in refs) for refs in (refs_h, vrefs_h))
    scales = tuple(t.square().mean().sqrt() for t in train_refs)
    model = MagneticPotential(args.variant).to(dev, dtype)
    # Near-zero cross directions are sensitive to roundoff under an arbitrary basis change.
    # Verify equivariance on an independent moderate-angle crystal, retaining all near-zero samples for training and metrics.
    check_data, _, _ = make_crystals(8, False, 156095)
    check_data = check_data.to(dev, dtype)
    checks = symmetry_check(model, check_data, rtol, atol)
    count = sum(p.numel() for p in model.parameters())
    print(f"{args.variant} {args.dtype} {dev} seed={args.seed} uuid={gpu['uuid']} parameters={count}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, foreach=False)
    epoch_rows = []
    gen = torch.Generator().manual_seed(args.seed + 5918)
    started = time.perf_counter()
    for epoch in range(args.epochs + 1):
        batch_grad_norms = []
        if epoch:
            for batch in torch.randperm(CONFIGURATIONS["train"], generator=gen).split(args.batch_size):
                ix = batch.to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = observables(model, train_data.slice(ix), create_graph=True)
                refs = tuple(r[ix] for r in train_refs)
                loss, _ = batch_metrics(pred, refs, scales)
                loss.backward()
                grad_norm = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm()
                batch_grad_norms.append(grad_norm.item())
                if not math.isfinite(batch_grad_norms[-1]):
                    raise RuntimeError(f"Non-finite parameter gradient in epoch {epoch}")
                optimizer.step()
        train_loss, train_mae = batch_metrics(observables(model, train_data), train_refs, scales)
        validation = observables(model, val_data)
        val_loss, val_mae = batch_metrics(validation, val_refs, scales)
        row = {
            "epoch": epoch,
            "train_loss": train_loss.item(),
            "validation_loss": val_loss.item(),
            "train_energy_mae": train_mae[0],
            "train_force_mae": train_mae[1],
            "train_torque_mae": train_mae[2],
            "validation_energy_mae": val_mae[0],
            "validation_force_mae": val_mae[1],
            "validation_torque_mae": val_mae[2],
            "parameter_grad_norm_median": float(torch.tensor(batch_grad_norms, dtype=torch.float64).quantile(.5)) if batch_grad_norms else None,
            "parameter_grad_norm_max": max(batch_grad_norms, default=None),
        }
        if near:
            mask = (theta <= 1e-4).to(dev)
            row["near_collinear_torque_mae"] = float((validation[2][mask] - val_refs[2][mask]).abs().mean())
        epoch_rows.append(row)
        if epoch in (0, args.epochs) or epoch % 25 == 0:
            print(json.dumps(row, allow_nan=False), flush=True)
    final_near = []
    if near:
        torque_mae = (validation[2] - val_refs[2]).abs().mean(dim=(1, 2)).tolist()
        final_near = [{"theta_rad": a, "order": "FM" if k % 2 == 0 else "AFM", "torque_mae": b}
                      for k, (a, b) in enumerate(zip(theta.tolist(), torque_mae))]
    source_commit = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    final_checks = symmetry_check(model, check_data, rtol, atol, initial=False)
    repeated = observables(model, val_data)
    for first, second in zip(validation, repeated):
        if not torch.equal(first, second):
            raise AssertionError("Repeated evaluation was not bitwise deterministic")
    result = {
        "experiment": "P1-2",
        "status": "ok",
        "variant": args.variant,
        "ablation": "near_collinear" if near else "hybrid_vs_pure_soc",
        "near_collinear_threshold_rad": 1e-4 if near else None,
        "precision": args.dtype,
        "seed": args.seed,
        "parameters": count,
        "source_commit": source_commit,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "hostname": socket.gethostname(),
        "device": args.device,
        "gpu_name": gpu["name"],
        "gpu_uuid": gpu["uuid"],
        "gpu_pci_bus_id": gpu["pci_bus_id"],
        "torch_version": torch.__version__,
        "verification": {
            "rtol": rtol, "atol": atol,
            "target_directional_derivative_abs_error": oracle_error,
            "epoch_zero_equivariance": checks,
            "final_equivariance": final_checks,
            "final_device_repeat_bitwise": True,
        },
        "training_wall_s": time.perf_counter() - started,
        "data_split_sizes": CONFIGURATIONS,
        "units": {"energy_mae": "eV/atom", "force_mae": "eV/angstrom", "torque_mae": "eV"},
        "loss_rms_scales": [t.item() for t in scales],
        "batch_size": args.batch_size,
        "epochs": epoch_rows,
        "final_near_collinear": final_near,
    }
    with args.out.open("w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--dtype", choices=("fp32", "fp64"))
    p.add_argument("--seed", type=int, default=109)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.variant is None:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        args.variant = VARIANTS[index % len(VARIANTS)]
        args.dtype = ("fp32", "fp64")[(index // len(VARIANTS)) % 2]
        args.seed += index // (2 * len(VARIANTS))
    if args.out is None:
        prefix = "exp5" if args.device == "cuda" else "exp5cpu"
        args.out = Path(os.environ["PAPER_RAW"]) / f"{prefix}-{args.variant}-{args.dtype}-seed{args.seed}-{os.environ['SLURM_JOB_ID']}.json"
    train(args)


if __name__ == "__main__":
    main()

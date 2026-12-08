#!/usr/bin/env python3
"""Measure spin derivatives of the same SOC scalar with two axial edge bases."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import socket
import subprocess

import torch

from te3nn import o3


def legacy_cross(si, sj):
    """Legacy Y^1 of the exact unit cross, with Y^1(0)=0 as the runtime sentinel."""
    cross = torch.cross(si, sj, dim=-1)
    norm = cross.norm(dim=-1, keepdim=True)
    return math.sqrt(3.0) * cross / torch.where(norm == 0, torch.ones_like(norm), norm)


def axial_slice(module):
    # Only the (1, 1) -> J=1 block of the degree-one spin-spin or bond-bond product has this label.
    return next(s for s, (_, ir) in zip(module.irreps_out.slices(), module.irreps_out) if ir == o3.Irrep("1ee"))


class SOCEnergy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.spin = o3.BipolarSphericalHarmonics(1, 1, 1, 1, -1, -1, normalize_a=False)
        self.bond = o3.BipolarSphericalHarmonics(1, 1, -1, -1, 1, 1, normalize_b=True)
        self.spin_axial = axial_slice(self.spin)
        self.bond_axial = axial_slice(self.bond)
        self.readout = o3.FullyConnectedTensorProduct("1ee", "1ee", "0ee", internal_weights=False)

    def forward(self, si, sj, bonds, variant):
        feature = self.spin(si, sj)[..., self.spin_axial] if variant == "bipolar" else legacy_cross(si, sj)
        context = self.bond(*bonds)[..., self.bond_axial]
        # Axial bond context gives the scalar a transverse derivative for this canting plane.
        # A common nonlinear scalar readout gives a finite, nonzero smooth Hessian.
        scalar = self.readout(feature, context, feature.new_ones(1)).squeeze(-1)
        return feature, scalar + scalar.square() / 8


def gradient(value, inputs, *, create_graph=False):
    return torch.autograd.grad(value.sum(), inputs, retain_graph=True, create_graph=create_graph)[0]


def measure(model, si, sj, bonds, angles, variant):
    # Each angle is an independent graph, so a VJP of the batch sum gives per-angle derivatives.
    start = 1 if variant == "legacy_cross" else 0
    v = sj[start:].detach().requires_grad_()
    feat, energy = model(si[start:], v, bonds, variant)
    field = -gradient(energy, v, create_graph=True)
    torque = torch.cross(v, field, dim=-1)
    hessian = torch.stack([-gradient(p, v) for p in field.unbind(-1)], dim=-2)
    jacobian = torch.stack([gradient(p, v) for p in feat.unbind(-1)], dim=-2)
    metrics = {
        "feature_norm": feat.norm(dim=-1),
        "feature_jacobian_frobenius": jacobian.norm(dim=(-2, -1)),
        "energy": energy,
        "field_norm": field.norm(dim=-1),
        "torque_norm": torque.norm(dim=-1),
        "hessian_frobenius": hessian.norm(dim=(-2, -1)),
    }
    sine = angles[start:].sin()
    if variant == "bipolar":
        expected_norm = sine * (3.0 / math.sqrt(2.0))
        expected_jacobian = torch.full_like(sine, 3.0)
    else:
        expected_norm = torch.full_like(sine, math.sqrt(3.0))
        expected_jacobian = math.sqrt(3.0) / sine
    torch.testing.assert_close(metrics["feature_norm"], expected_norm, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(metrics["feature_jacobian_frobenius"], expected_jacobian, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(hessian, hessian.transpose(-2, -1), rtol=1e-9, atol=1e-10)
    rows = [
        {"variant": variant, "theta_rad": theta, **{key: value[index].item() for key, value in metrics.items()}}
        for index, theta in enumerate(angles[start:].tolist())
    ]
    if start:
        rows.insert(0, {"variant": variant, "theta_rad": 0.0, **dict.fromkeys(metrics), "status": "singular"})
    return rows


def check_symmetry(model, si, sj, bonds, variant):
    rotation = o3.rand_matrix(dtype=si.dtype)
    _, base = model(si, sj, bonds, variant)
    checks = {}
    for name, a, b, c in (
        ("joint_rotation", si @ rotation.T, sj @ rotation.T, bonds @ rotation.T),
        ("lattice_inversion", si, sj, -bonds),
        ("time_reversal", -si, -sj, bonds),
    ):
        _, actual = model(a, b, c, variant)
        torch.testing.assert_close(actual, base, rtol=1e-9, atol=1e-10)
        checks[name] = (actual - base).abs().max().item()
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(7983)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    angles = torch.cat((torch.zeros(1), torch.logspace(-8, -1, 160)))
    si = torch.tensor([[0.0, 0.0, 1.0]]).expand(angles.numel(), -1)
    sj = torch.stack((angles.sin(), torch.zeros_like(angles), angles.cos()), dim=-1)
    bonds = torch.tensor([[1., -1., 0.], [1., 1., -2.]])
    variants = ("bipolar", "legacy_cross")
    model = SOCEnergy().eval()
    rows = [row for variant in variants for row in measure(model, si, sj, bonds, angles, variant)]
    legacy_zero_feature, legacy_zero_energy = model(si[:1], sj[:1], bonds, "legacy_cross")
    # The legacy runtime sentinel is recorded separately from the undefined normalized-cross endpoint.
    report = {
        "experiment": "P0-3",
        "source_commit": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": socket.gethostname(),
        "dtype": "fp64",
        "torch_version": torch.__version__,
        "device": "cpu",
        "angles_per_variant": len(angles),
        "legacy_zero_mapping": {"feature_norm": legacy_zero_feature.norm().item(), "energy": legacy_zero_energy.item()},
        "verification": {
            "rtol": 1e-9,
            "atol": 1e-10,
            "analytical_feature_and_jacobian_norms": "pass",
            "hessian_symmetry": "pass",
            "energy_symmetry_max_absolute_errors": {
                variant: check_symmetry(model, si[-10:], sj[-10:], bonds, variant) for variant in variants
            },
        },
        "rows": rows,
    }
    with args.out.open("w") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    columns = [*rows[0], "status"]
    with args.out.with_suffix(".csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()

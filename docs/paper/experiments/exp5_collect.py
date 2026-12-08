#!/usr/bin/env python3
"""Collect terminal Slurm evidence for the magnetic learning ablations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


METRICS = ("validation_energy_mae", "validation_force_mae", "validation_torque_mae", "near_collinear_torque_mae")
VARIANTS = ("hybrid", "pure_soc", "bipolar", "legacy_cross")
DTYPES = ("fp32", "fp64")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--array", action="append", required=True)
    parser.add_argument("--cpu-array", action="append", default=[])
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    accounting = subprocess.check_output(
        ["sacct", "-j", ",".join(args.array + args.cpu_array), "-X", "-n", "-P", "-o", "JobID,JobIDRaw,State,ExitCode"],
        text=True,
    )
    jobs = {}
    for line in accounting.splitlines():
        job_label, job_id, state, exit_code = line.split("|")
        if "_" in job_label and "[" not in job_label:
            jobs[job_id] = {"task": job_label, "state": state, "exit_code": exit_code}
    checksum = hashlib.sha256(Path(__file__).with_name("exp5_magnetic_training.py").read_bytes()).hexdigest()
    runs = []
    cpu_runs = []
    sources = list(args.raw.glob("exp5-*.json")) + list(args.raw.glob("exp5cpu-*.json"))
    for source in sorted(sources):
        run = json.loads(source.read_text())
        if run["array_job_id"] not in args.array + args.cpu_array:
            continue
        status = jobs.get(run["job_id"], {})
        if status.get("state") != "COMPLETED" or status.get("exit_code") != "0:0":
            continue
        is_cpu = run["array_job_id"] in args.cpu_array
        assert run["status"] == "ok" and run["device"] == ("cpu" if is_cpu else "cuda"), source
        assert (run["gpu_uuid"] is None) == is_cpu and run["script_sha256"] == checksum, source
        assert [r["epoch"] for r in run["epochs"]] == list(range(args.epochs + 1)), source
        run["slurm_accounting"] = status
        run["raw_file"] = source.name
        (cpu_runs if is_cpu else runs).append(run)
    for group in runs, cpu_runs:
        group.sort(key=lambda run: (run["precision"], VARIANTS.index(run["variant"]), run["seed"]))
    completed = {(run["precision"], run["variant"]) for run in runs}
    missing = [{"precision": d, "variant": v} for d in DTYPES for v in VARIANTS if (d, v) not in completed]
    sizes = sorted({run["parameters"] for run in runs + cpu_runs})
    assert len(sizes) <= 1, sizes
    report = {
        "experiment": "P1-2",
        "status": "partial" if missing else "complete",
        "array_job_ids": args.array,
        "cpu_diagnostic_array_job_ids": args.cpu_array,
        "parameter_counts": sizes,
        "protocol": {
            "dataset": "Polar 2x2x2 BCC-like periodic supercell with 16 sites, two sublattices, and 64 A–B bonds.",
            "model": "Shared radial MLP and invariant spin scalar, axial spin-pair, and quadrupole features. The hybrid uses DecoupledLinear and Couple with an isotropic readout and a zero-initialized residual. The matched pure SOC model couples bond and spin immediately and uses a single scalar MLP.",
            "target": "J(r) dot + K(r) dot^2 + D(r) (axis × bond_unit) · (si × sj) + 0.05 sum((s · axis)^2).",
            "labels": "Exact FP64 autograd of the Hamiltonian, rounded once for FP32 training.",
            "equivariance": "Spin-only and lattice-only leakage is checked at initialization for hybrid. SOC branch leakage is exactly zero; total-model transformation differences include floating-point roundoff.",
            "loss": "Mean of energy, force, and torque MSEs divided by their respective training-target mean squares.",
            "near_collinear": "FM and AFM configurations with logarithmic canting from 1e-6 to 0.2 rad; final near-collinear MAE uses theta <= 1e-4 rad.",
            "optimizer": "Adam, learning rate 0.002, no gradient clipping.",
        },
        "final_metrics": [
            {"variant": run["variant"], "precision": run["precision"], "seed": run["seed"], "job_id": run["job_id"],
             "gpu_uuid": run["gpu_uuid"], **{metric: run["epochs"][-1].get(metric) for metric in METRICS}}
            for run in runs
        ],
        "missing": missing,
        "slurm_tasks": jobs,
        "runs": runs,
        "cpu_diagnostic_runs": cpu_runs,
    }
    temp = args.out.with_name(f".{args.out.name}.tmp")
    with temp.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(args.out)
    print(f"{len(runs)} GPU runs and {len(cpu_runs)} CPU diagnostics collected, {len(missing)} GPU combinations pending")


if __name__ == "__main__":
    main()

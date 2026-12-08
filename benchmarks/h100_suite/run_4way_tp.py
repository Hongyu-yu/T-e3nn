#!/usr/bin/env python3
"""Four-arm standalone O(3) tensor-product matrix using the existing source-bound driver."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_utils import clean_benchmark_env, tensor_error, tp_fixture_digest
from audit_utils import (DEFAULT_UPSTREAM_PYTHON, DEFAULT_UPSTREAM_WHEEL, atomic_write_json,
                         sha256_file)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DRIVER = REPO / "benchmarks/tensor_product.py"
UPSTREAM = HERE / "run_upstream_e3nn_worker.py"
ARMS = ("triton", "upstream_e3nn_050", "luna", "oeq")


def ordinary_o3_irreps(irreps):
    return [[int(mul), [int(ir.l), int(ir.p)]] for mul, ir in irreps]


def build_matrix():
    rows = []

    def add(family, batch, units, ell, shared, dtype):
        rows.append({"family": family, "batch": batch, "num_features": units, "lmax": ell,
                     "shared_weights": shared, "dtype": dtype, "orders": (0, 1)})

    for batch in (4096, 16384):
        for units in (32, 64):
            for ell in (2, 3):
                for dtype in ("float32", "float64"):
                    add("uvu", batch, units, ell, False, dtype)
    for dtype in ("float32", "float64"):
        add("uvu-even", 4096, 64, 2, False, dtype)
    for units in (32, 64):
        for ell in (2, 3):
            for dtype in ("float32", "float64"):
                add("uvu", 4096, units, ell, True, dtype)
    for family in ("uvw",):
        for shared in (False, True):
            for units in (16, 32, 64):
                for ell in (2, 3):
                    for dtype in ("float32", "float64"):
                        add(family, 4096, units, ell, shared, dtype)
    add("uvw", 37304, 64, 3, False, "float64")
    return rows


def compare_shared_reference(torch, bundle, output_path, order, dtype_name):
    if not Path(output_path).is_file():
        return {"status": "HOLD", "reason": "TP output artifact is missing"}
    actual = torch.load(output_path, map_location="cpu", weights_only=True)
    expected = bundle["expected"]["o{}".format(order)]
    tolerance = {"rtol": 1.3e-6, "atol": 1e-5} if dtype_name == "float32" else {"rtol": 1e-9, "atol": 1e-10}
    if len(actual) != len(expected):
        return {"status": "FAIL", "reason": "tensor count mismatch", "expected": len(expected), "actual": len(actual)}
    tensors = []
    for index, (found, reference) in enumerate(zip(actual, expected)):
        row = tensor_error(f"o{order}_{index}", found, reference, **tolerance)
        row["passed"] &= found.dtype == reference.dtype
        tensors.append(row)
    return {"status": "PASS" if tensors and all(row["passed"] for row in tensors) else "FAIL",
            "tolerance": tolerance, "tensors": tensors, "fixture_sha256": bundle["archive_sha256"],
            "problem_identity_sha256": bundle["problem_identity_sha256"], "output_sha256": sha256_file(output_path)}


def analytical_weight_oom_bound(bundle, device_bytes):
    weight = bundle["tensors"]["weight"]
    bytes_required = weight.numel() * weight.element_size()
    return {"weight_bytes": bytes_required, "device_bytes": device_bytes,
            "lower_bound_oom": bytes_required > device_bytes,
            "source": "analytical_weight_tensor_lower_bound_only"}


def build_shared_bundle(row, out_path, seed=1729):
    import torch
    from te3nn import o3
    from benchmarks.adapters._o3_problems import tp_o3

    dtype = getattr(torch, row["dtype"])
    mode = "uvu-even" if row["family"] == "uvu-even" else row["family"]
    problem = tp_o3(row["num_features"], row["lmax"], mode, mul2=1)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        reference = o3.TensorProduct(*problem, shared_weights=row["shared_weights"], internal_weights=False)
    finally:
        torch.set_default_dtype(previous)
    front_end = {"irreps_in1": ordinary_o3_irreps(reference.irreps_in1),
                 "irreps_in2": ordinary_o3_irreps(reference.irreps_in2),
                 "irreps_out": ordinary_o3_irreps(reference.irreps_out),
                 "instructions": [list(ins) for ins in reference.instructions],
                 "weight_numel": int(reference.weight_numel)}
    problem_identity = {"family": "tp-o3", "case": "tp-" + mode, "batch": row["batch"],
                        "num_features": row["num_features"], "lmax": row["lmax"], "mul2": 1,
                        "shared_weights": row["shared_weights"], "dtype": row["dtype"], "front_end": front_end}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight_shape = (reference.weight_numel,) if row["shared_weights"] else (row["batch"], reference.weight_numel)
    tensors = {"input1": torch.randn((row["batch"], reference.irreps_in1.dim), generator=generator, dtype=dtype),
               "input2": torch.randn((row["batch"], reference.irreps_in2.dim), generator=generator, dtype=dtype),
               "weight": torch.randn(weight_shape, generator=generator, dtype=dtype),
               "output_cotangent": torch.randn((row["batch"], reference.irreps_out.dim), generator=generator, dtype=dtype)}
    refs = {}
    for order in (0, 1):
        x, y, w = (tensors[name].detach().requires_grad_(order == 1) for name in ("input1", "input2", "weight"))
        out = reference(x, y, w)
        values = (out.detach(),) if order == 0 else (out.detach(),) + tuple(
            value.detach() for value in torch.autograd.grad((out.tanh() * tensors["output_cotangent"]).sum()
                                                              / max(out.numel(), 1) ** 0.5, (x, y, w)))
        refs["o{}".format(order)] = values
    tensor_sha = {name: hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
                  for name, tensor in tensors.items()}
    bundle = {"schema": "standalone-tp-input-v1", "problem": problem_identity,
              "raw_instructions": [list(ins[:5]) for ins in problem[3]],
              "normalization": {"irrep_normalization": "component", "path_normalization": "element"},
              "seed": seed, "tensors": tensors, "tensor_sha256": tensor_sha, "expected": refs}
    bundle["problem_identity_sha256"] = hashlib.sha256(json.dumps(problem_identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle["fixture_sha256"] = tp_fixture_digest(bundle)
    torch.save(bundle, out_path)
    bundle["archive_sha256"] = sha256_file(out_path)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=REPO)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_4way_tp")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--env-b-python", type=Path, default=DEFAULT_UPSTREAM_PYTHON)
    parser.add_argument("--env-b-wheel", type=Path, default=DEFAULT_UPSTREAM_WHEEL)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    matrix = build_matrix()
    if args.cpu_self_test:
        assert len(matrix) == 51
        assert any(row["family"] == "uvu-even" and row["batch"] == 4096 and row["num_features"] == 64 and row["lmax"] == 2 for row in matrix)
        assert any(row["family"] == "uvw" and row["batch"] == 37304 and row["dtype"] == "float64" and not row["shared_weights"] for row in matrix)
        print(json.dumps({"status": "PASS", "shape_groups": len(matrix), "order_cells": len(matrix) * 2}))
        return
    if args.plan_only:
        print(json.dumps({"cells": len(matrix), "arm_cells": len(matrix) * 2 * len(ARMS), "matrix": matrix}, indent=2))
        return

    args.source_root = args.source_root.resolve()
    args.env_b_python = args.env_b_python.expanduser().absolute()
    args.env_b_wheel = args.env_b_wheel.expanduser().absolute()
    args.out_dir = args.out_dir.resolve()
    driver = args.source_root / "benchmarks/tensor_product.py"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t-e3nn-tp-") as temporary:
        manifest = Path(temporary) / "source.json"
        subprocess.run([sys.executable, str(driver), "snapshot", "--source-root", str(args.source_root),
                        "--revision-root", str(REPO), "--output", str(manifest)], check=True)
        sys.path.insert(0, str(args.source_root))
        report = {"schema": "fourway-tp-v1", "arms": ARMS, "cells": {}}
        for row_index, row in enumerate(matrix):
            bundle_key = "{}|B{}|U{}|l{}|{}|{}".format(row["family"], row["batch"], row["num_features"],
                                                     row["lmax"], "shared" if row["shared_weights"] else "unshared",
                                                     row["dtype"])
            shared_bundle_path = args.out_dir / "fixtures" / (hashlib.sha256(bundle_key.encode()).hexdigest() + ".pt")
            bundle = build_shared_bundle(row, shared_bundle_path)
            analytical_oom = None
            if args.device == "cuda":
                import torch
                analytical_oom = analytical_weight_oom_bound(bundle, torch.cuda.get_device_properties(0).total_memory)
            for order in row["orders"]:
                key = f"{bundle_key}|o{order}"
                report["cells"][key] = {}
                for arm in ARMS:
                    out = args.out_dir / f"{row_index:03d}_{order}_{arm}"
                    artifact = args.out_dir / "tensors" / ("{}.{}_{}.pt".format(hashlib.sha256(key.encode()).hexdigest(), arm, order))
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    if arm == "upstream_e3nn_050":
                        command = [str(args.env_b_python), str(UPSTREAM), "--python", str(args.env_b_python),
                                   "--wheel", str(args.env_b_wheel), "--standalone", "--problem-file", str(shared_bundle_path),
                                   "--tp-family", "uvw" if row["family"] == "uvw" else "uvu",
                                   "--batch", str(row["batch"]), "--num-features", str(row["num_features"]), "--lmax", str(row["lmax"]),
                                   "--dtype", row["dtype"], "--order", str(order), "--seed", str(bundle["seed"]),
                                   "--output", str(out.with_suffix(".json")), "--tensor-output", str(artifact)]
                        command.extend(("--device", args.device))
                        if row["family"] == "uvu-even":
                            command.append("--tp-even")
                        if row["shared_weights"]:
                            command.append("--shared-weights")
                    else:
                        family_case = "tp-uvw" if row["family"] == "uvw" else "tp-uvu-even" if row["family"] == "uvu-even" else "tp-uvu"
                        command = [sys.executable, str(driver), "run", "--source-root", str(args.source_root), "--manifest", str(manifest),
                                   "--family", "tp-o3", "--case", family_case, "--batch", str(row["batch"]),
                                   "--num-features", str(row["num_features"]), "--lmax", str(row["lmax"]), "--mul2", "1",
                                   "--workload", "inference" if order == 0 else "backward", "--tensor-input", str(shared_bundle_path),
                                   "--tensor-output", str(artifact),
                                   "--dtype", row["dtype"], "--device", args.device, "--backend", arm, "--output", str(out)]
                        command.append("--shared-weights" if row["shared_weights"] else "--no-shared-weights")
                    command.extend(("--warmup", str(args.warmup), "--blocks", str(args.blocks), "--steps", str(args.steps)))
                    environment = clean_benchmark_env()
                    try:
                        result = subprocess.run(command, cwd="/tmp", env=environment, text=True,
                                                capture_output=True, check=False, timeout=args.timeout)
                    except subprocess.TimeoutExpired as error:
                        result = None
                        measurement = {"status": "TIMEOUT", "timeout_s": args.timeout,
                                       "stderr_tail": str(error.stderr or "")[-2000:]}
                    if result is not None and arm == "upstream_e3nn_050":
                        try:
                            marker = "__UPSTREAM_E3NN_JSON__"
                            line = next(line for line in reversed(result.stdout.splitlines()) if line.startswith(marker))
                            measurement = json.loads(line[len(marker):])
                        except json.JSONDecodeError:
                            measurement = {"status": "ERROR", "stdout_tail": result.stdout[-2000:],
                                           "stderr_tail": result.stderr[-2000:]}
                        except StopIteration:
                            measurement = {"status": "ERROR", "returncode": result.returncode,
                                           "stdout_tail": result.stdout[-2000:], "stderr_tail": result.stderr[-2000:]}
                    elif result is not None:
                        measurement_path = out / "report.json"
                        measurement = json.loads(measurement_path.read_text()) if result.returncode == 0 and measurement_path.is_file() else {
                            "status": "ERROR", "stdout_tail": result.stdout[-2000:], "stderr_tail": result.stderr[-2000:]}
                    try:
                        import torch
                        measurement["shared_fixture_accuracy"] = compare_shared_reference(torch, bundle, artifact, order, row["dtype"])
                    except Exception as error:
                        measurement["shared_fixture_accuracy"] = {"status": "HOLD", "reason": "{}: {}".format(type(error).__name__, error)}
                    if "determinism_status" not in measurement:
                        measurement["determinism_status"] = "HOLD"
                    measurement["accuracy_status"] = (measurement["shared_fixture_accuracy"]["status"]
                                                      if result is not None and result.returncode == 0 else "HOLD")
                    if "FAIL" in (measurement["accuracy_status"], measurement["determinism_status"]):
                        measurement["status"] = "FAIL"
                    measurement["timing_status"] = measurement.get("timing_status", "RECORDED" if args.device == "cuda" and measurement.get("stage_gpu_ms_median") is not None else "CPU_SMOKE_ONLY" if args.device == "cpu" else "HOLD")
                    if analytical_oom is not None:
                        measurement["analytical_oom_lower_bound"] = analytical_oom
                        measurement["actual_cuda_oom"] = measurement.get("status") == "CUDA_OOM"
                    report["cells"][key][arm] = {"returncode": result.returncode if result else None,
                                                  "measurement": measurement, "fixture_sha256": bundle["archive_sha256"],
                                                  "problem_identity_sha256": bundle["problem_identity_sha256"],
                                                  "output_dim": int(bundle["expected"]["o0"][0].shape[-1]),
                                                  "input_sha256": bundle["tensor_sha256"]}
                    atomic_write_json(args.out_dir / "fourway_tp.json", report)
        report["matrix_summary"] = {
            key: ("FAIL" if any(entry["measurement"].get("status") == "FAIL" for entry in values.values()) else "PASS" if all(entry["measurement"].get("accuracy_status") == "PASS"
                                and entry["measurement"].get("determinism_status") == "PASS"
                                and entry["measurement"].get("timing_status") == "RECORDED"
                                for entry in values.values()) else "HOLD")
            for key, values in report["cells"].items()
        }
        report["status"] = "FAIL" if "FAIL" in report["matrix_summary"].values() else "PASS" if report["matrix_summary"] and all(value == "PASS" for value in report["matrix_summary"].values()) else "HOLD"
        atomic_write_json(args.out_dir / "fourway_tp.json", report)
    print(str(args.out_dir / "fourway_tp.json"))


if __name__ == "__main__":
    main()

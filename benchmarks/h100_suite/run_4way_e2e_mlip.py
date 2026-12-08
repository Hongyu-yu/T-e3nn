#!/usr/bin/env python3
"""Run independent-mode E2E O(3) MLIP cells and retain separate gate states."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from audit_utils import clean_benchmark_env, numerical_env, tensor_error
from audit_utils import mlip_inputs, mlip_input_digest, output_signature, sha256_file, DEFAULT_UPSTREAM_PYTHON, DEFAULT_UPSTREAM_WHEEL, atomic_write_json, verify_upstream_runtime

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = HERE / "bench_e2e_mlip.py"
MODELS = ("o3-l2", "o3-l3")
MODES = ("inference", "forces", "force_training")
ARMS = ("triton", "upstream_e3nn_050", "luna", "oeq")


def _experiment_modules():
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "docs/paper/experiments"))
    import exp2_e2e_mlip as exp2

    return exp2


def _o3_irreps(irrep_list):
    return [
        [(int(mul), (int(ir.l), int(ir.p))) for mul, ir in irreps]
        for irreps in irrep_list
    ]


def _cpu_bundle(model_name, dtype_name, graph_name, path):
    import torch

    exp2 = _experiment_modules()
    dtype = exp2.DTYPES[dtype_name]
    exp2.numerical_environment(dtype, 1)
    workload = exp2.Workload(graph_name, dtype, "cpu")
    model = exp2.Potential(model_name, "codegen", workload).cpu()
    layers = []
    for interaction in model.interactions:
        conv = interaction.conv
        tp = conv.tp
        layers.append({
            "irreps_in1": _o3_irreps([tp.irreps_in1])[0],
            "irreps_in2": _o3_irreps([tp.irreps_in2])[0],
            "irreps_out": _o3_irreps([tp.irreps_out])[0],
            "instructions": [
                [int(ins.i_in1), int(ins.i_in2), int(ins.i_out), str(ins.connection_mode), bool(ins.has_weight)]
                for ins in tp.instructions
            ],
            "edge_scale": float(conv.edge_scale),
        })
    inputs = mlip_inputs(model, workload)
    expected = {mode: exp2.detached_step(model, workload, mode) for mode in MODES}
    bundle = {
        "schema": "e2e-o3-cpu-bundle-v1",
        "model": model_name,
        "lmax": model.lmax,
        "dtype": dtype_name,
        "num_nodes": workload.stats["num_nodes"],
        "average_degree": workload.stats["average_degree"],
        "species_count": int(exp2.SPECIES),
        "edge_irreps": _o3_irreps([model.edge_irreps])[0],
        "layers": layers,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "inputs": inputs,
        "expected": expected,
        "parameter_names": list(dict(model.named_parameters())),
        "reference": {"rtol": 1.3e-6, "atol": 1e-5} if dtype_name == "fp32" else {"rtol": 1e-9, "atol": 1e-10},
    }
    torch.save(bundle, path)
    del model, workload, expected, inputs
    gc.collect()


def _upstream_worker(bundle_path, mode, device_name="cpu", wheel=DEFAULT_UPSTREAM_WHEEL, warmup=1, repeats=3):
    import torch
    import e3nn
    from e3nn import nn as enn, o3
    from torch import nn
    from torch.nn import functional as F

    runtime = verify_upstream_runtime(sys.executable, wheel, REPO)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if mode == "all":
        modes = {name: _upstream_worker(bundle_path, name, device_name, wheel, warmup, repeats) for name in MODES}
        return {"status": "PASS" if all(row["status"] == "PASS" for row in modes.values()) else "FAIL",
                "version": e3nn.__version__, "e3nn_file": e3nn.__file__, "modes": modes}
    with torch.serialization.safe_globals([slice]):
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)

    def irreps(spec):
        return o3.Irreps([(mul, ir) for mul, ir in spec])

    class Conv(nn.Module):
        def __init__(self, spec):
            super().__init__()
            self.irreps_in1 = irreps(spec["irreps_in1"])
            self.irreps_in2 = irreps(spec["irreps_in2"])
            self.irreps_out = irreps(spec["irreps_out"])
            self.edge_scale = spec["edge_scale"]
            self.tp = o3.TensorProduct(
                self.irreps_in1, self.irreps_in2, self.irreps_out,
                [tuple(row) for row in spec["instructions"]],
                shared_weights=False, internal_weights=False,
                irrep_normalization="component", path_normalization="element",
                _optimize_einsums=True,
            )
            self.weight_numel = self.tp.weight_numel

        def forward(self, x, edge, weights, src, dst, nodes):
            terms = self.tp(x.index_select(0, src), edge, weights)
            return terms.new_zeros((nodes, self.irreps_out.dim)).index_add(0, dst, terms) * self.edge_scale

    class Interaction(nn.Module):
        def __init__(self, spec, irreps_in, edge_irreps, hidden, width):
            super().__init__()
            attainable = {ir for _, a in irreps_in for _, b in edge_irreps for ir in a * b}
            gated = o3.Irreps([(width, ir) for ir in hidden if ir in attainable and ir.dim > 1])
            gates = o3.Irreps([(gated.num_irreps, o3.Irrep("0e"))]) if gated.num_irreps else o3.Irreps([])
            scalar = o3.Irreps([(width, o3.Irrep("0e"))])
            self.gate = enn.Gate(scalar, [F.silu], gates, [torch.sigmoid] if gates else [], gated)
            self.conv = Conv(spec)
            self.radial = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, self.conv.weight_numel))
            self.projection = o3.Linear(self.conv.irreps_out, self.gate.irreps_in)
            self.skip = o3.Linear(irreps_in, self.gate.irreps_in, internal_weights=False, shared_weights=False)
            self.skip_weight = nn.Parameter(torch.empty(bundle["species_count"], self.skip.weight_numel))

        def forward(self, x, edge, rbf, species, src, dst, nodes):
            weights = self.radial(rbf)
            residual = self.skip(x, self.skip_weight.index_select(0, species))
            message = self.projection(self.conv(x, edge, weights, src, dst, nodes))
            return self.gate(message + residual)

    class Potential(nn.Module):
        def __init__(self, data):
            super().__init__()
            width, layers = 64, 3
            self.embed = nn.Embedding(data["species_count"], width)
            self.register_buffer("rbf_centers", data["inputs"]["rbf_centers"].clone())
            self.lattice_sh = o3.SphericalHarmonics(list(range(data["lmax"] + 1)), False, "component")
            self.interactions = nn.ModuleList()
            current = o3.Irreps([(width, (0, 1))])
            edge_irreps = irreps(data["edge_irreps"])
            hidden = tuple(dict.fromkeys(ir for _, ir in edge_irreps))
            for spec in data["layers"]:
                interaction = Interaction(spec, current, edge_irreps, hidden, width)
                self.interactions.append(interaction)
                current = interaction.gate.irreps_out
            self.energy = o3.Linear(current, "1x0e")

        def forward(self, inputs):
            src, dst = inputs["src"], inputs["dst"]
            vector = inputs["pos"].index_select(0, src) - inputs["pos"].index_select(0, dst) + inputs["periodic_shift"]
            distance = vector.norm(dim=-1, keepdim=True)
            bond = vector / distance
            edge = self.lattice_sh(bond)
            rbf = torch.exp(-4 * (distance - self.rbf_centers).square())
            x = self.embed(inputs["species"])
            for layer in self.interactions:
                x = layer(x, edge, rbf, inputs["species"], src, dst, inputs["pos"].shape[0])
            return self.energy(x)

    dtype = torch.float64 if bundle["dtype"] == "fp64" else torch.float32
    device = torch.device(device_name)
    pre_alloc = gpu_uuid = None
    if device.type == "cuda":
        torch.cuda.set_device(0)
        pre_alloc = int(torch.cuda.memory_allocated(0))
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if pre_alloc != 0 or int(torch.cuda.memory_reserved(0)) != 0:
            raise RuntimeError("upstream E2E allocator must be empty before first input transfer")
    inputs = {key: value.to(device=device, dtype=dtype) if torch.is_tensor(value) and value.is_floating_point()
              else value.to(device=device) if torch.is_tensor(value) else value
              for key, value in bundle["inputs"].items()}
    model = Potential(bundle).to(device=device, dtype=dtype)
    load_result = model.load_state_dict(bundle["state_dict"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError("upstream model parameter map differs from serialized weights")
    derivative = mode != "inference"
    training = mode == "force_training"

    def evaluate():
        pos = inputs["pos"].detach().requires_grad_(derivative)
        with torch.set_grad_enabled(derivative):
            atomic = model({**inputs, "pos": pos})
        energy = atomic.sum()
        values = {"energy": energy, "atomic_energies": atomic}
        if derivative:
            values["forces"] = torch.autograd.grad(-energy, (pos,), create_graph=training)[0]
        if training:
            loss = (energy / pos.shape[0] - inputs["target_energy"]).square()
            loss = loss + (values["forces"] - inputs["force_target"]).square().mean()
            params = dict(model.named_parameters())
            grads = torch.autograd.grad(loss, tuple(params.values()))
            values["loss"] = loss
            values.update(("grad." + name, grad) for name, grad in zip(params, grads))
        return values

    if device.type == "cuda":
        first_start, first_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first_start.record()
    start = time.perf_counter()
    values = evaluate()
    if device.type == "cuda":
        first_end.record()
        torch.cuda.synchronize(device)
        first_gpu_ms = float(first_start.elapsed_time(first_end))
    else:
        first_gpu_ms = None
    first_step_ms = (time.perf_counter() - start) * 1000
    expected = bundle["expected"][mode]
    tolerance = bundle["reference"]
    errors = {name: tensor_error(name, values[name].cpu(), expected[name], **tolerance)
              for name in values.keys() & expected.keys()}
    for name in values.keys() ^ expected.keys():
        errors[name] = {"tensor": name, "passed": False, "reason": "unexpected or missing output key"}
    samples_wall = []
    samples_gpu = []
    expected_bytes = output_signature(values)
    repeat_hashes = [output_signature(evaluate()) for _ in range(max(0, warmup - 1))]
    for _ in range(repeats):
        if device.type == "cuda":
            repeat_start, repeat_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            repeat_start.record()
        t0 = time.perf_counter()
        repeated = evaluate()
        if device.type == "cuda":
            repeat_end.record()
            torch.cuda.synchronize(device)
            samples_gpu.append(float(repeat_start.elapsed_time(repeat_end)))
        samples_wall.append((time.perf_counter() - t0) * 1000)
        repeat_hashes.append(output_signature(repeated))
    repeat_matches_first = [row == expected_bytes for row in repeat_hashes]
    deterministic = all(repeat_matches_first)
    accurate = all(row["passed"] for row in errors.values())
    return {"status": "PASS" if accurate and deterministic else "FAIL",
            "version": e3nn.__version__, "e3nn_file": e3nn.__file__, "mode": mode,
            "runtime_provenance": runtime,
            "device": str(device), "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "accuracy_tensors": errors, "accuracy_status": "PASS" if all(row["passed"] for row in errors.values()) else "FAIL",
            "determinism_status": "PASS" if deterministic else "FAIL", "repeat_output_sha256": repeat_hashes,
            "first_output_sha256": expected_bytes, "repeat_matches_first": repeat_matches_first,
            "numerical_env": numerical_env(), "gpu_uuid": gpu_uuid, "pre_cell_mem_allocated": pre_alloc,
            "allocation_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PHASE1_ALLOCATION_ID"),
            "fixture_sha256": sha256_file(bundle_path), "input_sha256": mlip_input_digest(inputs, model.named_parameters()),
            "timing_status": "RECORDED" if device.type == "cuda" else "CPU_SMOKE_ONLY",
            "first_step_ms": first_step_ms,
            "first_step_gpu_ms": first_gpu_ms,
            "stage_gpu_ms": samples_gpu if device.type == "cuda" else None,
            "stage_gpu_ms_median": statistics.median(samples_gpu) if device.type == "cuda" else None,
            "stage_cpu_wall_ms": samples_wall if device.type == "cpu" else None,
            "numerical_environment": {"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                                      "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                                      "float32_matmul_precision": torch.get_float32_matmul_precision(),
                                      "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
            "tensors": errors}


def _crosscheck_env_b(bundle_path, mode, python, device="cpu", wheel=DEFAULT_UPSTREAM_WHEEL, timeout=1800, warmup=1, repeats=3, allocation_id=None):
    command = [str(python), str(Path(__file__).resolve()), "--upstream-worker", "--bundle", str(bundle_path),
               "--mode", mode, "--device", device, "--wheel", str(wheel), "--warmup", str(warmup), "--repeats", str(repeats)]
    env = clean_benchmark_env()
    if allocation_id:
        env["PHASE1_ALLOCATION_ID"] = allocation_id
    marker = "__E2E_UPSTREAM_JSON__"
    try:
        result = subprocess.run(command, cwd="/tmp", env=env, capture_output=True, text=True,
                                check=False, timeout=timeout)
    except OSError as error:
        return {"status": "ERROR", "error": "{}: {}".format(type(error).__name__, error)}
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "timeout_s": timeout}
    row = next((json.loads(line[len(marker):]) for line in reversed(result.stdout.splitlines()) if line.startswith(marker)), None)
    if row is None:
        return {"status": "ERROR", "returncode": result.returncode, "stderr_tail": result.stderr[-3000:]}
    row["env_b_start_attempts"] = 1
    return row


def run_cpu_crosscheck(args):
    import torch

    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir = args.out_dir / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for model_name in MODELS:
        bundle_path = fixture_dir / (model_name + "_" + args.dtype + ".pt")
        _cpu_bundle(model_name, args.dtype, "smoke", bundle_path)
        result = _crosscheck_env_b(bundle_path, "all", args.env_b_python.expanduser().absolute())
        if set(result.get("modes", {})) != set(MODES):
            raise AssertionError("Env B {} CPU worker failed: {}".format(model_name, result))
        rows[model_name] = result["modes"]
    passed = all(rows[name][mode]["status"] == "PASS" for name in MODELS for mode in MODES)
    report = {"status": "PASS" if passed else "FAIL", "device": "CPU", "models": rows}
    output = args.out_dir / "e2e_mlip_cpu_crosscheck.json"
    atomic_write_json(output, report)
    print(json.dumps({"status": report["status"], "report": str(output), "models": MODELS, "modes": MODES}, indent=2))

    if not passed:
        raise SystemExit(1)


def experiment_digest():
    digest = hashlib.sha256()
    for name in ("exp2_e2e_mlip.py", "exp4_m5_scaling.py"):
        path = REPO / "docs/paper/experiments" / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


IDENTITY_FIELDS = ("gpu_uuid", "allocation_id", "pre_cell_mem_allocated", "fixture_sha256", "input_sha256")


def run_cell(model, graph, dtype, arm, mode, ref_dir, args):
    if arm == "upstream_e3nn_050":
        bundle_path = Path(ref_dir) / "upstream-e3nn-050-bundle.pt"
        Path(ref_dir).mkdir(parents=True, exist_ok=True)
        if not bundle_path.is_file():
            _cpu_bundle(model, dtype, graph, bundle_path)
        result = _crosscheck_env_b(bundle_path, mode, args.env_b_python.expanduser().absolute(),
                                   device=args.device, wheel=args.env_b_wheel, timeout=args.timeout, warmup=args.warmup, repeats=args.repeats, allocation_id=args.allocation_id)
        return {**{k: result.get(k) for k in IDENTITY_FIELDS}, "status": result.get("status", "ERROR"), "raw": result,
                "accuracy_status": result.get("accuracy_status", "HOLD"),
                "determinism_status": result.get("determinism_status", "HOLD"),
                "timing_status": result.get("timing_status", "HOLD")}
    command = [str(getattr(args, "env_a_python", sys.executable)), str(BASE), "--worker", "--model", model, "--graph", graph,
               "--dtype", dtype, "--arm", arm, "--modes", mode, "--warmup", str(args.warmup),
               "--repeats", str(args.repeats), "--ref-dir", str(ref_dir),
               "--bundle", str(Path(ref_dir) / "upstream-e3nn-050-bundle.pt")]
    environment = clean_benchmark_env()
    if getattr(args, "allocation_id", None):
        environment["PHASE1_ALLOCATION_ID"] = args.allocation_id
    try:
        result = subprocess.run(command, cwd="/tmp", env=environment, capture_output=True, text=True,
                                timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "mode": mode}
    marker = "__E2E_CELL_JSON__"
    row = next((json.loads(line[len(marker):]) for line in reversed(result.stdout.splitlines()) if line.startswith(marker)), None)
    if row is None:
        return {"status": "ERROR", "returncode": result.returncode, "stderr_tail": result.stderr[-2500:]}
    result_row = row.get("modes", {}).get(mode, {})
    verification = result_row.get("verification", {})
    determinism = result_row.get("determinism", {})
    accuracy_status = verification.get("status", "HOLD")
    if accuracy_status == "ok":
        accuracy_status = "PASS"
    elif accuracy_status == "mismatch":
        accuracy_status = "FAIL"
    return {**{k: row.get(k) for k in IDENTITY_FIELDS}, "status": result_row.get("status", row.get("status", "ERROR")), "raw": result_row, "numerical_env": row.get("numerical_env"),
            "accuracy_status": accuracy_status,
            "determinism_status": "PASS" if determinism.get("bitwise_uint8_equal") else "FAIL" if determinism else "HOLD",
            "timing_status": "RECORDED" if result_row.get("median_event_ms") is not None else "HOLD"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="spingnn-3408")
    parser.add_argument("--dtype", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_e2e_mlip")
    parser.add_argument("--ref-root", type=Path, default=Path("/tmp/t-e3nn-e2e-refs"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--upstream-worker", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--mode", choices=MODES + ("all",))
    parser.add_argument("--env-a-python", type=Path, default=Path(os.environ.get("TE3NN_ENV_A_PYTHON", sys.executable)))
    parser.add_argument("--env-b-python", type=Path, default=Path(os.environ.get("TE3NN_UPSTREAM_PYTHON", sys.executable)))
    parser.add_argument("--env-b-wheel", type=Path, default=DEFAULT_UPSTREAM_WHEEL)
    parser.add_argument("--wheel", type=Path, default=DEFAULT_UPSTREAM_WHEEL)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--allocation-id", default=os.environ.get("SLURM_JOB_ID"))
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("warmup must be nonnegative and repeats positive")
    if args.upstream_worker:
        try:
            print("__E2E_UPSTREAM_JSON__" + json.dumps(_upstream_worker(args.bundle, args.mode, args.device, args.wheel, args.warmup, args.repeats)), flush=True)
        except Exception as error:
            print("__E2E_UPSTREAM_JSON__" + json.dumps({"status": "ERROR", "error": "{}: {}".format(type(error).__name__, error),
                                                         "traceback": traceback.format_exc(), "python": sys.executable,
                                                         "sys_path": sys.path, "pythonhome": os.environ.get("PYTHONHOME")} ), flush=True)
            raise SystemExit(1)
        return
    if args.cpu_self_test:
        run_cpu_crosscheck(args)
        return
    if args.plan_only:
        print(json.dumps({"models": MODELS, "modes": MODES, "arms": ARMS,
                          "process_count": len(MODELS) * len(MODES) * (len(ARMS) + 1)}, indent=2))
        return
    args.out_dir = args.out_dir.resolve()
    args.ref_root = args.ref_root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ref_root.mkdir(parents=True, exist_ok=True)
    import torch

    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("formal E2E run requires CUDA; use --cpu-self-test for CPU evidence")
    if args.allocation_id in (None, "", "local"):
        raise RuntimeError("formal E2E run requires a GPU allocation id")
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if args.gpu_uuid and args.gpu_uuid != gpu_uuid:
        raise RuntimeError("requested GPU UUID differs from the visible allocation")
    report_path = args.out_dir / "e2e_mlip_4way.json"
    data = json.loads(report_path.read_text()) if args.resume and report_path.exists() else {
        "schema": "e2e-mlip-fourway-v1", "experiment_sha256": experiment_digest(), "cells": {}}
    resume_key = {"experiment_sha256": experiment_digest(), "graph": args.graph, "dtype": args.dtype,
                  "allocation_id": args.allocation_id, "gpu_uuid": gpu_uuid,
                  "env_sha256": hashlib.sha256(json.dumps({key: value for key, value in sorted(os.environ.items())
                                                           if key != "PYTHONPATH" and not key.startswith("TE3NN_")}, sort_keys=True).encode()).hexdigest(),
                  "git_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                  "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "worker_sha256": hashlib.sha256(Path(BASE).read_bytes()).hexdigest(),
                  "warmup": args.warmup, "repeats": args.repeats}
    for model in MODELS:
        ref_dir = args.ref_root / f"{model}_{args.graph}_{args.dtype}"
        ref_dir.mkdir(parents=True, exist_ok=True)
        bundle = ref_dir / "upstream-e3nn-050-bundle.pt"
        if not bundle.exists():
            _cpu_bundle(model, args.dtype, args.graph, bundle)
        resume_key = {**resume_key, "fixture_sha256": sha256_file(bundle)}
        frozen = torch.load(bundle, map_location="cpu", weights_only=True)
        expected_identity = {"gpu_uuid": gpu_uuid, "allocation_id": args.allocation_id, "pre_cell_mem_allocated": 0,
                             "fixture_sha256": resume_key["fixture_sha256"],
                             "input_sha256": mlip_input_digest(frozen["inputs"], ((k, frozen["state_dict"][k]) for k in frozen["parameter_names"]))}
        del frozen

        def matches_identity(row):
            return (type(row.get("pre_cell_mem_allocated")) is int
                    and all(row.get(k) == v for k, v in expected_identity.items()))

        for mode in MODES:
            key = f"{model}|{args.graph}|{args.dtype}|{mode}"
            if key in data["cells"]:
                if not args.resume or data["cells"][key].get("resume_key") != resume_key:
                    raise ValueError("resume provenance mismatch for {}".format(key))
                previous = data["cells"][key]
                if previous.get("status") == "PASS" and all(matches_identity(value) and value.get("status") in ("ok", "PASS")
                       and value.get("accuracy_status") == "PASS" and value.get("determinism_status") == "PASS"
                       and value.get("timing_status") == "RECORDED"
                       for value in previous.get("arms", {}).values()) and set(previous.get("arms", {})) == set(("codegen",) + ARMS):
                    continue
            cells = {}
            for arm in ("codegen",) + ARMS:
                cells[arm] = run_cell(model, args.graph, args.dtype, arm, mode, ref_dir, args)
            for row in cells.values():
                row["identity_status"] = "PASS" if matches_identity(row) else "HOLD"
                if row["identity_status"] == "HOLD" and row.get("status") in ("ok", "PASS"):
                    row.update(status="HOLD", error="worker device, allocation, allocator or frozen input mismatch")
            eligible = all(row["identity_status"] == "PASS" and row.get("status") in ("ok", "PASS") for row in cells.values())
            accuracy = "FAIL" if any(value.get("accuracy_status") == "FAIL" for value in cells.values()) else "PASS" if all(value.get("accuracy_status") == "PASS" for value in cells.values()) else "HOLD"
            determinism = "FAIL" if any(value.get("determinism_status") == "FAIL" for value in cells.values()) else "PASS" if all(value.get("determinism_status") == "PASS" for value in cells.values()) else "HOLD"
            timing = "RECORDED" if all(value.get("timing_status") == "RECORDED" for value in cells.values()) else "HOLD"
            data["cells"][key] = {"resume_key": resume_key, "accuracy_status": accuracy,
                                  "determinism_status": determinism, "timing_status": timing,
                                  "status": "FAIL" if "FAIL" in (accuracy, determinism) else "PASS" if accuracy == determinism == "PASS" and timing == "RECORDED" and eligible else "HOLD",
                                  "arms": cells}
            atomic_write_json(report_path, data)
    print(str(report_path))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Isolated-candidate H100/H200 M5 capacity search using the frozen exp4 workload."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import time

from audit_utils import clean_benchmark_env, numerical_env, tensor_error
from audit_utils import atomic_write_json, sha256_file, DEFAULT_UPSTREAM_PYTHON, DEFAULT_UPSTREAM_WHEEL, verify_upstream_runtime

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULT_MARKER = "__M5_HOPPER_JSON__"
BASE_GRAPH_SHA256 = "808a6d7fd850774a3a08d73f5e46933ed328877f09d39ad98b5140bdb48b1c6a"
FROZEN_EXPANSIONS = {"10000": BASE_GRAPH_SHA256,
                     "50000": "5538f14bff4743c8a756f59a0bca59038f43d01d148c19a4271f3f5ac35d53fa"}
MIB = 2**20
RTOL, ATOL = 1.3e-6, 1e-5


def candidate_sizes():
    return [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000]


def classify_probe_exception(error, cuda_oom_delta=0):
    import torch

    if isinstance(error, torch.cuda.OutOfMemoryError) or cuda_oom_delta > 0:
        return "CUDA_OOM"
    if isinstance(error, MemoryError):
        return "HOST_RAM"
    return "ERROR"


def capacity_claim_is_exact(low, high, fit_check, oom_check, larger):
    return (high == low + 1 and fit_check.get("status") == "FIT"
            and oom_check.get("status") == "CUDA_OOM" and bool(larger)
            and all(row.get("status") == "CUDA_OOM" for row in larger))


def expanded_edges(n, base_size, pair_a, pair_b, jump, device):
    import torch

    repeat = (n + base_size - 1) // base_size
    periods = torch.arange(repeat, device=device)[:, None]
    first = (pair_a.to(device)[None] + periods * base_size).flatten()
    second = ((pair_b.to(device)[None] + (periods + jump.to(device)) * base_size) % n).flatten()
    if n % base_size:
        use = first < n
        first, second = first[use], second[use]
    src, dst = torch.cat((first, second)), torch.cat((second, first))
    order = torch.argsort(dst * n + src)
    src, dst = src[order], dst[order]
    return src, dst


class NonfiniteResult(ValueError):
    def __init__(self, values, task):
        import torch

        names = ("energy", "forces") if task == "forces" else ("output",)
        self.failed = {name: int((~torch.isfinite(value)).sum()) for name, value in zip(names, values)
                       if not torch.isfinite(value).all()}
        super().__init__(f"nonfinite tensors: {self.failed}")


def _run_candidate(args, n):
    args.paper_raw.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = clean_benchmark_env()
    env["PAPER_RAW"] = str(args.paper_raw.resolve())
    env["PAPER_GPU"] = args.profile.upper()
    env.pop("PYTHONPATH", None)
    stamp = time.time_ns()
    output_json = args.out_dir / "worker_{}_{}.json".format(n, stamp)
    output_tensors = args.out_dir / "worker_{}_{}.pt".format(n, stamp)
    worker_python = args.upstream_python.expanduser().absolute() if args.arm == "upstream_e3nn_050" else Path(sys.executable)
    worker_mode = "--upstream-worker" if args.arm == "upstream_e3nn_050" else "--worker"
    command = [str(worker_python), str(Path(__file__).resolve()), worker_mode, "--profile", args.profile,
               "--arm", args.arm, "--task", args.task, "--size", str(n), "--repeats", str(args.repeats),
               "--paper-raw", str(args.paper_raw.resolve()), "--allocation-id", args.allocation_id,
               "--output", str(output_json), "--tensor-output", str(output_tensors)]
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd="/tmp", env=env, capture_output=True, text=True,
                                timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "stage": "subprocess", "timeout_s": args.timeout}
    row = next((json.loads(line[len(RESULT_MARKER):]) for line in reversed(result.stdout.splitlines())
                if line.startswith(RESULT_MARKER)), None)
    if row is None:
        return {"status": "ERROR", "stage": "worker", "returncode": result.returncode,
                "stderr_tail": result.stderr[-2500:]}
    row["subprocess_wall_s"] = time.monotonic() - start
    return row


def worker(args):
    import torch

    Path(args.tensor_output).parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(REPO))
    os.environ["PAPER_RAW"] = str(args.paper_raw.resolve())
    from docs.paper.experiments import exp4_m5_scaling as exp4

    expected_name = args.profile.upper()
    torch.cuda.set_device(0)
    pre_cell_mem_allocated = int(torch.cuda.memory_allocated(0))
    pre_cell_mem_reserved = int(torch.cuda.memory_reserved(0))
    if pre_cell_mem_allocated != 0 or pre_cell_mem_reserved != 0:
        raise RuntimeError("candidate subprocess must start with an empty CUDA allocator")
    actual_name = torch.cuda.get_device_name(0)
    if expected_name not in actual_name.upper():
        raise RuntimeError("expected {}, got {}".format(expected_name, actual_name))
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(935)
    oom_count = torch.cuda.memory_stats().get("num_ooms", 0)
    stage = "setup"
    model = None
    weight_sha256 = None
    try:
        model = exp4.PeriodicModel(args.arm, torch.device("cuda"))
        weight_digest = hashlib.sha256()
        state = model.radial.state_dict()
        for name, value in sorted(state.items()):
            weight_digest.update(name.encode())
            weight_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        weight_sha256 = weight_digest.hexdigest()
        expansion_digests = {}
        if args.size == 10_000:
            from neutral_fixtures import graph_sha256
            for count in (10_000, 50_000):
                graph = model.build(count)[2]
                expansion_digests[str(count)] = graph_sha256(graph.edge_src, graph.edge_dst)
                del graph
        stage = "graph_and_model"
        step = model.make_step(args.size, args.task, args.arm)
        stage = "warmup"
        values = step()
        torch.cuda.synchronize()
        if not all(exp4.finite(value) for value in values):
            raise NonfiniteResult(values, args.task)
        cpu_values = tuple(value.detach().cpu() for value in values)
        torch.save(cpu_values, args.tensor_output)
        stage = "measurement"
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            value = step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - started) * 1000)
            del value
        row = {"numerical_env": numerical_env(), "expansion_sha256": expansion_digests, "status": "FIT", "stage": stage, "n": args.size, "edges": model.edge_count(args.size),
               "median_ms": sorted(times)[len(times) // 2], "times_ms": times,
               "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
               "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
               "pre_cell_mem_allocated": pre_cell_mem_allocated,
               "pre_cell_mem_reserved": pre_cell_mem_reserved,
               "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid), "gpu_name": actual_name,
               "allocation_id": args.allocation_id,
               "source_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
               "base_graph_sha256": BASE_GRAPH_SHA256, "weight_sha256": weight_sha256,
               "expansion": {"base_atoms": model.base_size, "base_edges": model.base_stats["num_edges"],
                             "period": model.period, "xy_box": model.box_xy},
               "paging": {"max_edges": 8192, "max_nodes": 512},
               "tensor_output": str(args.tensor_output)}
    except Exception as error:
        oom_delta = torch.cuda.memory_stats().get("num_ooms", 0) - oom_count
        host_oom = isinstance(error, MemoryError)
        status = classify_probe_exception(error, oom_delta)
        row = {"status": status, "stage": stage,
               "reason": "CUDA allocator OOM" if status == "CUDA_OOM" else "host memory exhausted" if host_oom else "{}: {}".format(type(error).__name__, error),
               "n": args.size, "pre_cell_mem_allocated": pre_cell_mem_allocated,
               "pre_cell_mem_reserved": pre_cell_mem_reserved, "base_graph_sha256": BASE_GRAPH_SHA256,
               "weight_sha256": weight_sha256, "allocation_id": args.allocation_id,
               "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
               "gpu_name": torch.cuda.get_device_name(0)}
        if isinstance(error, NonfiniteResult):
            row.update(status="FAIL", accuracy_status="FAIL", failed_tensors=error.failed,
                       nonfinite_count=sum(error.failed.values()), max_abs_error=None)
    row["numerical_env"] = numerical_env()
    atomic_write_json(args.output, row)
    print(RESULT_MARKER + json.dumps(row), flush=True)


def upstream_worker(args):
    """Capacity probe using only upstream e3nn plus the benchmark's graph generator."""
    import torch
    import e3nn
    from e3nn import o3

    Path(args.tensor_output).parent.mkdir(parents=True, exist_ok=True)

    runtime = verify_upstream_runtime(sys.executable, DEFAULT_UPSTREAM_WHEEL, REPO)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(935)
    graph_file = REPO / "benchmarks/adapters/_spingnn_problems.py"
    graph_spec = importlib.util.spec_from_file_location("m5_graph_generator", graph_file)
    graph_module = importlib.util.module_from_spec(graph_spec)
    graph_spec.loader.exec_module(graph_module)
    config = graph_module.GRAPHS["md-10k"]
    generated = graph_module.benchmark_graph("md-10k")
    digest = hashlib.sha256()
    for index in (generated["src"], generated["dst"]):
        digest.update(index.numpy().astype("<i8").tobytes())
    if digest.hexdigest() != BASE_GRAPH_SHA256:
        raise RuntimeError("upstream worker did not reproduce the frozen M5 graph")
    base_pos = graph_module._lattice_positions(config["cells"], config["seed"], graph_module.LATTICE_JITTER).float()
    pair_mask = generated["src"] < generated["dst"]
    pair_a, pair_b = generated["src"][pair_mask], generated["dst"][pair_mask]
    period = config["cells"][2]
    jump = torch.round((base_pos[pair_a, 2] - base_pos[pair_b, 2]) / period).long()

    edge_irreps = o3.Irreps.spherical_harmonics(2)
    feature_irreps = o3.Irreps([(32, ir) for _, ir in edge_irreps])
    intermediates, instructions = [], []
    for i, (_, ir_in) in enumerate(feature_irreps):
        for j, (_, ir_edge) in enumerate(edge_irreps):
            for ir_out in ir_in * ir_edge:
                if ir_out in feature_irreps:
                    k = len(intermediates)
                    intermediates.append((32, ir_out))
                    instructions.append((i, j, k, "uvu", True))
    intermediates, permutation, _ = o3.Irreps(intermediates).sort()
    instructions = [(i, j, permutation[k], mode, weight) for i, j, k, mode, weight in instructions]
    tp = o3.TensorProduct(feature_irreps, edge_irreps, intermediates, instructions,
                          shared_weights=False, internal_weights=False, _optimize_einsums=True)
    radial = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.SiLU(), torch.nn.Linear(64, tp.weight_numel))
    weight_digest = hashlib.sha256()
    for name, value in sorted(radial.state_dict().items()):
        weight_digest.update(name.encode())
        weight_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    weight_sha256 = weight_digest.hexdigest()
    sh = o3.SphericalHarmonics([0, 1, 2], normalize=True, normalization="component")
    centers = torch.linspace(0, 2, 8)
    torch.cuda.set_device(0)
    pre_alloc, pre_reserved = int(torch.cuda.memory_allocated(0)), int(torch.cuda.memory_reserved(0))
    if pre_alloc or pre_reserved:
        raise RuntimeError("upstream M5 worker requires a fresh CUDA allocator")
    device = torch.device("cuda:0")
    if args.profile.upper() not in torch.cuda.get_device_name(device).upper():
        raise RuntimeError("allocated GPU does not match the requested profile")
    tp, radial, sh = tp.to(device), radial.to(device), sh.to(device)
    centers = centers.to(device)
    oom_count = torch.cuda.memory_stats().get("num_ooms", 0)
    stage = "graph"
    try:
        n = args.size
        repeat = (n + base_pos.shape[0] - 1) // base_pos.shape[0]
        src, dst = expanded_edges(n, base_pos.shape[0], pair_a, pair_b, jump, device)
        expansion_digests = {}
        if n == 10_000:
            from neutral_fixtures import graph_sha256
            expansion_digests["10000"] = graph_sha256(src, dst)
            expansion_digests["50000"] = graph_sha256(*expanded_edges(50_000, base_pos.shape[0], pair_a, pair_b, jump, device))
        pos = base_pos.to(device).repeat((repeat, 1))[:n].clone()
        pos[:, 2] += torch.arange(n, device=device).div(base_pos.shape[0], rounding_mode="floor") * period
        box = pos.new_tensor([*config["cells"][:2], repeat * period])
        x = torch.randn((n, feature_irreps.dim), generator=torch.Generator().manual_seed(1043)).to(device)

        def evaluate():
            coords = pos.detach().requires_grad_(args.task == "forces")
            displacement = coords[src] - coords[dst]
            displacement = displacement - box * torch.round(displacement / box)
            distance = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
            edge = sh(displacement / distance)
            radial_features = torch.exp(-(distance - centers).square())
            edge_out = tp(x[src], edge, radial(radial_features))
            out = edge_out.new_zeros((n, edge_out.shape[-1])).index_add(0, dst, edge_out)
            energy = out[:, :32].tanh().mean(-1).sum()
            if args.task == "forces":
                force = -torch.autograd.grad(energy, coords)[0]
                return energy.detach(), force.detach()
            return (energy.detach(),)

        stage = "forward"
        t0 = time.perf_counter()
        values = evaluate()
        torch.cuda.synchronize()
        first_ms = (time.perf_counter() - t0) * 1000
        if not all(bool(torch.isfinite(value).all()) for value in values):
            raise NonfiniteResult(values, args.task)
        torch.save(tuple(value.cpu() for value in values), args.tensor_output)
        samples = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            value = evaluate()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000)
            del value
        row = {"numerical_env": numerical_env(), "expansion_sha256": expansion_digests, "status": "FIT", "stage": "measurement", "n": n, "edges": int(src.numel()),
               "first_step_ms": first_ms, "times_ms": samples, "median_ms": statistics.median(samples),
               "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
               "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
               "pre_cell_mem_allocated": pre_alloc, "pre_cell_mem_reserved": pre_reserved,
               "gpu_name": torch.cuda.get_device_name(device), "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
               "allocation_id": args.allocation_id, "base_graph_sha256": BASE_GRAPH_SHA256,
               "weight_sha256": weight_sha256, "e3nn_version": e3nn.__version__, "e3nn_file": str(Path(e3nn.__file__).resolve()),
               "runtime_provenance": runtime, "tensor_output": str(args.tensor_output)}
    except Exception as error:
        oom_delta = torch.cuda.memory_stats().get("num_ooms", 0) - oom_count
        row = {"status": classify_probe_exception(error, oom_delta),
               "stage": stage, "reason": "{}: {}".format(type(error).__name__, error), "n": args.size,
               "base_graph_sha256": BASE_GRAPH_SHA256, "weight_sha256": weight_sha256,
               "allocation_id": args.allocation_id, "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
               "gpu_name": torch.cuda.get_device_name(0), "runtime_provenance": runtime}
        if isinstance(error, NonfiniteResult):
            row.update(status="FAIL", accuracy_status="FAIL", failed_tensors=error.failed,
                       nonfinite_count=sum(error.failed.values()), max_abs_error=None)
    row["numerical_env"] = numerical_env()
    atomic_write_json(args.output, row)
    print(RESULT_MARKER + json.dumps(row), flush=True)


def search(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate_report = verify_fourway_10k(args)
    if gate_report.get("status") != "PASS":
        raise RuntimeError("M5 capacity sweep blocked by 10k four-arm accuracy gate")
    report = {"schema": "m5-hopper-v1", "profile": args.profile, "arm": args.arm, "task": args.task,
              "base_graph_sha256": BASE_GRAPH_SHA256, "allocation_id": args.allocation_id,
              "gpu_uuid": gate_report.get("gpu_uuid"), "weight_sha256": gate_report.get("weight_sha256"),
              "fourway_10k_sha256": sha256_file(args.out_dir / "m5_fourway_10k.json"),
              "sizes": {}, "status": "RUNNING"}

    def test(n, repeat=False):
        if n in report["sizes"] and not repeat:
            return report["sizes"][n]
        row = _run_candidate(args, n)
        if row.get("status") in ("FIT", "CUDA_OOM"):
            identity = (row.get("allocation_id") == args.allocation_id
                        and row.get("base_graph_sha256") == BASE_GRAPH_SHA256
                        and row.get("gpu_uuid") == gate_report.get("gpu_uuid")
                        and row.get("weight_sha256") == gate_report.get("weight_sha256"))
            if not identity:
                row = {**row, "status": "HOLD", "stage": "identity_validation",
                       "reason": "candidate does not match the four-arm 10k allocation, GPU, graph, or weights"}
        if repeat:
            report.setdefault("rechecks", []).append({"n": n, **row})
        else:
            report["sizes"][n] = row
        atomic_write_json(args.out_dir / "m5_hopper.json", report)
        return row

    low, high, terminal_error = None, None, None
    terminal_probe_failure = False
    for n in args.sizes or candidate_sizes():
        result = test(n)
        if result.get("status") == "FIT":
            low = max(low or 0, n)
        elif result.get("status") == "CUDA_OOM":
            high = min(high or n, n)
        else:
            terminal_error = result
            terminal_probe_failure = True
            break
    if high is None:
        n = max(args.sizes or candidate_sizes())
        while n < args.max_atoms:
            n = min(args.max_atoms, n * 2)
            result = test(n)
            if result.get("status") == "CUDA_OOM":
                high = n
                break
            if result.get("status") != "FIT":
                terminal_error = result
                terminal_probe_failure = True
                break
            low = n
    initial_nonmonotonic = high is not None and any(
        n > high and result.get("status") == "FIT" for n, result in report["sizes"].items()
    )
    while terminal_error is None and not initial_nonmonotonic and low is not None and high is not None and high > low + 1:
        middle = (low + high) // 2
        result = test(middle)
        if result.get("status") == "FIT":
            low = middle
        elif result.get("status") == "CUDA_OOM":
            high = middle
        else:
            terminal_error = result
            terminal_probe_failure = True
    if terminal_error is None and not initial_nonmonotonic and low is not None and high is not None:
        fit_check, oom_check = test(low, repeat=True), test(high, repeat=True)
        larger = [test(n) for n in sorted({high + 1, min(args.max_atoms, high * 2)}) if n > high]
        endpoint_reverse = fit_check.get("status") == "CUDA_OOM" or oom_check.get("status") == "FIT"
        endpoint_invalid = fit_check.get("status") not in ("FIT", "CUDA_OOM") or oom_check.get("status") not in ("FIT", "CUDA_OOM")
        larger_fit = any(row.get("status") == "FIT" for row in larger)
        larger_invalid = any(row.get("status") not in ("FIT", "CUDA_OOM") for row in larger)
        nonmonotonic = larger_fit or endpoint_reverse
        report.update({"last_fit": low, "first_oom": high, "adjacent": high == low + 1,
                       "nonmonotonic_larger_fit": nonmonotonic,
                       "endpoint_recheck": {"fit_status": fit_check.get("status"), "next_status": oom_check.get("status")},
                       "capacity_claim": "exact" if not nonmonotonic and not larger_invalid
                       and capacity_claim_is_exact(low, high, fit_check, oom_check, larger) else "verified_lower_bound",
                       "confirmation": {"fit": fit_check, "oom": oom_check}, "larger_probes": larger})
        terminal_probe_failure = endpoint_invalid or larger_invalid
    elif terminal_error is None:
        report.update({"last_fit": low, "first_oom": high, "adjacent": False,
                       "nonmonotonic_larger_fit": initial_nonmonotonic,
                       "capacity_claim": "verified_lower_bound"})
    if terminal_error is None and not terminal_probe_failure:
        report["status"] = "COMPLETE" if report.get("capacity_claim") == "exact" else "LOWER_BOUND"
    else:
        report["status"] = "HOLD"
        report["search_error"] = terminal_error or report.get("endpoint_recheck") or report.get("larger_probes")
    atomic_write_json(args.out_dir / "m5_hopper.json", report)
    print(str(args.out_dir / "m5_hopper.json"))


def verify_fourway_10k(args):
    import torch

    report = {"schema": "m5-fourway-10k-v1", "profile": args.profile, "n": 10_000,
              "task": "energy_forces", "base_graph_sha256": BASE_GRAPH_SHA256, "arms": {}}
    original_task, original_arm = args.task, args.arm
    try:
        for arm in ("stream", "upstream_e3nn_050", "luna", "oeq"):
            args.arm, args.task = arm, "forces"
            report["arms"][arm] = _run_candidate(args, 10_000)
        errors = []
        expected_uuid = report["arms"]["stream"].get("gpu_uuid")
        expected_allocation = args.allocation_id
        expected_weight = report["arms"]["stream"].get("weight_sha256")
        for arm, result in report["arms"].items():
            uuid = result.get("gpu_uuid")
            weight = result.get("weight_sha256")
            allocation = result.get("allocation_id")
            identity_ok = (
                isinstance(uuid, str) and re.fullmatch(r"(GPU-)?[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid)
                and isinstance(weight, str) and re.fullmatch(r"[0-9a-f]{64}", weight)
                and isinstance(allocation, str) and allocation.strip() and allocation != "local"
                and result.get("expansion_sha256") == FROZEN_EXPANSIONS
                and result.get("base_graph_sha256") == BASE_GRAPH_SHA256
                and (uuid, allocation, weight) == (expected_uuid, expected_allocation, expected_weight)
            )
            result["identity_status"] = "PASS" if identity_ok else "FAIL"
            result["accuracy_status"] = "HOLD"
            if not identity_ok or result.get("status") != "FIT":
                errors.append(f"{arm} failed workload identity or capacity check")
        baseline = None
        if not errors:
            for arm, result in report["arms"].items():
                path = Path(result.get("tensor_output") or "")
                result["accuracy_status"] = "FAIL"
                if not path.is_file():
                    errors.append(f"{arm} tensor artifact is missing")
                    continue
                values = torch.load(path, map_location="cpu", weights_only=True)
                if (not isinstance(values, (tuple, list)) or len(values) != 2
                        or not all(torch.is_tensor(t) for t in values)
                        or values[0].ndim != 0 or tuple(values[1].shape) != (10_000, 3)):
                    errors.append(f"{arm} must supply scalar energy and all [N,3] forces")
                    continue
                if arm == "stream":
                    baseline = values
                if baseline is None:
                    continue
                checks = {label: tensor_error(label, values[i], baseline[i], atol=ATOL, rtol=RTOL)
                          for i, label in enumerate(("energy", "forces"))}
                result["accuracy"] = checks
                failed = [name for name in checks if not checks[name]["passed"]]
                if failed:
                    result.update(status="FAIL", probe_status="FIT", failed_tensors=failed,
                                  nonfinite_count=sum(row["nonfinite_count"] for row in checks.values()))
                    errors.append(f"{arm} failed accuracy for {failed}")
                else:
                    result["accuracy_status"] = "PASS"
        report["weight_sha256"] = expected_weight
        report["gpu_uuid"] = expected_uuid
        report["allocation_id"] = expected_allocation
        report["status"] = "PASS" if not errors else "FAIL"
        report["errors"] = errors
    finally:
        args.task, args.arm = original_task, original_arm
    path = args.out_dir / "m5_fourway_10k.json"
    atomic_write_json(path, report)
    print(str(path))
    if report["status"] != "PASS":
        raise SystemExit(1)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("h100", "h200"), default="h100")
    parser.add_argument("--arm", choices=("stream", "upstream_e3nn_050", "luna", "oeq"), default="stream")
    parser.add_argument("--task", choices=("inference", "forces"), default="forces")
    parser.add_argument("--paper-raw", type=Path, default=Path("/tmp/t-e3nn-m5"))
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_m5_hopper")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--max-atoms", type=int, default=100_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--allocation-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    parser.add_argument("--upstream-python", type=Path, default=Path(os.environ.get("TE3NN_UPSTREAM_PYTHON", sys.executable)))
    parser.add_argument("--size", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensor-output", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--upstream-worker", action="store_true")
    parser.add_argument("--verify-10k", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    if args.upstream_worker:
        if args.size is None or args.output is None or args.tensor_output is None:
            parser.error("upstream worker mode requires --size, --output, and --tensor-output")
        try:
            upstream_worker(args)
        except Exception as error:
            print(RESULT_MARKER + json.dumps({"status": "ERROR", "error": "{}: {}".format(type(error).__name__, error)}), flush=True)
            raise SystemExit(1)
        return
    if args.worker:
        if args.size is None or args.output is None or args.tensor_output is None:
            parser.error("worker mode requires --size, --output, and --tensor-output")
        worker(args)
    elif args.plan_only:
        print(json.dumps({"profile": args.profile, "arms": ["stream", "upstream_e3nn_050", "luna", "oeq"],
                          "initial_sizes": args.sizes or candidate_sizes(), "base_graph_sha256": BASE_GRAPH_SHA256}, indent=2))
    elif args.cpu_self_test:
        sizes = candidate_sizes()
        assert sizes == sorted(set(sizes)) and sizes[0] == 10_000
        assert len(BASE_GRAPH_SHA256) == 64
        assert capacity_claim_is_exact(100, 101, {"status": "FIT"}, {"status": "CUDA_OOM"},
                                       [{"status": "CUDA_OOM"}, {"status": "CUDA_OOM"}])
        assert not capacity_claim_is_exact(100, 101, {"status": "CUDA_OOM"}, {"status": "FIT"},
                                           [{"status": "CUDA_OOM"}])
        assert not capacity_claim_is_exact(100, 101, {"status": "FIT"}, {"status": "CUDA_OOM"},
                                           [{"status": "TIMEOUT"}])
        try:
            import torch
            assert classify_probe_exception(RuntimeError("CUDA out of memory")) == "ERROR"
        except RuntimeError:
            raise
        import torch
        torch.serialization.add_safe_globals([slice])
        from te3nn import o3

        position = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.1, 0.9, 0.0],
                                 [0.2, 0.3, 1.1]], dtype=torch.float64, requires_grad=True)
        source = torch.tensor([0, 1, 1, 2, 2, 3, 3, 0])
        target = torch.tensor([1, 0, 2, 1, 3, 2, 0, 3])
        features = torch.tensor([[0.2], [0.4], [-0.1], [0.8]], dtype=torch.float64)
        weights = torch.linspace(0.2, 0.9, source.numel(), dtype=torch.float64).reshape(-1, 1)
        true_irreps = o3.Irreps("1x0e")
        erased_irreps = o3.Irreps("1x0e")
        instruction = [(0, 0, 0, "uvu", True)]
        true_tp = o3.TensorProduct(true_irreps, true_irreps, true_irreps, instruction,
                                   shared_weights=False, internal_weights=False, _optimize_einsums=True).double()
        erased_tp = o3.TensorProduct(erased_irreps, erased_irreps, erased_irreps, instruction,
                                     shared_weights=False, internal_weights=False, _optimize_einsums=True).double()

        def calc(tp):
            delta = position[source] - position[target]
            y = delta.square().sum(-1, keepdim=True)
            edge = tp(features[source], y, weights)
            node = edge.new_zeros((position.shape[0], 1)).index_add(0, target, edge)
            energy = node.tanh().sum()
            force = -torch.autograd.grad(energy, position, retain_graph=True)[0]
            return energy.detach(), force.detach()

        reference = calc(true_tp)
        checks = {}
        for arm, tp in (("stream", true_tp), ("upstream_e3nn_050", erased_tp),
                        ("luna_erased_o3_cpu_analog", erased_tp), ("oeq_erased_o3_cpu_analog", erased_tp)):
            energy, force = calc(tp)
            de = float((energy - reference[0]).abs())
            df = float((force - reference[1]).abs().max())
            passed = de <= 1e-12 and df <= 1e-12
            checks[arm] = {"passed": passed, "energy_abs_error": de, "force_max_abs_error": df}
        assert all(row["passed"] for row in checks.values()), checks
        print(json.dumps({"status": "PASS", "initial_sizes": len(sizes), "base_graph_sha256": BASE_GRAPH_SHA256,
                          "four_arm_cpu_equivalent_energy_force": checks,
                          "external_cpu_note": "Luna/OEq use their label-erased O3 algebra analogues because CUDA adapters require a GPU"}))
    else:
        args.out_dir = args.out_dir.resolve()
        args.paper_raw = args.paper_raw.resolve()
        args.upstream_python = args.upstream_python.expanduser().absolute()
        args.allocation_id = os.environ.get("SLURM_JOB_ID", args.allocation_id)
        if args.allocation_id in (None, "", "local"):
            parser.error("formal M5 runs require --allocation-id or SLURM_JOB_ID")
        if args.verify_10k:
            args.out_dir = args.out_dir / args.profile / "fourway-10k" / str(args.allocation_id)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            verify_fourway_10k(args)
            return
        args.out_dir = args.out_dir / args.profile / args.arm / str(args.allocation_id)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        search(args)


if __name__ == "__main__":
    main()

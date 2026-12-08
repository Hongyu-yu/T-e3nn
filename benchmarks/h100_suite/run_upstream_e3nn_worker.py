#!/usr/bin/env python3
"""Run the upstream e3nn 0.5.0 convolution reference in an isolated interpreter."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
from audit_utils import clean_benchmark_env, numerical_env, tensor_error, tp_fixture_digest, DEFAULT_UPSTREAM_PYTHON, DEFAULT_UPSTREAM_WHEEL, atomic_write_json, verify_upstream_runtime

DEFAULT_PYTHON = DEFAULT_UPSTREAM_PYTHON
RESULT_MARKER = "__UPSTREAM_E3NN_JSON__"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_tree_digest(package_dir):
    digest = hashlib.sha256()
    root = Path(package_dir)
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def launch(args):
    command = [str(args.python), str(Path(__file__).resolve()), "--worker", "--python", str(args.python),
               "--wheel", str(args.wheel), "--fixture", str(args.fixture), "--output", str(args.output), "--order", str(args.order)]
    command += ["--warmup", str(args.warmup), "--repeats", str(args.repeats), "--compile-backend", args.compile_backend]
    for flag, value in (("--expected-gpu-uuid", args.expected_gpu_uuid), ("--allocation-id", args.allocation_id)):
        if value:
            command.extend([flag, value])
    if args.exclusive_single_gpu:
        command.append("--exclusive-single-gpu")
    if args.compile:
        command.append("--compile")
    if args.device:
        command.extend(("--device", args.device))
    try:
        result = subprocess.run(command, cwd="/tmp", env=clean_benchmark_env(), text=True, capture_output=True,
                                check=False, timeout=args.timeout)
    except subprocess.TimeoutExpired as error:
        print(json.dumps({"status": "TIMEOUT", "timeout_s": args.timeout,
                          "stdout_tail": str(error.stdout or "")[-2000:],
                          "stderr_tail": str(error.stderr or "")[-2000:]}, indent=2))
        return 124
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            payload = json.loads(line[len(RESULT_MARKER):])
            if result.returncode:
                payload["worker_returncode"] = result.returncode
            print(json.dumps(payload, indent=2))
            return result.returncode
    raise RuntimeError("upstream worker failed: {}".format(result.stderr[-3000:]))


def _remove_source_root():
    source = os.path.normcase(os.path.realpath(REPO_ROOT))
    sys.path[:] = [entry for entry in sys.path if os.path.normcase(os.path.realpath(entry or os.getcwd())) != source]


def _run_chain(apply, tensors, order, graph_apply=False, record_events=False):
    import torch

    x, y, w = (tensors[key].detach().requires_grad_(True) for key in ("x", "y", "w"))
    dst = tensors["dst"]
    device = x.device
    cuda_events = record_events and device.type == "cuda"
    cumulative_start = torch.cuda.Event(enable_timing=True) if cuda_events else None
    stage_start = torch.cuda.Event(enable_timing=True) if cuda_events else None
    stage_end = torch.cuda.Event(enable_timing=True) if cuda_events else None
    cumulative_end = torch.cuda.Event(enable_timing=True) if cuda_events else None
    if cuda_events:
        cumulative_start.record()

    def forward(a, b, c):
        if graph_apply:
            return apply(a, b, c)
        edge = apply(a[tensors["src"]], b, c)
        result = a.new_zeros((tensors["num_nodes"], edge.shape[-1]))
        return result.index_add(0, dst, edge)

    if order == 0:
        if cuda_events:
            stage_start.record()
        with torch.no_grad():
            out = forward(x, y, w)
        values = (out.detach(),)
        if cuda_events:
            stage_end.record()
            cumulative_end.record()
            torch.cuda.synchronize(device)
            return values, {"stage_gpu_ms": stage_start.elapsed_time(stage_end),
                            "cum_gpu_ms": cumulative_start.elapsed_time(cumulative_end)}
        return (values, {"stage_gpu_ms": None, "cum_gpu_ms": None}) if record_events else values
    g = tensors["g"].detach().requires_grad_(order >= 2)
    rx, ry, rw = (tensors[key].detach().requires_grad_(order >= 3) for key in ("rx", "ry", "rw")) if order >= 2 else (None, None, None)
    sx, sy, sw, sg = (tensors[key].detach() for key in ("sx", "sy", "sw", "sg")) if order >= 3 else (None, None, None, None)

    out = forward(x, y, w)
    if order == 1 and cuda_events:
        stage_start.record()
    g1 = torch.autograd.grad(out, (x, y, w), grad_outputs=g, create_graph=order >= 2)
    if order == 1:
        values = tuple(value.detach() for value in g1)
        if cuda_events:
            stage_end.record()
            cumulative_end.record()
            torch.cuda.synchronize(device)
            return values, {"stage_gpu_ms": stage_start.elapsed_time(stage_end),
                            "cum_gpu_ms": cumulative_start.elapsed_time(cumulative_end)}
        return (values, {"stage_gpu_ms": None, "cum_gpu_ms": None}) if record_events else values
    if order == 2 and cuda_events:
        stage_start.record()
    g2 = torch.autograd.grad(g1, (g, x, y, w), grad_outputs=(rx, ry, rw), create_graph=order >= 3)
    if order == 2:
        values = tuple(value.detach() for value in g2)
        if cuda_events:
            stage_end.record()
            cumulative_end.record()
            torch.cuda.synchronize(device)
            return values, {"stage_gpu_ms": stage_start.elapsed_time(stage_end),
                            "cum_gpu_ms": cumulative_start.elapsed_time(cumulative_end)}
        return (values, {"stage_gpu_ms": None, "cum_gpu_ms": None}) if record_events else values
    if cuda_events:
        stage_start.record()
    g3 = torch.autograd.grad(g2, (g, x, y, w, rx, ry, rw), grad_outputs=(sg, sx, sy, sw))
    values = tuple(value.detach() for value in g3)
    if cuda_events:
        stage_end.record()
        cumulative_end.record()
        torch.cuda.synchronize(device)
        return values, {"stage_gpu_ms": stage_start.elapsed_time(stage_end),
                        "cum_gpu_ms": cumulative_start.elapsed_time(cumulative_end)}
    return (values, {"stage_gpu_ms": None, "cum_gpu_ms": None}) if record_events else values


def _measure_convolution(torch, device, run, warmup, repeats):
    cuda = device.type == "cuda"
    start = time.perf_counter()
    out, first_timing = run(record_events=True)
    if cuda:
        torch.cuda.synchronize(device)
    first_ms = (time.perf_counter() - start) * 1000
    reference_outputs = tuple(t.detach().cpu() for t in out)
    del out
    if cuda:
        torch.cuda.empty_cache()

    for _ in range(max(0, warmup - 1)):
        out = run()
        del out
    samples, hashes = [], []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize(device)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        start = time.perf_counter()
        out, timing = run(record_events=True)
        if cuda:
            end.record()
            torch.cuda.synchronize(device)
        samples.append({**timing, "wall_ms": (time.perf_counter() - start) * 1000,
                        "wall_gpu_ms": begin.elapsed_time(end) if cuda else None})
        hashes.append([hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in out])
        del out

    peak_alloc = None
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        out = run()
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20
        del out
    return reference_outputs, first_ms, first_timing, samples, hashes, peak_alloc


def worker(args):
    _remove_source_root()
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0" or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("launcher must set NVIDIA_TF32_OVERRIDE=0 and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    runtime = verify_upstream_runtime(args.python, args.wheel, REPO_ROOT)
    import torch
    torch.serialization.add_safe_globals([slice])
    import e3nn
    from e3nn import o3

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    package_file = Path(e3nn.__file__).resolve()
    with torch.serialization.safe_globals([slice]):
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    from neutral_fixtures import validate_fixture, order_ref_sha256, problem_digest

    validate_fixture(fixture, o3=o3)
    dtype = getattr(torch, fixture["dtype"])
    problem = fixture["problem"]
    instructions = [tuple(ins) for ins in problem["raw_instructions"]]
    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        tp = o3.TensorProduct(
            o3.Irreps([(mul, tuple(ir)) for mul, ir in problem["irreps_in1_o3"]]),
            o3.Irreps([(mul, tuple(ir)) for mul, ir in problem["irreps_in2_o3"]]),
            o3.Irreps([(mul, tuple(ir)) for mul, ir in problem["irreps_out_o3"]]),
            instructions,
            shared_weights=False,
            internal_weights=False,
            irrep_normalization=problem["irrep_normalization"],
            path_normalization=problem["path_normalization"],
            _optimize_einsums=True,
        )
    finally:
        torch.set_default_dtype(previous_default_dtype)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        if torch.cuda.memory_allocated(device) != 0 or torch.cuda.memory_reserved(device) != 0:
            raise RuntimeError("pre_cell_mem_allocated and reserved must be zero before model transfer")
        actual_uuid = str(torch.cuda.get_device_properties(device).uuid)
        if args.expected_gpu_uuid and actual_uuid != args.expected_gpu_uuid:
            raise RuntimeError("allocation GPU UUID mismatch {} != {}".format(actual_uuid, args.expected_gpu_uuid))
    tp = tp.to(device=device, dtype=dtype)
    tensors = {name: tensor.to(device=device, dtype=dtype) for name, tensor in fixture["tensors"].items()}
    tensors.update({name: fixture["graph"][name].to(device) for name in ("src", "dst")})
    tensors["num_nodes"] = fixture["graph"]["num_nodes"]
    apply = tp
    graph_apply = False
    compile_result = {"enabled": args.compile}
    if args.compile:
        source, target = tensors["src"], tensors["dst"]
        nodes = tensors["num_nodes"]

        def graph_convolution(x_nodes, edge_features, edge_weights):
            edge = tp(x_nodes.index_select(0, source), edge_features, edge_weights)
            return edge.new_zeros((nodes, edge.shape[-1])).index_add(0, target, edge)

        apply = torch.compile(graph_convolution, backend=args.compile_backend)
        graph_apply = True
        compile_result["backend"] = args.compile_backend
        compile_result["boundary"] = "gather -> upstream TensorProduct -> index_add"
    from run_w4c_bench import process_peak
    def run(record_events=False):
        return _run_chain(apply, tensors, args.order, graph_apply, record_events=record_events)

    with process_peak(device, args.exclusive_single_gpu) as peak:
        values, first_ms, first_timing, repeats, repeated_hashes, peak_alloc = _measure_convolution(
            torch, device, run, args.warmup, args.repeats
        )
    output_hashes = [hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for value in values]
    reference_names = ["o{}_{}".format(args.order, index) for index in range(len(values))]
    if reference_names and all(name in fixture["references"] for name in reference_names):
        tolerance = {"rtol": 1.3e-6, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 1e-9, "atol": 1e-10}
        accuracy_tensors = []
        for name, actual in zip(reference_names, values):
            expected = fixture["references"][name]
            accuracy_tensors.append(tensor_error(name, actual.cpu(), expected, **tolerance))
        accuracy_status = "PASS" if all(item["passed"] for item in accuracy_tensors) else "FAIL"
    else:
        accuracy_tensors, accuracy_status = [], "HOLD_REFERENCE_UNAVAILABLE"
    compile_result["gradient_status"] = {}
    if args.compile:
        try:
            explanation = torch._dynamo.explain(graph_convolution)(tensors["x"], tensors["y"], tensors["w"])
            compile_result["graph_breaks"] = explanation.graph_break_count
            compile_result["graphs"] = explanation.graph_count
        except Exception as error:
            compile_result["graph_break_error"] = "{}: {}".format(type(error).__name__, error)
        for test_order in range(4):
            try:
                _run_chain(apply, tensors, test_order, graph_apply)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                compile_result["gradient_status"]["o{}".format(test_order)] = "PASS"
            except Exception as error:
                compile_result["gradient_status"]["o{}".format(test_order)] = "{}: {}".format(type(error).__name__, error)
    row = {
        "status": "PASS" if accuracy_status == "PASS" and len({tuple(items) for items in repeated_hashes}) == 1 else "FAIL" if accuracy_status == "FAIL" else "HOLD",
        "version": e3nn.__version__,
        "e3nn_file": str(package_file),
        "runtime_provenance": runtime,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": runtime["triton"],
        "soabi": __import__("sysconfig").get_config_var("SOABI"),
        "installed_tree_sha256": runtime["installed_tree_sha256"],
        "wheel_sha256": runtime["wheel_sha256"],
        "fixture_sha256": sha256(args.fixture),
        "graph_sha256": fixture["graph_sha256"], "problem_identity_sha256": fixture["problem_identity_sha256"],
        "operator_sha256": problem_digest(problem),
        "ref_sha256": order_ref_sha256(fixture["reference_sha256"], args.order),
        "order": args.order,
        "pre_cell_mem_allocated": 0 if device.type == "cuda" else None,
        "pre_cell_mem_reserved": 0 if device.type == "cuda" else None,
        "device": str(device),
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else None,
        "allocation_id": args.allocation_id,
        "resolved_variant": "upstream_e3nn_0.5.0",
        "backend_version": runtime["version"],
        "numerical_environment": {"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                                  "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                                  "float32_matmul_precision": torch.get_float32_matmul_precision(),
                                  "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        "timing_status": "RECORDED" if device.type == "cuda" else "CPU_SMOKE_ONLY",
        "warmup": args.warmup, "repeats": args.repeats, "numerical_env": numerical_env(),
        "accuracy_status": accuracy_status,
        "output_sha256": output_hashes,
        "repeat_output_sha256": repeated_hashes,
        "determinism_status": "PASS" if len({tuple(items) for items in repeated_hashes}) == 1 else "FAIL",
        "strict_equivalence_pass": accuracy_status == "PASS" and len({tuple(items) for items in repeated_hashes}) == 1,
        "accuracy_tensors": accuracy_tensors,
        "compile": compile_result,
        "first_step_wall_ms": first_ms,
        "first_step_stage_gpu_ms": first_timing["stage_gpu_ms"],
        "first_step_cum_gpu_ms": first_timing["cum_gpu_ms"],
        "steady": {
            "stage_gpu_ms": [sample["stage_gpu_ms"] for sample in repeats] if device.type == "cuda" else None,
            "raw_stage_gpu_ms": [sample["stage_gpu_ms"] for sample in repeats] if device.type == "cuda" else None,
            "raw_cum_gpu_ms": [sample["cum_gpu_ms"] for sample in repeats] if device.type == "cuda" else None,
            "stage_gpu_ms_median": statistics.median(sample["stage_gpu_ms"] for sample in repeats) if device.type == "cuda" else None,
            "stage_gpu_ms_iqr": (statistics.quantiles([sample["stage_gpu_ms"] for sample in repeats], n=4, method="inclusive")[2]
                                  - statistics.quantiles([sample["stage_gpu_ms"] for sample in repeats], n=4, method="inclusive")[0]) if device.type == "cuda" and len(repeats) > 1 else (0.0 if device.type == "cuda" else None),
            "wall_ms": [sample["wall_ms"] for sample in repeats],
            "cpu_stage_wall_ms": [sample["wall_ms"] for sample in repeats] if device.type == "cpu" else None,
            "cum_gpu_ms": [sample["cum_gpu_ms"] for sample in repeats] if device.type == "cuda" else None,
        },
        "peak_alloc_mib": peak_alloc,
        **peak,
        "gradient_status": compile_result.get("gradient_status", {"o{}".format(args.order): "PASS"}),
    }
    atomic_write_json(args.output, row)
    print(RESULT_MARKER + json.dumps(row), flush=True)


def _iqr(samples):
    if len(samples) == 1:
        return 0.0
    q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return q3 - q1


def _time_tp_blocks(torch, device, step, warmup, blocks, steps):
    cuda = device.type == "cuda"
    first_ms = None
    warmup_start = time.perf_counter()
    for index in range(warmup):
        values = step()
        del values
        if index == 0:
            if cuda:
                torch.cuda.synchronize(device)
            first_ms = (time.perf_counter() - warmup_start) * 1000
    if cuda:
        torch.cuda.synchronize(device)
    samples = []
    for index in range(blocks):
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        begin = time.perf_counter()
        for _ in range(steps):
            values = step()
            del values
        if cuda:
            end.record()
            torch.cuda.synchronize(device)
        samples.append({"index": index, "steps": steps, "wall_seconds": time.perf_counter() - begin,
                        "cuda_seconds": start.elapsed_time(end) / 1000 if cuda else None})
    return first_ms, samples


def standalone_worker(args):
    _remove_source_root()
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0" or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("launcher must set NVIDIA_TF32_OVERRIDE=0 and CUBLAS_WORKSPACE_CONFIG=:4096:8")
    import torch
    torch.serialization.add_safe_globals([slice])
    import e3nn
    from e3nn import o3
    runtime = verify_upstream_runtime(args.python, args.wheel, REPO_ROOT)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    package_file = Path(e3nn.__file__).resolve()
    if args.problem_file is None:
        raise ValueError("standalone TP requires a common --problem-file")
    with torch.serialization.safe_globals([slice]):
        bundle = torch.load(args.problem_file, map_location="cpu", weights_only=True)
    problem = bundle["problem"]
    mode = "uvu-even" if args.tp_even else args.tp_family
    if (bundle.get("schema") != "standalone-tp-input-v1" or problem["case"] != "tp-" + mode
            or problem["batch"] != args.batch or problem["num_features"] != args.num_features
            or problem["lmax"] != args.lmax or problem["dtype"] != args.dtype
            or problem["shared_weights"] != args.shared_weights):
        raise ValueError("Env B TP CLI shape/options differ from the common fixture")
    problem_id = problem
    if hashlib.sha256(json.dumps(problem_id, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != bundle["problem_identity_sha256"]:
        raise ValueError("TP problem identity digest mismatch")
    irreps_in1, irreps_in2, irreps_out = [
        o3.Irreps([(mul, tuple(ir)) for mul, ir in problem["front_end"][key]])
        for key in ("irreps_in1", "irreps_in2", "irreps_out")
    ]
    hashes = {name: hashlib.sha256(value.contiguous().numpy()).hexdigest() for name,value in bundle["tensors"].items()}
    content = tp_fixture_digest(bundle)
    if hashes != bundle["tensor_sha256"] or content != bundle["fixture_sha256"]:
        raise ValueError("shared TP bundle checksum mismatch")
    raw = [tuple(item) for item in bundle["raw_instructions"]]
    dtype = getattr(torch, args.dtype)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        tp = o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, raw,
                              shared_weights=args.shared_weights, internal_weights=False,
                              irrep_normalization=bundle["normalization"]["irrep_normalization"],
                              path_normalization=bundle["normalization"]["path_normalization"],
                              _optimize_einsums=True)
    finally:
        torch.set_default_dtype(previous_dtype)
    def ordinary_irreps(irreps):
        return [[int(mul), [int(ir.l), int(ir.p)]] for mul, ir in irreps]

    front_end = {"irreps_in1": ordinary_irreps(tp.irreps_in1),
                 "irreps_in2": ordinary_irreps(tp.irreps_in2),
                 "irreps_out": ordinary_irreps(tp.irreps_out),
                 "instructions": [list(ins) for ins in tp.instructions],
                 "weight_numel": int(tp.weight_numel)}
    if front_end != problem["front_end"]:
        raise RuntimeError("Env B TP normalized problem/output blocks differ from shared fixture")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        if torch.cuda.memory_allocated(device) != 0 or torch.cuda.memory_reserved(device) != 0:
            raise RuntimeError("pre-cell CUDA allocator must be empty before TP transfer")
        actual_uuid = str(torch.cuda.get_device_properties(device).uuid)
        if args.expected_gpu_uuid and actual_uuid != args.expected_gpu_uuid:
            raise RuntimeError("allocation GPU UUID mismatch {} != {}".format(actual_uuid, args.expected_gpu_uuid))
    dtype = getattr(torch, args.dtype)
    tp = tp.to(device=device, dtype=dtype)
    need_grad = args.order > 0
    x = bundle["tensors"]["input1"].to(device=device).requires_grad_(need_grad)
    y = bundle["tensors"]["input2"].to(device=device).requires_grad_(need_grad)
    w = bundle["tensors"]["weight"].to(device=device).requires_grad_(need_grad)
    g = bundle["tensors"]["output_cotangent"].to(device=device)

    def step():
        if args.order == 0:
            with torch.no_grad():
                return (tp(x, y, w).detach(),)
        out = tp(x, y, w)
        scalar = (out.tanh() * g).sum() / math.sqrt(max(out.numel(), 1))
        return (out.detach(),) + tuple(value.detach() for value in torch.autograd.grad(scalar, (x, y, w)))

    first_ms, blocks = _time_tp_blocks(torch, device, step, args.warmup, args.blocks, args.steps)
    wall_ms = [1000 * b["wall_seconds"] / args.steps for b in blocks]
    gpu_ms = [1000 * b["cuda_seconds"] / args.steps for b in blocks] if device.type == "cuda" else None
    first_tuple = tuple(t.cpu() for t in step())
    samples = [[hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in first_tuple],
               [hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest() for t in step()]]
    expected = bundle["expected"]["o{}".format(args.order)]
    tolerance = {"rtol": 1.3e-6, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 1e-9, "atol": 1e-10}
    accuracy = []
    for index, (actual, reference) in enumerate(zip(first_tuple, expected)):
        accuracy.append(tensor_error(f"o{args.order}_{index}", actual.cpu(), reference, **tolerance))
    accuracy_status = "PASS" if len(accuracy) == len(first_tuple) == len(expected) and all(row["passed"] for row in accuracy) else "FAIL"
    if args.tensor_output:
        Path(args.tensor_output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(tuple(value.detach().cpu() for value in first_tuple), args.tensor_output)
    deterministic = len(set(tuple(row) for row in samples)) == 1
    row = {"status": "PASS" if accuracy_status == "PASS" and deterministic else "FAIL", "version": e3nn.__version__, "e3nn_file": str(package_file),
           "runtime_provenance": runtime, "torch": torch.__version__, "cuda": torch.version.cuda,
           "triton": runtime["triton"], "soabi": __import__("sysconfig").get_config_var("SOABI"),
           "wheel_sha256": runtime["wheel_sha256"],
           "numerical_env": numerical_env(), "family": mode, "batch": args.batch, "num_features": args.num_features, "lmax": args.lmax,
           "accuracy_status": accuracy_status, "accuracy_tensors": accuracy,
           "determinism_status": "PASS" if deterministic else "FAIL",
           "problem_identity_sha256": bundle["problem_identity_sha256"],
           "input_sha256": bundle["tensor_sha256"], "fixture_sha256": sha256(args.problem_file),
           "device": str(device), "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else None,
           "allocation_id": args.allocation_id,
           "shared_weights": args.shared_weights, "order": args.order, "instructions": len(tp.instructions),
           "weight_numel": tp.weight_numel, "output_dim": irreps_out.dim,
           "warmup": args.warmup, "blocks": args.blocks, "steps": args.steps,
           "first_step_wall_ms": first_ms, "timing_protocol": "block_elapsed_per_step", "timing_blocks": blocks,
           "stage_gpu_ms": gpu_ms, "stage_gpu_ms_median": statistics.median(gpu_ms) if gpu_ms else None,
           "stage_gpu_ms_iqr": _iqr(gpu_ms) if gpu_ms else None, "cum_gpu_ms": gpu_ms,
           "wall_ms_per_step": wall_ms, "wall_ms_median": statistics.median(wall_ms), "wall_ms_iqr": _iqr(wall_ms),
           "cpu_stage_wall_ms": wall_ms if device.type == "cpu" else None, "repeat_sha256": samples,
           "deterministic_bytes": deterministic, "timing_status": "RECORDED" if device.type == "cuda" else "CPU_SMOKE_ONLY",
           "tensor_output": str(args.tensor_output) if args.tensor_output else None}
    atomic_write_json(args.output, row)
    print(RESULT_MARKER + json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--wheel", type=Path, default=DEFAULT_UPSTREAM_WHEEL)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", type=int, choices=range(4), default=0)
    parser.add_argument("--device")
    parser.add_argument("--exclusive-single-gpu", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-backend", choices=("inductor", "eager"), default="inductor")
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--tp-family", choices=("uvu", "uvw"), default="uvu")
    parser.add_argument("--tp-even", action="store_true")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--num-features", type=int, default=32)
    parser.add_argument("--lmax", type=int, default=2)
    parser.add_argument("--shared-weights", action="store_true")
    parser.add_argument("--problem-file", type=Path)
    parser.add_argument("--tensor-output", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--allocation-id", default=os.environ.get("SLURM_JOB_ID", os.environ.get("PHASE1_ALLOCATION_ID")))
    parser.add_argument("--expected-gpu-uuid", "--expected-uuid")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if args.standalone and (args.blocks < 1 or args.steps < 1):
        parser.error("standalone TP blocks and steps must be positive")
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup nonnegative")
    args.python = args.python.expanduser().absolute()
    args.wheel = args.wheel.expanduser().absolute()
    args.fixture = args.fixture.expanduser().absolute() if args.fixture else None
    args.problem_file = args.problem_file.expanduser().absolute() if args.problem_file else None
    args.tensor_output = args.tensor_output.expanduser().absolute() if args.tensor_output else None
    args.output = args.output.expanduser().absolute()
    if args.standalone:
        standalone_worker(args)
    elif args.worker:
        if args.fixture is None:
            parser.error("--worker requires --fixture")
        worker(args)
    elif not args.python.is_file():
        parser.error("Env B Python not found: {}".format(args.python))
    else:
        raise SystemExit(launch(args))


if __name__ == "__main__":
    main()

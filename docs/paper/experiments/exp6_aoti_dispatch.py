"""Compare convolution dispatch, packaging, and replay with fixed SpinGNN inputs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import socket
import statistics
import subprocess
import time
import traceback
from pathlib import Path

import torch

from benchmarks.adapters._o3_problems import conv_o3
from benchmarks.adapters._spingnn_problems import benchmark_graph, spingnn_layer
from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.backends.external import library_module
from te3nn.kernels.ir import erase_labels, lower_tensor_product

RTOL, ATOL = 1.3e-6, 1e-5
ARMS = ("eager", "compile", "aoti", "cuda_graph", "luna", "oeq")
TENSOR_NAMES = {"inference": ("output",), "backward": ("loss", "dx", "dy", "dw")}


class Convolution(torch.nn.Module):
    def __init__(self, convolution, backward):
        super().__init__()
        self.convolution = convolution
        self.backward_step = backward

    def forward(self, x, y, w, src, dst, cotangent):
        out = self.convolution(x, y, w, src, dst)
        return (out * cotangent).sum() if self.backward_step else out


class CppInputArchive(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self.names = []
        for index, tensor in enumerate(tensors):
            name = f"tensor_{index}"
            self.register_buffer(name, tensor.detach().cpu())
            self.names.append(name)

    def forward(self):
        return tuple(getattr(self, name) for name in self.names)


def validate(got, reference, workload):
    if len(got) != len(reference):
        raise ValueError(f"Output count differs: {len(got)} vs {len(reference)}")
    checks = {}
    for label, value, target in zip(TENSOR_NAMES[workload], got, reference):
        value, target = value.detach().double(), target.detach().double()
        if value.shape != target.shape:
            raise ValueError(f"Shape differs for {label}: {value.shape} vs {target.shape}")
        finite = torch.isfinite(value) & torch.isfinite(target)
        delta = (value - target).abs()
        checks[label] = {
            "elements": target.numel(),
            "mismatched": int((~finite | (delta > ATOL + RTOL * target.abs())).sum()),
            "max_abs": float(delta.max()) if bool(finite.all()) else None,
        }
    return checks


def regular_step(implementation, args, backward):
    def run():
        output = implementation(*args)
        if backward:
            return output, *torch.autograd.grad(output, args[:3])
        return (output,)

    return run


def capture(step):
    # Warm allocator and specialization on a side stream before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = step()

    def replay():
        graph.replay()
        return result

    return replay


def measure(step, warmup, steps):
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    # Host timings surround just the call. Synchronized latency and device
    # stream intervals are sampled in separate loops to avoid event overhead.
    host_us, wall_us = [], []
    for _ in range(steps):
        start = time.perf_counter_ns()
        out = step()
        submitted = time.perf_counter_ns()
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        host_us.append((submitted - start) / 1e3)
        wall_us.append((end - start) / 1e3)
        del out

    before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    before.record()
    after.record()
    after.synchronize()
    stream_us = []
    for _ in range(steps):
        before.record()
        out = step()
        after.record()
        after.synchronize()
        stream_us.append(before.elapsed_time(after) * 1000)
        del out
    return {
        "host_us": statistics.median(host_us),
        "wall_us": statistics.median(wall_us),
        "stream_us": statistics.median(stream_us),
        "times_host_us": host_us,
        "times_wall_us": wall_us,
        "times_stream_us": stream_us,
    }


def profiler_trace(step, target):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        for _ in range(5):
            with torch.profiler.record_function("paper_dispatch_call"):
                step()
                torch.cuda.synchronize()
    profile.export_chrome_trace(str(target))
    kernels = {}
    for event in json.loads(target.read_text())["traceEvents"]:
        if event.get("cat") != "kernel":
            continue
        times = kernels.setdefault(event["name"], [])
        times.append(event["dur"])
    return {
        "kernel_count": sum(map(len, kernels.values())) / 5,
        "kernel_busy_us": sum(sum(times) for times in kernels.values()) / 5,
    }


def export_joint(module, args):
    from torch.export.experimental import _export_forward_backward
    from torch.export.graph_signature import OutputKind
    from torch.utils._pytree import tree_structure

    exported = _export_forward_backward(torch.export.export(module, args))
    outputs = exported.graph_signature.output_specs
    expected = [OutputKind.LOSS_OUTPUT] + [OutputKind.GRADIENT_TO_USER_INPUT] * 3
    if [entry.kind for entry in outputs] != expected:
        raise RuntimeError(f"Joint export returned unexpected outputs: {outputs}")
    # Joint export adds the gradients to the graph but retains the original
    # scalar-loss pytree. The package loader needs the updated tuple schema.
    root = exported.module_call_graph[0].signature
    root.outputs = [entry.arg for entry in outputs]
    root.out_spec = tree_structure(tuple(0 for _ in outputs))
    return exported


def aoti_package(module, args, backward, package_path):
    exported = export_joint(module, args) if backward else torch.export.export(module, args)
    package = torch._inductor.aoti_compile_and_package(exported, package_path=str(package_path))
    loaded = torch._inductor.aoti_load_package(package)

    def call():
        result = loaded(*args)
        return (result,) if isinstance(result, torch.Tensor) else tuple(result)

    return call, exported


def cpp_build(directory):
    torch_dir = Path(torch.__file__).resolve().parent
    include = torch_dir / "include"
    torch_lib = torch_dir / "lib"
    cuda_dir = Path(os.environ["CUDA_HOME"])
    executable = directory / "aoti_runner"
    source = Path(__file__).with_name("exp6_aoti_runner.cpp")
    command = [
        os.environ["CXX"],
        "-std=c++17",
        "-O2",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        f"-I{include}",
        f"-I{include / 'torch/csrc/api/include'}",
        f"-I{cuda_dir / 'include'}",
        str(source),
        "-o",
        str(executable),
        f"-L{torch_lib}",
        f"-Wl,-rpath,{torch_lib}",
        f"-L{cuda_dir / 'lib64'}",
        "-Wl,--no-as-needed",
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-lc10_cuda",
        "-lc10",
        "-lcudart",
    ]
    with (directory / "cpp-build.log").open("w") as logfile:
        subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT, check=True)
    return executable


def build_cpp_measurement(executable, package_path, args, reference, warmup, steps):
    fixture = package_path.with_suffix(".fixture.pt")
    archive = CppInputArchive((*args, *reference))
    torch.jit.trace(archive, ()).save(str(fixture))
    command = [str(executable), str(package_path), str(fixture), str(len(args)), str(warmup), str(steps)]
    output = subprocess.run(command, capture_output=True, text=True, check=False)
    package_path.with_suffix(".cpp.log").write_text(output.stdout + output.stderr)
    if output.returncode:
        raise RuntimeError(f"C++ runner returned {output.returncode}: {output.stderr[-2600:]}")
    return json.loads(output.stdout)


def external_callable(arm, module, args, n, backward):
    lib = library_module(arm)
    erased = erase_labels(lower_tensor_product(module.convolution.tp))
    backend = lib.Conv(lib.import_library(strict=True), erased, torch.float32, args[0].device)
    apply, graph_info = backend.bind(args[3], args[4], n)

    def forward(x, y, w, _src, _dst, cotangent):
        value = apply(x, y, w)
        return (value * cotangent).sum() if backward else value

    return forward, {"library": backend.describe(), "graph_view": graph_info}


def problem_inputs(spec, graph, backward):
    device = torch.device("cuda")
    n, e = graph["num_nodes"], graph["src"].numel()
    module = Convolution(o3.TensorProductConv(*spec, backend="triton").to(device), backward)
    generator = torch.Generator().manual_seed(20261124)

    def sample(shape, require_grad=False):
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device).requires_grad_(require_grad)

    args = (
        sample((n, module.convolution.irreps_in1.dim), backward),
        sample((e, module.convolution.irreps_in2.dim), backward),
        sample((e, module.convolution.weight_numel), backward),
        graph["src"].to(device),
        graph["dst"].to(device),
        sample((n, module.convolution.irreps_out.dim)),
    )
    return module, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("soc", "o3"))
    parser.add_argument("--workloads", nargs="+", choices=list(TENSOR_NAMES), default=list(TENSOR_NAMES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--no-cpp", action="store_true")
    parser.add_argument("--no-profile", action="store_true")
    cli = parser.parse_args()
    model = cli.model or ("soc", "o3")[int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))]
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    properties = torch.cuda.get_device_properties(0)
    gpu = os.environ["PAPER_GPU"]
    if gpu not in properties.name:
        raise RuntimeError(f"Expected RTX {gpu}; got {properties.name}")
    job = os.environ["SLURM_JOB_ID"]
    raw = Path(os.environ["PAPER_RAW"])
    output = raw / f"exp6-{job}.jsonl"
    artifacts = raw / "aoti" / job
    artifacts.mkdir(parents=True, exist_ok=True)
    graph = benchmark_graph("spingnn-3408")
    spec = spingnn_layer(1, 16, 2) if model == "soc" else conv_o3(64, 2)
    meta = {
        "job_id": job,
        "array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"),
        "host": socket.gethostname(),
        "gpu": gpu,
        "gpu_name": properties.name,
        "gpu_uuid": "GPU-" + str(properties.uuid).removeprefix("GPU-"),
        "model": model,
        "soc_layer_index": 1 if model == "soc" else None,
        "u": 16 if model == "soc" else 64,
        "lmax": 2,
        "n": graph["num_nodes"],
        "e": graph["stats"]["num_edges"],
        "graph": graph["stats"],
        "num_paths": len(spec[3]),
        "dtype": "float32",
        "torch": str(torch.__version__),
        "triton": importlib.metadata.version("triton"),
        "tf32": False,
        "deterministic": True,
        "rtol": RTOL,
        "atol": ATOL,
        "warmup": cli.warmup,
        "steps": cli.steps,
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_seed": 20261124,
    }

    def emit(kind, **record):
        row = dict(meta, kind=kind, **record)
        with output.open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        # Keep raw timing samples in the JSONL; logs summarize each arm.
        print(json.dumps({k: v for k, v in row.items() if not k.startswith("times_")}, allow_nan=False), flush=True)

    cpp = None
    cpp_error = None
    emit("setup")
    for workload in cli.workloads:
        backward = workload == "backward"
        module, args = problem_inputs(spec, graph, backward)
        with torch.set_grad_enabled(backward):
            native_graph = Graph(args[3], args[4], meta["n"])
            if backward:
                _ = native_graph.src_rowptr
            _ = native_graph.dst_rowptr

            def graph_bound(x, y, w, src, dst, cotangent):
                value = module.convolution(x, y, w, src, dst, graph=native_graph)
                return (value * cotangent).sum() if backward else value

            eager = regular_step(graph_bound, args, backward)
            eager_reference = tuple(value.detach() for value in eager())
            torch.set_default_dtype(torch.float64)
            try:
                fp64 = Convolution(o3.TensorProductConv(*spec, backend="codegen").cuda(), backward)
            finally:
                torch.set_default_dtype(torch.float32)
            reference_args = tuple(
                t.detach().double().requires_grad_(t.requires_grad) if t.is_floating_point() else t for t in args
            )
            reference = tuple(value.detach() for value in regular_step(fp64, reference_args, backward)())
            del fp64, reference_args
            for arm in cli.arms:
                extra = {}
                try:
                    started = time.perf_counter()
                    if arm == "eager":
                        step = eager
                        extra["implementation"] = module.convolution.last_impl
                    elif arm == "compile":
                        compiled = torch.compile(module, fullgraph=True, options={"triton.cudagraphs": False})
                        step = regular_step(compiled, args, backward)
                    elif arm == "aoti":
                        package = artifacts / f"{model}-{workload}.pt2"
                        step, exported = aoti_package(module, args, backward, package)
                        extra["exported_triton_ops"] = sorted(
                            {str(node.target) for node in exported.graph.nodes if "te3nn" in str(node.target)}
                        )
                        extra.update(
                            package_execution="explicit_joint_first_derivative" if backward else "forward",
                            package_bytes=package.stat().st_size,
                            package=str(package.relative_to(raw)),
                            package_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
                        )
                    elif arm == "cuda_graph":
                        step = capture(eager)
                    else:
                        external, extra = external_callable(arm, module, args, meta["n"], backward)
                        step = regular_step(external, args, backward)
                    sample = tuple(v.detach() for v in step())
                    torch.cuda.synchronize()
                    setup_seconds = time.perf_counter() - started
                    checks = validate(sample, reference, workload)
                    dispatch_checks = validate(sample, eager_reference, workload)
                    metrics = measure(step, cli.warmup, cli.steps)
                    torch.cuda.synchronize()
                    agreement = [*checks.values(), *dispatch_checks.values()]
                    status = "measured" if all(check["mismatched"] == 0 for check in agreement) else "numerical_mismatch"
                    emit(
                        "measurement",
                        arm=arm,
                        workload=workload,
                        status=status,
                        checks=checks,
                        checks_vs_eager=dispatch_checks,
                        setup_seconds=setup_seconds,
                        **metrics,
                        **extra,
                    )
                    if not cli.no_profile:
                        try:
                            name = f"{model}-{workload}-{arm}.trace.json"
                            emit(
                                "kernel_profile",
                                arm=arm,
                                workload=workload,
                                trace=name,
                                **profiler_trace(step, artifacts / name),
                            )
                        except Exception as exc:
                            emit("diagnostic", arm=arm, workload=workload, stage="profile", error=str(exc))
                    if arm == "aoti" and not cli.no_cpp:
                        try:
                            if cpp is None and cpp_error is None:
                                try:
                                    cpp = cpp_build(artifacts)
                                except Exception as exc:
                                    cpp_error = str(exc)
                            if cpp is None:
                                raise RuntimeError(cpp_error)
                            # C++ accepts flattened tensors and the Python loader's already-verified output.
                            metrics = build_cpp_measurement(cpp, package, args, sample, cli.warmup, cli.steps)
                            emit(
                                "measurement",
                                arm="aoti_cpp",
                                workload=workload,
                                status=status,
                                checks=checks,
                                checks_vs_eager=dispatch_checks,
                                **metrics,
                                **extra,
                            )
                        except Exception as exc:
                            emit(
                                "failure",
                                arm="aoti_cpp",
                                workload=workload,
                                status="error",
                                error=str(exc),
                                trace=traceback.format_exc()[-3500:],
                            )
                except Exception as exc:
                    emit(
                        "failure",
                        arm=arm,
                        workload=workload,
                        status="error",
                        error=str(exc),
                        trace=traceback.format_exc()[-3500:],
                    )
            torch._dynamo.reset()


if __name__ == "__main__":
    main()
